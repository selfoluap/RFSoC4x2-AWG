"""Web backend endpoints used by the desktop app, run against the device core with the FPGA
models (sequencer, ramp generator registers, ADC capture) instead of the board."""

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from backend import backend  # noqa: E402
from firmware import serrodyne as sg  # noqa: E402
from firmware.device import DeviceCore  # noqa: E402
from test_adc_capture import make_capture  # noqa: E402
from test_device_core import Controller, tone  # noqa: E402

RAMP = {"lines": [{"freq_hz": -1.33e9, "share": 1}, {"freq_hz": 0.0, "share": 5},
                  {"freq_hz": 0.87e9, "share": 3}],
        "period_samples": 1952, "sweep_hz": 604.3e6, "sweep_s": 4.003e-3, "end": "stop"}


@pytest.fixture
def board(monkeypatch):
    controller = Controller(seq=True, ramp=True)
    controller.adc, controller.capture_rig = make_capture()
    core = DeviceCore(controller)
    monkeypatch.setattr(backend.hardware_service, "_device", core)
    return TestClient(backend.app), controller


def test_ramp_plan_needs_no_board_and_validates():
    client = TestClient(backend.app)
    reply = client.post("/ramp/plan", json={**RAMP, "preview_samples": 64})
    assert reply.status_code == 200
    body = reply.json()
    assert len(body["samples"]) == 64 and body["info"]["steps"] > 1
    assert body["info"]["start_freqs_hz"][2] == pytest.approx(0.87e9, abs=1)
    assert client.post("/ramp/plan", json={**RAMP, "period_samples": 10}).status_code == 422
    reply = client.post("/ramp/plan", json={**RAMP, "sweep_s": None})
    assert reply.status_code == 400 and "sweep_s" in reply.json()["detail"]
    reply = client.post("/ramp/plan", json={**RAMP, "end": "repeat", "hold_s": 1e-3})
    assert reply.status_code == 200 and reply.json()["info"]["hold_s"] == pytest.approx(1e-3, abs=4e-9)
    reply = client.post("/ramp/plan", json={**RAMP, "end": "repeat"})
    assert reply.status_code == 400 and "hold_s" in reply.json()["detail"]


def test_ramp_load_arm_trigger_and_stop_all(board):
    client, controller = board
    reply = client.post("/device/dac0/ramp", json=RAMP)
    assert reply.status_code == 200 and reply.json()["mode"] == "ramp"
    assert reply.json()["ramp"]["duration_s"] == pytest.approx(4.003e-3, rel=1e-3)
    assert client.post("/device/dac0/arm", json={"trigger": "software"}).json()["state"] == "armed"
    assert client.post("/device/dac0/trigger").status_code == 200
    client.post("/device/stop_all")
    assert controller.serrodyne["dac0"].mmio.regs[sg.REG_CTRL] == 0
    messages = [r["message"] for r in client.get("/logs").json()["records"]]
    assert any("dac0: ramp loaded" in m for m in messages)
    last = client.get("/logs").json()["records"][-1]["seq"]
    assert client.get(f"/logs?after={last}").json()["records"] == []


def test_device_state_errors_are_409(board):
    client, _ = board
    reply = client.post("/device/dac2/trigger")
    assert reply.status_code == 409 and "nothing is loaded" in reply.json()["detail"]


def test_raw_loop_upload(board):
    client, _ = board
    reply = client.post("/device/dac2/loop", content=tone().astype("<i2").tobytes())
    assert reply.status_code == 200
    assert reply.json()["mode"] == "loop" and reply.json()["loaded_samples"] == 64
    assert client.post("/device/dac2/loop", content=b"\x01\x02\x03").status_code == 400
    capacity = next(c for c in client.get("/device/info").json()["channels"] if c["channel"] == "dac2")["loop_samples"]
    too_long = client.post("/device/dac2/loop", content=bytes(2 * capacity + 2))
    assert too_long.status_code == 413 and client.get("/device/status").json()["outputs"][1]["loaded_samples"] == 64
    assert client.post("/device/dac2/arm", json={"trigger": "immediate"}).json()["state"] == "running"


def test_capture_returns_raw_samples(board):
    client, _ = board
    reply = client.post("/adc/capture", json={"adc": "A", "samples": 1024})
    assert reply.status_code == 200 and reply.headers["x-triggered"] == "1"
    assert float(reply.headers["x-sample-rate"]) == pytest.approx(2.4576e9)
    data = np.frombuffer(reply.content, dtype="<i2")
    assert data.size == 1024 and np.array_equal(np.diff(data), np.ones(1023, dtype=np.int16))


def test_capture_of_all_inputs_returns_four_blocks(board):
    client, _ = board
    reply = client.post("/adc/capture", json={"adc": "all", "samples": 1024})
    assert reply.status_code == 200 and reply.headers["x-channels"] == "A,B,C,D"
    assert np.frombuffer(reply.content, dtype="<i2").size == 4 * 1024


def test_capture_without_trigger_auto_or_error(board):
    client, controller = board
    request = {"samples": 64, "trigger": "dac0", "timeout_s": 0.01}
    reply = client.post("/adc/capture", json=request)
    assert reply.status_code == 200 and reply.headers["x-triggered"] == "0"
    reply = client.post("/adc/capture", json={**request, "auto": False})
    assert reply.status_code == 409
    assert not controller.adc.status()["armed"], "a failed capture is disarmed"
    assert client.post("/adc/capture", json={"samples": 10**9}).status_code == 400


def test_clock_source_stops_outputs_first(board, monkeypatch):
    client, controller = board
    calls = []
    monkeypatch.setattr(controller, "set_external_rf_clks", lambda: calls.append("external"), raising=False)
    monkeypatch.setattr(controller, "set_internal_rf_clks", lambda: calls.append("internal"), raising=False)
    client.post("/device/dac2/loop", content=tone().astype("<i2").tobytes())
    client.post("/device/dac2/arm", json={"trigger": "immediate"})
    assert client.post("/device/clock", json={"source": "external"}).json() == {"clock_source": "external"}
    assert calls == ["external"]
    status = client.get("/device/status").json()["outputs"]
    assert all(o["state"] != "running" for o in status)


def test_live_socket_sends_info_then_header_and_raw_samples(board):
    client, _ = board
    with client.websocket_connect("/adc/live") as ws:
        info = ws.receive_json()
        assert info["type"] == "info" and info["capacity_samples"] >= 4096
        ws.send_json({"adc": "B", "samples": 4096, "fps": 30})
        while True:                              # frames already in flight still have 16384 samples
            message = ws.receive_json()
            if message["type"] == "frame":
                data = ws.receive_bytes()
                assert len(data) == 2 * message["samples"]
                if message["adc"] == "B" and message["samples"] == 4096:
                    break
        assert message["sample_rate_hz"] == pytest.approx(2.4576e9)
        assert np.frombuffer(data, dtype="<i2").size == 4096


def test_simple_waveform_loads_with_output_off(board, monkeypatch):
    client, _ = board
    monkeypatch.setattr(type(backend.hardware_service), "dac_sr", property(lambda self: 9.8304e9))
    monkeypatch.setattr(type(backend.hardware_service), "buf_len", property(lambda self: 4096))
    reply = client.post("/waveform/simple/load", json={"channels": ["dac2"], "waveform_type": "sine"})
    assert reply.status_code == 200
    dac2 = next(o for o in reply.json()["outputs"] if o["channel"] == "dac2")
    assert dac2["mode"] == "loop" and dac2["loaded_samples"] == 4096 and dac2["state"] == "idle"
    reply = client.post("/waveform/simple/load", json={"channels": ["dac2"], "waveform_type": "noise"})
    assert reply.status_code == 400
    reply = client.post("/waveform/simple/load", json={"channels": ["dac2"], "waveform_type": "sine", "amp": 0.5})
    assert reply.status_code == 422          # amp is in DAC codes, not a fraction of full scale


def test_no_cross_site_access(board):
    client, _ = board
    reply = client.options("/device/stop_all", headers={"Origin": "http://evil.example",
                                                        "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in reply.headers


def test_fire_arms_the_capture_before_starting_the_output(board, monkeypatch):
    client, controller = board
    order = []
    core = backend.hardware_service.device
    real_trigger = core.trigger

    def trigger(channel):
        order.append(("start", channel, controller.adc.status()["armed"]))
        result = real_trigger(channel)
        controller.capture_rig.dut.inp.dac0_status = 2            # the model sees DAC0 start
        return result

    monkeypatch.setattr(core, "trigger", trigger)
    client.post("/device/dac0/loop", content=tone().astype("<i2").tobytes())
    client.post("/device/dac0/arm", json={"trigger": "software"})
    reply = client.post("/adc/capture", json={"samples": 64, "trigger": "dac0", "fire": True,
                                              "timeout_s": 0.5, "auto": False})
    assert reply.status_code == 200 and reply.headers["x-triggered"] == "1"
    assert order == [("start", "dac0", True)], "the capture must already wait for the start"
