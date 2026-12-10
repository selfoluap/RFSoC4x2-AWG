"""Tests for the live ADC view: raw frames and the per-connection session loop."""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from backend.services.live import LiveView, run_live_session  # noqa: E402

from firmware.adc_capture import ADC_SAMPLE_RATE as FS  # noqa: E402


class FakeAdc:
    """Each input carries a different tone; counts captures."""

    def __init__(self, noise=20.0):
        self.tones = {"A": (400e6, 8000), "B": (900e6, 2000), "C": (1000e6, 30000), "D": (100e6, 500)}
        self.noise = noise
        self.calls = []
        self.rng = np.random.default_rng(0)
        self.burst = None

    def __call__(self, adc, samples):
        self.calls.append((adc, samples))
        freq, amp = self.tones[adc]
        t = (np.arange(samples) + self.rng.integers(0, 10_000)) / FS
        data = amp * np.sin(2 * np.pi * freq * t) + self.rng.normal(0, self.noise, samples)
        if self.burst:
            data += self.burst[1] * np.sin(2 * np.pi * self.burst[0] * t)
            self.burst = None
        return np.clip(np.round(data), -32764, 32764).astype(np.int16)


def samples_of(data):
    return np.frombuffer(data, dtype="<i2")


def test_frame_is_a_json_header_and_the_raw_samples():
    adc = FakeAdc()
    view = LiveView(adc)
    header, data = view.frame()
    json.dumps(header)
    assert adc.calls == [("A", 16384)]
    assert header["samples"] == 16384 and header["sample_rate_hz"] == FS
    assert header["seq"] == 1 and header["adc"] == "A" and header["triggered"] is None
    x = samples_of(data)
    assert x.size == 16384 and 7000 < np.abs(x).max() <= 8200          # the 8000-code tone on A


def test_settings_change_input_and_record_length():
    adc = FakeAdc()
    view = LiveView(adc)
    view.update(adc="c", samples=4096)
    header, data = view.frame()
    assert header["adc"] == "C" and header["samples"] == 4096
    assert adc.calls == [("C", 4096)] and samples_of(data).size == 4096


def test_invalid_settings_are_rejected_and_change_nothing():
    view = LiveView(FakeAdc(), capacity=65536)
    before = view.settings()
    for bad in ({"adc": "E"}, {"samples": 100}, {"samples": 65537}, {"fps": 100}, {"fps": "nan"},
                {"samples": 2048, "fps": 1000}, {"samples": 2048, "trigger": "edge"},
                {"nfft": 4096}, {"colour": "red"}):
        with pytest.raises(ValueError):
            view.update(**bad)
        assert view.settings() == before
    assert view.info()["capacity_samples"] == 65536


# ---------------------------------------------------------------------------- session loop
class FakeSocket:
    def __init__(self, script):
        self.script = list(script)       # (after_n_frames or predicate(socket), message or "close")
        self.sent = []
        self.closed = asyncio.Event()

    def frames(self):
        return [m for m in self.sent if isinstance(m, dict) and m["type"] == "frame"]

    async def receive_json(self):
        while True:
            ready = self.script and self.script[0][0]
            if self.script and (ready(self) if callable(ready) else len(self.frames()) >= ready):
                _, message = self.script.pop(0)
                if message == "close":
                    self.closed.set()
                    raise ConnectionError("closed")
                return message
            await asyncio.sleep(0.001)

    async def send_json(self, message):
        if self.closed.is_set():
            raise ConnectionError("closed")
        json.dumps(message)
        self.sent.append(message)

    async def send_bytes(self, data):
        if self.closed.is_set():
            raise ConnectionError("closed")
        assert isinstance(data, bytes)
        self.sent.append(data)


def run_session(view, script, timeout=5.0):
    socket = FakeSocket(script)

    async def main():
        await asyncio.wait_for(
            run_live_session(view, socket.receive_json, socket.send_json, socket.send_bytes,
                             sleep=lambda s: asyncio.sleep(min(s, 0.002))),
            timeout,
        )

    asyncio.run(main())
    return socket


def test_session_sends_info_then_frames_and_stops_capturing_when_the_client_leaves():
    adc = FakeAdc()
    view = LiveView(adc)
    socket = run_session(view, [(5, "close")])
    assert socket.sent[0]["type"] == "info" and socket.sent[0]["inputs"] == ["A", "B", "C", "D"]
    assert len(socket.frames()) >= 5
    assert [f["seq"] for f in socket.frames()] == list(range(1, len(socket.frames()) + 1))
    captures = len(adc.calls)
    assert captures <= len(socket.frames()) + 1, "no captures without a viewer"
    for i, message in enumerate(socket.sent):                     # every header has its samples
        if isinstance(message, dict) and message["type"] == "frame" and i + 1 < len(socket.sent):
            assert samples_of(socket.sent[i + 1]).size == message["samples"]


def test_session_applies_settings_and_reports_bad_ones():
    view = LiveView(FakeAdc())
    socket = run_session(view, [
        (2, {"adc": "B", "samples": 8192}),
        (4, {"samples": 5}),
        (6, {"running": False}),
        (6, {"running": True, "adc": "D"}),
        (8, "close"),
    ])
    types = [m["type"] for m in socket.sent if isinstance(m, dict)]
    assert types.count("settings") == 3 and types.count("error") == 1
    assert "samples must be" in next(m["message"] for m in socket.sent if isinstance(m, dict) and m["type"] == "error")
    frames = socket.frames()
    assert frames[0]["adc"] == "A" and frames[-1]["adc"] == "D"
    assert any(f["adc"] == "B" and f["samples"] == 8192 for f in frames)


def test_session_reports_capture_failure_and_pauses():
    def broken(adc, samples):
        raise RuntimeError("timed out waiting for the capture to finish")

    view = LiveView(broken)
    has_error = lambda socket: any(isinstance(m, dict) and m["type"] == "error" for m in socket.sent)
    socket = run_session(view, [(0, {"fps": 5}), (has_error, "close")])
    errors = [m for m in socket.sent if isinstance(m, dict) and m["type"] == "error"]
    assert errors and "capture failed" in errors[0]["message"]
    assert not view.running


# ---------------------------------------------------------------------------- analog trigger mode
def test_analog_trigger_mode_uses_the_triggered_capture_and_reports_it():
    adc = FakeAdc()
    outcomes = [True, True, False]

    def triggered(name, samples):
        return adc(name, samples), outcomes.pop(0)

    info = {"enabled": True, "adc": "A", "mode": "envelope", "threshold": 4000}
    view = LiveView(adc, capture_triggered=triggered, trigger_info=lambda: info)
    assert view.info()["trigger_modes"] == ["free", "analog"]
    free, _ = view.frame()
    assert free["triggered"] is None and free["trigger"] == info
    view.update(trigger="analog")
    assert view.settings()["trigger"] == "analog"
    assert [view.frame()[0]["triggered"] for _ in range(3)] == [True, True, False]
    view.update(trigger="free")
    assert view.frame()[0]["triggered"] is None


def test_analog_trigger_mode_needs_the_hardware():
    view = LiveView(FakeAdc())
    assert view.info()["trigger_modes"] == ["free"]
    with pytest.raises(ValueError, match="no analog trigger"):
        view.update(trigger="analog")
    with pytest.raises(ValueError):
        view.update(trigger="edge")
    assert view.settings()["trigger"] == "free" and view.frame()[0]["trigger"] is None


def test_all_inputs_at_once_send_four_equal_blocks():
    one = FakeAdc()
    all_inputs = lambda adc, n: np.stack([one(a, n) for a in "ABCD"]) if adc == "all" else one(adc, n)
    view = LiveView(all_inputs, capacity=262144, all_capacity=65536)
    assert "all" in view.info()["inputs"] and view.info()["capacity_all_samples"] == 65536
    view.update(samples=131072)
    view.update(adc="ALL")                             # the kept record length is shortened
    header, data = view.frame()
    assert (header["adc"], header["channels"], header["samples"]) == ("all", ["A", "B", "C", "D"], 65536)
    blocks = samples_of(data).reshape(4, 65536)
    assert 7000 < np.abs(blocks[0]).max() <= 8200 and np.abs(blocks[3]).max() < 700   # A, then ... D
    with pytest.raises(ValueError):
        view.update(samples=65537)
    with pytest.raises(ValueError):
        LiveView(FakeAdc()).update(adc="all")          # bitstream without it
