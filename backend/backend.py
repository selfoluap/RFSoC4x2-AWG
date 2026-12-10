"""Web API of the board, used by the desktop app (app/)."""

import asyncio
import collections
import logging
from contextlib import asynccontextmanager
from typing import Any, List, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.services.hardware import DAC_CHANNELS, HardwareService, hardware_service
from backend.services.live import LiveView, run_live_session
from backend.services.waveforms import generate_simple_waveform
from firmware import serrodyne
from firmware.adc_capture import ADC_INPUTS, ADC_SAMPLE_RATE, ALL_SAMPLES_MAX, CaptureError
from firmware.device import DeviceError


class LogBuffer(logging.Handler):
    """The last log records of this process, served by GET /logs."""

    def __init__(self, size: int = 500):
        super().__init__(level=logging.INFO)
        self.records = collections.deque(maxlen=size)
        self.seq = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.seq += 1
        self.records.append({"seq": self.seq, "time": record.created, "level": record.levelname,
                             "logger": record.name, "message": record.getMessage()})


log_buffer = LogBuffer()
logging.getLogger().addHandler(log_buffer)
logging.getLogger("backend").setLevel(logging.INFO)
logger = logging.getLogger(__name__)
ADC_LABELS = sorted(ADC_INPUTS)


class SimpleWaveformParams(BaseModel):
    channels: List[Literal["dac0", "dac2"]] = Field(default_factory=lambda: ["dac0"])
    waveform_type: str
    freq_mhz: float = 250.0
    amp: int = Field(default=16383, ge=1, le=32767)    # DAC codes; ge=1 also stops pydantic 1 truncating 0.5 to 0
    duty_cycle: float = Field(default=0.5, ge=0.0, le=1.0)


class AnalogTriggerParams(BaseModel):
    adc: Literal["A", "B", "C", "D"] = "A"
    mode: Literal["envelope", "rising", "falling"] = "envelope"
    threshold: int = 2000
    off_threshold: int | None = None
    release_ns: float | None = None
    enabled: bool = True


class RampLine(BaseModel):
    freq_hz: float
    share: float = Field(default=1.0, ge=0.0)
    amplitude: int | None = Field(default=None, ge=0, le=serrodyne.MAX_AMPLITUDE)


class RampParams(BaseModel):
    """Serrodyne ramp generator settings; see firmware/serrodyne.py ``plan``."""

    lines: List[RampLine]                                  # 1 to 4; serrodyne.plan checks
    period_samples: int = Field(default=1952, ge=serrodyne.MIN_PERIOD, le=serrodyne.MAX_PERIOD)
    sweep_hz: float = 0.0
    sweep_s: float | None = Field(default=None, gt=0.0)   # None: static pattern, needs end="hold"
    step_s: float | None = Field(default=None, gt=0.0)    # None: continuous sweep
    hold_s: float | None = Field(default=None, gt=0.0)    # end="repeat" only: hold before restarting
    amplitude: int = Field(default=30000, ge=0, le=serrodyne.MAX_AMPLITUDE)
    end: Literal["stop", "hold", "loop", "repeat"] = "hold"
    run_in: bool = False

    def plan_kwargs(self) -> dict:
        return {
            "lines": [(line.freq_hz, line.share) for line in self.lines],
            "period_samples": self.period_samples,
            "sweep_hz": self.sweep_hz,
            "sweep_s": self.sweep_s,
            "step_s": self.step_s,
            "hold_s": self.hold_s,
            "amplitude": [self.amplitude if line.amplitude is None else line.amplitude
                          for line in self.lines],
            "end": self.end,
            "run_in": self.run_in,
        }


class RampPlanParams(RampParams):
    preview_samples: int = Field(default=0, ge=0, le=65536)


class ArmParams(BaseModel):
    trigger: Literal["immediate", "software", "external"] = "software"
    repeats: int = Field(default=1, ge=1)
    end: Literal["stop", "hold", "loop"] = "stop"


class ClockParams(BaseModel):
    source: Literal["internal", "external"]


class CaptureParams(BaseModel):
    adc: Literal["A", "B", "C", "D", "all"] = "A"        # "all": every input at once
    samples: int = Field(default=65536, ge=16)
    trigger: Literal["software", "external", "dac0", "dac2", "analog"] = "software"
    delay_s: float = Field(default=0.0, ge=0.0)
    timeout_s: float = Field(default=1.0, gt=0.0, le=30.0)
    auto: bool = True
    fire: bool = False


def get_hardware_service() -> HardwareService:
    return hardware_service


def normalize_channels(channels: List[str]) -> List[str]:
    unique_channels = list(dict.fromkeys(channels))
    if not unique_channels:
        raise ValueError("Select at least one DAC channel")
    unsupported = [channel for channel in unique_channels if channel not in DAC_CHANNELS]
    if unsupported:
        raise ValueError(f"Unsupported DAC channel: {', '.join(unsupported)}")
    return unique_channels


@asynccontextmanager
async def lifespan(app: FastAPI):
    hardware_service.initialize()
    logger.info("hardware initialized")
    yield


app = FastAPI(
    title="RFSoC AWG Backend",
    description="REST API for RFSoC Arbitrary Waveform Generator control",
    version="1.0.0",
    lifespan=lifespan,
)

@app.exception_handler(DeviceError)
@app.exception_handler(serrodyne.SerrodyneError)
@app.exception_handler(CaptureError)
async def device_state_error(request: Request, error: Exception):
    """The request is valid, but the device cannot do it in its state or with this bitstream."""
    logger.warning("%s %s: %s", request.method, request.url.path, error)
    return JSONResponse(status_code=409, content={"detail": str(error)})


@app.exception_handler(ValueError)
async def bad_request(request: Request, error: ValueError):
    logger.warning("%s %s: %s", request.method, request.url.path, error)
    return JSONResponse(status_code=400, content={"detail": str(error)})


@app.post("/waveform/simple/load", response_model=dict[str, Any])
def load_simple_waveform(
    params: SimpleWaveformParams,
    hardware: HardwareService = Depends(get_hardware_service),
):
    """A test waveform computed here, loaded as a loop on the given channels; outputs stay off."""
    channels = normalize_channels(params.channels)
    signal = generate_simple_waveform(
        params.waveform_type,
        params.freq_mhz * 1e6,
        params.amp,
        hardware.dac_sr,
        hardware.buf_len,
        params.duty_cycle,
    )
    for channel in channels:
        hardware.load_dac(signal, channel)
    logger.info("%s: %s waveform at %g MHz loaded", ", ".join(channels), params.waveform_type, params.freq_mhz)
    return hardware.device.status()


@app.get("/device/info", response_model=dict[str, Any])
def get_device_info(hardware: HardwareService = Depends(get_hardware_service)):
    """What the loaded bitstream offers: playback modes, trigger input, ADC path, capacities."""
    return hardware.device.info()


@app.get("/device/status", response_model=dict[str, Any])
def get_device_status(hardware: HardwareService = Depends(get_hardware_service)):
    """State of both outputs, whoever set them up (a script through gRPC, or the desktop app)."""
    return hardware.device.status()


@app.post("/device/stop_all", response_model=dict[str, Any])
def stop_all_outputs(hardware: HardwareService = Depends(get_hardware_service)):
    return hardware.device.stop_all()


@app.get("/logs", response_model=dict[str, Any])
def get_logs(after: int = 0):
    """Log records of the backend process newer than sequence number ``after``."""
    return {"records": [r for r in list(log_buffer.records) if r["seq"] > after]}


@app.post("/device/{channel}/loop", response_model=dict[str, Any])
async def load_loop_samples(channel: Literal["dac0", "dac2"], request: Request,
                            hardware: HardwareService = Depends(get_hardware_service)):
    """Load raw samples (little-endian int16 in the body) as a looping waveform; output stays off."""
    entry = next(c for c in hardware.device.info()["channels"] if c["channel"] == channel)
    limit = 2 * entry["loop_samples"]
    body = bytearray()
    async for chunk in request.stream():          # read in pieces: a wrong 1 GB file must not fill the RAM
        body += chunk
        if len(body) > limit:
            raise HTTPException(status_code=413, detail=f"at most {entry['loop_samples']} samples fit in a loop")
    if not body or len(body) % 2:
        raise HTTPException(status_code=400, detail="body must be little-endian int16 samples")
    samples = np.frombuffer(body, dtype="<i2").astype(np.int16)
    status = await asyncio.to_thread(hardware.device.load_loop, channel, samples)
    logger.info("%s: loop of %d samples loaded", channel, samples.size)
    return status


@app.post("/ramp/plan", response_model=dict[str, Any])
def plan_ramp(params: RampPlanParams):
    """Check ramp settings without touching the board: the plan, and optionally the first
    ``preview_samples`` output samples, bit-exact."""
    words, info = serrodyne.plan(**params.plan_kwargs())
    samples = serrodyne.expected(words, params.preview_samples) if params.preview_samples else []
    return {"info": info, "samples": np.asarray(samples, dtype=int).tolist()}


@app.post("/device/{channel}/ramp", response_model=dict[str, Any])
def load_ramp(channel: Literal["dac0", "dac2"], params: RampParams,
              hardware: HardwareService = Depends(get_hardware_service)):
    """Configure the serrodyne ramp generator; arm it with /device/{channel}/arm."""
    status = hardware.device.load_ramp(channel, **params.plan_kwargs())
    info = status.get("ramp", {})
    logger.info("%s: ramp loaded, %d lines, sweep %.1f MHz in %.3f ms, end=%s", channel,
                len(params.lines), params.sweep_hz / 1e6, info.get("duration_s", 0) * 1e3, params.end)
    return status


@app.post("/device/{channel}/arm", response_model=dict[str, Any])
def arm_output(channel: Literal["dac0", "dac2"], params: ArmParams,
               hardware: HardwareService = Depends(get_hardware_service)):
    status = hardware.device.arm(channel, trigger=params.trigger, repeats=params.repeats, end=params.end)
    logger.info("%s: armed (%s trigger) -> %s", channel, params.trigger, status["state"])
    return status


@app.post("/device/{channel}/trigger", response_model=dict[str, Any])
def trigger_output(channel: Literal["dac0", "dac2"],
                   hardware: HardwareService = Depends(get_hardware_service)):
    status = hardware.device.trigger(channel)
    logger.info("%s: software trigger", channel)
    return status


@app.post("/device/{channel}/stop", response_model=dict[str, Any])
def stop_output(channel: Literal["dac0", "dac2"],
                hardware: HardwareService = Depends(get_hardware_service)):
    status = hardware.device.stop(channel)
    logger.info("%s: stopped", channel)
    return status


@app.post("/device/clock", response_model=dict[str, Any])
def set_clock_source(params: ClockParams, hardware: HardwareService = Depends(get_hardware_service)):
    """Switch the RF clock reference. Both outputs are stopped first. "external" needs 10 MHz on
    CLK IN, otherwise the clocks lose lock."""
    hardware.device.set_clock_source(params.source)
    logger.info("RF clock reference: %s (outputs stopped)", params.source)
    return {"clock_source": params.source}


@app.post("/device/sync_tiles", response_model=dict[str, Any])
def sync_tiles(hardware: HardwareService = Depends(get_hardware_service)):
    """Multi-tile sync of the DAC tiles, and of the ADC tiles when the bitstream has it. Both
    outputs are stopped first."""
    result = hardware.device.sync_tiles()
    logger.info("tile sync: DAC %s, ADC %s (outputs stopped)", result["dac"],
                result["adc"] if result["adc"] else "not in this bitstream")
    return result


@app.post("/adc/capture")
def capture_adc(params: CaptureParams, hardware: HardwareService = Depends(get_hardware_service)):
    """One capture. The body of the reply is the samples as little-endian int16 (adc "all":
    input A, then B, C, D, equally long); the headers X-Triggered (1, or 0 when ``auto`` captured
    without a trigger), X-Sample-Rate and X-Channels (e.g. "A" or "A,B,C,D") describe them."""
    data, triggered = hardware.capture_adc_single(
        params.adc, params.samples, trigger=params.trigger, delay_s=params.delay_s,
        timeout_s=params.timeout_s, auto=params.auto, fire=params.fire)
    channels = ADC_LABELS if params.adc == "all" else [params.adc]
    logger.info("capture ADC %s: %d samples, %s trigger%s", params.adc, data.shape[-1], params.trigger,
                "" if triggered else " (none came, captured anyway)")
    return Response(content=data.astype("<i2").tobytes(), media_type="application/octet-stream",
                    headers={"X-Triggered": "1" if triggered else "0",
                             "X-Sample-Rate": repr(ADC_SAMPLE_RATE), "X-Channels": ",".join(channels)})


@app.get("/adc/trigger", response_model=dict[str, Any])
def get_analog_trigger(hardware: HardwareService = Depends(get_hardware_service)):
    """Settings and status (active, peak, events) of the analog trigger."""
    info = hardware.analog_trigger_info()
    return {"available": False} if info is None else {"available": True, **info}


@app.post("/adc/trigger", response_model=dict[str, Any])
def set_analog_trigger(
    params: AnalogTriggerParams,
    hardware: HardwareService = Depends(get_hardware_service),
):
    trigger = hardware.analog_trigger
    if trigger is None:
        raise HTTPException(status_code=400, detail="This bitstream has no analog trigger")
    try:
        trigger.configure(
            params.adc,
            threshold=params.threshold,
            mode=params.mode,
            off_threshold=params.off_threshold,
            release_s=None if params.release_ns is None else params.release_ns * 1e-9,
            enable=params.enabled,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"available": True, **trigger.info()}


@app.websocket("/adc/live")
async def adc_live(websocket: WebSocket):
    """Live ADC records, raw.

    The server sends one "info" message, then while running a "frame" header followed by one
    binary message of little-endian int16 samples. The app may send settings at any time:
    {"adc": "A".."D" or "all", "samples": 1024..capacity, "fps": 0.5..30, "running": bool,
    "trigger": "free" | "analog"}. Captures only run while a client is connected.
    """
    await websocket.accept()
    capture = hardware_service.adc
    if capture is None:
        await websocket.send_json({
            "type": "error",
            "message": "This bitstream has no ADC capture path (build with RFSOC_AWG_ADC=1).",
        })
        await websocket.close()
        return
    has_trigger = hardware_service.analog_trigger is not None
    view = LiveView(
        hardware_service.capture_adc,
        capacity=capture.capacity,
        capture_triggered=hardware_service.capture_adc_triggered if has_trigger else None,
        trigger_info=hardware_service.analog_trigger_info if has_trigger else None,
        all_capacity=ALL_SAMPLES_MAX if hardware_service.device.capabilities().get("adc_all") else 0,
    )
    await run_live_session(view, websocket.receive_json, websocket.send_json, websocket.send_bytes)
    try:
        await websocket.close()
    except Exception:
        pass   # already closed by the client

