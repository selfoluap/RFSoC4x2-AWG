"""Live ADC view: free-running captures streamed raw to the desktop app.

The processor re-arms the capture block, self-triggers it and reads a record, a few times per
second. Each frame sees at most 107 us of signal, so this shows continuous or repetitive signals,
not rare events. Spectra, averaging and readouts are computed by the app (app/src/dsp.rs), the
same way for live frames and single captures.

This module knows nothing about FastAPI or PYNQ: ``LiveView`` takes a capture function and
``run_live_session`` takes send/receive coroutines, so both are unit tested off the board.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Awaitable, Callable

import numpy as np

from firmware.adc_capture import ADC_INPUTS, ADC_SAMPLE_RATE

ALL = "all"                       # every input at once, sample-aligned (bitstreams with "adc_all")

MIN_SAMPLES = 1024
MAX_FPS = 30.0


class LiveView:
    """Produces frames from a capture function ``capture(adc, samples) -> int16 array``."""

    def __init__(self, capture: Callable[[str, int], np.ndarray], capacity: int = 262144,
                 sample_rate: float = ADC_SAMPLE_RATE, capture_triggered=None, trigger_info=None,
                 all_capacity: int = 0):
        """``all_capacity``: samples per input when recording all inputs at once (adc "all",
        frames of shape (4, n)); 0 when the bitstream cannot. ``capture_triggered(adc, samples) -> (int16 array, triggered)`` enables the "analog"
        trigger mode, which holds the time trace still; ``trigger_info() -> dict`` adds the
        analog trigger's settings and status to every frame."""
        self._capture = capture
        self._capture_triggered = capture_triggered
        self._trigger_info = trigger_info
        self.trigger = "free"
        self.capacity = int(capacity)
        self.all_capacity = int(all_capacity)
        self.sample_rate = float(sample_rate)
        self.adc = "A"
        self.samples = min(16384, self.capacity)
        self.fps = 15.0
        self.running = True
        self.seq = 0

    # ------------------------------------------------------------------ settings
    def settings(self) -> dict:
        return {
            "adc": self.adc,
            "samples": self.samples,
            "fps": self.fps,
            "running": self.running,
            "trigger": self.trigger,
        }

    def info(self) -> dict:
        return {
            "sample_rate_hz": self.sample_rate,
            "capacity_samples": self.capacity,
            "inputs": sorted(ADC_INPUTS) + ([ALL] if self.all_capacity else []),
            "capacity_all_samples": self.all_capacity,
            "max_fps": MAX_FPS,
            "trigger_modes": ["free", "analog"] if self._capture_triggered else ["free"],
            "settings": self.settings(),
        }

    def update(self, adc=None, samples=None, fps=None, running=None, trigger=None, **unknown) -> None:
        """Apply a settings message from the app. Raises ValueError and changes nothing if any
        value is invalid."""
        if unknown:
            raise ValueError(f"unknown setting: {', '.join(sorted(unknown))}")
        new_adc, new_samples, new_fps = self.adc, self.samples, self.fps
        if adc is not None:
            new_adc = ALL if str(adc).lower() == ALL else str(adc).upper()
            if new_adc not in ADC_INPUTS and not (new_adc == ALL and self.all_capacity):
                raise ValueError(f"adc must be one of {self.info()['inputs']}")
        capacity = self.all_capacity if new_adc == ALL else self.capacity
        if samples is not None:
            new_samples = int(samples)
            if not MIN_SAMPLES <= new_samples <= capacity:
                raise ValueError(f"samples must be between {MIN_SAMPLES} and {capacity}")
        new_samples = min(new_samples, capacity)     # a record length kept from one input
        if fps is not None:
            new_fps = float(fps)
            if not (math.isfinite(new_fps) and 0.5 <= new_fps <= MAX_FPS):
                raise ValueError(f"fps must be between 0.5 and {MAX_FPS:g}")
        if trigger is not None:
            if trigger not in ("free", "analog"):
                raise ValueError('trigger must be "free" or "analog"')
            if trigger == "analog" and self._capture_triggered is None:
                raise ValueError("this bitstream has no analog trigger")
            self.trigger = trigger
        self.adc, self.samples, self.fps = new_adc, new_samples, new_fps
        if running is not None:
            self.running = bool(running)

    # ------------------------------------------------------------------ frames
    def frame(self) -> tuple[dict, bytes]:
        """Capture once. Returns the frame header (JSON-serialisable) and the samples as
        little-endian int16 bytes."""
        started = time.perf_counter()
        triggered = None
        if self.trigger == "analog":
            samples, triggered = self._capture_triggered(self.adc, self.samples)
        else:
            samples = self._capture(self.adc, self.samples)
        samples = np.asarray(samples)
        data = samples.astype("<i2").tobytes()       # all inputs: A, then B, C, D
        self.seq += 1
        return {
            "type": "frame",
            "seq": self.seq,
            "adc": self.adc,
            "channels": sorted(ADC_INPUTS) if self.adc == ALL else [self.adc],
            "samples": samples.shape[-1],
            "sample_rate_hz": self.sample_rate,
            # None: free running. True: the record starts at an analog trigger. False: no
            # trigger came in time and the record was taken anyway.
            "triggered": None if triggered is None else bool(triggered),
            "trigger": self._trigger_info() if self._trigger_info else None,
            "capture_ms": round((time.perf_counter() - started) * 1e3, 2),
        }, data


async def run_live_session(
    view: LiveView,
    receive_json: Callable[[], Awaitable[dict]],
    send_json: Callable[[dict], Awaitable[None]],
    send_bytes: Callable[[bytes], Awaitable[None]],
    to_thread=asyncio.to_thread,
    sleep=asyncio.sleep,
) -> None:
    """Serve one app connection until it closes.

    Settings messages from the app are applied as they arrive; frames are captured in a worker
    thread and sent at the requested rate while ``running`` is set, each as a JSON header
    followed by one binary message with the samples. Returns when
    ``receive_json`` or ``send_json`` raises (the socket closed), so the capture loop never
    runs without a viewer.
    """
    closed = asyncio.Event()

    async def reader():
        try:
            while True:
                message = await receive_json()
                try:
                    if not isinstance(message, dict):
                        raise ValueError("settings must be a JSON object")
                    view.update(**message)
                    await send_json({"type": "settings", **view.settings()})
                except (ValueError, TypeError) as error:
                    await send_json({"type": "error", "message": str(error)})
        except Exception:
            pass                                               # disconnect
        finally:
            closed.set()

    reader_task = asyncio.ensure_future(reader())
    try:
        await send_json({"type": "info", **view.info()})
        while not closed.is_set():
            if not view.running:
                await sleep(0.05)
                continue
            started = time.monotonic()
            try:
                header, data = await to_thread(view.frame)
            except Exception as error:                         # hardware trouble: report, pause
                view.running = False
                await send_json({"type": "error", "message": f"capture failed: {error}"})
                await send_json({"type": "settings", **view.settings()})
                continue
            await send_json(header)
            await send_bytes(data)
            await sleep(max(0.0, 1.0 / view.fps - (time.monotonic() - started)))
    except Exception:
        pass                                                   # send failed: socket closed
    finally:
        reader_task.cancel()
        try:
            await reader_task
        except BaseException:
            pass
