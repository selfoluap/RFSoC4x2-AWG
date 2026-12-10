import threading
from typing import Optional

import numpy as np

from firmware.adc_capture import CaptureError
from firmware.device import DeviceCore, device_is_loaded, get_device

DAC_AMP = int(np.iinfo(np.int16).max)
DAC_CHANNELS = ("dac0", "dac2")


class HardwareService:
    """What the web backend needs from the board.

    Everything goes through the process-wide device core (firmware/device.py), so the web
    page, the gRPC device server and anything else in this process see one state.
    """

    def __init__(self, device: Optional[DeviceCore] = None):
        self._device = device                 # tests pass one in; on the board it is created lazily
        # one capture memory, shared by the live view and any other capture
        self._adc_lock = threading.Lock()

    def initialize(self) -> None:
        _ = self.device

    @property
    def initialized(self) -> bool:
        return self._device is not None or device_is_loaded()

    @property
    def device(self) -> DeviceCore:
        if self._device is None:
            self._device = get_device()
        return self._device

    @property
    def controller(self):
        return self.device.controller

    def info(self) -> dict:
        return self.controller.info()

    @property
    def dac_sr(self) -> float:
        value = self.info()["rfdc"].get("dac0_sampling_rate_gsps")
        if value is None:
            raise ValueError("Overlay info does not include DAC0 sampling rate")
        return float(value) * 1.0e9

    @property
    def buf_len(self) -> int:
        return int(self.info()["dac0"]["bram_int16_samples"])

    # ------------------------------------------------------------------ test waveforms (loop mode)
    def load_dac(self, signal: np.ndarray, channel: str = "dac0") -> None:
        """Load a looping test waveform, clipped to int16; the output stays off until armed."""
        data = np.round(np.clip(np.asarray(signal, dtype=float), -DAC_AMP, DAC_AMP)).astype(np.int16)
        self.device.load_loop(channel, data)

    # ------------------------------------------------------------------ ADC
    @property
    def adc(self):
        """ADC capture of the overlay, or None when the bitstream has no ADC path."""
        return getattr(self.controller, "adc", None)

    def capture_adc(self, adc: str, samples: int) -> np.ndarray:
        """Capture now from ADC input "A".."D". Safe to call from several threads."""
        capture = self.adc
        if capture is None:
            raise CaptureError("this bitstream has no ADC capture (build with RFSOC_AWG_ADC=1)")
        with self._adc_lock:
            return capture.capture(adc, samples)

    def capture_adc_single(self, adc: str, samples: int, trigger: str = "software",
                           delay_s: float = 0.0, timeout_s: float = 1.0, auto: bool = True,
                           fire: bool = False):
        """One capture on any trigger source; returns ``(samples, triggered)``.

        ``trigger``: "software" (now), "external" (PMOD0 pin 0), "dac0" / "dac2" (start of that
        output) or "analog". ``fire`` software-triggers the armed output named by a "dac0"/"dac2"
        trigger right after the capture is armed, so the record starts with the playback.
        Without a trigger within ``timeout_s``: ``auto`` captures anyway (triggered False),
        otherwise the capture is disarmed and the CaptureError raised.
        """
        capture = self.adc
        if capture is None:
            raise CaptureError("this bitstream has no ADC capture (build with RFSOC_AWG_ADC=1)")
        with self._adc_lock:
            capture.arm(adc, samples, trigger=trigger, delay_s=delay_s)
            try:
                if trigger == "software":
                    capture.trigger()
                elif fire and trigger in DAC_CHANNELS:
                    self.device.trigger(trigger)
                try:
                    return capture.read(timeout=timeout_s), True
                except CaptureError:
                    if not auto:
                        raise
                capture.trigger()
                return capture.read(), False
            except Exception:
                capture.disarm()
                raise

    @property
    def analog_trigger(self):
        """Analog trigger of the overlay, or None when the bitstream has no ADC path."""
        return getattr(self.controller, "analog_trigger", None)

    def capture_adc_triggered(self, adc: str, samples: int, auto_timeout: float = 0.05):
        """Capture on the analog trigger, or after ``auto_timeout`` without one."""
        capture = self.adc
        if capture is None:
            raise CaptureError("this bitstream has no ADC capture (build with RFSOC_AWG_ADC=1)")
        with self._adc_lock:
            return capture.capture_triggered(adc, samples, trigger="analog", auto_timeout=auto_timeout)

    def analog_trigger_info(self) -> Optional[dict]:
        trigger = self.analog_trigger
        return None if trigger is None else trigger.info()


hardware_service = HardwareService()


__all__ = [
    "HardwareService",
    "hardware_service",
    "DAC_AMP",
    "DAC_CHANNELS",
]
