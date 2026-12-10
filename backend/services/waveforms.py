import numpy as np

from firmware import signals


def generate_simple_waveform(
    waveform_type: str,
    freq_hz: float,
    amp: float,
    dac_sr: float,
    buf_len: int,
    duty_cycle: float = 0.5,
) -> np.ndarray:
    match waveform_type:
        case "static":
            return np.zeros(int(buf_len), dtype=np.int16)
        case "sine":
            return signals.sine(freq_hz, dac_sr, buf_len, amplitude=amp)
        case "cos":
            return signals.cosine(freq_hz, dac_sr, buf_len, amplitude=amp)
        case "sawtooth":
            return signals.sawtooth(freq_hz, dac_sr, buf_len, amplitude=amp)
        case "square":
            if not (0.0 <= duty_cycle <= 1.0):
                raise ValueError("duty_cycle must be between 0 and 1")
            return signals.square(freq_hz, dac_sr, buf_len, amplitude=amp, duty=duty_cycle)
        case _:
            raise ValueError(f"Unsupported waveform type: {waveform_type}")
