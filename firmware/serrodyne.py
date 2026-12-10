"""Serrodyne ramp generator (SerrodyneGen in the FPGA): driver and bit-exact model.

The generator computes the serrodyne pattern instead of playing it from memory. Up to four
lines (sawtooth ramps) share each period of T samples: line k plays during segment k, so the
segment lengths set the shares, as ``ratios`` do in ``signals.serrodyne``. Every line has its own
phase accumulator, which keeps running while other segments play, and its frequency can sweep
linearly (or in steps) after the trigger:

    idle (0 V) -> arm -> [run-in: start frequencies] -> trigger -> sweep for N clocks
               -> stop (0 V) | hold (final frequencies) | loop (start again)
               | repeat (final frequencies for hold_s, then start again)

``expected()`` reproduces the FPGA's integer arithmetic bit for bit, so the exact output can be
predicted: for tests, and to check headroom before a filter.

Nothing here imports pynq at module level, so it can be unit tested off the board.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

DAC_SAMPLE_RATE = 9.8304e9
LANES = 32                                   # samples per 307.2 MHz clock
CLOCK_RATE = DAC_SAMPLE_RATE / LANES
N_LINES = 4
FREQ_BITS = 48
FREQ_LSB_HZ = DAC_SAMPLE_RATE / (1 << FREQ_BITS)   # 34.9 uHz
MIN_PERIOD, MAX_PERIOD = 32, 65535
MAX_AMPLITUDE = 32767
MAX_COUNT = (1 << 32) - 1
ID_VALUE = 0x53524447                        # "SRDG"
VERSION_REPEAT = 0x00010100                  # 1.1: end="repeat" and HOLD_CLOCKS

# registers (byte offsets)
REG_CTRL = 0x00
REG_STATUS = 0x04
REG_PERIOD = 0x08
REG_SEG01 = 0x0C
REG_SEG2 = 0x10
REG_SWEEP_CLOCKS = 0x14
REG_STEP_CLOCKS = 0x18
REG_ID = 0x1C
REG_VERSION = 0x20
REG_HOLD_CLOCKS = 0x24                       # from VERSION_REPEAT on
REG_LINE_BASE = 0x40
REG_LINE_STRIDE = 0x20
LINE_FREQ_LO, LINE_FREQ_HI, LINE_SWEEP_LO, LINE_SWEEP_HI = 0x00, 0x04, 0x08, 0x0C
LINE_PHASE, LINE_AMP = 0x10, 0x14

CTRL_ARM = 1 << 0
CTRL_SW_TRIGGER = 1 << 1
CTRL_EXT_TRIG_EN = 1 << 2
CTRL_END_SHIFT = 3
CTRL_SELECT = 1 << 5
CTRL_RUN_IN = 1 << 6
END_MODES = {"stop": 0, "hold": 1, "loop": 2, "repeat": 3}
STATUS_BITS = {"armed": 0, "running": 1, "done": 2, "holding": 3, "stall": 4, "selected": 5}

_M27 = (1 << 27) - 1
_M48 = (1 << 48) - 1
_M64 = (1 << 64) - 1


class SerrodyneError(RuntimeError):
    pass


# ---------------------------------------------------------------------------- register contents
@dataclass
class LineWords:
    freq: int = 0          # cycles per sample x 2^48, 48-bit two's complement
    sweep: int = 0         # signed 48 bit, added to freq every STEP_CLOCKS clocks of the sweep
    phase: int = 0         # start phase x 2^32 (cycles); the accumulator starts at phase << 16
    amplitude: int = 0     # 0 .. 32767: the sawtooth runs from -amplitude to +amplitude


@dataclass
class Words:
    """Everything `arm` latches, as integers exactly as written to the registers."""

    period: int = MIN_PERIOD                 # T, samples
    seg_ends: tuple = (MIN_PERIOD,) * 3      # end of segments 0, 1, 2 (segment 3 ends at T)
    sweep_clocks: int = 1                    # N
    step_clocks: int = 1                     # U: frequencies change every U clocks
    hold_clocks: int = 0                     # H: hold of end="repeat" (else unused)
    end: str = "stop"
    run_in: bool = False
    lines: list = field(default_factory=lambda: [LineWords() for _ in range(N_LINES)])


def freq_word(freq_hz: float) -> int:
    return int(round(float(freq_hz) / DAC_SAMPLE_RATE * (1 << FREQ_BITS))) & _M48


def word_hz(word: int) -> float:
    """Frequency of a 48-bit two's complement frequency word."""
    word &= _M48
    if word >> 47:
        word -= 1 << 48
    return word * FREQ_LSB_HZ


def segment_lengths(ratios: Sequence[float], n_samples: int) -> list[int]:
    """Split n_samples by ratios exactly as ``signals.serrodyne`` does."""
    total = float(sum(ratios))
    lengths = [int(round(n_samples * (float(r) / total))) for r in ratios]
    delta = n_samples - sum(lengths)
    index = 0
    while delta != 0 and index < len(lengths) * 4:
        k = index % len(lengths)
        candidate = lengths[k] + (1 if delta > 0 else -1)
        if candidate >= 0:
            lengths[k] = candidate
            delta = n_samples - sum(lengths)
        index += 1
    return lengths


# ---------------------------------------------------------------------------- bit-exact model
def _line_state(words: Words, line: LineWords, beats: np.ndarray):
    """Phase and frequency accumulators (uint64, 48 bits used) at each beat after the trigger.

    The FPGA, per clock: phase += 32 * freq; during the sweep, freq += sweep at the end of every
    U-th clock, as long as the sweep has not reached its last clock N-1. Closed form:
        F(m)   = F0 + dF * floor(min(m, N-1) / U)
        phi(m) = P + 32 * sum_{j<m} F(j)
    "loop" restarts both at m = N, "repeat" at m = N + H.
    """
    n = max(1, words.sweep_clocks)
    u = max(1, words.step_clocks)
    m = _cycle_beats(words, beats)
    f0 = np.uint64(line.freq & _M48)
    df = np.uint64(line.sweep & _M64)                    # sign-extended two's complement
    with np.errstate(over="ignore"):
        g = (np.minimum(m, n - 1) // u).astype(np.uint64)
        freq = (f0 + df * g) & np.uint64(_M48)
        # G(m) = sum_{j<m} floor(min(j, N-1) / U)
        mc = np.minimum(m, n)
        q = (mc // u).astype(np.uint64)
        r = (mc % u).astype(np.uint64)
        big_g = np.uint64(u) * ((q * (q - np.uint64(1))) // np.uint64(2)) + q * r
        big_g = big_g + np.maximum(m - n, 0).astype(np.uint64) * np.uint64((n - 1) // u)
        s = m.astype(np.uint64) * f0 + df * big_g
        phase = (np.uint64((line.phase & 0xFFFFFFFF) << 16) + (s << np.uint64(5))) & np.uint64(_M48)
    return phase, freq


def _cycle_beats(words: Words, beats) -> np.ndarray:
    """Beats since the last (re)start: "loop" restarts after N clocks, "repeat" after N + H."""
    m = np.asarray(beats, dtype=np.int64)
    n = max(1, words.sweep_clocks)
    if words.end == "loop":
        return m % n
    if words.end == "repeat":
        return m % (n + max(1, words.hold_clocks))
    return m


def expected_beats(words: Words, start_beat: int, n_beats: int) -> np.ndarray:
    """Output samples for beats start_beat .. start_beat+n_beats-1 after the trigger, shape
    (n_beats, 32), int16. Beat 0 is the first beat of the sweep."""
    beats = np.arange(int(start_beat), int(start_beat) + int(n_beats), dtype=np.int64)
    period = max(MIN_PERIOD, int(words.period))
    n = max(1, words.sweep_clocks)
    m = _cycle_beats(words, beats)
    lanes = np.arange(LANES, dtype=np.int64)
    pos = ((m * LANES) % period)[:, None] + lanes[None, :]
    pos = np.where(pos >= period, pos - period, pos)
    e0, e1, e2 = (int(e) for e in words.seg_ends)
    seg = np.where(pos < e0, 0, np.where(pos < e1, 1, np.where(pos < e2, 2, 3)))
    out = np.zeros((beats.size, LANES), dtype=np.int64)
    for k, line in enumerate(words.lines):
        sel = seg == k
        if not sel.any():
            continue
        phase, freq = _line_state(words, line, beats)
        c = (((phase >> np.uint64(21)) + np.uint64(1024)) & np.uint64(_M27)).astype(np.int64)
        a = (freq >> np.uint64(21)).astype(np.int64)
        a = np.where(a >= 1 << 26, a - (1 << 27), a)                 # signed 27 bit
        lane_phase = (c[:, None] + a[:, None] * lanes[None, :]) & _M27
        u16 = lane_phase >> 11                                       # rounded top 16 bits
        v = ((u16 - 32768) * int(line.amplitude) + (1 << 14)) >> 15
        out[sel] = v[sel]
    if words.end == "stop":
        out[beats >= n] = 0
    return out.astype(np.int16)


def expected(words: Words, samples: int, start_sample: int = 0) -> np.ndarray:
    """``samples`` output samples starting ``start_sample`` samples after the sweep starts."""
    first = int(start_sample) // LANES
    last = -(-(int(start_sample) + int(samples)) // LANES)
    data = expected_beats(words, first, last - first).reshape(-1)
    offset = int(start_sample) - first * LANES
    return data[offset: offset + int(samples)]


# ---------------------------------------------------------------------------- planning
def plan(
    lines,
    period_samples: int,
    *,
    sweep_hz=0.0,
    sweep_s: float | None = None,
    amplitude=30000,
    end: str = "stop",
    step_s: float | None = None,
    run_in: bool = False,
    phases=None,
    hold_s: float | None = None,
) -> tuple[Words, dict]:
    """Register words for a serrodyne pattern with a linear Doppler sweep.

    ``lines``: up to four ``(start frequency in Hz, share of the period)``.
    ``period_samples``: gating period T (32 .. 65535); the gating puts sidebands at fs/T.
    ``sweep_hz``: change of every line's frequency over the sweep (a list gives one per line).
    ``sweep_s``: sweep duration. None means a static pattern, played until stop() (end="hold").
    ``step_s``: None for a continuous sweep, or the duration of each step for a staircase.
    ``hold_s``: end="repeat" only: how long the final frequencies play before the sweep restarts.
    ``amplitude``: DAC codes, 0 .. 32767 (a list gives one per line).
    ``phases``: start phase of each line in cycles. By default each segment starts at phase 0 in
    the first period, as ``signals.serrodyne`` does, and a 0 Hz line sits at 0 V.
    """
    lines = [(float(f), float(r)) for f, r in lines]
    if not 1 <= len(lines) <= N_LINES:
        raise ValueError(f"between 1 and {N_LINES} lines")
    if any(r < 0 for _, r in lines) or sum(r for _, r in lines) <= 0:
        raise ValueError("shares must be >= 0 and not all zero")
    if any(abs(f) >= DAC_SAMPLE_RATE / 2 for f, _ in lines):
        raise ValueError("line frequencies must lie within +-fs/2 (4.9152 GHz)")
    period = int(period_samples)
    if not MIN_PERIOD <= period <= MAX_PERIOD:
        raise ValueError(f"period_samples must be between {MIN_PERIOD} and {MAX_PERIOD}")
    if end not in END_MODES:
        raise ValueError(f"end must be one of {sorted(END_MODES)}, got {end!r}")
    nl = len(lines)

    def per_line(value, name):
        values = list(value) if isinstance(value, (list, tuple, np.ndarray)) else [value] * nl
        if len(values) != nl:
            raise ValueError(f"{name} needs one value per line ({nl})")
        return [float(v) for v in values]

    sweeps = per_line(sweep_hz, "sweep_hz")
    amps = per_line(amplitude, "amplitude")
    if any(not 0 <= a <= MAX_AMPLITUDE for a in amps):
        raise ValueError(f"amplitude must be between 0 and {MAX_AMPLITUDE}")

    if sweep_s is None:
        if any(s != 0 for s in sweeps):
            raise ValueError("a sweep needs sweep_s")
        if end != "hold":
            raise ValueError('a static pattern (sweep_s=None) plays until stop(): use end="hold"')
        n_clocks = 1
    else:
        n_clocks = int(round(float(sweep_s) * CLOCK_RATE))
        if not 1 <= n_clocks <= MAX_COUNT:
            raise ValueError(f"sweep_s must be between {1 / CLOCK_RATE:.3g} s and "
                             f"{MAX_COUNT / CLOCK_RATE:.3g} s")
    if step_s is None:
        u_clocks = 1
    else:
        u_clocks = int(round(float(step_s) * CLOCK_RATE))
        if not 1 <= u_clocks <= MAX_COUNT:
            raise ValueError("step_s out of range")
    updates = (n_clocks - 1) // u_clocks
    h_clocks = 0
    if end == "repeat":
        if sweep_s is None or hold_s is None:
            raise ValueError('end="repeat" needs sweep_s and hold_s')
        h_clocks = int(round(float(hold_s) * CLOCK_RATE))
        if not 1 <= h_clocks <= MAX_COUNT:
            raise ValueError(f"hold_s must be between {1 / CLOCK_RATE:.3g} s and "
                             f"{MAX_COUNT / CLOCK_RATE:.3g} s")
    elif hold_s is not None:
        raise ValueError('hold_s only applies to end="repeat"')

    lengths = segment_lengths([r for _, r in lines], period)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)
    ends = list(np.cumsum(lengths).astype(int)) + [period] * (N_LINES - nl)
    words = Words(period=period, seg_ends=tuple(int(e) for e in ends[:3]), sweep_clocks=n_clocks,
                  step_clocks=u_clocks, hold_clocks=h_clocks, end=end, run_in=bool(run_in))

    if phases is not None:
        phases = per_line(phases, "phases")
    for k, ((f, _), s, a) in enumerate(zip(lines, sweeps, amps)):
        fw = freq_word(f)
        dfw = 0
        if updates > 0:
            dfw = int(round(s / DAC_SAMPLE_RATE * (1 << FREQ_BITS) / updates))
            if not -(1 << 47) <= dfw < (1 << 47):
                raise ValueError(f"line {k}: sweep of {s / 1e6:.1f} MHz per update is too large")
        if phases is not None:
            ph = int(round(phases[k] * (1 << 32))) & 0xFFFFFFFF
        elif f == 0:
            ph = 1 << 31                                       # phase pi: 0 V
        else:
            signed = fw - (1 << 48) if fw >> 47 else fw
            p48 = (-signed * int(starts[k])) & _M48           # phase 0 at the segment start
            ph = ((p48 + (1 << 15)) >> 16) & 0xFFFFFFFF
        words.lines[k] = LineWords(freq=fw, sweep=dfw, phase=ph, amplitude=int(round(a)))

    start = [word_hz(w.freq) for w in words.lines[:nl]]
    final = [word_hz(w.freq + w.sweep * updates) for w in words.lines[:nl]]
    info = {
        "period_samples": period,
        "grid_hz": DAC_SAMPLE_RATE / period,
        "segment_samples": lengths,
        "start_freqs_hz": start,
        "final_freqs_hz": final,
        "sweep_hz": [b - a for a, b in zip(start, final)],
        "duration_s": n_clocks / CLOCK_RATE,
        "steps": updates + 1,
        "step_s": u_clocks / CLOCK_RATE,
        "sweep_clocks": n_clocks,
        "step_clocks": u_clocks,
        "hold_s": h_clocks / CLOCK_RATE,
        "hold_clocks": h_clocks,
    }
    return words, info


# ---------------------------------------------------------------------------- driver
def version_text(version: int) -> str:
    return f"{version >> 16}.{version >> 8 & 0xFF}"


class SerrodyneGen:
    """One DAC channel's ramp generator. ``mmio`` has ``read(offset)`` / ``write(offset, value)``.

    While selected (from `arm` until `stop`), the generator drives the DAC instead of the
    sequencer / loop player. Switch only while both are idle.
    """

    def __init__(self, name, mmio, sleep=time.sleep):
        self.name = name
        self.mmio = mmio
        self._sleep = sleep
        self._ctrl = 0
        self.words: Words | None = None
        self.info_last: dict = {}
        ident = int(mmio.read(REG_ID))
        if ident != ID_VALUE:
            raise SerrodyneError(f"{name}: no serrodyne generator (ID 0x{ident:08X})")
        self.version = int(mmio.read(REG_VERSION))
        self._write_ctrl(0)

    # ------------------------------------------------------------------ configuration
    def configure(self, lines, period_samples, **kwargs) -> dict:
        """Plan and write the registers; takes effect at the next `arm`. See ``plan``."""
        if self.status()["running"]:
            raise SerrodyneError(f"{self.name}: stop() before configuring")
        words, info = plan(lines, period_samples, **kwargs)
        if words.end == "repeat" and self.version < VERSION_REPEAT:
            raise SerrodyneError(f"{self.name}: end=\"repeat\" needs a bitstream with SerrodyneGen >= "
                                 f"{version_text(VERSION_REPEAT)}; this one is {version_text(self.version)}")
        self.write_words(words)
        self.info_last = info
        return info

    def write_words(self, words: Words) -> None:
        w = self.mmio.write
        e0, e1, e2 = words.seg_ends
        w(REG_PERIOD, words.period & 0xFFFF)
        w(REG_SEG01, (e0 & 0xFFFF) | (e1 & 0xFFFF) << 16)
        w(REG_SEG2, e2 & 0xFFFF)
        w(REG_SWEEP_CLOCKS, words.sweep_clocks & 0xFFFFFFFF)
        w(REG_STEP_CLOCKS, words.step_clocks & 0xFFFFFFFF)
        if words.end == "repeat":                           # older bitstreams lack the register
            w(REG_HOLD_CLOCKS, words.hold_clocks & 0xFFFFFFFF)
        for k, line in enumerate(words.lines):
            base = REG_LINE_BASE + k * REG_LINE_STRIDE
            w(base + LINE_FREQ_LO, line.freq & 0xFFFFFFFF)
            w(base + LINE_FREQ_HI, (line.freq >> 32) & 0xFFFF)
            w(base + LINE_SWEEP_LO, line.sweep & 0xFFFFFFFF)
            w(base + LINE_SWEEP_HI, (line.sweep >> 32) & 0xFFFF)
            w(base + LINE_PHASE, line.phase & 0xFFFFFFFF)
            w(base + LINE_AMP, line.amplitude & 0x7FFF)
        self.words = replace(words, lines=[replace(x) for x in words.lines])

    # ------------------------------------------------------------------ playback
    def arm(self, external_trigger: bool = False, timeout: float = 1.0) -> None:
        """Select the generator for this DAC, latch the configuration, wait for a trigger."""
        if self.words is None:
            raise SerrodyneError(f"{self.name}: configure() first")
        self._write_ctrl(self._ctrl & CTRL_SELECT)           # disarm, keep the selection
        ctrl = CTRL_SELECT | END_MODES[self.words.end] << CTRL_END_SHIFT
        if self.words.run_in:
            ctrl |= CTRL_RUN_IN
        if external_trigger:
            ctrl |= CTRL_EXT_TRIG_EN
        self._write_ctrl(ctrl)
        self._write_ctrl(ctrl | CTRL_ARM)
        self._wait("armed", True, timeout)

    def trigger(self) -> None:
        """Software trigger; the sweep starts a fixed number of clock cycles later."""
        if not self.status()["armed"]:
            raise SerrodyneError(f"{self.name}: not armed ({self.status()})")
        self._write_ctrl(self._ctrl | CTRL_SW_TRIGGER)
        self._write_ctrl(self._ctrl & ~CTRL_SW_TRIGGER)

    def stop(self, release: bool = True) -> None:
        """Disarm (output 0 V). ``release`` hands the DAC back to the sequencer / loop player."""
        self._write_ctrl(0 if release else self._ctrl & CTRL_SELECT)
        self._sleep(0.001)

    def wait_done(self, timeout: float | None = None) -> dict:
        """Block until an end="stop" sweep has finished; raises if the stream stalled."""
        if self.words is None or self.words.end != "stop":
            raise SerrodyneError(f"{self.name}: only end=\"stop\" sweeps finish")
        if timeout is None:
            timeout = 2.0 * self.words.sweep_clocks / CLOCK_RATE + 1.0
        self._wait("done", True, timeout)
        status = self.status()
        if status["stall"]:
            raise SerrodyneError(f"{self.name}: the output stream stalled")
        return status

    def expected(self, samples: int, start_sample: int = 0) -> np.ndarray:
        """Exact output (int16) of the configured sweep, ``start_sample`` after its start."""
        if self.words is None:
            raise SerrodyneError(f"{self.name}: configure() first")
        return expected(self.words, samples, start_sample)

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        raw = int(self.mmio.read(REG_STATUS))
        return {name: bool(raw >> bit & 1) for name, bit in STATUS_BITS.items()}

    def info(self) -> dict:
        return {"name": self.name, "version": self.version, **self.info_last,
                "status": self.status()}

    # ------------------------------------------------------------------ helpers
    def _write_ctrl(self, value: int) -> None:
        self._ctrl = value & 0xFFFFFFFF
        self.mmio.write(REG_CTRL, self._ctrl)

    def _wait(self, flag: str, value: bool, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while True:
            status = self.status()
            if status[flag] == value:
                return
            if time.monotonic() >= deadline:
                raise SerrodyneError(f"{self.name}: timed out waiting for {flag}={value} ({status})")
            self._sleep(0.0005)


def attach(overlay) -> dict:
    """Ramp generators of an overlay built with RFSOC_AWG_SRDG=1; ``{}`` without them."""
    ip = getattr(overlay, "ip_dict", {})
    gens = {}
    for name, hier in (("dac0", "hier_dac_play"), ("dac2", "hier_dac2_play")):
        key = f"{hier}/SerrodyneGen_0"
        if key not in ip:
            continue
        from pynq import MMIO
        gens[name] = SerrodyneGen(name, MMIO(ip[key]["phys_addr"], ip[key]["addr_range"]))
    return gens
