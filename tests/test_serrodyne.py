"""Off-board tests for the serrodyne ramp generator: bit-exact model and driver."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from firmware import serrodyne as sg  # noqa: E402
from firmware import signals  # noqa: E402

FS = sg.DAC_SAMPLE_RATE
M48 = (1 << 48) - 1


def staircase(ratios, freqs, pattern, n_steps=2, amplitude=30000):
    blocks, info = signals.serrodyne_staircase(ratios=ratios, freqs_hz=freqs,
                                               pattern_samples=pattern, n_steps=n_steps,
                                               amplitude=amplitude, sample_rate=FS)
    return blocks, info


# ---------------------------------------------------------------------------- pattern
@pytest.mark.parametrize("ratios,freqs,pattern", [
    ([1, 5, 3], [-1.33e9, 0.0, 0.87e9], 1952),
    ([2, 3, 1, 4], [0.4e9, -2.1e9, 1.7e9, 0.0], 2048),
    ([1], [0.87e9], 64),
    ([1, 1], [-0.6e9, 0.6e9], 96),
])
def test_static_pattern_equals_serrodyne(ratios, freqs, pattern):
    blocks, info = staircase(ratios, freqs, pattern)
    words, _ = sg.plan(list(zip(info["snapped_freqs_hz"], ratios)), pattern,
                       amplitude=30000, end="hold")
    got = sg.expected(words, 4 * pattern).astype(int)
    want = np.tile(blocks[0], 4).astype(int)
    assert np.abs(got - want).max() <= 1


def test_zero_hz_line_is_zero_volts():
    words, _ = sg.plan([(0.0, 1)], 64, end="hold")
    assert not sg.expected(words, 640).any()


# ---------------------------------------------------------------------------- accumulators
def iterate(words, line, n_beats):
    """Beat-by-beat version of what the RTL does (python ints)."""
    n, u = max(1, words.sweep_clocks), max(1, words.step_clocks)
    p0, f0 = (line.phase << 16) & M48, line.freq & M48
    df = line.sweep & M48                    # sign-extended to 48 bits
    phi, f, m, sc, h, state, out = p0, f0, 0, 0, 0, "run", []
    for _ in range(n_beats):
        out.append((phi, f))
        if state == "run":
            if m == n - 1:
                if words.end == "loop":
                    phi, f, m, sc = p0, f0, 0, 0
                elif words.end in ("hold", "repeat"):
                    state, h = "hold", 0
                    phi = (phi + 32 * f) & M48
                else:
                    state = "done"
                continue
            phi = (phi + 32 * f) & M48
            if sc == u - 1:
                sc, f = 0, (f + df) & M48
            else:
                sc += 1
            m += 1
        elif state == "hold":
            if words.end == "repeat" and h == max(1, words.hold_clocks) - 1:
                phi, f, m, sc, state = p0, f0, 0, 0, "run"
            else:
                phi, h = (phi + 32 * f) & M48, h + 1
    return out


@pytest.mark.parametrize("end", ["stop", "hold", "loop", "repeat"])
@pytest.mark.parametrize("n,u", [(1, 1), (37, 1), (50, 7), (64, 64), (23, 100)])
def test_closed_form_equals_iteration(end, n, u):
    rng = np.random.default_rng(n * 1000 + u)
    line = sg.LineWords(freq=int(rng.integers(0, 1 << 48)),
                        sweep=int(rng.integers(-(1 << 47), 1 << 47)),
                        phase=int(rng.integers(0, 1 << 32)), amplitude=12345)
    words = sg.Words(period=1000, sweep_clocks=n, step_clocks=u, hold_clocks=11, end=end,
                     lines=[line] * 4)
    nb = 3 * n + 5
    ref = iterate(words, line, nb)
    phase, freq = sg._line_state(words, line, np.arange(nb))
    valid = nb if end != "stop" else n
    assert [(int(p), int(f)) for p, f in zip(phase[:valid], freq[:valid])] == ref[:valid]


# ---------------------------------------------------------------------------- sweep
def peak_hz(x, start, length):
    seg = x[start:start + length].astype(float)
    spec = np.abs(np.fft.rfft(seg * np.hanning(length)))
    j = int(np.argmax(spec[1:])) + 1
    a, b, c = np.log(spec[j - 1:j + 2] + 1e-12)
    return (j + 0.5 * (a - c) / (a - 2 * b + c)) * FS / length


def test_continuous_sweep_slope_and_range():
    words, info = sg.plan([(0.87e9, 1)], 64, sweep_hz=604.3e6, sweep_s=4.003e-3)
    # per-clock rate rounded to 34.9 uHz, accumulated over 1.23 M clocks: <= 21.5 Hz
    assert info["sweep_hz"][0] == pytest.approx(604.3e6, abs=25.0)
    assert info["duration_s"] == pytest.approx(4.003e-3, abs=4e-9)
    rate = 604.3e6 / 4.003e-3
    for t in (0.0, 1e-3, 3.9e-3):
        start = int(t * FS) // 32 * 32
        x = sg.expected(words, 16384, start)
        assert peak_hz(x, 0, 16384) == pytest.approx(0.87e9 + rate * (start + 8192) / FS, abs=0.3e6)


def test_step_mode_reproduces_staircase_frequencies():
    ratios, freqs, pattern, repeats, n_steps = [1, 5, 3], [-1.33e9, 0.0, 0.87e9], 1952, 168, 120
    blocks, info = staircase(ratios, freqs, pattern, n_steps=2)
    step_s = repeats * pattern / FS
    words, plan_info = sg.plan(list(zip(info["snapped_freqs_hz"], ratios)), pattern,
                               sweep_hz=(n_steps - 1) * info["grid_hz"],
                               sweep_s=n_steps * step_s, step_s=step_s)
    assert plan_info["steps"] == n_steps
    clocks_per_step = repeats * pattern // 32
    for k in (0, 1, 60, 119):
        _, freq = sg._line_state(words, words.lines[2], np.array([k * clocks_per_step + 5]))
        assert sg.word_hz(int(freq[0])) == pytest.approx(info["snapped_freqs_hz"][2]
                                                         + k * info["grid_hz"], abs=1.0)
    # the first step is today's block 0, repeated
    got = sg.expected(words, 3 * pattern).astype(int)
    assert np.abs(got - np.tile(blocks[0], 3).astype(int)).max() <= 1


def test_end_modes():
    lines = [(0.3e9, 1), (-0.5e9, 1)]
    n = 40
    stop, _ = sg.plan(lines, 100, sweep_hz=2e6, sweep_s=n * 32 / FS, end="stop")
    hold, _ = sg.plan(lines, 100, sweep_hz=2e6, sweep_s=n * 32 / FS, end="hold")
    loop, _ = sg.plan(lines, 100, sweep_hz=2e6, sweep_s=n * 32 / FS, end="loop")
    a = sg.expected_beats(stop, 0, 2 * n)
    assert a[:n].any() and not a[n:].any()
    b = sg.expected_beats(hold, 0, 2 * n)
    assert np.array_equal(b[:n], a[:n]) and b[n:].any()
    _, f_end = sg._line_state(hold, hold.lines[0], np.array([n - 1, n, 2 * n]))
    assert len(set(int(x) for x in f_end)) == 1
    c = sg.expected_beats(loop, 0, 3 * n)
    assert np.array_equal(c[:n], a[:n]) and np.array_equal(c[n:2 * n], a[:n])
    h = 13
    repeat, info = sg.plan(lines, 100, sweep_hz=2e6, sweep_s=n * 32 / FS, end="repeat",
                           hold_s=h * 32 / FS)
    assert (info["hold_clocks"], repeat.hold_clocks) == (h, h)
    d = sg.expected_beats(repeat, 0, 2 * (n + h))
    cycle = b[:n + h]                                   # sweep, then the hold of end="hold"
    assert np.array_equal(d[:n + h], cycle) and np.array_equal(d[n + h:], cycle)


def test_plan_validation():
    with pytest.raises(ValueError):
        sg.plan([(0.1e9, 1)] * 5, 100, end="hold")
    with pytest.raises(ValueError):
        sg.plan([(0.1e9, 1)], 31, end="hold")
    with pytest.raises(ValueError):
        sg.plan([(5e9, 1)], 100, end="hold")
    with pytest.raises(ValueError):
        sg.plan([(0.1e9, 1)], 100)                       # static needs end="hold"
    with pytest.raises(ValueError):
        sg.plan([(0.1e9, 1)], 100, sweep_hz=1e9, end="hold")   # sweep needs sweep_s
    with pytest.raises(ValueError):
        sg.plan([(0.1e9, 1)], 100, amplitude=40000, end="hold")
    with pytest.raises(ValueError, match="hold_s"):
        sg.plan([(0.1e9, 1)], 100, sweep_hz=1e6, sweep_s=1e-6, end="repeat")
    with pytest.raises(ValueError, match="hold_s"):
        sg.plan([(0.1e9, 1)], 100, sweep_hz=1e6, sweep_s=1e-6, end="hold", hold_s=1e-6)


# ---------------------------------------------------------------------------- driver
class FakeMMIO:
    """Register file with just enough behaviour for the driver: arm sets `armed`."""

    def __init__(self):
        self.regs = {sg.REG_ID: sg.ID_VALUE, sg.REG_VERSION: 0x10000}
        self.log = []

    def read(self, offset):
        if offset == sg.REG_STATUS:
            ctrl = self.regs.get(sg.REG_CTRL, 0)
            return (ctrl & sg.CTRL_ARM) | (bool(ctrl & sg.CTRL_SELECT) << 5)
        return self.regs.get(offset, 0)

    def write(self, offset, value):
        self.log.append((offset, value))
        self.regs[offset] = value


def test_driver_writes_registers():
    mmio = FakeMMIO()
    gen = sg.SerrodyneGen("dac0", mmio, sleep=lambda s: None)
    info = gen.configure([(-1.33e9, 1), (0.0, 5), (0.87e9, 3)], 1952,
                         sweep_hz=604.3e6, sweep_s=4.003e-3, amplitude=[20000, 25000, 30000])
    w = gen.words
    assert mmio.regs[sg.REG_PERIOD] == 1952
    e = info["segment_samples"]
    assert mmio.regs[sg.REG_SEG01] == e[0] | (e[0] + e[1]) << 16
    assert mmio.regs[sg.REG_SEG2] == 1952
    assert mmio.regs[sg.REG_SWEEP_CLOCKS] == w.sweep_clocks
    for k in range(3):
        base = sg.REG_LINE_BASE + k * sg.REG_LINE_STRIDE
        freq = mmio.regs[base + sg.LINE_FREQ_LO] | mmio.regs[base + sg.LINE_FREQ_HI] << 32
        assert freq == w.lines[k].freq
        assert mmio.regs[base + sg.LINE_AMP] == [20000, 25000, 30000][k]
    sweep = (mmio.regs[sg.REG_LINE_BASE + sg.LINE_SWEEP_LO]
             | mmio.regs[sg.REG_LINE_BASE + sg.LINE_SWEEP_HI] << 32)
    assert sweep == w.lines[0].sweep & M48 and sweep != 0
    gen.arm(external_trigger=True)
    ctrl = mmio.regs[sg.REG_CTRL]
    assert ctrl & sg.CTRL_ARM and ctrl & sg.CTRL_SELECT and ctrl & sg.CTRL_EXT_TRIG_EN
    gen.trigger()
    assert (sg.REG_CTRL, ctrl | sg.CTRL_SW_TRIGGER) in mmio.log
    gen.stop()
    assert mmio.regs[sg.REG_CTRL] == 0


def test_driver_rejects_missing_block():
    mmio = FakeMMIO()
    mmio.regs[sg.REG_ID] = 0
    with pytest.raises(sg.SerrodyneError):
        sg.SerrodyneGen("dac0", mmio)


def test_driver_repeat_needs_version_1_1():
    kwargs = dict(sweep_hz=1e6, sweep_s=1e-6, end="repeat", hold_s=2e-6)
    old = sg.SerrodyneGen("dac0", FakeMMIO(), sleep=lambda s: None)
    with pytest.raises(sg.SerrodyneError, match="needs a bitstream with SerrodyneGen >= 1.1; this one is 1.0"):
        old.configure([(0.1e9, 1)], 100, **kwargs)
    mmio = FakeMMIO()
    mmio.regs[sg.REG_VERSION] = sg.VERSION_REPEAT
    gen = sg.SerrodyneGen("dac0", mmio, sleep=lambda s: None)
    info = gen.configure([(0.1e9, 1)], 100, **kwargs)
    assert mmio.regs[sg.REG_HOLD_CLOCKS] == info["hold_clocks"] == round(2e-6 * sg.CLOCK_RATE)
    gen.arm()
    assert mmio.regs[sg.REG_CTRL] >> sg.CTRL_END_SHIFT & 3 == 3
