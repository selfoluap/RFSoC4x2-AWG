"""Sequencer staircase vs serrodyne ramp generator: one line chirped 100 -> 700 MHz in 4 ms.

Off-board: builds both DAC sample streams from the bit-exact models (the staircase blocks the
sequencer plays, and serrodyne.expected() for the generator), measures the line frequency in short
windows across the sweep and compares it with the ideal linear chirp.

    python examples/ramp_vs_staircase.py [--plot out.png]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firmware import serrodyne as sg  # noqa: E402
from firmware import signals  # noqa: E402

FS = sg.DAC_SAMPLE_RATE
F0, F1, T = 100e6, 700e6, 4e-3
P = 1952                     # sequencer block = gating period; grid fs/P = 5.036 MHz
AMP = 30000
WIN = 8192                   # analysis window, 0.83 us
N_WIN = 400


def staircase():
    grid = FS / P
    n_steps = int(round((F1 - F0) / grid)) + 1
    repeats = int(round(T / (n_steps * P / FS)))
    blocks, info = signals.serrodyne_staircase([1], [F0], P, n_steps, amplitude=AMP, sample_rate=FS)
    total = n_steps * repeats * P

    def window(start):
        idx = np.arange(start, start + WIN)
        blk = np.minimum(idx // P // repeats, n_steps - 1)
        return blocks[blk, idx % P].astype(float)

    info.update(n_steps=n_steps, repeats=repeats, duration_s=total / FS,
                memory_samples=blocks.size)
    return window, total, info


def ramp():
    words, info = sg.plan([(F0, 1.0)], P, sweep_hz=F1 - F0, sweep_s=T, amplitude=AMP, end="stop")
    return (lambda start: sg.expected(words, WIN, start).astype(float)), info["sweep_clocks"] * sg.LANES, info


def peak_hz(x):
    # zero-padded FFT peak + parabolic interpolation, searched in 50..800 MHz
    n = 16 * WIN
    s = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(WIN), n))
    lo, hi = int(50e6 / FS * n), int(800e6 / FS * n)
    k = lo + int(np.argmax(s[lo:hi]))
    a, b, c = np.log(s[k - 1:k + 2] + 1e-12)
    return (k + 0.5 * (a - c) / (a - 2 * b + c)) * FS / n


def measure(window, total):
    starts = np.linspace(0, total - WIN, N_WIN).astype(int)
    t = (starts + WIN / 2) / FS
    f = np.array([peak_hz(window(s)) for s in starts])
    return t, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", help="write a PNG of frequency and error vs time")
    args = ap.parse_args()

    results = {}
    for name, (window, total, info) in {"sequencer": staircase(), "ramp": ramp()}.items():
        t, f = measure(window, total)
        slope, icpt = np.polyfit(t, f, 1)
        err = f - (F0 + (F1 - F0) * t / T)
        results[name] = (t, f, err)
        print(f"\n== {name}")
        for k in ("grid_hz", "snapped_freqs_hz", "final_freqs_hz", "start_freqs_hz", "sweep_hz",
                  "n_steps", "repeats", "steps", "duration_s", "memory_samples"):
            if k in info:
                print(f"  {k:17s} {info[k]}")
        print(f"  fitted slope      {slope / 1e9:.5f} MHz/ms  (ideal {(F1 - F0) / T / 1e9:.5f})")
        print(f"  fitted start      {icpt / 1e6:.3f} MHz")
        print(f"  dev. from ideal   rms {np.sqrt(np.mean(err**2)) / 1e3:.1f} kHz, "
              f"max {np.abs(err).max() / 1e3:.1f} kHz")
        print(f"  dev. from own fit max {np.abs(f - np.polyval([slope, icpt], t)).max() / 1e3:.1f} kHz")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
        for name, (t, f, err) in results.items():
            a1.plot(t * 1e3, f / 1e6, label=name)
            a2.plot(t * 1e3, err / 1e6, label=name)
        a1.set_ylabel("line frequency (MHz)")
        a2.set_ylabel("minus ideal chirp (MHz)")
        a2.set_xlabel("time (ms)")
        a1.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()
