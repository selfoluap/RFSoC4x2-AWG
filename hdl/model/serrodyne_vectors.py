"""Test vectors for hdl/tb_SerrodyneGen.v from the bit-exact model in firmware/serrodyne.py.

    python3 hdl/model/serrodyne_vectors.py <output dir>

Writes, for every case:
  srdg_cases.hex   one 128-bit word per case: {ctrl bits, beats to check, offset in exp, flags}
                   flags: [0] external trigger  [1] check run-in output  [15:8] trigger delay
  srdg_regs.hex    the driver's register writes {addr, data}, each case ended by FFFFFFFF
  srdg_exp.hex     expected output beats after the trigger (512 bit, sample 0 in bits 15:0)
  srdg_runin.hex   expected run-in beats (before the trigger) of the run-in case
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from firmware import serrodyne as sg  # noqa: E402

FS = sg.DAC_SAMPLE_RATE
CLK = 32 / FS


class Recorder:
    def __init__(self):
        self.writes = []

    def read(self, offset):
        return {sg.REG_ID: sg.ID_VALUE}.get(offset, 0)

    def write(self, offset, value):
        if offset != sg.REG_CTRL:
            self.writes.append((offset, value & 0xFFFFFFFF))


def beat_hex(beat):
    word = 0
    for i, v in enumerate(beat.astype(np.int64)):
        word |= (int(v) & 0xFFFF) << (16 * i)
    return f"{word:0128X}"


def cases():
    grid = FS / 1952
    snap = [round(f / grid) * grid for f in (-1.33e9, 0.0, 0.87e9)]
    yield "static 3-line pattern (today's block 0), hold", dict(
        lines=list(zip(snap, [1, 5, 3])), period_samples=1952, end="hold"), 200, False, 3
    yield "4 lines, continuous sweep, stop", dict(
        lines=[(-1.33e9, 1), (0.21e9, 2), (2.4e9, 1), (0.87e9, 3)], period_samples=500,
        sweep_hz=[2e6, 2e6, -1e6, 2.5e6], sweep_s=150 * CLK, amplitude=[30000, 12000, 32767, 25000],
        end="stop"), 200, True, 0
    yield "step mode U=7, period 100, loop", dict(
        lines=[(0.3e9, 1), (-0.45e9, 1)], period_samples=100, sweep_hz=50e6, sweep_s=100 * CLK,
        step_s=7 * CLK, end="loop"), 260, False, 5
    yield "minimum period 32, sweep then hold", dict(
        lines=[(1.1e9, 1)], period_samples=32, sweep_hz=-1.5e6, sweep_s=20 * CLK, end="hold"), \
        60, True, 1
    yield "odd edges, zero-length segment, negative sweep, stop", dict(
        lines=[(0.7e9, 3), (-0.2e9, 0), (-3.1e9, 2), (0.05e9, 5)], period_samples=1003,
        sweep_hz=-2e6, sweep_s=80 * CLK, amplitude=20000, end="stop"), 100, False, 2
    yield "run-in, then sweep and hold", dict(
        lines=[(0.5e9, 1), (-0.9e9, 2)], period_samples=200, sweep_hz=3e6, sweep_s=100 * CLK,
        end="hold", run_in=True), 120, False, 4
    yield "sweep 20, hold 13, repeat (3 cycles)", dict(
        lines=[(0.6e9, 2), (-1.2e9, 1)], period_samples=96, sweep_hz=4e6, sweep_s=20 * CLK,
        end="repeat", hold_s=13 * CLK), 3 * 33 + 5, True, 6


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    case_words, regs, exp, runin = [], [], [], []
    for name, kwargs, n_check, ext, delay in cases():
        words, _ = sg.plan(**kwargs)
        rec = Recorder()
        sg.SerrodyneGen("vec", rec, sleep=lambda s: None).write_words(words)
        regs += [f"{a:08X}{d:08X}" for a, d in rec.writes] + ["FFFFFFFF00000000"]
        ctrl = sg.END_MODES[words.end] << sg.CTRL_END_SHIFT
        ctrl |= sg.CTRL_RUN_IN if words.run_in else 0
        ctrl |= sg.CTRL_EXT_TRIG_EN if ext else 0
        flags = int(ext) | int(words.run_in) << 1 | delay << 8
        case_words.append(f"{ctrl:08X}{n_check:08X}{len(exp):08X}{flags:08X}")
        exp += [beat_hex(b) for b in sg.expected_beats(words, 0, n_check)]
        if words.run_in:
            static = replace(words, end="hold", lines=[replace(x, sweep=0) for x in words.lines])
            runin = [beat_hex(b) for b in sg.expected_beats(static, 0, 64)]
        print(f"case {len(case_words) - 1}: {name}: {len(rec.writes)} writes, {n_check} beats")
    (out / "srdg_cases.hex").write_text("\n".join(case_words) + "\n")
    (out / "srdg_regs.hex").write_text("\n".join(regs) + "\n")
    (out / "srdg_exp.hex").write_text("\n".join(exp) + "\n")
    (out / "srdg_runin.hex").write_text("\n".join(runin) + "\n")
    print(f"{len(case_words)} cases, {len(exp)} beats, {len(regs)} register words")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
