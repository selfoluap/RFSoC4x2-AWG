"""Board test: are DAC A and DAC B aligned after every multi-tile sync?
Cables: DAC A -> ADC A, DAC B -> ADC B (as in hw_loopback_test.py).
    sudo -E bash ~xilinx/awg-test/scripts/run_tests.sh overlays_mts mts
Each round syncs the tiles (DAC 0+2, and ADC 0+2 when the bitstream has it), plays the same 60 MHz
sine on both DACs and captures each on its own loopback ADC, triggered by that DAC's start. The
sine's delay in the record is the arrival time after the start; DAC B minus DAC A must not change
from sync to sync. Old bitstreams jumped by 16 DAC samples (1.63 ns) after most syncs.
Uses the backend and firmware of this tree (AWG_LAB=~xilinx/rfsoc-lab uses the deployed backend's
instead). Stop the backend first.
Results: results/mts/<stamp>/mts_<stamp>.txt and .json.
"""
import os
import sys
import numpy as np
from hwtest import HwTest, LOOPBACK, BITFILE
LAB = os.environ.get("AWG_LAB")               # e.g. ~xilinx/rfsoc-lab to test the deployed backend's code
if LAB:
    sys.path.insert(0, os.path.expanduser(LAB))
DAC_FS, ADC_FS = 9.8304e9, 2.4576e9
N = 16384                                    # loop length, whole number of periods
F = 100 * DAC_FS / N                         # 60 MHz: period 16.7 ns, a 1.63 ns jump is 35 degrees
ROUNDS, REPEATS = 20, 3                      # syncs, captures per channel per sync
CAPTURE, SKIP = 8192, 2048                   # skip the start: the analog path is slower than the trigger
JUMP = 16 / DAC_FS                           # the misalignment seen on old bitstreams


def delay(x):
    """Delay of the sine in the record (s, modulo one period) and its amplitude."""
    tt = np.arange(SKIP, x.size) / ADC_FS
    A = np.column_stack([np.sin(2 * np.pi * F * tt), np.cos(2 * np.pi * F * tt), np.ones_like(tt)])
    (a, b, _), *_ = np.linalg.lstsq(A, x[SKIP:].astype(float), rcond=None)
    return (np.arctan2(-b, a) / (2 * np.pi * F)) % (1 / F), float(np.hypot(a, b))


def wrap(dt):
    return (dt + 0.5 / F) % (1 / F) - 0.5 / F


t = HwTest("mts", "MTS")
t.n_steps = 3
dev = None
try:
    os.environ["RFSOC_BITFILE"] = str(BITFILE)
    from backend.services.hardware import HardwareService
    from firmware.device import get_device
    t.oled.show("MTS loading", "bitstream...")
    hw = HardwareService(get_device())
    dev = hw.device
    # ------------------------------------------------------------------ 1
    t.step("bitstream")
    caps = dev.capabilities()
    print(f"{BITFILE}\ncapabilities {caps}")
    t.check(bool(caps.get("adc")), "ADC capture present")
    t.check(bool(getattr(dev.controller, "has_adc_mts", False)), "ADC tiles have multi-tile sync")
    sine = np.round(0.5 * 32767 * np.sin(2 * np.pi * F * np.arange(N) / DAC_FS)).astype(np.int16)
    # ------------------------------------------------------------------ 2
    t.step("sync and measure")
    rounds = []
    for r in range(ROUNDS):
        t.oled.show("MTS sync", f"round {r + 1}/{ROUNDS}")
        mts = dev.sync_tiles()               # stops both outputs, raises on failure
        row = {"mts": mts}
        for ch in ("dac2", "dac0"):          # DAC A, DAC B
            ds, amps = [], []
            for _ in range(REPEATS):
                dev.load_loop(ch, sine)
                dev.arm(ch, trigger="software")
                x, trig = hw.capture_adc_single(LOOPBACK[ch], CAPTURE, trigger=ch, fire=True, auto=False)
                dev.stop(ch)
                d, a = delay(x)
                ds.append(d)
                amps.append(a)
            ds = np.array(ds)
            row[ch] = {"delay_ns": float((ds[0] + np.mean(wrap(ds - ds[0]))) * 1e9),
                       "spread_ps": float(np.ptp(wrap(ds - ds[0])) * 1e12), "amp": float(np.mean(amps))}
        row["b_minus_a_ns"] = float(wrap((row["dac0"]["delay_ns"] - row["dac2"]["delay_ns"]) * 1e-9) * 1e9)
        rounds.append(row)
        print(f"sync {r + 1:2d}: DAC latency {mts['dac']['latency']} offset {mts['dac']['offset']}"
              f" | ADC {mts['adc'] and mts['adc']['latency']}"
              f" | A {row['dac2']['delay_ns']:7.3f} ns  B {row['dac0']['delay_ns']:7.3f} ns"
              f"  B-A {row['b_minus_a_ns']:+7.3f} ns")
    t.data("rounds", rounds)
    # ------------------------------------------------------------------ 3
    t.step("alignment")
    diffs = np.array([r["b_minus_a_ns"] for r in rounds])
    spread = np.ptp(wrap((diffs - diffs[0]) * 1e-9)) * 1e9
    lat = [r["mts"]["dac"]["latency"] for r in rounds]
    print(f"B-A over {ROUNDS} syncs: mean {diffs.mean():+.3f} ns, spread {spread:.3f} ns "
          f"(a 16-sample jump is {JUMP * 1e9:.2f} ns)")
    t.check(all(r["dac2"]["amp"] > 3000 and r["dac0"]["amp"] > 3000 for r in rounds),
            "sine seen on both loopback inputs", min_amp=round(min(min(r["dac2"]["amp"], r["dac0"]["amp"]) for r in rounds)))
    t.check(all(l[0] == l[2] for l in lat), "DAC tiles 0 and 2 report the same latency")
    t.check(max(max(r["dac2"]["spread_ps"], r["dac0"]["spread_ps"]) for r in rounds) < 50,
            "repeat captures within a sync agree (< 50 ps)")
    t.check(spread < 0.2, "DAC B - DAC A the same after every sync (spread < 0.2 ns)",
            spread_ns=round(float(spread), 3), mean_ns=round(float(diffs.mean()), 3))
    dev.stop_all()
    t.finish()
except Exception as e:
    import traceback
    traceback.print_exc()
    try:
        dev and dev.stop_all()
    except Exception:
        pass
    t.crashed(e)
