"""Board test: four-input ADC capture (adc="all") and the serrodyne "repeat" end mode.
Needs a bitstream with the all-inputs capture (builds from 2026-12-08 15:43 on) and SRDG.
Cables: DAC A -> ADC A, DAC B -> ADC B (C and D open), as in hw_loopback_test.py.
  1. blocks present: all-inputs capture, SerrodyneGen >= 1.1, ADC multi-tile sync
  2. all inputs quiet with the DACs off
  3. loopback through all-inputs capture: each tone only on its own input, clean, no crosstalk;
     same level as a single-input capture of that input
  4. alignment: the same 60 MHz sine on both DACs; B - A delay in an all-inputs record must not
     change from capture to capture (a stream recorded one word late would move it 3.26 ns)
  5. serrodyne end="repeat": sweep, hold the final frequency, then sweep again
    sudo -E bash ~xilinx/awg-test/scripts/run_tests.sh overlays_adc4 adc4
Results: results/adc4/<stamp>/adc4_<stamp>.txt and .json.
"""
import numpy as np
from hwtest import HwTest, LOOPBACK

DAC_FS = 9.8304e9
N = 16384                                    # loop length (samples), whole number of periods
TONES = {"dac0": 341 * DAC_FS / N, "dac2": 587 * DAC_FS / N}   # 204.6 / 352.2 MHz, as in loopback
F_ALIGN = 100 * DAC_FS / N                   # 60 MHz, period 16.7 ns
AMP = 0.5
CAPTURE = 65536                              # per input, the all-inputs maximum
ALIGN_CAPTURES, ALIGN_N = 30, 16384
WORD_JUMP = 8 / 2.4576e9                     # one capture word of one stream: 3.26 ns

# serrodyne: three lines as in hw_serrodyne_test.py; the 0 Hz line sweeps 0 -> 200 MHz in the ADC band
LINES = [(-1.33e9, 1), (0.0, 5), (0.87e9, 3)]
PAT = 1952
SWEEP_HZ, SWEEP_S, HOLD_S = 200e6, 0.4e-3, 0.2e-3
RATE = SWEEP_HZ / SWEEP_S
CYCLE = SWEEP_S + HOLD_S
NWIN = 4096                                  # 1.67 us: the line moves 0.83 MHz in it

t = HwTest("adc4", "ADC4")
t.n_steps = 5
try:
    ol = t.load_overlay()
    from firmware.adc_capture import ADC_SAMPLE_RATE as FS, FULL_SCALE, spectrum
    from firmware import serrodyne as sg

    def sine(f):
        tt = np.arange(N) / DAC_FS
        return np.round(AMP * 32767 * np.sin(2 * np.pi * f * tt)).astype(np.int16)

    def fit(x, f):
        """Amplitude, delay (s, modulo one period) and fit SNR (dB) of a sine at f in x."""
        tt = np.arange(x.size) / FS
        A = np.column_stack([np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt), np.ones_like(tt)])
        (a, b, c), *_ = np.linalg.lstsq(A, x, rcond=None)
        resid = x - A @ np.array([a, b, c])
        snr = 10 * np.log10(max((A[:, :2] @ np.array([a, b])).var(), 1e-9) / max(resid.var(), 1e-9))
        return float(np.hypot(a, b)), (np.arctan2(-b, a) / (2 * np.pi * f)) % (1 / f), float(snr)

    def tone_dbfs(x, f):
        fb, lvl = spectrum(x)
        i = np.argmin(np.abs(fb - f))
        return float(lvl[max(i - 2, 0):i + 3].max())

    def rms_dbfs(x):
        return 20 * np.log10(max(x.std(), 1e-9) / FULL_SCALE)

    def capture_all(n=CAPTURE):
        x = ol.adc.capture(adc="all", samples=n).astype(float)
        return dict(zip("ABCD", x))

    # ------------------------------------------------------------------ 1
    t.step("blocks present")
    t.check(ol.adc is not None and ol.adc.has_all, "ADC capture with the all-inputs mode")
    gens = getattr(ol, "serrodyne", {})
    versions = {ch: g.version for ch, g in gens.items()}
    print("serrodyne versions", {ch: sg.version_text(v) for ch, v in versions.items()})
    t.check(set(gens) == {"dac0", "dac2"} and all(v >= sg.VERSION_REPEAT for v in versions.values()),
            "serrodyne generators on dac0 and dac2, version >= 1.1",
            versions={ch: sg.version_text(v) for ch, v in versions.items()})
    t.check(ol.has_adc_mts, "ADC tiles have multi-tile sync")
    ol.init_tile_sync()
    ol.sync_dac_tiles()
    if ol.has_adc_mts:
        ol.sync_adc_tiles()
    ol.dac0.disable(); ol.dac2.disable()

    # ------------------------------------------------------------------ 2
    t.step("all quiet")
    capture_all(8192)                            # first capture after the load is noisier: discard
    off = capture_all()
    st = ol.adc.status()
    off_rms = {a: rms_dbfs(x) for a, x in off.items()}
    print("DACs off:", {a: round(v, 1) for a, v in off_rms.items()}, "dBFS rms;", st)
    t.data("off_rms_dbfs", off_rms)
    t.check(all(x.size == CAPTURE for x in off.values()), f"{CAPTURE} samples of each input",
            sizes=[int(x.size) for x in off.values()])
    t.check(st["done"] and st["samples"] == CAPTURE, "status reports the capture done and its length",
            status=st)
    t.check(all(v < -55 for v in off_rms.values()), "all inputs quiet with DACs off (< -55 dBFS rms)")
    off_tone = {name: {a: tone_dbfs(x, f) for a, x in off.items()} for name, f in TONES.items()}

    # ------------------------------------------------------------------ 3
    t.step("all-inputs loopback")
    for name in ("dac0", "dac2"):
        p = getattr(ol, name)
        p.load_waveform(sine(TONES[name]))
        p.enable()
        rows = capture_all()
        want = LOOPBACK[name]
        single = ol.adc.capture(adc=want, samples=CAPTURE).astype(float)
        p.disable()
        f = TONES[name]
        lv = {a: tone_dbfs(x, f) for a, x in rows.items()}
        amp, _, snr = fit(rows[want], f)
        clip = int((np.abs(rows[want]) >= 32760).sum())
        lv_single = tone_dbfs(single, f)
        print(f"{name} on: tone per input {({a: round(v, 1) for a, v in lv.items()})} dBFS; "
              f"ADC {want} fit SNR {snr:.1f} dB, single-input capture {lv_single:.1f} dBFS")
        t.data(name, {"levels_dbfs": lv, "fit_snr_db": snr, "single_dbfs": lv_single, "clip": clip})
        hits = [a for a in "ABCD" if lv[a] - off_tone[name][a] > 20]
        t.check(hits == [want], f"{name} ({f / 1e6:.1f} MHz) appears only on ADC {want}", seen_on=hits)
        t.check(-20 < lv[want] < -6, f"{name}: level on ADC {want} between -20 and -6 dBFS",
                level_dbfs=round(lv[want], 1))
        t.check(snr > 40, f"{name}: clean sine over the whole record (fit SNR > 40 dB)",
                fit_snr_db=round(snr, 1))
        t.check(clip == 0, f"{name}: no clipping")
        xt = max(lv[a] - lv[want] for a in "ABCD" if a != want)
        t.check(xt < -60, f"{name}: crosstalk into the other inputs below -60 dBc", worst_dbc=round(xt, 1))
        t.check(abs(lv[want] - lv_single) < 0.5, f"{name}: same level as a single-input capture (0.5 dB)",
                diff_db=round(lv[want] - lv_single, 2))

    # ------------------------------------------------------------------ 4
    t.step("A/B alignment")
    s = sine(F_ALIGN)
    for p in (ol.dac0, ol.dac2):
        p.load_waveform(s)
        p.enable()
    period = 1 / F_ALIGN
    dts, amps = [], []
    for _ in range(ALIGN_CAPTURES):
        r = capture_all(ALIGN_N)
        aA, dA, _ = fit(r[LOOPBACK["dac2"]], F_ALIGN)
        aB, dB, _ = fit(r[LOOPBACK["dac0"]], F_ALIGN)
        dts.append(dB - dA)
        amps.append((aA, aB))
    ol.dac0.disable(); ol.dac2.disable()
    dts = np.array(dts)
    rel = (dts - dts[0] + period / 2) % period - period / 2       # change against the first capture
    spread = float(np.ptp(rel))
    print(f"B - A over {ALIGN_CAPTURES} captures: {dts[0] * 1e9:+.3f} ns, spread {spread * 1e12:.1f} ps")
    t.data("align_b_minus_a_ns", dts * 1e9)
    t.check(min(min(a) for a in amps) > 0.05 * FULL_SCALE, "sine seen on ADC A and B in every capture")
    t.check(spread < 20e-12, "B - A delay identical in every all-inputs capture (spread < 20 ps)",
            spread_ps=round(spread * 1e12, 1))
    t.check(np.all(np.abs(rel) < WORD_JUMP / 4), "no capture with a stream one word off (3.26 ns)")

    # ------------------------------------------------------------------ 5
    t.step("serrodyne repeat")
    gen = gens["dac0"]

    def line_hz(x, f_expect, span=2.0e6):
        w = np.hanning(x.size)
        A = np.abs(np.fft.rfft((x - x.mean()) * w))
        fb = np.fft.rfftfreq(x.size, 1 / FS)
        m = np.flatnonzero(np.abs(fb - f_expect) < span)
        i = m[np.argmax(A[m])]
        a, b, c = np.log(A[i - 1:i + 2] + 1e-12)
        return fb[i] + 0.5 * (a - c) / (a - 2 * b + c) * (fb[1] - fb[0])

    def expect(tm):
        m = tm % CYCLE
        return RATE * m if m < SWEEP_S else SWEEP_HZ

    info = gen.configure(LINES, PAT, sweep_hz=SWEEP_HZ, sweep_s=SWEEP_S, hold_s=HOLD_S,
                         amplitude=30000, end="repeat")
    print(f"programmed: {info['sweep_hz'][1] / 1e6:.3f} MHz in {info['duration_s'] * 1e3:.3f} ms, "
          f"hold {info['hold_s'] * 1e3:.3f} ms")
    times = [0.10e-3, 0.30e-3, 0.50e-3, 0.65e-3, 0.90e-3, 1.10e-3, 1.35e-3, 1.75e-3, 2.50e-3]
    rows = []
    for tm in times:
        gen.arm()
        ol.adc.arm(adc=LOOPBACK["dac0"], samples=NWIN, trigger="dac0", delay_s=tm - NWIN / FS / 2)
        gen.trigger()
        x = ol.adc.read(timeout=2.0).astype(float)
        st = gen.status()
        gen.stop()
        fm = line_hz(x, expect(tm))
        rows.append({"t_ms": tm * 1e3, "expect_mhz": expect(tm) / 1e6, "f_mhz": fm / 1e6, "status": st})
        print(f"t {tm * 1e3:5.2f} ms: {fm / 1e6:8.3f} MHz (expected {expect(tm) / 1e6:8.3f}) {st}")
    t.data("repeat", rows)
    worst = max(abs(r["f_mhz"] - r["expect_mhz"]) for r in rows)
    t.check(worst < 0.3, "line follows sweep / hold / restart at all 9 times (within 300 kHz)",
            worst_khz=round(worst * 1e3, 1))
    t.check(all(r["status"]["running"] and not r["status"]["done"] for r in rows),
            "still running, never done (repeat does not end)")
    t.check(not any(r["status"]["stall"] for r in rows), "no stall")
    t.finish()
except Exception as e:
    import traceback
    traceback.print_exc()
    try:
        ol.dac0.disable(); ol.dac2.disable()
        for g in getattr(ol, "serrodyne", {}).values():
            g.stop()
    except Exception:
        pass
    t.crashed(e)
