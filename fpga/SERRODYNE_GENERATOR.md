# Serrodyne ramp generator

Generates the serrodyne pattern in the FPGA from a few registers, with a continuous linear
Doppler sweep, instead of playing it from waveform memory.

**Status: in every bitstream since 2026-12-04 (`RFSOC_AWG_SRDG=1`) and tested on the board
(last 2026-12-10, build 20261208_154322). Version 1.1 adds the end mode "repeat". The RTL matches
the bit-exact Python model sample for sample in xsim (7 cases, both xsim modes).**

## Why

The staircase in sequence mode stores one pattern per Doppler step. Its step is the line grid
fs/P: 5.036 MHz today (P = 1952 samples). Finer steps need longer patterns *and* more of them,
so memory grows with 1/step²: even 95 % of all BRAM and URAM only gets to about 2.1 MHz on both
channels.

The generator computes the waveform instead:

- the sweep is continuous, with no steps;
- line frequencies, shares, sweep range, sweep time and amplitudes are registers, changed between
  shots without uploading anything;
- it uses no waveform memory, only about 64 DSP slices per channel.

The sequencer stays for anything that is not piecewise ramps.

## What it generates

Each channel has up to **4 lines**. Line k has a start frequency, a sweep rate, a start phase and
an amplitude. The output is gated with a period of T samples. Segment k of each period plays the
sawtooth of line k, so the shares of the lines are the segment lengths, as in
`signals.serrodyne(ratios, ...)`.

```
period T:  |-- seg 0: line 0 --|------ seg 1: line 1 ------|---- seg 2: line 2 ----|
            (e.g. -1.33 GHz, 1/9)   (0 Hz, 5/9)                 (+0.87 GHz, 3/9)
```

- **Every line has its own phase accumulator that keeps running** while other segments play.
  The optical phase of every line is therefore continuous. When all frequencies lie on the grid
  fs/T, the output is the same as today's pattern (the prototype matches within 1 LSB). Off the
  grid, frequencies are exact instead of snapped to it.
- **Sample:** `v = A_k * (phase/pi - 1)`, a sawtooth from -A to +A, the same as `serrodyne()`
  with `width=1`. A 0 Hz line with start phase pi gives 0 V, as today.
- **Sweep:** all line frequencies change linearly for `sweep_clocks` clock cycles. Each line has
  its own rate; the driver sets them equal by default, so all lines move together as in the
  staircase.
- **Step mode:** with an update interval U > 1, the frequencies jump every U clocks instead of
  sliding. This turns the same hardware into a staircase with phase-continuous steps, so stepped
  and continuous sweeps can be compared in the lab with otherwise identical settings.
- **Timeline:**

  ```
  idle (0 V) -> arm -> [run-in: start frequencies, no sweep] -> trigger -> sweep for N clocks
             -> stop (0 V) | hold (keep final frequencies) | loop (start again)
             | repeat (keep final frequencies for H clocks, then start again; version 1.1)
  ```

  The trigger is the software trigger bit or a rising edge on PMOD0 pin 0, the same pin the
  sequencer uses. The delay from trigger to the first sample is fixed. Run-in is optional
  (default off, as with the sequencer today).

## Arithmetic

The DAC path runs at 307.2 MHz with 32 samples per clock (the "lanes").

| Quantity | Width | Resolution |
|---|---|---|
| Frequency word F_k (cycles per sample x 2^48) | 48 bit, signed | fs / 2^48 = 34.9 uHz |
| Sweep rate dF_k, added to F_k every U clocks | 48 bit, signed | 34.9 uHz per update |
| Phase accumulator phi_k, += 32 F_k every clock | 48 bit | |
| Lane phase `(phi_k >> 21) + i * (F_k >> 21)` | 27 bit | one DSP48E2 per lane |
| Sawtooth value (top 16 bits of the lane phase) x A_k, rounded | 16 x 16 bit | one DSP48E2 per lane |

Per lane the logic is: position in the period `(pos + i) mod T` → segment → which line's phase,
frequency and amplitude to use → two DSP slices → sample.

Prototype results (`proto.py`, numpy, same integer arithmetic):

| Check | Result |
|---|---|
| Static 3-line pattern vs `serrodyne()` (P = 1952, ratios 1:5:3) | within 1 LSB on all samples except 4 that sit exactly on a 2π wrap (+A instead of -A, the same optical phase). The RTL rounds the lane phase so these match too. |
| Using one F for all 32 lanes of a clock (F changes per clock) | phase error 7.3e-7 cycles, -107 dB |
| 27-bit lane phase | phase error ≤ 2.3e-7 cycles, -117 dB |
| 604.3 MHz in 4.003 ms: dF = 14,070,653 per clock | end-frequency error from rounding dF: at most ±21 Hz |
| Sweep slope measured from the generated samples | 0.15098 MHz/us, programmed 0.15096 |

## Limits

| | Value |
|---|---|
| Lines | 4 per channel |
| Line frequency | any, -4.9 to +4.9 GHz (the analog bandwidth limits what is useful) |
| Gating period T | 32 to 65,535 samples (3.3 ns to 6.7 us): one cycle of the line pattern, repeated for as long as the output runs; sets the sideband spacing fs / T (5.036 MHz at 1952). Segment edges at any sample |
| Sweep step per update | any (48 bit), so step mode can jump a full grid step |
| Sweep length | up to 2^32 clocks = 13.98 s |
| Step mode interval | 1 to 2^32 clocks |
| Amplitude per line | 0 to 32,767 |

## Registers (one AXI-Lite slave per channel)

| Offset | Name | Bits |
|---|---|---|
| 0x00 | CTRL | [0] arm  [1] sw_trigger (rising edge)  [2] ext_trig_en  [4:3] end mode (0 stop, 1 hold, 2 loop, 3 repeat)  [5] select (1 = generator drives the DAC, change only while idle)  [6] run-in |
| 0x04 | STATUS | [0] armed  [1] running  [2] done  [3] holding  [4] stall (sticky)  [5] selected |
| 0x08 | PERIOD | [15:0] T in samples |
| 0x0C | SEG01 | [15:0] end of segment 0  [31:16] end of segment 1 (samples, cumulative) |
| 0x10 | SEG23 | [15:0] end of segment 2  [31:16] end of segment 3 (= T) |
| 0x14 | SWEEP_CLOCKS | sweep length in 307.2 MHz clocks |
| 0x18 | STEP_CLOCKS | frequency update interval U (0 or 1 = continuous) |
| 0x1C | ID | read-only 0x53524447 ("SRDG"), lets the driver detect the block |
| 0x20 | VERSION | read-only: 0x00010000 = 1.0, 0x00010100 = 1.1 (adds repeat and HOLD_CLOCKS) |
| 0x24 | HOLD_CLOCKS | repeat: hold length H in 307.2 MHz clocks (0 counts as 1); 1.1 and later |
| 0x40 + 0x20 k | LINE k FREQ_LO | F_k [31:0] |
| 0x44 + 0x20 k | LINE k FREQ_HI | F_k [47:32] |
| 0x48 + 0x20 k | LINE k SWEEP_LO | dF_k [31:0] |
| 0x4C + 0x20 k | LINE k SWEEP_HI | dF_k [47:32] |
| 0x50 + 0x20 k | LINE k PHASE | start phase (2π / 2^32) |
| 0x54 + 0x20 k | LINE k AMP | [14:0] amplitude |

Addresses: `hier_dac_play/SerrodyneGen_0` at 0xB0280000, `hier_dac2_play/SerrodyneGen_0` at
0xB0281000 (4 KiB each).

`arm` latches the configuration, as in the sequencer. The register file runs on the 307.2 MHz
DAC clock and hangs off `internalRAM_interconnect`, which already crosses from the PS clock for
the waveform memories, so the generator has one clock and needs no CDC constraints.
Trigger-to-output delay: 12 clocks (39 ns) after the trigger is seen (simulation).

## Where it sits

```
DACSeqStreamer --> SerrodyneGen --> DDR4Player (DacSourceMux) --> clock converter --> RFDC
                   select = 0: passes the sequencer through
                   select = 1: generator output
```

- `SerrodyneGen` takes the sequencer status in and puts out the same word with its own
  "running" bit ORed in. The ADC capture's "DAC start" trigger therefore works for both sources
  unchanged.
- The pass-through has one register stage, so the sequencer's trigger-to-output delay grows by
  one clock (3.26 ns). The board tests re-measure it.
- Block-design script `src/bd/add_serrodyne.tcl`, run last (after the DDR4 add-on); build
  with `RFSOC_AWG_SRDG=1` (needs `RFSOC_AWG_SEQ=1`).

**Resources per channel:** 64 DSP slices, about 6-8 k LUTs, about 10 k registers, no BRAM or
URAM. Both channels add about 3 % of the DSP slices and 3-4 % of the LUTs. The current build uses
15 % of the LUTs and 3 of the 4,272 DSP slices. There is no wide memory to route, so timing at
307.2 MHz should be easy.

## Driver

```python
gen = ol.serrodyne["dac0"]               # empty dict when the bitstream has no generator
gen.configure(
    lines=[(-1.33e9, 1), (0.0, 5), (0.87e9, 3)],   # (start frequency, share of the period)
    period_samples=1952,                 # gating period: sidebands at fs / period
    sweep_hz=604.3e6, sweep_s=4.003e-3,  # all lines move together; a list gives one per line
    amplitude=30000,                     # or one per line
    end="stop",                          # "stop" | "hold" | "loop" | "repeat" (+ hold_s=...)
    step_s=None,                         # None = continuous; e.g. 33.4e-6 = staircase steps
    run_in=False,
)
gen.arm(external_trigger=True)           # gen.trigger() starts it from software
gen.wait_done(timeout=10)
x = gen.model(samples=65536)             # bit-exact expected output, for checks and headroom
```

The web backend takes the same parameters (`POST /device/{channel}/ramp`, see `ARCHITECTURE.md`).

## Predistortion

| What | How | When |
|---|---|---|
| Amplifier gain at each line's frequency | amplitude per line (registers) | in the generator |
| DAC sinc roll-off (-3.2 dB at 4.5 GHz) | RFDC inverse sinc, mode 1, set from software; back the amplitude off by about 1.5 dB | test first, no rebuild |
| Amplifier/modulator S21 including the harmonics (edge sharpness) | `DacEqualizer`: programmable symmetric FIR, 33-65 taps, after the source mux so it serves every player; bypass for DDR4 interpolation modes | separate step, after the inverse-sinc and spur measurements; 540-1,060 DSP slices per channel |
| Arbitrary per-step shaping | not possible here; stays with the sequencer | |

## Verification

1. **Python model** (`hdl/model/serrodyne_model.py`, bit-exact) with pytest:
   - static pattern = `serrodyne()`;
   - step mode = the staircase frequencies;
   - sweep slope;
   - segment edges, end modes and run-in.
2. **Verilog testbench** (`hdl/tb_SerrodyneGen.v`): RTL output compared sample-exactly with
   model vectors (static, sweep, step mode, end modes, ext trigger), plus a fixed trigger delay for
   every trigger phase. Run in xsim with and without `-debug`.
3. **Board test** `hw_serrodyne_test.py` (OLED, result files, loopback cables as today):
   1. Static generator output vs staircase block 0: the same waveform on the ADC.
   2. Continuous sweep: 120 captures of 13 us spread over the 4 ms (capture delay). The +0.87
      GHz line follows a straight line (slope, largest deviation, no steps). The staircase run
      shows the steps for comparison.
   3. Step mode reproduces the staircase step frequencies (today: within 1.3 kHz).
   4. Both channels, external trigger, end modes, fixed trigger delay, switching back to the
      sequencer.
   5. RFDC inverse sinc off/on.
4. **In the lab:** line purity on the light (Fabry-Pérot cavity or beat note). This cannot be
   automated here.

Results:

| Item | State |
| --- | --- |
| Testbench | `hdl/run_tb_serrodyne.sh`: 7 cases pass with and without `-debug` (2026-12-10) |
| Board, `hw_serrodyne_test.py` | 16/16 on builds 20261204_103112 and 20261208_154322: static pattern = staircase block 0 (correlation > 0.98, level within 3 %), continuous sweep rate within 0.1 % and within 300 kHz of the programmed line at 60 times, no steps, step mode on the staircase grid, end modes stop / hold / loop, both channels at once, hand-back to the sequencer (items 1 to 4 above) |
| Board, `hw_srdg_waveform_test.py` | 9/9 on build 20261204_103112: static patterns at 25 to 700 MHz and chirps recorded through the loopback match the band-limited model (correlation 0.95 to 0.99) |
| Board, slow waveforms | 8/9 on build 20261204_103112: a static 2.5 MHz pattern does not match (correlation 0.55); the ADC inputs are AC-coupled. Not investigated yet |
| Board, end mode "repeat" (1.1) | `hw_adc4_test.py`: sweep, hold and restart within 126 kHz at 9 times over 4 cycles |
| Inverse sinc off/on (item 5) | **not tested yet** |

## Files

| File | Purpose |
|---|---|
| `src/rtl/SerrodyneGen.v` | the generator with its AXI4-Lite registers |
| `src/bd/add_serrodyne.tcl` | inserts it into both DAC channels |
| `../firmware/serrodyne.py` | driver (`ol.serrodyne["dac0"]`), `plan()`, bit-exact `expected()` |
| `../hdl/tb_SerrodyneGen.v`, `../hdl/run_tb_serrodyne.sh` | testbench and runner |
| `../hdl/model/serrodyne_vectors.py` | writes the testbench vectors from the model |
| `../tests/test_serrodyne.py` | model and driver tests |
| board: `~/awg-test/scripts/hw_serrodyne_test.py` | hardware test through the ADC loopback |

## Steps

| Step | Effort |
|---|---|
| Python model, driver, pytest | half a day |
| RTL `SerrodyneGen` and testbench against the model | 1-1.5 days |
| Block design, build (about 2.5 h), timing | half a day |
| Board test | half a day |
| `DacEqualizer` (FIR), after the inverse-sinc test | about 2 days, separate |

## Choices made (change before the RTL if needed)

- 4 lines per channel (3 used today); 8 would roughly double the lane multiplexers.
- One sweep rate per line, set equal by default.
- Idle output is 0 V; run-in is an option.
- End modes stop, hold and loop, as in the sequencer, plus repeat (sweep, hold, again).
