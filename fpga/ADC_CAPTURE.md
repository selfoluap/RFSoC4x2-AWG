# ADC capture, spectrum, live view and analog trigger

Records one of the four ADC inputs, or all four at once, into on-chip memory on a trigger, turns a capture into a
spectrum in Python, shows both live in the desktop app, and can trigger on the ADC signal itself.

**Status: capture in every bitstream since 2026-12-03, all-inputs mode since build
20261208_154322; tested on the board through the DAC -> ADC loopback (2026-12-10). The analog
trigger is built and passes its testbench but has no board test yet.**

## What you get

| Property | Value |
| --- | --- |
| Inputs | ADC A to D: one at a time, or all four at once, sample-aligned (`adc="all"`) |
| Sample rate | 2457.6 MS/s (4915.2 MS/s ADC, decimated by 2 in the RFDC), 14-bit: exactly a quarter of the DAC rate, same reference |
| Frequency range | DC to 1228.8 MHz; higher frequencies fold back (a tone at f shows at 2457.6 MHz - f) |
| Record length | one input: up to 262,144 samples = 106.7 us; all four: up to 65,536 samples = 26.7 us each (16 UltraRAM either way) |
| Trigger | software, PMOD0 pin 0, the start of DAC0 / DAC2 sequence playback, or the analog trigger |
| Trigger delay | 0 to about 28 s in steps of 6.51 ns, to place the window anywhere in a long sequence |
| Spectrum | computed in Python from a capture: Hann window, averaged, in dBFS; 75 kHz bins at 65,536 points |

The ADC inputs of the RFSoC 4x2 are coupled through on-board baluns, so they show RF, not DC or
slow levels. Check the low-frequency cutoff in the board manual.

With a cable from a DAC output to an ADC input this gives a self-test of the players without a
scope: trigger the capture on playback start, set the delay, and look at any 107 us window of
the output up to 2.46 GHz.

## Use

```python
from firmware import OverlayController
from firmware.adc_capture import spectrum

ol = OverlayController("rfsocawg_adc.bit")
adc = ol.adc                                  # None when the bitstream has no ADC path

samples = adc.capture("A")                    # 262,144 samples now, as int16
freqs, level_dbfs = spectrum(samples)         # averaged spectrum, 0 dBFS = full-scale sine

# 107 us window, 2 ms into a Doppler staircase on DAC0, started by the same trigger
adc.arm("A", trigger="dac0", delay_s=2e-3)
ol.seq["dac0"].arm(repeats=168, external_trigger=True)
window = adc.read(timeout=10)
```

`spectrum(samples, nfft=4096)` averages more segments for a smoother trace with coarser bins.

## Analog trigger

A detector on one ADC input that raises a trigger when a signal appears, as an alternative to
the digital PMOD pin.

| Type | Fires when | Use |
| --- | --- | --- |
| `envelope` | any \|sample\| reaches the threshold | an RF burst of any carrier frequency |
| `rising` | a sample rises to the threshold (signed) | a positive edge or pulse |
| `falling` | a sample falls to the threshold (signed) | a negative edge or pulse |

| Property | Value |
| --- | --- |
| Time resolution | one 16-sample word, 6.51 ns |
| Detection delay | fixed: 3 clock cycles (9.8 ns) inside the FPGA, plus the ADC's own delay (to be measured) |
| Hysteresis | separate "off" threshold; default half the threshold in envelope mode |
| Release time | 0 to 213 us; bridges the zero crossings of a slow carrier (default 26 ns) |
| Readings | active, event count, and the input's peak level for choosing a threshold |

What it triggers:

- **Capture:** `ol.adc.arm("A", trigger="analog")`.
- **DAC players:** the players' trigger input becomes "PMOD pin OR analog trigger", so a player
  armed with `external_trigger=True` starts on either. The analog trigger is silent unless it
  is enabled.
- **Live view:** "analog" trigger mode in the desktop app starts every record at the trigger, so the time
  trace stands still (to within one word, 6.51 ns); without a signal it falls back to
  untriggered after 50 ms, like an oscilloscope's auto mode.

```python
trig = ol.analog_trigger                      # None when the bitstream has no ADC path
print(trig.status()["peak"])                  # with the signal applied: pick about half of this
trig.configure("B", threshold=4000)           # RF burst on ADC B
ol.seq["dac0"].arm(repeats=168, external_trigger=True)   # the burst on ADC B starts playback
```

The ADC inputs are AC-coupled, so a slow level change (a photodiode's DC level) does not reach
the detector; an RF burst or a fast edge does.

State: 8 logic tests on the detector model, 5 driver tests running the detector and capture
models together, the live-view analog-trigger tests. The Verilog (`src/rtl/AnalogTrigger.v`, testbench
`../hdl/tb_AnalogTrigger.v`) is not compiled or simulated; expected last line of the testbench:
`PASS: analog trigger tests, no errors`. Compile it together with the capture block:
`iverilog -g2012 -o tb_adc hdl/tb_ADCCapture.v fpga/src/rtl/ADCCapture.v fpga/src/rtl/AnalogTrigger.v`.

## Live view (desktop app)

The desktop app (`app/`, Scope view) shows one ADC input or all four continuously: time trace, spectrum
(FFT size 1,024 to 65,536, averaging over up to 256 frames, max hold) or spectrogram
(frequency over time within one record).

How it works (software only, no FPGA change):

- The app opens a WebSocket to `/adc/live` and sends the input, record length (1,024 samples up
  to the capture memory), frame rate (0.5 to 30 fps) and trigger mode. For each frame the
  backend re-arms the capture, triggers it itself, reads the record and sends a JSON header
  followed by the raw int16 samples as one binary message (128 kB for 65,536 samples).
- All spectra are computed in the app (`app/src/dsp.rs`), the same way for live frames and
  single captures: segments of the FFT size, mean removed, Hann window, power averaged across
  segments. The scaling matches `spectrum()` above, checked by a test against numpy's numbers.
- The board only captures while a client is connected and running.
- The live view and other captures share the one capture memory through a lock in the backend.
- Each frame is a snapshot of at most 107 us, so the ADC is watched for well under 1 % of the
  time: good for continuous or repeating signals, rare events are usually missed.
- In "free" trigger mode the time trace does not stand still; "analog" starts every record at
  the analog trigger.

State: the frame builder and connection loop pass 8 tests off the board; the app's DSP, the
frame parsing and a headless draw of every view pass `cargo test`. Run on the board (adc4
bitstream, free trigger, 15 fps, 65,536 samples per input with all four inputs): about 25 ms per
capture, a 250 MHz loopback sine read 250.2 MHz at -13.7 dBFS; screenshot in the
[README](../README.md#desktop-app). The analog trigger mode of the live view is not yet tried on
the board.

Files: `backend/services/live.py`, `/adc/live` in `backend/backend.py`,
`app/src/backend.rs` (client), `app/src/dsp.rs`, `app/src/main.rs` (Scope view).

## How it works

```
RFDC ADC stream (8 samples per beat, 307.2 MHz) ------------------------------+
                                                    (one chain per ADC)      +-> input select
                                                                             -> ADCCapture -> memory -> PS
```

After the trigger, `ADCCapture` skips `delay` x 16 samples and writes the next `nrows` 512-bit
words to the memory: four consecutive beats of one input (32 samples), or with "all" one beat of
each input (8 samples each, stream 0 in the lowest bits). Both modes start on the same beat after
the trigger. "All" assumes the four streams are valid on the same cycles (they share a tile
clock); stream 0's valid paces the record.

Registers (GPIO): `ctrl` [0] arm, [1] software trigger, [4:2] trigger source, [6:5] input,
[7] all inputs. `status` [0] armed, [1] busy, [2] done, [15] all-inputs mode available (0 on older
bitstreams, which the driver reports as `has_all = False`), [29:16] words written. `delay` in
16-sample steps (6.51 ns). `nrows` in 512-bit words (older bitstreams: 256-bit words).

The The processor reads them through the memory's other port. The ADC streams are never
stalled, and gaps in the stream's valid signal lose no samples.

## Files

| File | Purpose |
| --- | --- |
| `src/rtl/ADCCapture.v` | input select, trigger, delay, recorder |
| `src/bd/add_adc_capture.tcl` | enables the ADCs, adds stream chains, memory and GPIOs |
| `src/constraints/adc_capture.xdc` | CDC constraints |
| `../hdl/tb_ADCCapture.v` | self-checking Verilog testbench |
| `../hdl/model/adc_capture_model.py` | register-transfer model |
| `../firmware/adc_capture.py` | driver (`ol.adc`) and `spectrum()` |
| `../tests/test_adc_capture*.py` | tests |

## What is verified

| Item | State |
| --- | --- |
| Capture logic: input select, record length, delay, all trigger sources, stream gaps, re-arm | 20 tests pass on the Python model |
| Driver, run against that model; spectrum frequency, level in dBFS, averaging, aliasing | 14 tests pass |
| Verilog source | `hdl/tb_ADCCapture.v` and `hdl/tb_AnalogTrigger.v` pass in Vivado xsim 2024.1 (2026-12-10) |
| Block design script, constraints | built in every bitstream since 2026-12-03; timing met in all the board-tested builds |
| Hardware, one input | `hw_loopback_test.py` 18/18 (builds 20261203_190027, 20261204_103112, 20261208_154322): DAC A arrives on ADC A and DAC B on ADC B, -13 dBFS, fit SNR > 40 dB, crosstalk below -60 dBc, inputs below -55 dBFS rms with the DACs off. Captures triggered by DAC playback start have a fixed delay (`hw_seq_test.py`, spread < 16 ps) |
| Hardware, all inputs | `hw_adc4_test.py` 24/24 (build 20261208_154322): 65,536 samples per input, each tone only on its own input (crosstalk below -87 dBc), same level as a single-input capture within 0.01 dB, B - A delay identical within 1.1 ps over 30 captures |
| Hardware, analog trigger | **not tested on the board** |

## Bring-up

Done; kept for rebuilding from scratch.

1. Simulate (Icarus Verilog shown; the 2026-12-10 run used Vivado xsim):
   ```bash
   iverilog -g2012 -o tb_adc hdl/tb_ADCCapture.v fpga/src/rtl/ADCCapture.v \
       fpga/src/rtl/AnalogTrigger.v && vvp tb_adc
   iverilog -g2012 -o tb_atrig hdl/tb_AnalogTrigger.v fpga/src/rtl/AnalogTrigger.v && vvp tb_atrig
   ```
   Expected last lines: `PASS: capture tests, no errors` and
   `PASS: analog trigger tests, no errors`.
2. Build: `RFSOC_AWG_SEQ=1 RFSOC_AWG_ADC=1 ./build_all.sh` (the ADC path needs the sequencer).

What the first board runs showed:

- **Converter settings**: real, decimation by 2, mixer bypassed, 8 samples per 307.2 MHz word
  (`add_adc_capture.tcl`). Without decimation the RFDC does not accept that stream width.
- **Input labels**: confirmed with cables for A and B (DAC A -> ADC A, DAC B -> ADC B). C and D
  follow from the tile order and stay quiet in the loopback test; not checked with a signal.
- **Sample order**: a captured sine fits a sine to 48 dB SNR over the whole record, in both modes.
- **Alignment to playback**: ADC tiles 0 and 2 are in the multi-tile sync (`/device/sync_tiles`),
  from the same SYSREF as the DACs (`SysrefCapture.v`).
- **Low frequencies**: the inputs are AC-coupled. A static 2.5 MHz pattern recorded through the
  loopback did not match the model (correlation 0.55; 25 MHz and up match above 0.97). Not
  investigated yet.

## Limits of this first version

- Recording all four inputs at once quarters the record length (65,536 samples each).
- 107 us per capture. Longer windows need more decimation or recording into the DDR4.
- The spectrum is computed on the processor, a few updates per second at best; no live FFT in
  the FPGA, and not yet in the desktop app.
- No pre-trigger samples.
