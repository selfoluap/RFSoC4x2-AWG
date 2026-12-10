# Signal generator overlay: limits and targets

A short booklet. What the hardware allows, what follows from it for each mode, and what we still
have to measure. Draft, 2026-12-08.

Source tags: **[HW]** RFSoC 4x2 reference manual / AMD DS926, **[Build]** current design
(`extensions-adc-decim2`), **[Calc]** arithmetic from the above, **[Measure]** unknown until
tested on the board.

## 1. Fixed by the hardware

| Item | Value | Source |
|---|---|---|
| DAC outputs | 2 (DAC A = tile 230, DAC B = tile 228), SMA, single-ended | [HW] |
| Resolution | 14 bit; ideal SNR 86 dB (real SFDR/noise lower, see DS926) | [HW] [Calc] |
| Max sample rate | 9.85 GS/s; we run 9.8304 GS/s | [HW] [Build] |
| Output path | DC-blocking capacitor + MABA-011118 balun, **10 MHz to 10 GHz**, no filter, no amplifier | [HW] |
| DAC analog bandwidth | about 7.5 GHz (Gen3 figure; check DS926 for the ZU48DR) | [HW] |
| Built into each DAC | interpolation 1x to 40x, 48-bit fine-mixer NCO, coarse mixer, NRZ or mix-mode output | [HW] |
| On-chip memory | 60 Mb BRAM + URAM in total | [HW] |
| PL DDR4 | 4 GiB, 64 bit, DDR4-2400 (19.2 GB/s peak) | [HW] |
| DSP slices | about 4,200 | [HW] |
| Clocks | DAC/ADC reference 491.52 MHz, SYSREF 7.68 MHz, external clock and sync inputs | [HW] |

Consequences that a user will notice:

- **No DC and nothing below ~10 MHz.** The output is AC-coupled through a balun. Slow square
  waves and long flat pulse tops sag. A DC offset setting is not possible without external
  hardware.
- **No reconstruction filter.** Every tone at f also produces an image at fs - f
  (e.g. 4 GHz → image at 5.83 GHz). Labs need an external low-pass for clean spectra above a few GHz.
- **NRZ roll-off** (sinc): -0.6 dB at 2 GHz, -2.5 dB at 4 GHz, -3.9 dB at 4.9 GHz. The DAC has
  an inverse-sinc filter that can flatten this in the first Nyquist zone.

## 2. Time and frequency grid

| Item | Value | Source |
|---|---|---|
| Sample period | 101.7 ps | [Calc] |
| Fabric clock | 614.4 MHz, 16 samples per clock (1.63 ns) | [Build] |
| Waveform memory word | 32 samples = 3.26 ns; loop lengths come in these steps | [Build] |
| DDS / NCO frequency step | fs / 2^48 = 34.9 µHz | [Calc] |
| Clean-loop grid at full BRAM length | fs / 131,072 = 75 kHz (finer with auto-fit, see 3.3) | [Calc] |
| DAC A ↔ DAC B alignment | deterministic after SYSREF sync; repeatability over power cycles | [Measure] |

## 3. Modes

### 3.1 Built-in waveforms (DDS)

Sine, cosine, square/pulse with duty cycle, triangle, sawtooth. Generated in the fabric from a
48-bit phase counter. No memory, no seam, frequency changes are phase-continuous.

| Shape | Usable range (target) | Limit |
|---|---|---|
| Sine/cos | 10 MHz to ~4.5 GHz | balun below, Nyquist and image above |
| Square, saw, triangle | 10 MHz to a few hundred MHz | harmonics alias above ~4.9 GHz; edges limited by bandwidth; sag at low frequency |

Cost: one sine lookup or two DSP slices per lane; 16 lanes per channel.

### 3.2 Carrier + shape (NCO + I/Q)

The buffer holds the slow envelope as I/Q samples; the DAC interpolates and the NCO adds the
carrier. Bandwidth is about 80 % of the I/Q input rate, centred on the carrier.

| Interpolation | I/Q rate | Usable bandwidth around carrier | Length from 256 KiB |
|---|---|---|---|
| 4x | 2457.6 MS/s | ~2.0 GHz (±1.0 GHz) | 27 µs |
| 8x | 1228.8 MS/s | ~980 MHz (±490 MHz) | 53 µs |
| 16x | 614.4 MS/s | ~490 MHz (±245 MHz) | 107 µs |
| 40x | 245.76 MS/s | ~200 MHz (±100 MHz) | 267 µs |

[Calc]; the 80 % figure is the usual interpolation-filter pass band, check DS926/PG269.

- Carrier change = one register write, no upload.
- Carrier phase is continuous across loops. A pulse that starts and ends at zero has no seam.
- Needs a second DAC configuration (complex input, interpolation, fine mixer).
  Changing interpolation is a converter setting, not a new bitstream, if the fabric path supports
  both rates. To decide.

### 3.3 Direct upload (today's mode)

Every sample at 9.8304 GS/s. For wideband signals: chirps across GHz, serrodyne patterns, sharp
edges, several tones far apart.

| Memory | Length per channel | Source |
|---|---|---|
| BRAM/URAM, 256 KiB per channel | 13.3 µs | [Build] |
| Sequencer, doubled memory | 26.7 µs, as blocks with repeat counts | [Build] |
| All on-chip RAM, theoretical | ~190 µs per channel | [Calc] |
| PL DDR4, full rate, bit-packed | 0.25 s (14 bit) to 0.44 s (8 bit), one channel | [Calc], DDR4_PLAYER.md |
| PL DDR4, 2x to 4x interpolated | 0.44 s to 0.87 s per channel | [Calc] |

Loop seams: the loop length is a multiple of 32 samples. The app fits loop length and cycle
count to the requested frequency, shows requested vs actual frequency and flags any seam.

## 4. Targets (what we promise)

Draft; numbers to confirm on the board.

- [ ] Frequency range: 10 MHz to 4.5 GHz (first Nyquist zone); mix-mode above that is "experimental".
- [ ] Frequency resolution: 35 µHz (DDS and NCO).
- [ ] Phase-continuous frequency changes in DDS and carrier + shape.
- [ ] Two channels, fixed and repeatable delay between them after every sync and power cycle.
- [ ] Trigger in (PMOD) with fixed delay to the first sample; trigger jitter [Measure].
- [ ] Amplitude: calibrated in dBm at the SMA, flatness over frequency [Measure].
- [ ] Spurious and harmonics: SFDR over frequency [Measure].
- [ ] Phase noise: depends on the LMX2594 clocking [Measure].
- [ ] Every setting reachable from the Python API, not only the GUI.

## 5. To measure on the board

1. Output power vs frequency, with and without inverse sinc.
2. SFDR and image level at 100 MHz, 1, 2, 3, 4 GHz.
3. Phase noise at 1 GHz (10 Hz to 10 MHz offset).
4. DAC A ↔ DAC B delay over 20 syncs and 5 power cycles.
5. Square wave at 10, 50, 100 MHz: sag and edge time.
6. DDR4 full-rate playback: does the 14-bit mode keep up (buffer low-water mark).
7. Overlay switch time (load, clocks, tiles, sync).
