# Roadmap

Direction: one RFSoC 4x2 box, several instruments. Each instrument is its own overlay on a shared
core; one app with a mode per instrument. Reliability and a clean Python API come before features.

## Now

- [x] Commit the Dec 8 timing fixes (SYSREF capture, clock-wizard phase alignment, ADC AXI on the
      100 MHz PS clock). Build `20261208_154322` meets timing (WNS +0.043 ns).
- [ ] Fix the DDR4 / clock-wizard address overlap reported by the block-design check.
- [x] Bring-up on the board: sequencer, ADC capture (one and all inputs), serrodyne generator,
      DAC multi-tile sync (2026-12-10, build `20261208_154322`; see the block docs in `fpga/`).
- [ ] Bring-up on the board: DDR4 player (calibration, playback, full-rate modes), analog trigger,
      serrodyne inverse-sinc test, fixed latency across power cycles.
- [ ] Testbench `hdl/tb_DACRAMstreamer.v` needs an `ActivityDetector` module that is not in the
      repository.
- [x] Put the desktop app (`app/`) under version control.

## Architecture: instruments as overlays

- **Shared core** (in every overlay): RF data converters, clocks, SYSREF sync, DDR4, web backend.
- **Signal generator**: AWG (BRAM + DDR4 playback), built-in waveforms, serrodyne generator.
- **Spectrum analyzer**: ADC capture, FFT in the FPGA for a fast live view.
- **Sequencer** (later): lab timing and triggers.
- App: shared shell (connect, status, sync, calibration) plus one panel per instrument. Picking a
  mode loads its overlay. App and overlay check each other's version.
- Switching starts as a full overlay reload (expect seconds: bitstream, clocks, tile start-up,
  SYSREF re-sync). Measure it on the board before considering anything else.
- Partial reconfiguration (DFX) only if two instruments must run at the same time: static region
  for the shared core, swappable region for the instrument. Large effort, harder timing.

## Use case: He₂* laser cooling and trapping (our lab)

Reference: Verdegay et al., "Laser cooling Rydberg molecules: a detailed study of the helium
dimer", arXiv:2505.14798. Target cooling transition: **a–e at 464.6 nm** (Γ/2π = 2.85 MHz).
The lab's self-built laser is at about 920 nm, i.e. the **a–c line at 918.3 nm** (Γ/2π = 3.56 MHz,
branching 91 %, up to two vibrational repumpers in the paper's scheme). Doppler shift at 918 nm:
530 m/s ≈ 577 MHz. Setup: vacuum chamber, photodiodes.

What the experiment needs, and where the RFSoC fits:

| Need | Numbers (paper) | RFSoC part |
|---|---|---|
| Main cycle on a–e: Q(1) line, a(N=1, J=1) → e(J'=0), closed rotationally | one line; the other a(N=1) levels J=0 and J=2 sit about 1.33 and 0.87 GHz away | EOM sidebands / serrodyne lines |
| Address all three fine-structure levels of a(N=1) (a–c P(1) line, used for cooling or as repump) | c(N=0, J=1) decays to J=0/1/2 with 11/33/56 % (1:3:5) | the current serrodyne pattern (−1.33, 0, +0.87 GHz, shares 1/9, 5/9, 3/9) matches this weighting |
| Chirped slowing of the beam | 530 → 10 m/s; Doppler shift ≈ 1.14 GHz at 465 nm (a–e, 5,000 photons) or ≈ 0.57 GHz at 918 nm (a–c, 10,000 photons); about 1–10 ms | serrodyne sweep (continuous) or sequencer staircase |
| Repumping | paper's best scheme for a–e: vibrational repump via a–c (force near ħkΓ/2); plus rotational repumpers for v=0, because 0.7 % decay via the d state fills other a(N, J) levels (220 → 4,090 photons; about 4,850 needed) | second DAC channel / more serrodyne lines |
| Timing per shot | pulsed valve, 20 µs pulses, up to 1.5 kHz (one shot every 667 µs) | sequencer triggered by the valve, fixed delay |
| Detection | photodiodes, fluorescence | see below |
| Later, in the trap | state preparation (spin-stretched state against Penning losses), dark-state remixing, fine-structure spectroscopy | microwave pulses at 0.87 / 1.33 / 2.2 GHz (carrier + shape), plus amplifier and antenna |

Requirements this adds:

- [ ] **Sideband purity:** the serrodyne's unwanted lines must stay far below the wanted ones on a
      2.85 MHz-wide transition. Measure the optical spectrum after the EOM (Fabry-Pérot or beat note).
- [ ] **Sweep:** about 1.2 GHz in 1–10 ms, all lines moving together, phase-continuous. Already in
      the serrodyne design.
- [ ] **Photodiodes:** the RFSoC ADC inputs are AC-coupled (balun, 10 MHz to 10 GHz). Slow
      fluorescence or absorption signals (DC to MHz) **cannot** go into them. Options: an external
      ADC on SYZYGY/Pmod, or a separate DAQ. Fast photodiodes (beat notes, EOM sidebands at GHz) are
      fine on the RFSoC ADC, which suits checking the serrodyne optically.
- [ ] **Two channels used together:** cooling EOM + repump EOM (or microwave), synced, one timeline.
- [ ] **TTL outputs** on the same timeline for shutters, AOM switches, camera, valve.

Not in the paper (it is a theory proposal, not an apparatus description), so to confirm in the lab:
whether the 920 nm laser is used for cooling or as the repumper, which repump lasers are actually built, which signals are digitized, and whether microwave pulses in the trap are planned
(the paper mentions magnetic-dipole mixing of fine-structure levels only as a dark-state issue).

## Signal generator

Limits and targets: [fpga/SIGNAL_GENERATOR_SPEC.md](fpga/SIGNAL_GENERATOR_SPEC.md).

### Built-in waveforms (DDS in the fabric)

- [ ] Phase accumulator (≥ 48 bit): continuous phase, no buffer seam, µHz resolution.
      Check whether the serrodyne phase ramp can be reused.
- [ ] Shapes from the phase: saw (phase), triangle (folded phase), square/pulse (threshold = duty),
      sine/cos (LUT or DSP). Parallel samples per fabric clock need one lookup each; budget
      DSP/BRAM.
- [ ] Warn or limit for saw/square/triangle at high frequencies (harmonics alias).
- [ ] Quick first version: sine from the DAC fine-mixer NCO with a constant input (no fabric logic).

### Uploaded waveforms (keep)

The DAC RAM streamer loops over a programmable length in whole 512-bit words (32 samples,
3.26 ns at 9.8304 GS/s). A periodic signal repeats cleanly only if the loop length holds a whole
number of periods: f = k * fs / L.

- [ ] Fit check on upload: show "clean" / "small seam" / "phase jump" with the jump size.
- [ ] Auto-fit by default: choose loop length L (multiple of 32) and cycle count k so that
      k * fs / L is closest to the requested frequency; show requested vs actual frequency.
- [ ] User options: keep exact frequency (accept the seam), snap frequency, or set the length
      manually.
- [ ] For arbitrary uploads without a known frequency: suggest the nearest loop end where the
      wrap is smooth.
- [ ] Later: uploaded waveform as baseband/envelope, carrier from the NCO
      (phase-continuous at any carrier).

## Spectrum analyzer

Current ADC capture limits (see `fpga/ADC_CAPTURE.md`):

- [ ] Longer records than 107 µs (more decimation or recording into DDR4).
- [ ] Pre-trigger samples.
- [ ] FFT in the FPGA / live spectrum in the app (now: a few updates per second on the processor).
- [ ] ADC data through DDR4 to the desktop app for fast plot updates.

## App

- [ ] Sequence mode and DDR4 waveform upload.
- [ ] Mode picker that loads the matching overlay.
- [ ] Python API on par with the GUI (labs script everything).
