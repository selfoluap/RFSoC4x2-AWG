# RFSoC Lab (desktop app)

Native app (Rust, egui) for the board. It talks to the web backend (`backend/backend.py`) over
HTTP and the `/adc/live` WebSocket. The board only captures and sends raw samples; spectra,
averaging, max hold, readouts and the spectrogram are computed here (`src/dsp.rs`), the same way
for live frames and single captures.

## 1. Start the backend on the board (as root)

```
ssh -t xilinx@pynq 'sudo bash -c "source /etc/profile.d/pynq_venv.sh && source /etc/profile.d/xrt_setup.sh && cd /home/xilinx/rfsoc-lab && RFSOC_BITFILE=/home/xilinx/awg-test/overlays_srdg/rfsocawg.bit RFSOC_BACKEND_HOST=0.0.0.0 exec python3 -m device_server"'
```

It loads the bitstream (a few seconds) and listens on port 8001. Without gRPC installed,
`device_server` starts only the web backend, which is all the app needs. The backend has no
login: anyone who can reach port 8001 can drive the outputs.

## 2. Build and run the app (on a computer with a screen)

```
cd app
cargo run --release -- http://pynq:8001
```

Needs Rust 1.95 or newer (`rustup update`). The address can also be set with `RFSOC_URL` or
typed into the top bar.

## Layout

Every view shows a card per output (DAC A, DAC B) at the top: its state on the board, what it
plays, **Start** (load the edited settings and arm), **Trigger** (while armed) and **Stop**. A card
says "Edited" when the form differs from what is playing. Errors stay in the bottom bar until
cleared.

- **Scope**: Run (live view, up to 30 fps) / Stop / Single (one capture on the trigger chosen
  in the side panel: now, PMOD0 pin 0, DAC A/B start, analog). Input ADC A to D, or **All**: the four
  inputs recorded at the same time (65,536 samples each, bitstreams with `adc_all`), one trace
  each; click a name in the legend to hide it. Time trace, spectrum (averaging,
  max hold) or spectrogram, up to the capture memory (262,144 samples). The analog trigger
  applies as soon as a setting changes; its level is drawn on the trace. **Save** writes the
  record as `.npy` plus a `.json` of the settings to `~/rfsoc-captures/`.
- **Generator**: per output, one of
  - **Sine**: frequency and amplitude;
  - **Ramp**: one serrodyne sawtooth;
  - **Concatenated ramps**: up to four lines sharing each gating period;
  - **File**: an int16 `.npy`/`.bin` waveform, repeated.

  Ramps can **chirp**: a span, a chirp time (continuous or staircase), then stop, hold the final
  frequencies, or hold for a set time and repeat (needs SerrodyneGen 1.1 in the bitstream).
  The preview follows the form as you type. Presets save both outputs' settings to
  `~/.config/rfsoc-lab/presets.json`.
- **Device**: bitstream, features, RF clock reference, multi-tile sync.
- **Log**: the board's log, and every request this app sent, copyable as a Python script.

Plots: wheel zooms time around the pointer, Ctrl+wheel (or pinch) zooms vertically,
Shift+wheel pans, drag pans, right-drag zooms to a box, double-click or **Fit** resets. Number
fields take units when typed: `870M`, `1.2 GHz`, `500 us`; a bare number is in the field's unit.
Amplitudes and levels are in percent of full scale.

Output labels follow the loopback measurement: `dac2` = DAC A, `dac0` = DAC B.

Not in the app yet: sequence-mode and DDR4 waveform upload, several boards.

`cargo test` runs the DSP, protocol and a headless draw of every view.
