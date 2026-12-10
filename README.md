# RFSoC4x2 Based AWG

A 9.8304 GS/s arbitrary waveform generator and 2.4576 GS/s four-input digitizer on the RFSoC 4x2
board, with a PYNQ overlay and a native desktop app.

![RFSoC 4x2 board](docs/images/board.png)

## Overview

- **Two DAC outputs** (DAC A, DAC B) at 9.8304 GS/s, 14 bit, aligned to each other by multi-tile
  sync (DAC B - DAC A stays within a few picoseconds from sync to sync).
- **Four ADC inputs** (A to D) at 2.4576 GS/s, 14 bit, recorded one at a time or all four at once.
- **Python API** (`firmware/`): one driver per FPGA block, plus `DeviceCore`, which gives both
  outputs the same load / arm / trigger / stop operations. Jupyter notebooks with examples.
- **Desktop app** (`app/`, Rust): scope, spectrum, spectrogram and generator for the lab PC.

## Modes

### Playback (per DAC output)

| Mode | Block | What it plays | Length |
| --- | --- | --- | --- |
| `loop` | on-chip memory | One waveform, repeated until stopped | up to 262,144 samples (26.7 µs) |
| `sequence` | on-chip memory ([SEQUENCER.md](fpga/SEQUENCER.md)) | Equal-length blocks, each repeated 1 to 2³²-1 times, then stop, hold or loop. Sample-exact block boundaries. | up to 65,535 blocks in 262,144 samples |
| `long` | PL DDR4 ([DDR4_PLAYER.md](fpga/DDR4_PLAYER.md)) | Long arbitrary waveforms streamed from the DDR4: full rate from 14/12/8-bit packed samples (one channel), or 2x-16x interpolated | 0.25 s at full rate, seconds interpolated |
| `ramp` | serrodyne generator ([SERRODYNE_GENERATOR.md](fpga/SERRODYNE_GENERATOR.md)) | Up to four serrodyne lines computed in the FPGA, with a continuous (or stepped) linear frequency sweep. End: stop, hold, loop, or repeat (hold the final frequencies, then sweep again). | no memory limit |

Every mode starts on a software trigger, the external trigger input (PMOD0 pin 0) or right away.
Loading stops that channel first; outputs stay off until armed.

### Capture (ADC)

| Mode | What it records ([ADC_CAPTURE.md](fpga/ADC_CAPTURE.md)) |
| --- | --- |
| One input | Up to 262,144 samples (107 µs) of ADC A, B, C or D |
| All inputs | Up to 65,536 samples of each of the four inputs, sample-aligned |

A capture starts on software, the external trigger, the start of DAC A or DAC B playback (the record
then starts at a fixed delay after the first output sample), or the **analog trigger**: an edge or
envelope threshold on the ADC signal itself. An extra delay of up to 28 s in 6.51 ns steps skips
ahead after the trigger.

## Desktop App

The app runs on the lab PC and talks to a small HTTP/WebSocket backend on the board
(`python -m backend`, port 8001). The board only captures and sends raw samples; the app computes
spectra, averaging, max hold and the spectrogram itself.

- **Scope**: live view or single capture of one input or all four; time trace, spectrum or
  spectrogram; analog trigger settings.
- **Generator**: test waveforms, waveform files, and the ramp generator, per output; arm, trigger,
  stop. **Stop all** is always visible.
- **Device**: bitstream and its capabilities, reference clock, multi-tile sync.
- **Log**: the board's log.

![Scope: live spectrum of all four inputs](docs/images/app-scope-spectrum.png)

*Live view of all four inputs, with DAC A and DAC B cabled to ADC A and ADC B: DAC A plays a
250 MHz sine (blue), DAC B holds the end of a chirp of three ramps (orange); C and D carry no
signal.*

<table>
  <tr>
    <td><a href="docs/images/app-scope-time.png"><img src="docs/images/app-scope-time.png" alt="Scope, time trace"></a></td>
    <td><a href="docs/images/app-generator.png"><img src="docs/images/app-generator.png" alt="Generator, ramp settings"></a></td>
    <td><a href="docs/images/app-device.png"><img src="docs/images/app-device.png" alt="Device view"></a></td>
  </tr>
  <tr>
    <td>Scope: the same capture as time traces</td>
    <td>Generator: three ramp lines with a 604 MHz chirp and its preview</td>
    <td>Device: bitstream, capabilities, clock reference, tile sync</td>
  </tr>
</table>

Start the backend on the board and the app on the PC; details in [app/README.md](app/README.md):

```bash
sudo scripts/install_backend_service.sh       # on the board, once: backend as a systemd service
cd app && cargo run --release -- http://<rfsoc-board-ip>:8001
```

The backend has no login: anyone who can reach port 8001 can drive the outputs. Keep the board on
a trusted network.

## Python API

```bash
scripts/install.sh            # firmware package + example notebooks via pynq get-notebooks
```

```python
from firmware.device import get_device
from firmware.signals import sine

dev = get_device()               # loads overlays/rfsocawg.bit once; the OLED shows the overlay version
dev.sync_tiles()                 # multi-tile sync: DAC A and DAC B aligned
dev.load_loop("dac2", sine(60e6, 9.8304e9, 16384, amplitude=16000))   # DAC A: 60 MHz
dev.arm("dac2", trigger="immediate")
x = dev.controller.adc.capture(adc="all", samples=65536)               # shape (4, 65536): A, B, C, D
dev.stop_all()
```

`dev.load_sequence`, `dev.load_long` and `dev.load_ramp` load the other modes; `dev.status()`
shows what each output does. `firmware.OverlayController` gives direct access to every block.

More: [ARCHITECTURE.md](ARCHITECTURE.md) (layers, every API endpoint) and the
[documentation](https://rfsoc4x2-awg-docs.readthedocs.io/en/latest/).

## FPGA

Vivado 2024.1, part `xczu48dr-ffvg1517-2-e`. The build scripts are in `fpga/`; optional blocks
are switched on with `RFSOC_AWG_SEQ`, `RFSOC_AWG_ADC`, `RFSOC_AWG_DDR4`, `RFSOC_AWG_SRDG`. See
[fpga/README.md](fpga/README.md). The bitstream in `overlays/` has all four.

[![Block design](docs/images/blockdesign.png)](docs/images/blockdesign.svg)

The block design (Vivado; click for the zoomable SVG, rotated by 90 degrees).

## Repository Structure

```
RFSoC4x2-AWG/
├── app/                   # Desktop app (Rust, egui)
├── backend/               # HTTP/WebSocket backend for the app (FastAPI)
├── firmware/              # Python drivers, DeviceCore, notebooks
├── fpga/                  # Vivado build scripts, RTL, block design, block docs
├── hdl/                   # Testbenches and bit-exact Python models of the RTL
├── overlays/              # Bitstream and hardware handoff
├── deploy/                # systemd service for the backend
├── scripts/               # Install scripts and board tests
├── docs/images/           # Images for this README
└── tests/                 # pytest: drivers against the RTL models, DeviceCore, backend
```

## Contributing

If you find bugs or have any other ideas in mind what to add, please feel free to open a pull request.

## License

MIT
