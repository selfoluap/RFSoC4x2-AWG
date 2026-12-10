# RFSoC4x2 Based AWG

A simple 9.8304 GSPS AWG implementation using the RFSoC 4x2 development board and the PYNQ framework.

![](device.png)

## Overview

- **Waveform generation**: 9.8304 GSPS DAC output with 14-bit resolution
- **User-friendly interfaces**: Jupyter notebooks with example code
- **Desktop app**: Rust app (`app/`) for the lab PC, talking to a FastAPI backend on the board

## Documentation

**[Documentation](https://rfsoc4x2-awg-docs.readthedocs.io/en/latest/)**

How the parts fit together, with every endpoint: [ARCHITECTURE.md](ARCHITECTURE.md).

## Quick Start

Follow the [installation guide](https://rfsoc4x2-awg-docs.readthedocs.io/en/latest/installation/) to get started.

To install the firmware helpers into the active Python environment and deliver the example notebooks through PYNQ, run:

```bash
scripts/install.sh
```

Installed notebooks can import the overlay controller and signal helpers directly:

```python
from firmware import OverlayController
from firmware.signals import sine, sawtooth
```

## Desktop App and Board Backend

The board runs one process, `python -m device_server`: the gRPC device server plus the web
backend (FastAPI, port 8001) that the desktop app talks to. The backend has no login: anyone
who can reach port 8001 can drive the outputs. Install it as a systemd service on the board:

```bash
sudo scripts/install_backend_service.sh
sudo systemctl status rfsoc-backend
curl http://127.0.0.1:8001/device/info
```

Then build and run the app on a computer with a screen; see [app/README.md](app/README.md):

```bash
cd app
cargo run --release -- http://<rfsoc-board-ip>:8001
```

## Device Server

The board can run as a network device for an experiment control system (h2pcontrol or any gRPC
client): scripts load waveforms and arm the outputs, a timing master's TTL starts them, and the
desktop app shows the state. See [device_server/README.md](device_server/README.md). The gRPC
layer has not been run yet.

## Repository Structure

```
RFSoC4x2-AWG/
├── app/                   # Desktop app (Rust)
├── backend/               # FastAPI backend for the app
├── device_server/         # gRPC device server
├── hdl/                   # Hardware description language files
├── firmware/              # Firmware-facing hardware helper modules
├── overlays/              # FPGA bitstreams and hardware handoffs
├── deploy/                # systemd service
├── scripts/               # Utility and deployment scripts
└── tests/                 # Test files
```

## FPGA Build

The FPGA build process is automated using Vivado TCL scripts located in the `scripts/` folder:

![alt text](blockdesign.png)

## Contributing

If you find bugs or have any other ideas in mind what to add, please feel free to open a pull request.

## License

MIT
