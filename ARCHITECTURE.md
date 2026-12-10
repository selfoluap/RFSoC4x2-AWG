# Architecture

How the parts of RFSoC4x2-AWG fit together, and every endpoint between them. State: December 2026.

```
 lab PC                                   RFSoC 4x2 board (PYNQ, one process: python -m device_server)
 ┌──────────────────────┐   HTTP + WS    ┌────────────────────────────────────────────────────────────┐
 │ Desktop app (app/)   │ ─────────────► │ web backend  backend/backend.py   (FastAPI, port 8001)     │
 │ Rust, egui           │   port 8001    │   └ HardwareService  backend/services/hardware.py          │
 │ spectra, spectrogram │                │   └ LiveView         backend/services/live.py              │
 └──────────────────────┘                │                                                            │
 ┌──────────────────────┐   gRPC         │ gRPC server  device_server/  (port 50051, not yet run)     │
 │ experiment scripts   │ ─────────────► │                                                            │
 │ (h2pcontrol, Python) │   port 50051   │        both call ▼ (one lock, one state)                   │
 └──────────────────────┘                │ DeviceCore   firmware/device.py                            │
 ┌──────────────────────┐   TTL          │   └ drivers  firmware/sequencer.py, ddr4_player.py,        │
 │ timing master        │ ─────────────► │              serrodyne.py, adc_capture.py,                 │
 │ (PulseBlaster)       │   PMOD0 pin 0  │              analog_trigger.py, overlay_controller.py      │
 └──────────────────────┘                │        ▼ MMIO / AXI                                        │
                                         │ FPGA bitstream  fpga/src/rtl/*.v                           │
                                         │   DAC0, DAC2 out (9.8304 GS/s)   ADC A-D in (2.4576 GS/s)  │
                                         └────────────────────────────────────────────────────────────┘
```

## Layers

| Layer | Where | Job |
| --- | --- | --- |
| FPGA | `fpga/src/rtl/`, built by `fpga/build_all.*` | Players that feed the two DACs, ADC capture, analog trigger. Optional parts are switched on at build time: `RFSOC_AWG_SEQ`, `RFSOC_AWG_DDR4`, `RFSOC_AWG_ADC`, `RFSOC_AWG_SRDG`. |
| Drivers | `firmware/*.py` | One Python class per FPGA block, register-level. No pynq import at module level, so they are unit tested against Python models of the RTL. |
| Device core | `firmware/device.py` | The one object that owns the hardware. Gives both outputs the same operations: load, arm, trigger, stop, status. Holds a lock, so the web API, gRPC and notebooks can share the board. Created once per process by `get_device()`; the bitstream is `$RFSOC_BITFILE` or the packaged one. |
| Web backend | `backend/` | HTTP/WebSocket API for the desktop app. Thin: validates requests (pydantic), calls the device core or the ADC drivers, logs. No login, no CORS. |
| gRPC server | `device_server/` | The same device core for experiment control systems. Started by `python -m device_server`, which also starts the web backend in the same process (or only the web backend if gRPC is not installed). |
| Desktop app | `app/` | Native Rust app for the lab PC: Scope, Generator, Device, Logs views, Stop all always visible. Computes all spectra itself. |

### FPGA blocks and their drivers

| Block (RTL) | Driver | What it does |
| --- | --- | --- |
| `DACRAMstreamer.v` | `overlay_controller.DacPlayer` | Original on-chip loop player per DAC (bitstreams without the sequencer). |
| `DACSeqStreamer.v` | `sequencer.py` | Sequence mode: equally long blocks, each repeated, end = stop / hold / loop; external or software trigger. Also used for loop mode when present. |
| `DDR4Player.v`, `DDR4Streamer.v` | `ddr4_player.py` | Long waveforms from the PL DDR4: full rate (14/12/8-bit packed, one channel) or interpolated 2x-16x. |
| `SerrodyneGen.v` | `serrodyne.py` | Ramp generator: up to 4 serrodyne lines, sweep (continuous or staircase), end mode. Computes the waveform in the FPGA. |
| `DacSourceMux.v` | (in the drivers) | Chooses which player drives each DAC. |
| `ADCCapture.v` | `adc_capture.py` | Records up to 262,144 samples (106.7 µs) of one ADC input; trigger: software, PMOD0 pin 0, DAC0/DAC2 start, analog; delay in 6.51 ns steps. |
| `AnalogTrigger.v` | `analog_trigger.py` | Trigger on the ADC signal itself: envelope, rising or falling edge, threshold, release. |

### Channels and labels

Firmware channel `dac2` is connector **DAC A**, `dac0` is **DAC B** (loopback measurement). ADC
inputs are named `A`-`D` after the connectors.

## Web API (port 8001)

All bodies are JSON unless noted. `{channel}` is `dac0` or `dac2`. Errors: 400 bad value,
409 the device cannot do it now or with this bitstream (`detail` says why), 413 upload too big,
422 request does not match the schema.

### Device

| Method, path | Body | Reply | Notes |
| --- | --- | --- | --- |
| `GET /device/info` | - | capabilities (loop, sequence, long, ramp, adc, analog_trigger, external_trigger), capacities per channel, bitfile, clock source | What the bitstream offers. |
| `GET /device/status` | - | `{"outputs": [{channel, mode, state, block, loaded_samples, warnings, buffer_low_water, ramp?}]}` | state: idle, armed, running, holding, done. Polled by the app twice a second. |
| `POST /device/stop_all` | - | status | Stops both outputs, the ramp generator included. |
| `POST /device/clock` | `{"source": "internal" \| "external"}` | `{"clock_source"}` | Stops both outputs, then switches the RF reference, under the device lock. External needs 10 MHz on CLK IN. |
| `POST /device/sync_tiles` | - | `{"dac": {"latency": [4], "offset": [4]}, "adc": {...} or null}` | Multi-tile sync of DAC tiles 0 and 2, and of ADC tiles 0 and 2 when the bitstream has it (`adc` null otherwise); stops both outputs first, under the device lock. Equal latency does not prove alignment: check with a loopback capture. |

### Outputs

| Method, path | Body | Reply | Notes |
| --- | --- | --- | --- |
| `POST /device/{channel}/loop` | raw little-endian int16 samples (`application/octet-stream`) | channel status | Looping waveform; output stays off. At most the loop capacity (413 beyond). |
| `POST /waveform/simple/load` | `{channels: ["dac0"\|"dac2"], waveform_type: static\|sine\|cos\|sawtooth\|square, freq_mhz, amp (DAC codes 1-32767), duty_cycle}` | status | Test waveform computed on the board, loaded as a loop; outputs stay off. |
| `POST /ramp/plan` | ramp settings (below) + `preview_samples` (0-65536) | `{info, samples}` | Checks ramp settings without touching the board; `samples` is the bit-exact start of the output. |
| `POST /device/{channel}/ramp` | ramp settings | status with `ramp` (the plan) | Configures the ramp generator; arm to play. |
| `POST /device/{channel}/arm` | `{trigger: immediate\|software\|external, repeats: >=1, end: stop\|hold\|loop}` | status | Starts or prepares playback of what is loaded. Loop mode without the sequencer: immediate only. Ramp: end mode comes from the ramp settings. |
| `POST /device/{channel}/trigger` | - | status | Software trigger of an armed output. |
| `POST /device/{channel}/stop` | - | status | Stops; what is loaded stays loaded. |

Ramp settings: `{lines: [{freq_hz, share, amplitude?}] (1-4), period_samples, sweep_hz, sweep_s,
step_s, amplitude, end: stop|hold|loop, run_in}`. `sweep_s` null = static pattern (needs
`end: hold`); `step_s` null = continuous sweep, else staircase. See `firmware/serrodyne.py plan`.

### ADC

| Method, path | Body | Reply | Notes |
| --- | --- | --- | --- |
| `POST /adc/capture` | `{adc: A-D, samples (>=16), trigger: software\|external\|dac0\|dac2\|analog, delay_s, timeout_s (<=30), auto, fire}` | raw little-endian int16; headers `X-Triggered` (1/0), `X-Sample-Rate` | One capture. `auto`: capture anyway after the timeout. `fire`: arm the capture, then software-trigger the armed output named by `trigger`, so the record starts with the playback. |
| `GET /adc/trigger` | - | `{available, enabled, adc, mode, threshold, off_threshold, release_s, active, peak, peak_dbfs, events}` | Analog trigger settings and status. |
| `POST /adc/trigger` | `{adc, mode: envelope\|rising\|falling, threshold, off_threshold?, release_ns?, enabled}` | as GET | |
| `WS /adc/live` | see below | | Live view. |

`/adc/live` protocol:

1. Server sends `{"type": "info", sample_rate_hz, capacity_samples, inputs, max_fps, trigger_modes, settings}`.
2. Client sends settings at any time: `{adc, samples (1024 to capacity), fps (0.5-30), running, trigger: free|analog}`. Server answers `{"type": "settings", ...}` or `{"type": "error", message}`.
3. While running, per frame: a JSON header `{"type": "frame", seq, adc, samples, sample_rate_hz, triggered, trigger, capture_ms}`, then one binary message with the samples (little-endian int16).
4. Captures stop when the client disconnects. A capture failure is reported and pauses the view.

The live view and `/adc/capture` share the one capture memory through a lock.

### Logs

| Method, path | Reply | Notes |
| --- | --- | --- |
| `GET /logs?after=N` | `{"records": [{seq, time, level, logger, message}]}` | The last 500 log records of the backend process with `seq > N`. `seq` restarts at 1 when the backend restarts. |

## gRPC API (port 50051)

Service `RfsocAwgService` in `device_server/protos/h2pcontrol/rfsocawg/v1/rfsoc_awg.proto`, served
by `device_server/rpcs.py` (plain gRPC: `standalone.py`; h2pcontrol: `service.py`).

| RPC | Does |
| --- | --- |
| `GetInfo`, `GetStatus` | as `/device/info`, `/device/status` |
| `LoadLoop` | int16 bytes as a loop |
| `LoadSequence` | int16 bytes + `block_samples` as sequence blocks |
| `LoadWaveform` (client stream) | header (channel, `sample_bits` or `interpolation`), then chunks: long waveform into the DDR4, streamed without holding it all in memory |
| `Arm`, `Trigger`, `Stop`, `StopAll` | as the web endpoints |

Not over gRPC yet: ramp generator, ADC, clock, tile sync, logs. The gRPC layer has never run.

## Desktop app (`app/`)

| File | Job |
| --- | --- |
| `src/main.rs` | UI: Scope (live or single, time / spectrum / spectrogram, analog trigger), Generator (waveform, file, ramp; arm, trigger, stop), Device (bitstream, capabilities, clock, tile sync), Logs. |
| `src/backend.rs` | Talks to the web API: one worker thread for requests, a poller (status and logs every 0.5 s), a thread per live session. Stop all gets its own thread so it is never queued behind a slow request. |
| `src/dsp.rs` | The only place ADC samples become spectra, for live and single alike: segments of the FFT size, mean removed, Hann window, power averaged (same scaling as `firmware.adc_capture.spectrum`, checked by a test). Spectrogram, readouts (peak, rms, clipping), plot decimation, `.npy`/`.bin` loading. |

Averaging over live frames and max hold are done in the app.

## Running it

| What | Command |
| --- | --- |
| Board, by hand | `sudo` + `source /etc/profile.d/pynq_venv.sh` + `RFSOC_BITFILE=... RFSOC_BACKEND_HOST=0.0.0.0 python3 -m device_server` |
| Board, as a service | `sudo scripts/install_backend_service.sh` (`deploy/systemd/rfsoc-backend.service`, backend on 0.0.0.0:8001) |
| App | `cd app && cargo run --release -- http://<board>:8001` (Rust 1.95+) |
| Tests | `python -m pytest tests` (drivers against RTL models, device core, API, live view); `cd app && cargo test` |

Environment: `RFSOC_BITFILE` (bitstream), `RFSOC_BACKEND_HOST` (default 127.0.0.1),
`RFSOC_BACKEND_PORT` (default 8001), `RFSOC_URL` (app's board address).

## Safety notes

- No login on either port: anyone who can reach the board can drive the outputs.
- Stop all (app button, `POST /device/stop_all`, `StopAll`) stops every player, including the
  ramp generator.
- Loading anything stops that channel first; outputs stay off until armed.

See also: `fpga/README.md` and the block docs next to it (`SEQUENCER.md`, `DDR4_PLAYER.md`,
`ADC_CAPTURE.md`, `SERRODYNE_GENERATOR.md`), `device_server/README.md`, `app/README.md`.
