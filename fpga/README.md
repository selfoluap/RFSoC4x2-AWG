# RFSoC Dual-DAC Playback Rebuild Package

This folder contains a self-contained Vivado Tcl build flow for recreating the project and generating a bitstream.

## Tested For

- Board: RFSoC4x2 / ZCU208
- Vivado: 2024.1
- Part: `xczu48dr-ffvg1517-2-e`
- Board part: `realdigital.org:rfsoc4x2:part0:1.0`

Other Vivado versions may require IP upgrades and may not reproduce the same implementation result.

## Scripts

- `create_project.sh`: Linux launcher for project creation
- `create_project.bat`: Windows launcher for project creation
- `build_bitstream.sh`: Linux launcher for synthesis, implementation, bitstream generation, and artifact export
- `build_bitstream.bat`: Windows launcher for synthesis, implementation, bitstream generation, and artifact export
- `build_all.sh`: Linux launcher for the complete create-and-build flow
- `build_all.bat`: Windows launcher for the complete create-and-build flow
- `clean.sh`: Linux cleanup for generated Vivado files
- `clean.bat`: Windows cleanup for generated Vivado files
- `create_project.tcl`: top-level Vivado project creation entrypoint
- `build_bitstream.tcl`: top-level Vivado bitstream build entrypoint
- `build_all.tcl`: top-level Vivado complete rebuild entrypoint
- `scripts/settings.tcl`: project, device, path, and output settings
- `scripts/create_project_impl.tcl`: creates the Vivado project from source
- `scripts/build_bitstream_impl.tcl`: runs synthesis, implementation, and bitstream generation
- `scripts/export_artifacts.tcl`: exports the bitstream, HWH, and reports

## Build Commands

From this folder on Linux, create the Vivado project first:

```bash
./create_project.sh
```

Then build the bitstream:

```bash
./build_bitstream.sh
```

On Windows, using a Vivado 2024.1 command prompt:

```bat
create_project.bat
build_bitstream.bat
```

Equivalent direct Vivado commands:

```bash
vivado -mode batch -source create_project.tcl -log create_project.log -journal create_project.jou
vivado -mode batch -source build_bitstream.tcl -log build_bitstream.log -journal build_bitstream.jou
```

To run both steps in one command:

```bash
./build_all.sh
```

To remove generated project files and Vivado logs from this folder:

```bash
./clean.sh
```

On Windows:

```bat
clean.bat
```

## Outputs

The generated Vivado project is written to:

```text
build/vivado/rfsocawg.xpr
```

Exported hardware artifacts are written to:

```text
artifacts/rfsocawg-dual-dacplay-full-<timestamp>/
```

Expected exported files include `bd_wrapper.bit`, `bd.hwh`, `rfsocawg.bit`, `rfsocawg.hwh`, and final route, timing, and DRC reports.

## Reference Run

The completed local reference run was fully routed with 0 routing errors, and met timing with `WNS=0.059 ns` and `TNS=0.000 ns`.

Use your newly generated reports as the source of truth for a fresh build.

## Multi-tile sync (SYSREF)

`src/rtl/SysrefCapture.v` feeds the converter's `user_sysref_dac` and `user_sysref_adc`:
PL_SYSREF is captured on PL_CLK, then re-registered on the DAC fabric clock (614.4 MHz) and on
the ADC fabric clock (307.2 MHz) as timed paths. ADC tiles 0 and 2 have multi-tile sync enabled
(`add_adc_capture.tcl`); DACs and ADCs are synced by separate calls (`mts_dac`, `mts_adc`) from
the same SYSREF, which `DeviceCore.sync_tiles` runs one after the other.

Bitstreams up to 2026-12-04 synced only the DACs and used an `xpm_cdc_single` for their SYSREF;
its built-in false path left the PL_CLK -> 614.4 MHz transfer untimed. Measured on the board, DAC A
and DAC B ended up 16 samples (1.63 ns) apart after most syncs, aligned after the others, while
MTS always reported latency 288 on both tiles. Check a new build with two loopback cables: same
sine on both DACs, each capture triggered by its own DAC's start (`fire`), the start times must
agree after every sync.

Result with the bitstream of 2026-12-08 (`scripts/hw_mts_test.py`, 3 x 20 syncs): DAC B - DAC A
stays at -1.729 ns within 2 ps, once `DeviceCore.sync_tiles` runs `init_tile_sync` (first sync,
MMCM reset, tile reset, as Xilinx RFSoC-MTS does) before the first sync after a load. Without it
the difference took one of two values 3.26 ns apart. Both outputs still move together by one
614.4 MHz cycle (1.63 ns) against the capture from sync to sync.

## Optional: PL DDR4 long-waveform player

Building with `RFSOC_AWG_DDR4=1` in the environment adds the PL DDR4 controller and a DDR4 player
per DAC: 0.25 to 0.44 s at the full 9.8304 GS/s from bit-packed samples, or 1.75 to 3.5 s at a
reduced input rate. Off by default; built in the bitstream in `overlays/`, playback not yet tested
on hardware. See [DDR4_PLAYER.md](DDR4_PLAYER.md).

## Optional: sequence mode

Building with `RFSOC_AWG_SEQ=1` replaces the looping player by one that plays stored blocks with
repeat counts on a trigger (for example a 4 ms Doppler staircase) and doubles the waveform
memory. Off by default; built in the bitstream in `overlays/` and tested on the board. See
[SEQUENCER.md](SEQUENCER.md).

## Optional: ADC capture and spectrum

Building with `RFSOC_AWG_SEQ=1 RFSOC_AWG_ADC=1` enables the four ADCs and adds a triggered
capture memory (262,144 samples of one input or 65,536 of all four, at 2457.6 MS/s) with a
Python spectrum function. Off by default; built in the bitstream in `overlays/` and tested on the
board (the analog trigger not yet). See [ADC_CAPTURE.md](ADC_CAPTURE.md).

## Optional: serrodyne ramp generator

Building with `RFSOC_AWG_SRDG=1` (with `RFSOC_AWG_SEQ=1`) adds a generator per DAC that computes
up to four serrodyne lines with a continuous or stepped linear frequency sweep in the FPGA,
instead of playing them from memory. Off by default; built in the bitstream in `overlays/` and
tested on the board. See [SERRODYNE_GENERATOR.md](SERRODYNE_GENERATOR.md).
