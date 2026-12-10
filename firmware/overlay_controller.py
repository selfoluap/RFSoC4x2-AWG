from pathlib import Path
import time

import numpy as np
from pynq import MMIO, Overlay
import xrfclk
import xrfdc


VERSION = "2.0.0"            # overlay controller version, printed and shown on the OLED on load

LMK_FREQ_MHZ = 245.76
LMX_FREQ_MHZ = 491.52
RF_CLOCK_SOURCE_INTERNAL = "internal"
RF_CLOCK_SOURCE_EXTERNAL = "external"
def _find_default_bitfile():
    """Search for the AWG bitstream in common install locations."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "overlays" / "rfsocawg.bit",  # repo root or notebook dir
        here.parent / "overlays" / "rfsocawg.bit",       # inside installed package
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]  # fall back to first; let Overlay() raise a clear error


DEFAULT_BITFILE = _find_default_bitfile()
ACTIVE_DAC_TILES = 0b0101
DAC_REF_TILE = 2
ACTIVE_ADC_TILES = 0b0101
ADC_REF_TILE = 2
# clock wizard (clocktree/clkwiz) AXI registers, PG065
CLOCKWIZARD_RESET, CLOCKWIZARD_STATUS, CLOCKWIZARD_RESET_TOKEN = 0x0000, 0x0004, 0x000A
MTS_TARGET_LATENCY_AUTO = -1


def show_on_oled(line1, line2=""):
    """Write two lines (16 characters each) to the board's OLED. Best effort: needs root and the
    rfsoc4x2 package; does nothing if either is missing."""
    try:
        from rfsoc4x2 import oled

        oled.oled_display().write(f"{line1[:16]:<16}\n{line2[:16]:<16}")
    except Exception as error:                   # not root, not the board, no OLED driver
        print(f"(OLED not updated: {error})")


class DacPlayer:
    """Controller for one DAC BRAM player."""

    def __init__(self, overlay, name, bram_ip, enable_gpio, length_gpio, length_width=18):
        self.overlay = overlay
        self.name = name
        self.enable_gpio = enable_gpio
        self.length_gpio = length_gpio
        self.length_mask = (1 << length_width) - 1
        self.waveform_length = 0

        memory = overlay.mem_dict[bram_ip]
        self.bram_ip = bram_ip
        self.bram_base_addr = memory["phys_addr"]
        self.bram_bytes = memory["addr_range"]
        self.mmio = MMIO(self.bram_base_addr, self.bram_bytes)
        self.buffer = self.mmio.array[: self.mmio.length].view(np.int16)

    @property
    def capacity(self):
        """Maximum number of int16 samples that fit in the player BRAM."""
        return self.buffer.size

    def enable(self):
        self.enable_gpio.on()

    def disable(self):
        self.enable_gpio.off()

    def is_enabled(self):
        return bool(self.enable_gpio.read())

    def set_waveform_length(self, length):
        length = int(length)
        if length < 0:
            raise ValueError("waveform length must be non-negative")
        if length > self.capacity:
            raise ValueError(
                f"waveform length {length} exceeds {self.name} capacity "
                f"of {self.capacity} int16 samples"
            )
        if length > self.length_mask:
            raise ValueError(
                f"waveform length {length} exceeds 18-bit hardware limit "
                f"of {self.length_mask} samples"
            )

        self.length_gpio.write(length, self.length_mask)
        self.waveform_length = length

    def load_waveform(self, waveform):
        data = np.asarray(waveform, dtype=np.int16)
        if data.ndim != 1:
            raise ValueError("waveform must be a 1D array")
        if data.size > self.capacity:
            raise ValueError(
                f"waveform has {data.size} samples, but {self.name} capacity "
                f"is {self.capacity} int16 samples"
            )

        if data.size == self.capacity:
            write_data = np.ascontiguousarray(data)
        else:
            write_data = np.zeros(self.capacity, dtype=np.int16)
            write_data[: data.size] = data

        self.buffer[:] = write_data
        self.set_waveform_length(data.size)

    def info(self):
        return {
            "name": self.name,
            "bram_ip": self.bram_ip,
            "bram_base_addr": self.bram_base_addr,
            "bram_bytes": self.bram_bytes,
            "bram_int16_samples": self.capacity,
            "waveform_length": self.waveform_length,
            "enabled": self.is_enabled(),
        }


class OverlayController(Overlay):
    """PYNQ overlay controller for the RFSoC4x2 AWG bitstream."""

    def __init__(self, bitfile=DEFAULT_BITFILE, download=True, **kwargs):
        print(f"OverlayController: v{VERSION}")
        xrfclk.set_ref_clks(lmk_freq=LMK_FREQ_MHZ, lmx_freq=LMX_FREQ_MHZ)
        self.set_internal_rf_clks()
        time.sleep(0.1)

        self.bitfile_path = str(Path(bitfile).expanduser())
        super().__init__(self.bitfile_path, download=download, **kwargs)
        self.xrfdc = self.usp_rf_data_converter_1       

        self.dac0 = DacPlayer(
            overlay=self,
            name="dac0",
            bram_ip="hier_dac_play/axi_bram_ctrl_0",
            enable_gpio=self.gpio_control.axi_gpio_dac.channel1[0],
            length_gpio=self.gpio_control.axi_gpio_dac.channel2,
            length_width=18,
        )
        self.dac2 = DacPlayer(
            overlay=self,
            name="dac2",
            bram_ip="hier_dac2_play/axi_bram_ctrl_0",
            enable_gpio=self.gpio_control.axi_gpio_dac.channel1[1],
            length_gpio=self.gpio_control.axi_gpio_dac2.channel1,
            length_width=18,
        )

        self.dac0.disable()
        self.dac2.disable()

        # Sequence players; empty unless the bitstream was built with the sequencer.
        from .sequencer import attach as _attach_seq_players

        self.seq = _attach_seq_players(self)

        # ADC capture; None unless the bitstream was built with the ADC path.
        from .adc_capture import attach as _attach_adc_capture

        self.adc = _attach_adc_capture(self)

        # Analog trigger on an ADC input; None unless the bitstream has the ADC path.
        from .analog_trigger import attach as _attach_analog_trigger

        self.analog_trigger = _attach_analog_trigger(self)

        # Long-waveform players; empty unless the bitstream was built with the PL DDR4.
        from .ddr4_player import attach as _attach_ddr4_players

        self.ddr4 = _attach_ddr4_players(self)

        # Serrodyne ramp generators; empty unless the bitstream was built with them.
        from .serrodyne import attach as _attach_serrodyne

        self.serrodyne = _attach_serrodyne(self)

        show_on_oled("RFSoC AWG", f"Overlay v{VERSION}")

    def attach_ddr4(self, split=(0.5, 0.5)):
        """Re-divide the PL DDR4 between DAC0 and DAC2, e.g. ``(1.0, 0.0)`` for full rate."""
        from .ddr4_player import attach as _attach_ddr4_players

        for player in self.ddr4.values():
            player.stop()
        self.ddr4 = _attach_ddr4_players(self, split=split)
        return self.ddr4

    def info(self):
        return {
            "overlay_controller_version": VERSION,
            "bitfile": self.bitfile_path,
            "clocks": {
                "lmk_freq_mhz": LMK_FREQ_MHZ,
                "lmx_freq_mhz": LMX_FREQ_MHZ,
                "rf_clock_source": self.rf_clock_source,
            },
            "rfdc": {
                "dac0_sampling_rate_gsps": self._rfdc_parameter("C_DAC0_Sampling_Rate"),
                "dac0_fabric_freq_mhz": self._rfdc_parameter("C_DAC0_Fabric_Freq"),
                "dac2_sampling_rate_gsps": self._rfdc_parameter("C_DAC2_Sampling_Rate"),
                "dac2_fabric_freq_mhz": self._rfdc_parameter("C_DAC2_Fabric_Freq"),
            },
            "dac0": self.dac0.info(),
            "dac2": self.dac2.info(),
        }

    def _rfdc_parameter(self, name):
        parameters = self.ip_dict["usp_rf_data_converter_1"].get("parameters", {})
        value = parameters.get(name)
        try:
            return float(value)
        except (TypeError, ValueError):
            return value

    def sync_dac_tiles(self, target_latency=MTS_TARGET_LATENCY_AUTO):
        """Configure RFDC multi-tile synchronization for the active DAC tiles."""
        self.xrfdc.mts_dac_config.Tiles = ACTIVE_DAC_TILES
        self.xrfdc.mts_dac_config.RefTile = DAC_REF_TILE
        self.xrfdc.mts_dac_config.SysRef_Enable = 1
        self.xrfdc.mts_dac_config.Target_Latency = target_latency
        return self.xrfdc.mts_dac()

    @property
    def has_adc_mts(self):
        """Whether the bitstream enables multi-tile sync on the ADC tiles (builds from 2026-12-05)."""
        return str(self._rfdc_parameter("C_ADC0_Multi_Tile_Sync")).lower() == "true"

    def sync_adc_tiles(self, target_latency=MTS_TARGET_LATENCY_AUTO):
        """Configure RFDC multi-tile synchronization for the active ADC tiles."""
        self.xrfdc.mts_adc_config.Tiles = ACTIVE_ADC_TILES
        self.xrfdc.mts_adc_config.RefTile = ADC_REF_TILE
        self.xrfdc.mts_adc_config.SysRef_Enable = 1
        self.xrfdc.mts_adc_config.Target_Latency = target_latency
        return self.xrfdc.mts_adc()

    def init_tile_sync(self):
        """Once after loading or a clock change, before the first sync: a first sync, then restart
        the fabric clocks (MMCM reset) and the tiles, as Xilinx RFSoC-MTS ``init_tile_sync`` does.
        Without it the first sync after a load lands elsewhere than the later ones."""
        adc = self.has_adc_mts
        for config in (self.xrfdc.mts_dac_config, self.xrfdc.mts_adc_config) if adc else (self.xrfdc.mts_dac_config,):
            config.Tiles = 0b0001                        # as in RFSoC-MTS: one tile first
            config.SysRef_Enable = 1
            config.Target_Latency = MTS_TARGET_LATENCY_AUTO
        self.xrfdc.mts_dac()
        if adc:
            self.xrfdc.mts_adc()
        self.clocktree.clkwiz.write(CLOCKWIZARD_RESET, CLOCKWIZARD_RESET_TOKEN)
        time.sleep(0.1)
        if self.clocktree.clkwiz.read(CLOCKWIZARD_STATUS) & 1 != 1:
            raise RuntimeError("the fabric clock MMCM did not lock again after its reset")
        for n in range(4):
            if ACTIVE_DAC_TILES >> n & 1:
                self.xrfdc.dac_tiles[n].Reset()
            if adc and ACTIVE_ADC_TILES >> n & 1:
                self.xrfdc.adc_tiles[n].SetupFIFOBoth(0)  # restarts the MTS engine; the next sync enables the FIFOs

    def dac_mts_info(self):
        """Return the current DAC MTS configuration fields."""
        config = self.xrfdc.mts_dac_config
        return {
            "tiles": config.Tiles,
            "ref_tile": config.RefTile,
            "sysref_enable": config.SysRef_Enable,
            "target_latency": config.Target_Latency,
        }

    def set_external_rf_clks(self):
        """Use the 10 MHz reference connected to CLK_IN for the RF clocks."""
        for lmk in xrfclk.lmk_devices:
            with open(lmk["spi_device"], "rb+", buffering=0) as f:
                data = b"\x01\x47\x0A"
                f.write(data)

        self.rf_clock_source = RF_CLOCK_SOURCE_EXTERNAL

    def set_internal_rf_clks(self):
        """Use the on-board oscillator as the RF clock reference."""
        for lmk in xrfclk.lmk_devices:
            with open(lmk["spi_device"], "rb+", buffering=0) as f:
                data = b"\x01\x47\x1A"
                f.write(data)

        self.rf_clock_source = RF_CLOCK_SOURCE_INTERNAL
