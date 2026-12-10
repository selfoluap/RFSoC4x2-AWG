"""Register-transfer model of fpga/src/rtl/ADCCapture.v. Same caveat as the other models.

A beat is one stream word (128 bit, 8 samples). ``legacy=True`` models the bitstreams before the
all-inputs mode: 2 beats per 256-bit memory word, no ctrl[7], status bit 15 clear.
"""

from __future__ import annotations

from dataclasses import dataclass, field

C_IDLE, C_ARMED, C_DELAY, C_REC, C_DONE = range(5)

CTRL_ARM = 1 << 0
CTRL_SW_TRIGGER = 1 << 1
CTRL_SRC_SHIFT = 2
CTRL_ADC_SHIFT = 5
CTRL_ALL = 1 << 7
BEAT_BITS = 128


@dataclass
class Inputs:
    ctrl: int = 0
    delay: int = 0
    nrows: int = 0
    ext_trigger: int = 0
    dac0_status: int = 0
    dac2_status: int = 0
    analog_trig: int = 0     # `active` output of the AnalogTrigger inside ADCCapture
    tdata: list = field(default_factory=lambda: [0, 0, 0, 0])
    tvalid: list = field(default_factory=lambda: [0, 0, 0, 0])


class AdcCaptureModel:
    def __init__(self, mem_size_bytes: int = 524288, legacy: bool = False):
        self.legacy = legacy
        self.BEATS = 2 if legacy else 4               # beats per memory word
        self.WORD_BYTES = 16 * self.BEATS
        self.ROWS = mem_size_bytes // self.WORD_BYTES
        self.inp = Inputs()
        self.d_r = self.v_r = self.a_r = 0
        self.bc = 0
        self.lanes = [0, 0, 0]
        self.arm_1 = self.arm_2 = self.swt_1 = self.swt_2 = self.swt_3 = 0
        self.ext_1 = self.ext_2 = self.ext_3 = self.d0_1 = self.d2_1 = self.at_1 = 0
        self.state = C_IDLE
        self.delay_left = self.rows_left = self.wr_row = 0
        self.mem_we = self.mem_addr = self.mem_wdata = 0
        self.memory: dict[int, int] = {}          # row -> word (test bench side)

    @property
    def status(self) -> dict:
        return {
            "armed": int(self.state == C_ARMED),
            "busy": int(self.state in (C_DELAY, C_REC)),
            "done": int(self.state == C_DONE),
            "has_all": int(not self.legacy),
            "rows": self.wr_row,
        }

    def status_word(self) -> int:
        s = self.status
        return s["armed"] | s["busy"] << 1 | s["done"] << 2 | s["has_all"] << 15 | s["rows"] << 16

    def tick(self, aresetn: int = 1) -> None:
        i = self.inp
        # memory write port (test bench side), using the outputs valid before this edge
        if self.mem_we:
            self.memory[self.mem_addr // self.WORD_BYTES] = self.mem_wdata

        state, d_r, v_r, a_r, bc = self.state, self.d_r, self.v_r, self.a_r, self.bc
        src = i.ctrl >> CTRL_SRC_SHIFT & 7
        trig = (
            (self.swt_2 and not self.swt_3)
            or (src == 1 and self.ext_2 and not self.ext_3)
            or (src == 2 and (i.dac0_status >> 1 & 1) and not self.d0_1)
            or (src == 3 and (i.dac2_status >> 1 & 1) and not self.d2_1)
            or (src == 4 and i.analog_trig and not self.at_1)
        )
        rows_cfg = self.ROWS if (i.nrows == 0 or i.nrows > self.ROWS) else i.nrows
        every = not self.legacy and bool(i.ctrl & CTRL_ALL)
        arm_2 = self.arm_2
        delay_left, rows_left, wr_row = self.delay_left, self.rows_left, self.wr_row

        sel = i.ctrl >> CTRL_ADC_SHIFT & 3
        self.d_r, self.v_r = i.tdata[sel], i.tvalid[sel]
        self.a_r = sum(i.tdata[s] << (BEAT_BITS * s) for s in range(4))
        self.arm_1, self.arm_2 = i.ctrl & 1, self.arm_1
        self.swt_1, self.swt_2, self.swt_3 = i.ctrl >> 1 & 1, self.swt_1, self.swt_2
        self.ext_1, self.ext_2, self.ext_3 = i.ext_trigger, self.ext_1, self.ext_2
        self.d0_1, self.d2_1 = i.dac0_status >> 1 & 1, i.dac2_status >> 1 & 1
        self.at_1 = i.analog_trig
        self.mem_we = 0

        if not aresetn or not arm_2:
            self.state = C_IDLE
        elif state == C_IDLE:
            self.delay_left, self.rows_left, self.wr_row = i.delay, rows_cfg, 0
            self.state = C_ARMED
        elif state == C_ARMED:
            self.bc = 0                            # packing starts with the beat after the trigger
            if trig:
                self.state = C_REC if delay_left == 0 else C_DELAY
        elif state == C_DELAY:                     # counts 2-beat (16-sample) steps
            if v_r:
                self.bc = (bc + 1) % 4
                if bc & 1:
                    self.delay_left = delay_left - 1
                    if delay_left == 1:
                        self.state, self.bc = C_REC, 0
        elif state == C_REC:
            if v_r:
                self.bc = (bc + 1) % 4
                last = bc == self.BEATS - 1
                if not last and not every:
                    self.lanes[bc] = d_r
                if every or last:
                    word = a_r if every else sum(v << (BEAT_BITS * k) for k, v in enumerate(self.lanes[:bc] + [d_r]))
                    self.mem_wdata, self.mem_addr, self.mem_we = word, wr_row * self.WORD_BYTES, 1
                    self.wr_row, self.rows_left = wr_row + 1, rows_left - 1
                    if rows_left == 1:
                        self.state = C_DONE
                    if self.legacy:
                        self.bc = 0
