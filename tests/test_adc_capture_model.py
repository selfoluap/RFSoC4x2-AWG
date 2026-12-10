"""Logic tests for the ADC capture block, run against the register-transfer model."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hdl" / "model"))

from adc_capture_model import CTRL_ADC_SHIFT, CTRL_ALL, CTRL_ARM, CTRL_SRC_SHIFT, CTRL_SW_TRIGGER, AdcCaptureModel  # noqa: E402


class Bench:
    """Feeds four streams; stream s carries the beat (s << 40) | n for its n-th valid beat."""

    def __init__(self, valid_probability=1.0, seed=1, legacy=False):
        self.dut = AdcCaptureModel(legacy=legacy)
        self.rng = random.Random(seed)
        self.p = valid_probability
        self.counts = [0, 0, 0, 0]
        self.cycle = 0
        self.step(4, aresetn=0)

    def step(self, n=1, aresetn=1):
        for _ in range(n):
            for s in range(4):
                valid = int(self.rng.random() < self.p)
                self.dut.inp.tvalid[s] = valid
                self.dut.inp.tdata[s] = (s << 40) | self.counts[s] if valid else 0xDEAD
                self.counts[s] += valid
            self.dut.tick(aresetn)
            self.cycle += 1

    def arm(self, adc, nrows, delay=0, source=0, every=False):
        i = self.dut.inp
        i.ctrl = (adc << CTRL_ADC_SHIFT) | (source << CTRL_SRC_SHIFT) | (CTRL_ALL if every else 0)
        i.nrows, i.delay = nrows, delay
        self.step(3)
        i.ctrl |= CTRL_ARM
        self.run_until(lambda: self.dut.status["armed"])

    def sw_trigger(self):
        self.dut.inp.ctrl |= CTRL_SW_TRIGGER
        self.step(4)
        self.dut.inp.ctrl &= ~CTRL_SW_TRIGGER

    def run_until(self, predicate, limit=200_000):
        for _ in range(limit):
            if predicate():
                return
            self.step()
        raise AssertionError("condition never met")

    def captured(self, nrows):
        """The beats of the first `nrows` memory words, in memory order."""
        self.step(3)
        mask = (1 << 128) - 1
        return [self.dut.memory[r] >> (128 * k) & mask for r in range(nrows) for k in range(self.dut.BEATS)]


def count(beat):
    return beat & 0xFFFFFFFF



@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("adc", [0, 1, 2, 3])
@pytest.mark.parametrize("nrows", [1, 2, 100])
def test_records_consecutive_beats_of_the_selected_adc(adc, nrows, legacy):
    bench = Bench(legacy=legacy)
    bench.arm(adc, nrows)
    bench.step(20)
    assert bench.dut.memory == {}, "nothing is written before the trigger"
    bench.sw_trigger()
    bench.run_until(lambda: bench.dut.status["done"])
    beats = bench.captured(nrows)
    assert all(b >> 40 == adc for b in beats)
    assert [count(b) for b in beats] == list(range(count(beats[0]), count(beats[0]) + nrows * bench.dut.BEATS))
    assert bench.dut.status["rows"] == nrows and len(bench.dut.memory) == nrows
    assert bench.dut.status["has_all"] == int(not legacy)


def test_all_inputs_records_the_four_streams_from_the_same_beat():
    bench = Bench()
    bench.counts = [100, 100, 100, 100]
    bench.arm(0, 50, every=True)
    bench.sw_trigger()
    bench.run_until(lambda: bench.dut.status["done"])
    beats = bench.captured(50)
    rows = [beats[r * 4:(r + 1) * 4] for r in range(50)]
    assert all([b >> 40 for b in row] == [0, 1, 2, 3] for row in rows)
    assert all(len({count(b) for b in row}) == 1 for row in rows), "lanes from different beats"
    assert [count(row[0]) for row in rows] == list(range(count(rows[0][0]), count(rows[0][0]) + 50))


def test_all_inputs_starts_on_the_same_beat_as_one_input():
    firsts = set()
    for every in (False, True):
        for delay in (0, 3):
            bench = Bench()
            bench.arm(0, 4, delay=delay, source=2, every=every)
            bench.step(7)
            at = bench.counts[0]
            bench.dut.inp.dac0_status = 2
            bench.run_until(lambda: bench.dut.status["done"])
            firsts.add((delay, count(bench.captured(4)[0]) - at))
    assert len(firsts) == 2 and {f - 2 * d for d, f in firsts} == {min(f for _, f in firsts)}


def test_all_inputs_is_ignored_by_legacy_bitstreams():
    bench = Bench(legacy=True)
    bench.arm(1, 3, every=True)
    bench.sw_trigger()
    bench.run_until(lambda: bench.dut.status["done"])
    assert all(b >> 40 == 1 for b in bench.captured(3))


def test_whole_memory_when_nrows_is_zero_or_too_large():
    for nrows in (0, 100_000):
        bench = Bench()
        bench.arm(1, nrows)
        bench.sw_trigger()
        bench.run_until(lambda: bench.dut.status["done"])
        beats = bench.captured(8192)
        assert len(bench.dut.memory) == 8192
        assert count(beats[-1]) - count(beats[0]) == 4 * 8192 - 1


def test_delay_skips_exactly_two_beats_per_step():
    firsts = {}
    for delay in (0, 1, 2, 500):
        bench = Bench()
        bench.arm(0, 4, delay=delay)
        bench.sw_trigger()
        bench.run_until(lambda: bench.dut.status["done"])
        firsts[delay] = count(bench.captured(4)[0])
    assert {d: f - firsts[0] for d, f in firsts.items()} == {0: 0, 1: 2, 2: 4, 500: 1000}


def test_gaps_in_the_stream_lose_no_beat():
    bench = Bench(valid_probability=0.6, seed=3)
    bench.arm(2, 300, delay=40)
    bench.sw_trigger()
    bench.run_until(lambda: bench.dut.status["done"])
    beats = [count(b) for b in bench.captured(300)]
    assert beats == list(range(beats[0], beats[0] + 1200))


@pytest.mark.parametrize("source,field", [(1, "ext_trigger"), (2, "dac0_status"), (3, "dac2_status"), (4, "analog_trig")])
def test_trigger_sources_are_only_honoured_when_selected(source, field):
    for selected in (0, source):
        bench = Bench()
        bench.arm(3, 8, source=selected)
        setattr(bench.dut.inp, field, 2 if field.endswith("status") else 1)
        bench.step(60)
        assert bench.dut.status["done"] == int(selected == source)
        assert bench.dut.status["armed"] == int(selected != source)


def test_capture_starts_a_fixed_number_of_beats_after_playback_starts():
    offsets = set()
    for wait in (5, 6, 23):
        bench = Bench()
        bench.arm(0, 2, source=2)
        bench.step(wait)
        at = bench.counts[0]
        bench.dut.inp.dac0_status = 2
        bench.run_until(lambda: bench.dut.status["done"])
        offsets.add(count(bench.captured(2)[0]) - at)
    assert len(offsets) == 1


def test_disarm_and_rearm_overwrites_from_the_start():
    bench = Bench()
    bench.arm(0, 50)
    bench.sw_trigger()
    bench.run_until(lambda: bench.dut.status["done"])
    bench.dut.inp.ctrl &= ~CTRL_ARM
    bench.step(5)
    assert bench.dut.status == {"armed": 0, "busy": 0, "done": 0, "has_all": 1, "rows": 50}
    bench.arm(1, 10)
    assert bench.dut.status["rows"] == 0
    bench.sw_trigger()
    bench.run_until(lambda: bench.dut.status["done"])
    beats = bench.captured(11)
    assert all(b >> 40 == 1 for b in beats[:40]) and all(b >> 40 == 0 for b in beats[40:])
