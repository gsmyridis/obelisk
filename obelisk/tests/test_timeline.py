"""Tests of the timeline of a run, on records written by hand. They need neither Mojo nor a GPU."""

from __future__ import annotations

import gzip
import json
import re
import tempfile
import unittest
from enum import IntEnum
from pathlib import Path

import numpy as np

from obelisk.artifact import RUNTIME_DIR, TaskFamilySpec
from obelisk.timeline import Activity, HeaderField, RecordField, Timeline

FAMILIES = (
    TaskFamilySpec("task_0", "gemm", 0, 800),
    TaskFamilySpec("task_1", "gemm", 1, None),
    TaskFamilySpec("task_2", "attention", 2, 0),
)
START_NS = 1_800_000_000_000_000_000  # A float64 cannot hold this to the nanosecond.


def run(cycles_per_ns: tuple[int, int] = (1, 2)) -> Timeline:
    """Two SMs, whose clocks differ in rate and start. SM 1 starts 10 ns later. In ns:

    SM 0   task_0            | task_1: parts, then their merge | task_2
    SM 1   (none) ...................... task_1: part          | (none)
    """
    stages = {
        # id, started, inputs, first page, last page, computed, stored, ended, waits
        0: [
            ((0, 0, 0), 20, 0, 60, 90, 100, 130, 140, 0, 10),
            # Its second row of tiles of A is ready at 200, after the first page.
            ((1, 0, 0), 150, 200, 180, 210, 220, 230, 240, 40, 25),
            ((1, 1, 0), 240, 400, 0, 0, 0, 420, 430, 160, 0),
            ((2, 0, 0), 430, 440, 0, 0, 0, 0, 500, 10, 0),
        ],
        1: [((1, 0, 1), 30, 150, 170, 300, 310, 380, 390, 120, 0)],
    }
    words = np.zeros((2, HeaderField.COUNT + 5 * RecordField.COUNT), np.uint64)
    for sm, (begin, end) in enumerate(((0, 510), (10, 400))):
        rate, first_cycles = cycles_per_ns[sm], 10**15 * (sm + 1)
        words[sm, : HeaderField.COUNT] = [
            first_cycles,
            START_NS + begin,
            first_cycles + (end - begin) * rate,
            START_NS + end,
            32,
        ]
        for i, ((family, is_merge, task), *stamps, event, page) in enumerate(
            stages[sm]
        ):
            at = HeaderField.COUNT + i * RecordField.COUNT
            words[sm, at : at + RecordField.COUNT] = [
                (1 << 63) | (family << 40) | (is_merge << 32) | task,
                *(s and first_cycles + (s - begin) * rate for s in stamps),
                event * rate,
                page * rate,
            ]
    return Timeline.from_words(words, FAMILIES)


class TimelineTests(unittest.TestCase):
    def test_reads_the_layout_that_the_runtime_writes(self) -> None:
        """Catches a field added or moved on one side only: every time would be another one."""
        source = (RUNTIME_DIR / "runtime/hopper/records.mojo").read_text("utf-8")
        for fields in (HeaderField, RecordField):
            assert issubclass(fields, IntEnum)
            struct = source.split(f"struct {fields.__name__}:")[1].split("\nstruct ")[0]
            struct = struct.split("# ====")[0]
            written = re.findall(r"comptime (\w+) = (\d+)", struct)
            self.assertEqual(
                {name: int(value) for name, value in written},
                {field.name: field.value for field in fields},
            )

    def test_attributes_all_time_of_all_sms(self) -> None:
        """Catches time that is counted twice or not at all, and a wait blamed on the wrong
        thing: on the tasks of other SMs, on HBM, or on there being no task."""
        timeline = run()
        activities = timeline.activities()
        expected = {
            #                     task_0, task_1 part, its merge, task_2, part on SM 1
            Activity.LAUNCH: [20, 0, 0, 0, 30],
            Activity.SWITCH: [0, 10, 0, 0, 0],
            Activity.INPUT: [0, 30 + 20, 160, 10, 0],
            Activity.NO_TASK: [0, 0, 0, 0, 120],
            Activity.FIRST_LOAD: [40, 0, 0, 0, 20],
            Activity.PAGES: [10, 5, 0, 0, 0],
            Activity.COMPUTE: [30, 15, 30, 60, 140],
            Activity.STORE: [40, 20, 0, 0, 80],
        }
        for activity, times in expected.items():
            with self.subTest(activity):
                np.testing.assert_allclose(activities[activity], times, atol=1e-6)
        # After their last tasks, 10 ns on SM 0 and 120 ns on SM 1.
        self.assertAlmostEqual(timeline.idle_tail(), 130)
        total = sum(time.sum() for time in activities.values()) + timeline.idle_tail()
        self.assertAlmostEqual(total, 2 * timeline.duration)

    def test_a_task_lasts_until_its_last_stage(self) -> None:
        """Catches trusting the stamps next to a barrier, which came too early on an H100: tasks
        ended before their result was computed."""
        words = run().words.copy()
        first = words[0, HeaderField.COUNT :]
        cycles = words[0, HeaderField.FIRST_CYCLES]
        first[RecordField.ENDED] = cycles + 70
        first[RecordField.COUNT + RecordField.STARTED] = cycles + 75
        timeline = Timeline.from_words(words, FAMILIES)
        # The result was visible at 130.
        self.assertAlmostEqual(timeline.at(RecordField.ENDED)[0], 130)
        self.assertAlmostEqual(timeline.at(RecordField.STARTED)[1], 130)

    def test_estimates_the_bandwidth(self) -> None:
        """Catches bytes that are lost, and time without any load that is overlooked."""
        times, rate, loading = run().weight_bandwidth()
        lengths = np.diff(times)
        self.assertAlmostEqual((rate[:-1] * lengths).sum() / 1e9, 800)
        # task_0 loads from 20 to 90. The parts of task_1 load from 150 to 300 and from 180 to
        # 210, at a speed that is not known because the size of its weights is not.
        self.assertAlmostEqual(lengths[loading[:-1] == 0].sum(), 510 - 70 - 150)

    def test_sees_clocks_that_are_not_aligned(self) -> None:
        """Catches the check of the clocks passing whatever they say."""
        self.assertEqual(run().clock_error(), 0)
        timeline = run()
        timeline.times[timeline.sm == 1, RecordField.STORED] += 50
        self.assertAlmostEqual(timeline.clock_error(), 30)

    def test_rejects_a_run_that_did_not_finish(self) -> None:
        """Catches a timeline of zeros, read before the first run."""
        with self.assertRaisesRegex(ValueError, "finished"):
            Timeline.from_words(np.zeros((2, 15), np.uint64), FAMILIES)

    def test_save_and_trace(self) -> None:
        """Catches records or families that get lost in the file, and stages that Perfetto
        would drop because they reach beyond their task."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "step.npz"
            run().save(path)
            timeline = Timeline.load(path)
            self.assertEqual(timeline.summary(1e9), run().summary(1e9))
            trace_path = Path(directory) / "step.json.gz"
            timeline.write_trace(trace_path)
            with gzip.open(trace_path, "rt") as file:
                events = json.load(file)["traceEvents"]
        slices = [event for event in events if event["ph"] == "X"]
        tasks = [event for event in slices if "args" in event]
        self.assertEqual(len(tasks), 5)
        for stage in slices:
            begin, end = stage["ts"], stage["ts"] + stage["dur"]
            self.assertTrue(
                any(
                    task["tid"] == stage["tid"]
                    and task["ts"] - 1e-6 <= begin
                    and end <= task["ts"] + task["dur"] + 1e-6
                    for task in tasks
                ),
                stage,
            )


if __name__ == "__main__":
    unittest.main()
