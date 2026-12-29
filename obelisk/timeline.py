"""Where the time of a megakernel goes: a timeline of one run, with a row per SM.

A graph emitted with ``profile=True`` records when each of its tasks went through its stages::

    model = session.init(session.compile(graph.emit_mojo(profile=True)), weights_registry=weights)
    model.execute(x)
    timeline = model.timeline()
    timeline.save("step.npz")
    timeline.write_trace("step.json.gz")  # open it in https://ui.perfetto.dev
    print(timeline.summary(peak_bandwidth=3.35e12))

A saved timeline is analysed on any machine, with::

    python -m obelisk.timeline step.npz --peak-bandwidth 3.35e12 --trace step.json.gz

An idle SM costs nothing as long as the others keep HBM busy, because a decode step cannot be
faster than reading its weights once. So the summary has both: what the SMs waited for, and for
how long no SM was loading weights.

This module does not need the compiler or a GPU.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from .artifact import TaskFamilySpec

__all__ = ["Activity", "HeaderField", "RecordField", "Timeline"]


# =======================================================================
# What the megakernel writes. `runtime/nvidia/records.mojo` defines it.
# =======================================================================


class HeaderField(IntEnum):
    """The words at the start of an SM's records."""

    FIRST_CYCLES = 0
    FIRST_NS = 1
    LAST_CYCLES = 2
    LAST_NS = 3
    TIMER_STEP_NS = 4
    COUNT = 5


class RecordField(IntEnum):
    """The words of a task record."""

    ID = 0
    STARTED = 1
    INPUTS_READY = 2
    FIRST_PAGE = 3
    LAST_PAGE = 4
    COMPUTED = 5
    STORED = 6
    ENDED = 7
    EVENT_WAIT = 8
    PAGE_WAIT = 9
    STARTED_NS = 10
    COUNT = 11


_STAMPS = slice(RecordField.STARTED, RecordField.ENDED + 1)
_DURATIONS = slice(RecordField.EVENT_WAIT, RecordField.PAGE_WAIT + 1)

_ANCHOR_STEPS = 50
"""The fewest steps of the shared timer between two points at which the clock of an SM is aligned.

A reading of the timer is up to one step old, so the rate of the clock between two points is off by
up to one part in this number. More steps make rates more exact and follow changes less closely."""


def _shared_ns(
    header: np.ndarray, records: np.ndarray, cycles: np.ndarray
) -> np.ndarray:
    """Converts cycles of one SM since its start to nanoseconds since its start.

    Args:
        header: The first words of the SM, as signed integers.
        records: Its task records, in the order in which they started, as signed integers.
        cycles: What to convert.
    """
    step = header[HeaderField.TIMER_STEP_NS]
    points = records[:, [RecordField.STARTED, RecordField.STARTED_NS]] - header[:2]
    # A reading is half a step too low on average.
    points[:, 1] += step // 2
    last = header[2:4] - header[:2]
    anchors = [np.zeros(2, np.int64)]
    for point in points:
        far_enough = point[1] - anchors[-1][1] >= _ANCHOR_STEPS * step
        if far_enough and last[1] - point[1] >= _ANCHOR_STEPS * step:
            anchors.append(point)
    known_cycles, known_ns = np.array([*anchors, last]).T
    return np.interp(cycles, known_cycles, known_ns)


def _overlaps_previous(
    sm: np.ndarray,
    family: np.ndarray,
    is_merge: np.ndarray,
    families: Sequence[TaskFamilySpec],
) -> np.ndarray:
    """Whether each task may start before the previous one of its SM is done.

    That holds within a matrix product that is not split, whose roles go through all tiles of the
    SM without waiting for each other. Everywhere else there is a barrier between two tasks.
    """
    may_overlap = np.array([spec.kind == "gemm" for spec in families], bool)
    may_overlap[np.unique(family[is_merge])] = False
    overlaps = may_overlap[family]
    overlaps[:1] = False
    overlaps[1:] &= (sm[1:] == sm[:-1]) & (family[1:] == family[:-1])
    return overlaps


# =======================================================================
# Timeline
# =======================================================================


class Activity(StrEnum):
    """What an SM does with its time. Every nanosecond of every SM is exactly one of these."""

    COMPUTE = "compute"
    """The consumer had what it needed. In tasks that do not stream pages (attention, gather,
    argmax and merges), everything after the wait for their input, so also their loads."""

    INPUT = "waiting for input"
    """A task waited for tasks of other SMs."""

    NO_TASK = "no task"
    """The kernel that ran had no task for this SM, or none was left."""

    FIRST_LOAD = "first load"
    """The input was ready, but the first pages of the task were still on their way from HBM.
    The pipeline runs empty between two tasks, and this is the time to fill it again."""

    PAGES = "waiting for pages"
    """The consumer waited for a later page, so HBM did not keep up with it."""

    STORE = "store"
    """The result was computed but not yet visible to other SMs, and the SM had not started its
    next task. A store that runs behind the next task costs the SM nothing."""

    SWITCH = "switch"
    """From the end of one task to the start of the next, if they do not overlap."""

    LAUNCH = "launch"
    """Before the first task of the SM: SMs do not start at the same moment, and each reads the
    clocks."""


@dataclass(frozen=True)
class Timeline:
    """One run of a megakernel. Times are in nanoseconds since its first SM started."""

    words: np.ndarray
    """What the megakernel wrote, ``uint64 [SMs, words]``."""

    families: tuple[TaskFamilySpec, ...]
    """The task families, in the order in which each SM runs them."""

    sm: np.ndarray
    """The SM of each task. Those of one SM are adjacent, and in the order in which they ran."""

    family: np.ndarray
    """The index of each task's family."""

    is_merge: np.ndarray
    """Whether it adds up the parts of a tile, which other tasks computed."""

    task: np.ndarray
    """Its number within the parts or merges of the family."""

    times: np.ndarray
    """``float64 [tasks, RecordField.COUNT]``, where a stage that a task lacks is NaN.
    ``EVENT_WAIT`` and ``PAGE_WAIT`` are durations."""

    starts: np.ndarray
    """When each SM started."""

    ends: np.ndarray
    """When each SM was done."""

    @classmethod
    def from_words(
        cls, words: np.ndarray, families: Sequence[TaskFamilySpec]
    ) -> Timeline:
        """Decodes what a megakernel wrote.

        Args:
            words: The records of every SM, ``uint64 [SMs, words]``.
            families: The task families of the megakernel, in order.

        Returns:
            The timeline.

        Raises:
            ValueError: If the megakernel did not run to its end.
        """
        header = words[:, : HeaderField.COUNT].astype(np.int64)
        records = words[:, HeaderField.COUNT :].reshape(
            len(words), -1, RecordField.COUNT
        )
        cycles = (
            header[:, HeaderField.LAST_CYCLES] - header[:, HeaderField.FIRST_CYCLES]
        )
        nanoseconds = header[:, HeaderField.LAST_NS] - header[:, HeaderField.FIRST_NS]
        if (cycles <= 0).any() or (nanoseconds <= 0).any():
            raise ValueError("the records are not those of a finished run")
        # Subtracted as integers: a float64 cannot hold the clocks exactly.
        first_ns = header[:, HeaderField.FIRST_NS]
        starts = (first_ns - first_ns.min()).astype(np.float64)
        ns_per_cycle = nanoseconds / cycles

        sm, slot = np.nonzero(records[:, :, RecordField.ID])
        used = records[sm, slot]
        ids = used[:, RecordField.ID]
        times = np.full(used.shape, np.nan)
        since_start = used[:, _STAMPS].astype(np.int64) - header[sm, None, 0]
        for i in range(len(words)):
            mine = sm == i
            times[mine, _STAMPS] = starts[i] + _shared_ns(
                header[i], used[mine].astype(np.int64), since_start[mine]
            )
        times[:, _STAMPS][used[:, _STAMPS] == 0] = np.nan
        times[:, _DURATIONS] = used[:, _DURATIONS] * ns_per_cycle[sm, None]
        # Thread 0 stamps the end of a task right after a barrier. On an H100 that stamp was up to
        # 4 us earlier than those of other roles from before the barrier, as if thread 0 had read
        # the clock when it got there itself. The barrier comes first in the machine code, and why
        # it does not hold back the clock is not known. What does hold is that a task lasts until
        # its last stage, and that after a barrier the SM starts the next one later than that.
        ended = np.nanmax(times[:, _STAMPS], axis=1)
        times[:, RecordField.ENDED] = ended
        family = ((ids >> np.uint64(40)) & np.uint64(0x3FFFFF)).astype(np.int64)
        is_merge = ((ids >> np.uint64(32)) & np.uint64(1)).astype(bool)
        after_barrier = ~_overlaps_previous(sm, family, is_merge, families)
        after_barrier[:1] = False
        after_barrier[1:] &= sm[1:] == sm[:-1]
        follows = np.flatnonzero(after_barrier)
        started = times[:, RecordField.STARTED]
        started[follows] = np.maximum(started[follows], ended[follows - 1])
        return cls(
            words=words,
            families=tuple(families),
            sm=sm,
            family=family,
            is_merge=is_merge,
            task=(ids & np.uint64(0xFFFFFFFF)).astype(np.int64),
            times=times,
            starts=starts,
            ends=starts + nanoseconds,
        )

    def save(self, path: str | Path) -> None:
        """Writes the timeline to an ``.npz`` file, for :meth:`load`."""
        families = json.dumps([asdict(family) for family in self.families])
        with Path(path).open("wb") as file:
            np.savez_compressed(file, words=self.words, families=np.array(families))

    @classmethod
    def load(cls, path: str | Path) -> Timeline:
        """Reads what :meth:`save` wrote."""
        with np.load(path) as saved:
            families = json.loads(str(saved["families"]))
            return cls.from_words(
                saved["words"], [TaskFamilySpec(**family) for family in families]
            )

    @property
    def num_sms(self) -> int:
        """The number of SMs."""
        return len(self.starts)

    @property
    def duration(self) -> float:
        """From the start of the first SM to the end of the last one."""
        return float(self.ends.max())

    def at(self, field: RecordField) -> np.ndarray:
        """Returns one column of :attr:`times`."""
        return self.times[:, field]

    # -------------------------------------------------------------------
    # What the SMs did
    # -------------------------------------------------------------------

    def turns(self) -> tuple[np.ndarray, np.ndarray]:
        """Divides the time of each SM among its tasks, so that no two have the same moment.

        The tiles of a matrix product overlap on their SM: while the consumer finishes one, the
        loader fetches pages of the next, and the storer writes the last. The consumer is what
        an SM must keep busy, so the turn of a task follows it. It begins when the task has
        started and the consumer is done with the one before. It ends when the result is computed
        and the next task has started, or else when the result is stored.

        Returns:
            When the turn of each task begins, and when it ends.
        """
        started, ended = self.at(RecordField.STARTED), self.at(RecordField.ENDED)
        computed = self.at(RecordField.COMPUTED)
        next_started = np.append(started[1:], np.inf)
        next_started[np.append(self.sm[1:] != self.sm[:-1], True)] = np.inf
        # Without a stamp of the consumer, the whole task is its work.
        computed = np.where(np.isnan(computed), ended, computed)
        until = np.minimum(ended, np.maximum(computed, next_started))
        previous = np.where(self._is_first(), -np.inf, np.roll(until, 1))
        return np.maximum(started, previous), until

    def _is_first(self) -> np.ndarray:
        """Whether each task is the first of its SM."""
        return np.diff(self.sm, prepend=-1) != 0

    def activities(self) -> dict[Activity, np.ndarray]:
        """Returns the time of each task by what its SM did, within the task's turn.

        The time before a turn counts as part of it. What is left of the run after the last
        task of each SM is not included, see :meth:`idle_tail`.
        """
        started, ended = self.turns()
        inputs_ready = self.at(RecordField.INPUTS_READY)
        first_page = self.at(RecordField.FIRST_PAGE)
        computed = self.at(RecordField.COMPUTED)
        streams = ~np.isnan(first_page)

        # Without pages, whatever follows the wait for input is work.
        work_from = np.where(streams, first_page, np.fmax(started, inputs_ready))
        work_to = np.where(np.isnan(computed), ended, computed)
        # A row of tiles of A can become ready only after the first page was there.
        waited_until = np.fmin(np.fmax(started, inputs_ready), work_from)
        page_wait = np.where(streams, self.at(RecordField.PAGE_WAIT), 0.0)
        # The consumer sees a late page, not why it is late. As long as Events were still
        # outstanding, blame those.
        late_input = np.fmax(inputs_ready - work_from, 0.0)
        late_input = np.where(np.isnan(late_input), 0.0, late_input)
        late_input = np.minimum(
            np.minimum(page_wait, late_input), self.at(RecordField.EVENT_WAIT)
        )
        input_wait = waited_until - started + late_input

        is_first = self._is_first()
        before = started - np.where(is_first, 0.0, np.roll(ended, 1))
        phase = self._phases()
        skipped = (phase - np.where(is_first, -1, np.roll(phase, 1))) > 1
        zero = np.zeros_like(started)
        return {
            Activity.COMPUTE: work_to - work_from - page_wait,
            Activity.INPUT: np.where(skipped, zero, input_wait),
            Activity.NO_TASK: np.where(skipped, input_wait, zero),
            Activity.FIRST_LOAD: work_from - waited_until,
            Activity.PAGES: page_wait - late_input,
            Activity.STORE: ended - work_to,
            Activity.SWITCH: np.where(is_first, zero, before),
            Activity.LAUNCH: np.where(is_first, before, zero),
        }

    def _begins_work(self) -> np.ndarray:
        """When each task had what it needs to load its first page, or to start computing."""
        ready = np.fmax(self.at(RecordField.STARTED), self.at(RecordField.INPUTS_READY))
        # Later rows of tiles of A may become ready after the first page has arrived.
        return np.fmin(ready, self.at(RecordField.FIRST_PAGE))

    def span(self, family: int) -> float:
        """The time from when the first task of a family could begin until its last one ended.

        An SM that has no task in the families before this one arrives early and waits, which is
        not part of the span.
        """
        of_family = self.family == family
        begin = self._begins_work()[of_family].min()
        return float(self.at(RecordField.ENDED)[of_family].max() - begin)

    def idle_tail(self) -> float:
        """The time of all SMs after their last task, added up."""
        last = np.zeros(self.num_sms)
        np.maximum.at(last, self.sm, self.at(RecordField.ENDED))
        return float((self.duration - last).sum())

    def _phases(self) -> np.ndarray:
        """Numbers what each SM goes through in order: the families, and in a split one first the
        parts and then the merges."""
        return np.unique(self.family * 2 + self.is_merge, return_inverse=True)[1]

    # -------------------------------------------------------------------
    # What HBM did
    # -------------------------------------------------------------------

    def weight_bandwidth(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimates how fast weights were loaded.

        The megakernel does not record single loads. This spreads the bytes of a family evenly
        over its tasks, and those of a task over the time from its input being ready to its last
        page. KV caches and activations are left out.

        Returns:
            Times, the bytes per second from each of them until the next, and how many tasks
            load meanwhile. A family whose size is symbolic only counts in the last.
        """
        streams = ~np.isnan(self.at(RecordField.LAST_PAGE))
        tasks = np.bincount(self.family[streams], minlength=len(self.families))
        weight_bytes = np.array([f.weight_bytes or 0 for f in self.families], float)
        size = (weight_bytes / np.maximum(tasks, 1))[self.family][streams]
        first = self._begins_work()[streams]
        last = self.at(RecordField.LAST_PAGE)[streams]
        rate = size / np.maximum(last - first, 1.0) * 1e9
        times, index = np.unique(
            np.concatenate([[0.0, self.duration], first, last]), return_inverse=True
        )
        loads = np.zeros(len(times), int)
        change = np.zeros(len(times))
        np.add.at(loads, index[2:], np.repeat([1, -1], len(first)))
        np.add.at(change, index[2:], np.concatenate([rate, -rate]))
        # Adding and subtracting leaves rounding errors where nothing is loaded.
        loading = np.cumsum(loads)
        return times, np.where(loading > 0, np.cumsum(change), 0.0), loading

    def clock_error(self) -> float:
        """The most by which a merge seems to start before one of its parts was done.

        That cannot happen, so it is a lower bound for how far the clocks of two SMs are apart
        after they were aligned. It is 0 if the order of all of them is right.
        """
        worst = 0.0
        for family in np.unique(self.family[self.is_merge]):
            of_family = self.family == family
            merges, parts = of_family & self.is_merge, of_family & ~self.is_merge
            ready = np.empty(np.count_nonzero(merges))
            ready[self.task[merges]] = self.at(RecordField.INPUTS_READY)[merges]
            tile = self.task[parts] % len(ready)
            early = self.at(RecordField.STORED)[parts] - ready[tile]
            worst = max(worst, float(early.max()))
        return worst

    # -------------------------------------------------------------------
    # Output
    # -------------------------------------------------------------------

    def summary(self, peak_bandwidth: float | None = None) -> str:
        """Says where the time went.

        Args:
            peak_bandwidth: What HBM can deliver, in bytes per second, to compare with.

        Returns:
            Lines of text.
        """
        activities = self.activities()
        totals = {activity: float(time.sum()) for activity, time in activities.items()}
        totals[Activity.NO_TASK] += self.idle_tail()
        all_sms = self.duration * self.num_sms
        times, _, loading = self.weight_bandwidth()
        weight_bytes = sum(family.weight_bytes or 0 for family in self.families)

        lines = [
            f"{self.duration / 1e3:.1f} us on {self.num_sms} SMs, "
            f"{len(self.sm)} tasks of {len(self.families)} families",
            f"weights: {weight_bytes / 1e6:.1f} MB, on average "
            f"{weight_bytes / self.duration:.0f} GB/s",
        ]
        if peak_bandwidth:
            bound = weight_bytes / peak_bandwidth * 1e9
            lines.append(
                f"bound:   {bound / 1e3:.1f} us to read them at {peak_bandwidth / 1e9:.0f} "
                f"GB/s, {bound / self.duration:.0%} of the run"
            )
        idle = float(np.diff(times)[loading[:-1] == 0].sum())
        lines.append(
            f"no SM loads weights for {idle / 1e3:.1f} us, {idle / self.duration:.0%}"
        )
        lines += ["", "average SM"]
        lines += [
            f"  {activity:<18}{time / self.num_sms / 1e3:9.1f} us {time / all_sms:7.1%}"
            for activity, time in sorted(totals.items(), key=lambda item: -item[1])
        ]
        lines += ["", *self._family_table(activities)]
        timer_step, error = (
            self.words[:, HeaderField.TIMER_STEP_NS].max(),
            self.clock_error(),
        )
        lines += [
            "",
            f"clocks: the timer that aligns them advances by {timer_step} ns. "
            + (
                f"Some merge starts {error:.0f} ns before its input is ready, so times of "
                "different SMs are off by at least that"
                if error
                else "No merge starts before its input is ready, as it should be"
            ),
        ]
        return "\n".join(lines)

    def _family_table(self, activities: dict[Activity, np.ndarray]) -> Iterator[str]:
        """The families with the same code in one row, such as those of all layers."""
        shown = {
            Activity.COMPUTE: "compute",
            Activity.INPUT: "input",
            Activity.NO_TASK: "no task",
            Activity.FIRST_LOAD: "first load",
            Activity.PAGES: "pages",
            Activity.STORE: "store",
        }
        yield "per kernel: its span and SMs, and what all SMs together spent on it, in us"
        yield (
            f"  {'kernel':<22}{'span us':>9}{'SMs':>5}{'GB/s':>7}"
            + "".join(f"{heading:>12}" for heading in shown.values())
        )
        code = np.array([family.code for family in self.families])
        for first in np.unique(code):
            members = np.flatnonzero(code == first)
            span, sms = [], []
            for family in members:
                of_family = self.family == family
                if not of_family.any():
                    continue
                span.append(self.span(int(family)))
                sms.append(len(np.unique(self.sm[of_family])))
            if not span:
                continue
            spec = self.families[first]
            rate = (spec.weight_bytes or 0) / float(np.mean(span))
            mine = np.isin(self.family, members)
            name = f"{spec.name} {spec.kind} x{len(members)}"
            yield (
                f"  {name:<22}{np.mean(span) / 1e3:9.2f}{np.mean(sms):5.0f}{rate:7.0f}"
                + "".join(
                    f"{activities[activity][mine].sum() / 1e3:12.1f}"
                    for activity in shown
                )
            )

    def write_trace(self, path: str | Path) -> None:
        """Writes a gzip'd trace for https://ui.perfetto.dev, with a row per SM and the
        estimated bandwidth of the weights.

        The row of an SM shows the turns of its tasks (:meth:`turns`). A second row has the stores
        that run behind the next task."""
        trace = {"displayTimeUnit": "ns", "traceEvents": list(self._trace_events())}
        with gzip.open(path, "wt", encoding="utf-8") as file:
            json.dump(trace, file)

    def _trace_events(self) -> Iterator[dict[str, Any]]:
        # Slices of one row must contain each other or be apart, and stores behind the next task
        # are neither.
        def slice_(
            name: str, sm: int, begin: float, end: float, behind: bool = False
        ) -> dict[str, Any]:
            # The format counts in microseconds.
            return {
                "name": name,
                "ph": "X",
                "pid": 0,
                "tid": 2 * sm + behind,
                "ts": round(begin / 1e3, 4),
                "dur": round((end - begin) / 1e3, 4),
            }

        yield {"name": "process_name", "ph": "M", "pid": 0, "args": {"name": "SMs"}}
        for sm in range(self.num_sms):
            for tid, name in (
                (2 * sm, f"SM {sm:03}"),
                (2 * sm + 1, f"SM {sm:03} store"),
            ):
                args = {"name": name}
                yield {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": 0,
                    "tid": tid,
                    "args": args,
                }
        times, rates, _ = self.weight_bandwidth()
        for time, rate in zip(times, rates, strict=True):
            yield {
                "name": "weights GB/s (estimate)",
                "ph": "C",
                "pid": 0,
                "ts": round(time / 1e3, 4),
                "args": {"GB/s": round(rate / 1e9, 1)},
            }

        activities = self.activities()
        turns = zip(*self.turns(), strict=True)
        first = self._is_first()
        stored_until = 0.0
        for i, (row, (begin, end)) in enumerate(zip(self.times, turns, strict=True)):
            sm, family = int(self.sm[i]), self.families[self.family[i]]
            part = " merge" if self.is_merge[i] else ""
            args = {str(a): f"{time[i]:.0f} ns" for a, time in activities.items()}
            args["task"] = str(self.task[i])
            yield slice_(f"{family.name} {family.kind}{part}", sm, begin, end) | {
                "args": args
            }
            streams = not np.isnan(row[RecordField.FIRST_PAGE])
            waited = activities[Activity.INPUT][i] + activities[Activity.NO_TASK][i]
            ready = np.fmax(begin, row[RecordField.INPUTS_READY])
            work = row[RecordField.FIRST_PAGE] if streams else ready
            ready = min(ready, work)
            done = np.fmin(row[RecordField.COMPUTED], end)
            stages = (
                (Activity.INPUT if waited else "", begin, ready),
                (Activity.FIRST_LOAD, ready, work),
                (Activity.COMPUTE, work, done),
                (Activity.STORE, done, end),
            )
            for name, stage_begin, stage_end in stages:
                if name and stage_end > stage_begin:
                    yield slice_(name, sm, stage_begin, stage_end)
            # The storer writes one page after the other.
            behind_from = end if first[i] else max(end, stored_until)
            stored_until = row[RecordField.ENDED]
            if stored_until > behind_from:
                yield slice_(
                    f"{family.name} {Activity.STORE}",
                    sm,
                    behind_from,
                    stored_until,
                    behind=True,
                )


def main() -> None:
    """Prints the summary of a saved timeline."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("timeline", type=Path, help="what Timeline.save wrote")
    parser.add_argument(
        "--peak-bandwidth", type=float, help="of HBM, in bytes per second"
    )
    parser.add_argument("--trace", type=Path, help="write a trace for Perfetto there")
    args = parser.parse_args()
    timeline = Timeline.load(args.timeline)
    print(timeline.summary(args.peak_bandwidth))
    if args.trace:
        timeline.write_trace(args.trace)


if __name__ == "__main__":
    main()
