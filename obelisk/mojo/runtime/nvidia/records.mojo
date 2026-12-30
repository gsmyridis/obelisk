"""Task records: when each Task of a megakernel went through its stages.

A megakernel emitted with `profile` writes one record per Task to HBM, and
`obelisk/timeline.py` turns the records of a run into a timeline. Without `profile` nothing here
is called.

    records of one SM    [ header | Task | Task | Task | ... | zeros ]
    a Task record        [ id | started | inputs_ready | ... | started_ns ]

Every SM writes only its own part, in the order in which it starts its Tasks, so no atomic
operation is needed. The roles of a Task stamp different fields of the same record. They may run
ahead of each other, so the records of an SM's consecutive Tasks can overlap in time.

**Clocks.** Stamps are values of `%clock64`, the cycle counter of the SM. Reading it is cheap,
but every SM counts from another start. `%globaltimer` is shared by all SMs, but it only advances
in steps, whose size depends on the GPU and its settings (32 ns and about 1 us are both
reported). So the header has both clocks at the first and at the last moment of the kernel, each
time read right after the timer advanced. Every Task also reads both when it starts, without waiting
for the timer. The host interpolates between these points to convert the cycles of an SM to the
shared time. One line for the whole run was not enough: during a decode step the clocks of some SMs
changed their rate, and drifted up to 11 us apart.
"""

from std.sys._assembly import inlined_assembly

# =======================================================================
# Layout, which `obelisk/timeline.py` repeats
# =======================================================================


struct HeaderField:
    """The words at the start of an SM's records."""

    comptime FIRST_CYCLES = 0
    """`%clock64` when the kernel started."""
    comptime FIRST_NS = 1
    """`%globaltimer` at the same moment."""
    comptime LAST_CYCLES = 2
    """`%clock64` when the last Task was done."""
    comptime LAST_NS = 3
    """`%globaltimer` at the same moment."""
    comptime TIMER_STEP_NS = 4
    """By how much `%globaltimer` advanced at once."""
    comptime COUNT = 5


struct RecordField:
    """The words of a Task record. All but `ID` and `STARTED_NS` are cycles, and 0 if the Task has no
    such stage."""

    comptime ID = 0
    """`family << 40 | is_merge << 32 | task`, plus `1 << 63` to tell it from an unused record."""
    comptime STARTED = 1
    comptime INPUTS_READY = 2
    """The last Event wait was over."""
    comptime FIRST_PAGE = 3
    """The pages of the first stream step had arrived."""
    comptime LAST_PAGE = 4
    """The pages of the last stream step had arrived."""
    comptime COMPUTED = 5
    """The result was in SMEM, or the partial result of a part in registers."""
    comptime STORED = 6
    """The result was visible to other SMs, right before the signals."""
    comptime ENDED = 7
    """All roles were done. It can be too early, by the time that the thread that stamps it waited
    for the others. The host corrects it with the other stamps."""
    comptime EVENT_WAIT = 8
    """A duration: how long the Task waited for Events."""
    comptime PAGE_WAIT = 9
    """A duration: how long the consumer waited for pages after those of the first step."""
    comptime STARTED_NS = 10
    """`%globaltimer` at `STARTED`, up to one step of the timer too low."""
    comptime COUNT = 11


# =======================================================================
# On the GPU
# =======================================================================


@inline(.always)
def _cycles() -> UInt64:
    # The side effect keeps the compiler from merging two reads or moving one.
    return inlined_assembly[
        "mov.u64 $0, %clock64;", UInt64, constraints="=l", has_side_effect=True
    ]()


@inline(.always)
def _global_ns() -> UInt64:
    return inlined_assembly[
        "mov.u64 $0, %globaltimer;", UInt64, constraints="=l", has_side_effect=True
    ]()


@inline(.always)
def _next_global_ns(now: UInt64) -> UInt64:
    """Spins until `%globaltimer` is no longer `now`, and returns its new value."""
    var next = now
    while next == now:
        next = _global_ns()
    return next


struct WaitTimer[counts_first: Bool](TrivialRegisterPassable):
    """Adds up the waits of one thread.

    Every wait counts the time of reading the clock, also one that is over at once.

    Parameters:
        counts_first: Whether `total` contains the first wait.
    """

    var began: UInt64
    var first_end: UInt64
    """When the first wait was over, or 0 before that."""
    var last_end: UInt64
    var total: UInt64

    @inline(.always)
    def __init__(out self):
        self.began = 0
        self.first_end = 0
        self.last_end = 0
        self.total = 0

    @inline(.always)
    def begin(mut self):
        """Call right before a wait."""
        self.began = _cycles()

    @inline(.always)
    def end(mut self):
        """Call right after the wait."""
        self.last_end = _cycles()
        if self.first_end == 0:
            self.first_end = self.last_end
            comptime if not Self.counts_first:
                return
        self.total += self.last_end - self.began


struct TaskRecorder(TrivialRegisterPassable):
    """Writes the Task records of one SM.

    Every thread has a copy, and the copies must be at the same record when a Task family starts.
    In a family whose threads meet after each Task, all of them call `start_task` and `end_task`. In
    a family whose roles run ahead, each role moves a copy of its own with `advance`, and afterwards
    all threads `advance` by the number of Tasks. Stamps come from one thread of the role that
    knows the time.
    """

    var words: MutPointer[UInt64, MutUntrackedOrigin]
    """The records of this SM."""
    var record: Int
    """Where the current record starts in `words`."""
    var family: Int
    """The position of the running Task family in the megakernel."""

    @inline(.always)
    def __init__(
        out self,
        records: MutPointer[UInt64, MutUntrackedOrigin],
        sm_id: Int,
        words_per_sm: Int,
    ):
        """The recorder of SM `sm_id`, at its first record."""
        self.words = records.unsafe_offset(sm_id * words_per_sm)
        self.record = HeaderField.COUNT
        self.family = 0

    @inline(.always)
    def start_kernel(self, tid: Int):
        """Reads both clocks before the first Task. It takes up to two steps of the timer."""
        if tid == 0:
            var first = _next_global_ns(_global_ns())
            var second = _next_global_ns(first)
            self.words[unsafe_offset=HeaderField.FIRST_CYCLES] = _cycles()
            self.words[unsafe_offset=HeaderField.FIRST_NS] = second
            self.words[unsafe_offset=HeaderField.TIMER_STEP_NS] = second - first

    @inline(.always)
    def end_kernel(self, tid: Int):
        """Reads both clocks after the last Task."""
        if tid == 0:
            var now = _next_global_ns(_global_ns())
            self.words[unsafe_offset=HeaderField.LAST_CYCLES] = _cycles()
            self.words[unsafe_offset=HeaderField.LAST_NS] = now

    @inline(.always)
    def start_task[is_merge: Bool = False](self, task: Int, tid: Int):
        """Opens the record of `task`, a number within the family."""
        if tid == 0:
            var id = (UInt64(1) << 63) | (UInt64(self.family) << 40) | UInt64(task)
            comptime if is_merge:
                id |= UInt64(1) << 32
            self._write(RecordField.ID, id)
            self.stamp[RecordField.STARTED]()
            self._write(RecordField.STARTED_NS, _global_ns())

    @inline(.always)
    def end_task(mut self, tid: Int):
        """Closes the record. Call after the barrier that ends the Task."""
        if tid == 0:
            self.stamp[RecordField.ENDED]()
        self.record += RecordField.COUNT

    @inline(.always)
    def advance(mut self, count: Int = 1):
        """Moves forward by `count` Task records without stamping."""
        self.record += count * RecordField.COUNT

    @inline(.always)
    def end_family(mut self):
        """Moves on to the next Task family."""
        self.family += 1

    @inline(.always)
    def stamp[field: Int](self):
        """Writes the time to a field of the record."""
        self._write(field, _cycles())

    @inline(.always)
    def event_waits(self, waits: WaitTimer[True]):
        """Writes how long the Task waited for Events."""
        self._write(RecordField.INPUTS_READY, waits.last_end)
        self._write(RecordField.EVENT_WAIT, waits.total)

    @inline(.always)
    def page_waits(self, waits: WaitTimer[False]):
        """Writes how long the consumer waited for pages."""
        self._write(RecordField.FIRST_PAGE, waits.first_end)
        self._write(RecordField.LAST_PAGE, waits.last_end)
        self._write(RecordField.PAGE_WAIT, waits.total)

    @inline(.always)
    def _write(self, field: Int, value: UInt64):
        self.words[unsafe_offset=self.record + field] = value


# =======================================================================
# On the host
# =======================================================================


def record_words(tasks_per_sm: Int) -> Int:
    """The size of one SM's records, in words of 8 bytes, if it runs at most `tasks_per_sm`
    Tasks."""
    return HeaderField.COUNT + tasks_per_sm * RecordField.COUNT
