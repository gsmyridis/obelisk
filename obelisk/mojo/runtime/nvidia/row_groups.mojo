"""Which rows of a product read the same matrix, for kernels that compute those together.

Each row chooses a matrix at run time, such as the weights of an expert. If the kernel took the rows
one by one, it would read a matrix once for every row that chose it. Instead every SM sorts the rows
into *groups* with the same matrix, and by the same rule, so that all SMs agree without exchanging
anything:

```text
row        0   1   2   3   4   5   6
matrix     9   4   9   7   4   9   9
```

A row joins the last group with its matrix, or starts a new one if there is none or it is full. With at
most 3 rows in a group:

```text
group 0: rows 0 2 5      group 1: rows 1 4      group 2: row 3      group 3: row 6
```

A row finds the first row of its group in one pass over the matrices. Which rows are the first of a
group is written as one bit per row, so that counting the groups before a row takes few instructions.
All SMs wait while this happens, between two Tasks of every layer.
"""

from std.bit import count_trailing_zeros, pop_count
from std.math import ceildiv
from std.memory import bitcast
from std.utils.static_tuple import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier


struct RowGroups[num_rows: Int, max_rows: Int, space: AddressSpace = AddressSpace.shared](
    TrivialRegisterPassable
):
    """The groups of `num_rows` rows, with at most `max_rows` each, in memory that the threads of a
    CTA share."""

    comptime num_masks = ceildiv(Self.num_rows, WARP_SIZE)
    comptime num_words = Self.num_rows * (1 + Self.max_rows) + Self.num_masks
    """The size of `words`."""

    var words: MutPointer[Int32, MutUntrackedOrigin, address_space=Self.space]
    """The matrix of every row, then the rows of every group, then a mask for every 32 rows, whose bits
    say which of them are the first of a group."""

    @inline(.always)
    def __init__(out self, words: MutPointer[Int32, _, address_space=Self.space]):
        """Groups in `words`, which must outlive them. They are not built yet."""
        self.words = words.unsafe_origin_cast[MutUntrackedOrigin]()

    # -------------------------------------------------------------------
    # Building them
    # -------------------------------------------------------------------

    @inline(.always)
    def build[num_threads: Int](self, tid: Int):
        """Sorts the rows into groups. All `num_threads` threads of the CTA call this after `set_matrix`
        was called for every row, and may read the groups when it returns."""
        comptime assert Self.num_rows <= num_threads and num_threads % WARP_SIZE == 0
        barrier()
        var has_row = tid < Self.num_rows
        var first = 0
        var position = 0
        if has_row:
            first, position = self.find_group(tid)
        if tid < Self.num_masks * WARP_SIZE:
            var first_rows = warp.vote[.uint32](has_row and position == 0)
            self.set_first_rows(tid // WARP_SIZE, first_rows)
        for member in range(tid, Self.num_rows * Self.max_rows, num_threads):
            self.clear(member)
        barrier()
        if has_row:
            self.place(tid, first, position)
        barrier()

    @inline(.always)
    def set_matrix(self, row: Int, matrix: Int):
        """Says that `row` reads `matrix`."""
        self.words[unsafe_offset=row] = Int32(matrix)

    @inline(.always)
    def clear(self, member: Int):
        """Empties a place for a row, of which every group has `max_rows`."""
        self.words[unsafe_offset=Self.num_rows + member] = -1

    @inline(.always)
    def set_first_rows(self, mask: Int, rows: UInt32):
        """Says which of the 32 rows from `mask * 32` on are the first of a group."""
        self.words[unsafe_offset=Self.num_rows * (1 + Self.max_rows) + mask] = bitcast[.int32](rows)

    @inline(.always)
    def find_group(self, row: Int) -> Tuple[Int, Int]:
        """Returns the first row of the group of `row`, and the position of `row` in the group. The
        matrices of all rows must be set."""
        var matrix = self.matrix(row)
        # A bit for each row before this one, if it has the same matrix. The comparisons do not depend
        # on each other, so a thread does not wait for one before the next.
        var same = StaticTuple[UInt32, Self.num_masks](fill=0)
        var earlier = 0
        comptime for mask in range(Self.num_masks):
            comptime first = mask * WARP_SIZE
            if first < row:
                comptime for i in range(min(WARP_SIZE, Self.num_rows - first)):
                    var is_same = self.matrix(first + i) == matrix and first + i < row
                    same[mask] |= UInt32(is_same) << UInt32(i)
                earlier += Int(pop_count(same[mask]))
        var position = Int(UInt(earlier) % UInt(Self.max_rows))
        if position == 0:
            return (row, 0)
        # The rows of earlier groups come first.
        var skipped = earlier - position
        comptime for mask in range(Self.num_masks):
            var count = Int(pop_count(same[mask]))
            if skipped < count:
                for _ in range(skipped):
                    same[mask] &= same[mask] - 1
                return (mask * WARP_SIZE + Int(count_trailing_zeros(same[mask])), position)
            skipped -= count
        return (row, position)

    @inline(.always)
    def place(self, row: Int, first: Int, position: Int):
        """Writes `row` to its group, once the first rows of all groups are known and the places are
        clear. `first` and `position` are what `find_group` returned."""
        var last_mask = first // WARP_SIZE
        var before = (UInt32(1) << UInt32(first % WARP_SIZE)) - 1
        var group = pop_count(self._first_rows(last_mask) & before)
        for mask in range(last_mask):
            group += pop_count(self._first_rows(mask))
        var member = Int(group) * Self.max_rows + position
        self.words[unsafe_offset=Self.num_rows + member] = Int32(row)

    # -------------------------------------------------------------------
    # Reading them
    # -------------------------------------------------------------------

    @inline(.always)
    def num_groups(self) -> Int:
        """Returns how many groups there are."""
        var count: UInt32 = 0
        comptime for mask in range(Self.num_masks):
            count += pop_count(self._first_rows(mask))
        return Int(count)

    @inline(.always)
    def num_members(self, group: Int) -> Int:
        """Returns how many rows `group` has. They have the first places."""
        var count = 0
        comptime for member in range(Self.max_rows):
            count += Int(self.row(group, member) >= 0)
        return count

    @inline(.always)
    def row(self, group: Int, member: Int) -> Int:
        """Returns the row at place `member` of `group`, or -1."""
        return Int(self.words[unsafe_offset=Self.num_rows + group * Self.max_rows + member])

    @inline(.always)
    def matrix(self, row: Int) -> Int:
        """Returns the matrix that `row` reads."""
        return Int(self.words[unsafe_offset=row])

    @inline(.always)
    def _first_rows(self, mask: Int) -> UInt32:
        return bitcast[.uint32](
            self.words[unsafe_offset=Self.num_rows * (1 + Self.max_rows) + mask]
        )


struct PageCursor[num_steps: Int, stride: Int](TrivialRegisterPassable):
    """Goes through the pages that one of `stride` warpgroups has of a sequence of tiles.

    Every tile has `num_steps` pages. The warpgroups take them in turns, and swap turns from one tile
    to the next, so that over two tiles all have the same number."""

    var tile: Int
    var step: Int
    """Which page of the tile."""
    var warpgroup: Int

    @inline(.always)
    def __init__(out self, tile: Int, warpgroup: Int):
        """At the first page that `warpgroup` has of `tile`."""
        self.tile = tile
        self.warpgroup = warpgroup
        self.step = Int(UInt(tile + warpgroup) % UInt(Self.stride))

    @inline(.always)
    def advance(mut self):
        """Moves to the next page of the warpgroup, which may belong to the next tile."""
        self.step += Self.stride
        if self.step >= Self.num_steps:
            self = Self(self.tile + 1, self.warpgroup)
