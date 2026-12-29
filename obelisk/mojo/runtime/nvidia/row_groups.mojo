"""Which rows of a product read the same matrix, for kernels that compute those together.

Each row chooses a matrix at run time, such as the weights of an expert. If the kernel took the rows
one by one, it would read a matrix once for every row that chose it. Instead every SM sorts the rows
into *groups* with the same matrix, and by the same rule, so that all SMs agree without exchanging
anything:

```text
row        0   1   2   3   4   5   6
matrix     9   4   9   7   4   9   9
earlier    0   0   1   0   1   2   3       how many rows before it chose the same
```

With at most 3 rows in a group, a new one starts at every row whose `earlier` is a multiple of 3:

```text
group 0: rows 0 2 5      group 1: rows 1 4      group 2: row 3      group 3: row 6
```
"""

from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier


struct RowGroups[num_rows: Int, max_rows: Int, space: AddressSpace = AddressSpace.shared](
    TrivialRegisterPassable
):
    """The groups of `num_rows` rows, with at most `max_rows` each, in memory that the threads of a
    CTA share."""

    comptime num_words = Self.num_rows * (2 + Self.max_rows)
    """The size of `words`."""

    var words: MutPointer[Int32, MutUntrackedOrigin, address_space=Self.space]
    """The matrix of every row, then its `earlier`, then the rows of every group."""

    @inline(.always)
    def __init__(out self, words: MutPointer[Int32, _, address_space=Self.space]):
        """Groups in `words`, which must outlive them. They are not built yet."""
        self.words = words.unsafe_origin_cast[MutUntrackedOrigin]()

    # -------------------------------------------------------------------
    # Building them
    # -------------------------------------------------------------------

    @inline(.always)
    def build(self, tid: Int, num_threads: Int):
        """Sorts the rows into groups. All threads of the CTA call this after `set_matrix` was called
        for every row, and may read the groups when it returns."""
        barrier()
        for row in range(tid, Self.num_rows, num_threads):
            self.count_earlier(row)
        for member in range(tid, Self.num_rows * Self.max_rows, num_threads):
            self.clear(member)
        barrier()
        for row in range(tid, Self.num_rows, num_threads):
            self.place(row)
        barrier()

    @inline(.always)
    def set_matrix(self, row: Int, matrix: Int):
        """Says that `row` reads `matrix`."""
        self.words[unsafe_offset=row] = Int32(matrix)

    @inline(.always)
    def clear(self, member: Int):
        """Empties a place for a row, of which every group has `max_rows`."""
        self.words[unsafe_offset=2 * Self.num_rows + member] = -1

    @inline(.always)
    def count_earlier(self, row: Int):
        """Writes `earlier` of `row`, once the matrices of all rows are set."""
        var matrix = self.matrix(row)
        var count: Int32 = 0
        for other in range(row):
            count += Int32(self.matrix(other) == matrix)
        self.words[unsafe_offset=Self.num_rows + row] = count

    @inline(.always)
    def place(self, row: Int):
        """Writes `row` to its group, once `earlier` of all rows is written and the places are
        clear."""
        var matrix = self.matrix(row)
        var position = Int(UInt(self._earlier(row)) % UInt(Self.max_rows))
        var first_earlier = self._earlier(row) - position
        var group = 0
        for other in range(row):
            if self._starts_group(other):
                if self.matrix(other) == matrix and self._earlier(other) == first_earlier:
                    break
                group += 1
        self.words[unsafe_offset=2 * Self.num_rows + group * Self.max_rows + position] = Int32(row)

    # -------------------------------------------------------------------
    # Reading them
    # -------------------------------------------------------------------

    @inline(.always)
    def num_groups(self) -> Int:
        """Returns how many groups there are."""
        var count = 0
        for row in range(Self.num_rows):
            count += Int(self._starts_group(row))
        return count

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
        return Int(self.words[unsafe_offset=2 * Self.num_rows + group * Self.max_rows + member])

    @inline(.always)
    def matrix(self, row: Int) -> Int:
        """Returns the matrix that `row` reads."""
        return Int(self.words[unsafe_offset=row])

    @inline(.always)
    def _earlier(self, row: Int) -> Int:
        return Int(self.words[unsafe_offset=Self.num_rows + row])

    @inline(.always)
    def _starts_group(self, row: Int) -> Bool:
        return UInt(self._earlier(row)) % UInt(Self.max_rows) == 0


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
