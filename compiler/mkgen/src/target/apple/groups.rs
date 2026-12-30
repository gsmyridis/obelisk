//! Groups the rows of a chunk by the matrix that they multiply with, for mixtures of experts.
//!
//! Each row of a mixture chooses a few experts, its slots:
//!
//! ```text
//! y[d0, d1, d2] = sum over d3 of x[d0, d3] * w[experts[d0, d1], d3, d2]
//! ```
//!
//! Two rows rarely choose the same expert in the same slot, so these are no products of matrices, and each
//! row reads its weights alone. But rows often choose the same experts. So one more kernel sorts the pairs of a
//! row and a slot by expert. In a chunk, which has many rows, it makes groups of 8 or 16 with the same one. Over
//! the places `d0` among the sorted pairs, the kernel is
//!
//! ```text
//! y[rows[d0], slots[d0], d2] = sum over d3 of x[rows[d0], d3] * w[experts[d0], d3, d2]
//! ```
//!
//! where all rows of a tile have the same weights. The few rows of a step fill no tiles, so there each group is
//! one pair.

use common::{DType, Dim};
use dialect_mkf::{
    access::{AccessEntry, AccessMap},
    axis::{AxisId, AxisSet},
};

use super::{
    emit::matrix,
    kernel::{KernelMath, Operand, Term},
    msl,
    plan::{BufferId, MetalBuffer},
};

/// How the pairs of rows and slots of a kernel can be grouped.
pub struct Grouping {
    /// The operand that says which matrix each pair multiplies with.
    pub index: usize,
    row: AxisId,
    slot: AxisId,
    /// The axis of the outputs of the weights.
    pub column: AxisId,
    pub num_rows: i64,
    pub num_slots: i64,
    pub num_matrices: i64,
}

/// The buffers that the sorted pairs are in, each with an element for every place.
#[derive(Clone, Copy)]
pub struct SortedPairs {
    pub rows: BufferId,
    pub slots: BufferId,
    /// Which matrix a pair multiplies with, or -1 in groups that are not used.
    pub matrices: BufferId,
}

/// The axis of a kernel that counts sorted pairs.
#[derive(Clone, Copy)]
pub struct GroupedAxis {
    pub axis: AxisId,
    /// Places of a group, whose pairs have the same matrix.
    pub size: i64,
    /// The operand that has [`SortedPairs::matrices`].
    pub matrices: usize,
}

impl Grouping {
    /// How `math` can be grouped, if it can and has more than one row.
    pub fn of(
        math: &KernelMath,
        buffers: &[MetalBuffer],
        is_weight: impl Fn(usize) -> bool,
    ) -> Option<Self> {
        if math.grouped.is_some() || !matrix::is_whole(math) {
            return None;
        }
        let mut weights = math.sums.iter().filter_map(|sum| match &sum.term {
            Term::Product(_, rhs) => Some(rhs),
            Term::Of(_) => None,
        });
        let grouping = |rhs| {
            let inputs = msl::inputs(rhs);
            let &[weight] = &inputs[..] else {
                return None;
            };
            let operand = &math.operands[weight];
            let entries = operand.map.entries();
            let gathered = entries
                .iter()
                .enumerate()
                .find_map(|(dim, entry)| match entry {
                    AccessEntry::Gathered { operand } => Some((dim, *operand)),
                    _ => None,
                });
            let (dim, index) = gathered.filter(|_| msl::is_identity(rhs) && is_weight(weight))?;
            let &[AccessEntry::Axis(row), AccessEntry::Axis(slot)] =
                math.operands[index].map.entries()
            else {
                return None;
            };
            let mut axes = operand.map.axis_set().iter();
            let column = axes.find(|&axis| Some(axis) != math.sum_axis)?;
            let (Dim::Static(num_rows), Dim::Static(num_slots), Dim::Static(num_matrices)) = (
                math.size(row),
                math.size(slot),
                &buffers[operand.buffer].shape[dim],
            ) else {
                return None;
            };
            Some(Self {
                index,
                row,
                slot,
                column,
                num_rows: *num_rows,
                num_slots: *num_slots,
                num_matrices: *num_matrices,
            })
        };
        let first = grouping(weights.next()?)?;
        let is_same = |rhs| grouping(rhs).is_some_and(|other| other.index == first.index);
        (first.num_rows > 1 && weights.all(is_same)).then_some(first)
    }

    /// Places of a group: 1 for few rows, and otherwise as many tiles as a task takes, if the matrices have
    /// enough rows to fill them.
    pub fn size(&self) -> i64 {
        if self.num_rows <= MAX_SINGLE_ROWS {
            return 1;
        }
        let pairs = self.num_rows * self.num_slots / self.num_matrices;
        if pairs >= 4 * matrix::TILE {
            2 * matrix::TILE
        } else {
            matrix::TILE
        }
    }

    /// The most groups that there can be: every matrix may have one that is not full.
    pub fn max_groups(&self) -> i64 {
        let size = self.size();
        (self.num_rows * self.num_slots + self.num_matrices * (size - 1)) / size
    }

    /// The same kernel over sorted pairs.
    pub fn apply(&self, mut math: KernelMath, pairs: SortedPairs) -> KernelMath {
        let first = math.operands.len();
        let [rows, slots, matrices] = [0, 1, 2].map(|i| first + i);
        let place = self.row;
        let entry = |entry: &AccessEntry| match *entry {
            AccessEntry::Axis(axis) if axis == self.row => AccessEntry::Gathered { operand: rows },
            AccessEntry::Axis(axis) if axis == self.slot => {
                AccessEntry::Gathered { operand: slots }
            }
            AccessEntry::Gathered { operand } if operand == self.index => {
                AccessEntry::Gathered { operand: matrices }
            }
            other => other,
        };
        let axes = |axes: AxisSet| {
            let axes = axes
                .iter()
                .map(|axis| if axis == self.slot { place } else { axis });
            axes.fold(AxisSet::EMPTY, |set, axis| {
                set.union(AxisSet::singleton(axis))
            })
        };
        let regroup = |operand: &mut Operand| {
            let entries = operand.map.entries().iter().map(entry).collect();
            operand.map = AccessMap::new(entries).expect("no axis comes twice, as before");
            operand.axes = axes(operand.axes);
        };
        math.operands.iter_mut().for_each(regroup);
        math.stores
            .iter_mut()
            .for_each(|store| regroup(&mut store.to));
        for sum in &mut math.sums {
            sum.axes = axes(sum.axes);
        }
        let added = [pairs.rows, pairs.slots, pairs.matrices].map(|buffer| Operand {
            buffer,
            dtype: DType::SI32,
            shape: vec![Dim::Static(self.max_groups() * self.size())],
            map: AccessMap::new(vec![AccessEntry::Axis(place)]).expect("one axis"),
            axes: AxisSet::singleton(place),
        });
        math.add_operands(added);
        math.axes[place.index()] = Dim::Static(self.max_groups() * self.size());
        math.grouped = Some(GroupedAxis {
            axis: place,
            size: self.size(),
            matrices,
        });
        math.without_unused()
    }
}

/// Rows up to which a group is a single pair, because most groups of a tile would be almost empty.
///
/// The pairs are sorted nevertheless. Those with the same matrix then run one after the other and find it in the
/// system level cache: with 8 rows that took 14% off a step of Qwen3 30B-A3B, and 7% off one of GPT-OSS 20B with
/// 4 rows.
const MAX_SINGLE_ROWS: i64 = 8;
