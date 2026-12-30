//! In which order the elements of each buffer are stored.
//!
//! A SIMD group reads a row of a matrix product as fast as memory allows if the row is contiguous:
//! each lane then loads 8 bytes, and the lanes together two whole cache lines. The graph stores a
//! weight as `[in, out]`, where what a sum reads is a column. Nothing outside the emitted kernels
//! sees how a weight is stored, so it is stored the other way around, once, while it is loaded.
//!
//! The caches of attention, inputs and results keep the order of the graph.

use std::collections::HashMap;

use dialect_mkf::{
    access::{AccessEntry, AccessMap},
    axis::AxisId,
};

use super::{
    kernel::{KernelMath, Operand},
    plan::{BufferId, Layout},
};
use crate::CodegenErr;

/// The layouts chosen so far. A buffer that is not in it can still have any.
#[derive(Default)]
pub struct Layouts {
    chosen: HashMap<BufferId, Layout>,
}

impl Layouts {
    /// Makes the summed axis of every weight of `math` contiguous.
    pub fn choose_for_sums(
        &mut self,
        math: &KernelMath,
        is_weight: impl Fn(BufferId) -> bool,
    ) -> Result<(), CodegenErr> {
        let Some(axis) = math.sum_axis else {
            return Ok(());
        };
        for operand in math.operands.iter().filter(|o| is_weight(o.buffer)) {
            let Some(dim) = dim_of(&operand.map, axis) else {
                continue;
            };
            let layout = if operand.dtype.is_packed() {
                if dim + 2 != operand.map.rank() {
                    return Err(CodegenErr::unsupported(
                        "4-bit weights that are summed over another dimension than the second-to-last",
                    ));
                }
                Layout::PackedRows
            } else {
                let others = (0..operand.map.rank()).filter(|&d| d != dim);
                Layout::Strided(others.chain([dim]).collect())
            };
            self.choose(operand.buffer, layout)?;
        }
        Ok(())
    }

    /// Stores what an elementwise kernel reads in the order of what it writes, so that it goes
    /// through both in the order of memory. Only for operands whose layout is still open.
    pub fn follow_result(&mut self, math: &KernelMath, is_open: impl Fn(BufferId) -> bool) {
        let [store, ..] = &math.stores[..] else {
            return;
        };
        let axes = self.stored_axes(&store.to);
        for operand in math.operands.iter().filter(|o| is_open(o.buffer)) {
            let mut order: Vec<usize> = (0..operand.map.rank()).collect();
            let position = |dim: &usize| match operand.map.entries()[*dim] {
                AccessEntry::Axis(axis) => axes.iter().position(|&a| a == axis),
                AccessEntry::PinnedZero | AccessEntry::Gathered { .. } => None,
            };
            if order.iter().all(|dim| position(dim).is_some()) {
                order.sort_by_key(position);
                self.chosen
                    .entry(operand.buffer)
                    .or_insert(Layout::Strided(order));
            }
        }
    }

    /// Fixes the layout of `buffer`.
    ///
    /// # Errors
    ///
    /// Fails if another kernel needs another one. Such a tensor would have to be stored twice.
    pub fn choose(&mut self, buffer: BufferId, layout: Layout) -> Result<(), CodegenErr> {
        if *self.chosen.entry(buffer).or_insert_with(|| layout.clone()) == layout {
            Ok(())
        } else {
            Err(CodegenErr::unsupported(
                "a weight that two kernels need in different orders",
            ))
        }
    }

    /// The layout of a buffer with `rank` dimensions.
    pub fn get(&self, buffer: BufferId, rank: usize) -> Layout {
        let chosen = self.chosen.get(&buffer).cloned();
        chosen.unwrap_or_else(|| Layout::row_major(rank))
    }

    /// The axes that index `operand`, in the order of memory.
    pub fn stored_axes(&self, operand: &Operand) -> Vec<AxisId> {
        let Layout::Strided(order) = self.get(operand.buffer, operand.map.rank()) else {
            return Vec::new();
        };
        let entries = operand.map.entries();
        order
            .iter()
            .filter_map(|&dim| match entries[dim] {
                AccessEntry::Axis(axis) => Some(axis),
                AccessEntry::PinnedZero | AccessEntry::Gathered { .. } => None,
            })
            .collect()
    }

    /// Whether elements of `operand` that differ in `axis` by one are next to each other.
    pub fn is_contiguous_along(&self, operand: &Operand, axis: AxisId) -> bool {
        match self.get(operand.buffer, operand.map.rank()) {
            Layout::PackedRows => dim_of(&operand.map, axis) == operand.map.rank().checked_sub(2),
            Layout::Strided(order) => {
                order.last().map(|&dim| operand.map.entries()[dim]) == Some(AccessEntry::Axis(axis))
            }
        }
    }
}

/// The dimension that `axis` indexes.
fn dim_of(map: &AccessMap, axis: AxisId) -> Option<usize> {
    let entry = AccessEntry::Axis(axis);
    map.entries().iter().position(|&e| e == entry)
}
