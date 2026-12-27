//! How many rows a graph computes, on which the tile sizes of all targets depend.

use common::{Dim, TypeExt};
use dialect_mkf::ops::kernel::KernelOp;
use dialect_mkg::{ops::GraphOp, types::TensorType};
use pliron::{context::Context, operation::Operation};

/// Whether `graph` has kernels and all their results have at most `max_rows` rows, known at
/// compile time.
pub fn has_few_rows(ctx: &Context, graph: GraphOp, max_rows: i64) -> bool {
    let mut kernels = graph
        .get_entry_block(ctx)
        .iter(ctx)
        .filter(|&op| Operation::is_op::<KernelOp>(op, ctx))
        .peekable();
    kernels.peek().is_some()
        && kernels.all(|op| {
            let result = op.deref(ctx).get_result(0);
            TensorType::of_value(ctx, result).is_ok_and(|ty| match ty.shape() {
                [] => true,
                [rows] | [.., rows, _] => {
                    matches!(rows, Dim::Static(m) if *m <= max_rows)
                }
            })
        })
}
