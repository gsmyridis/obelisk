//! Lowering from `mkg` to `mkf`: each whole-tensor op becomes a kernel that computes it.
//!
//! `mkf` keeps `mkg.graph` and `mkg.tensor`, so nothing around an op changes. The op is replaced
//! by a kernel with the same operands and result types:
//!
//! ```text
//! y = mkg.relu (x)   ->   y = mkf.kernel (x) [in [[d0, d1]], out [[d0, d1]]] { relu }
//! ```
//!
//! | `mkg` op                               | becomes                                      | in               |
//! | -------------------------------------- | -------------------------------------------- | ---------------- |
//! | `matmul`, `vecmat`                     | `mkf.contract`, and a cast to the result     | `matmul.rs`      |
//! | `reduce`                               | `mkf.reduce`                                 | `reduce.rs`      |
//! | `relu`, `silu`, `rsqrt`, `cast`, `add`, `mul`, `min`, `max` | the `mkf` op of the same name         | `elementwise.rs` |
//! | `broadcast`, `transpose`, `take`, `const` | nothing: folded into the kernels that read it | `views.rs`      |
//! | `reshape`                              | itself: a target may read the same memory under another shape | |
//! | structured ops (`attention`, `gather`, `argmax`, `top_k_softmax`) | itself: no kernel can express it   |                  |

use common::DType;
use dialect_mkg::{
    interfaces::StructuredOpInterface,
    ops::{
        GraphOp, MatmulOp as MkgMatmulOp, OutputOp, ReduceOp as MkgReduceOp, ReshapeOp,
        TransposeOp as MkgTransposeOp, VecmatOp,
    },
};
use pliron::{
    context::{Context, Ptr},
    input_err_noloc,
    irbuild::{
        IRStatus,
        listener::DummyListener,
        rewriter::{IRRewriter, Rewriter},
    },
    op::{Op, op_impls},
    operation::Operation,
    result::Result,
    value::Value,
};
use thiserror::Error;

use crate::{
    access::AccessMap,
    axis::{AxisId, AxisSet},
    ops::KernelOp,
    passes::remove_dead_ops,
};

mod elementwise;
mod matmul;
mod reduce;
mod views;

#[cfg(test)]
mod tests;

use elementwise::{is_elementwise, lower_elementwise};
use matmul::{lower_matmul, lower_vecmat};
use reduce::lower_reduce;
use views::{is_view, lower_transpose};

// =======================================================================
// Options and errors
// =======================================================================

/// Choices of the lowering that change how results are rounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowerOptions {
    /// The dtype in which a matmul of `f16`, `bf16` or `f8*` operands sums its products.
    pub low_precision_accum: DType,
}

impl Default for LowerOptions {
    fn default() -> Self {
        Self {
            low_precision_accum: DType::F32,
        }
    }
}

/// Errors from lowering a graph.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LowerErr {
    #[error("unsupported op `{op_name}` in mkg -> mkf lowering")]
    UnsupportedOp { op_name: String },
    #[error("mixed operand dtypes ({lhs}, {rhs}) in a matrix product are not supported in V1")]
    MixedMatmulInputDtypes { lhs: DType, rhs: DType },
    #[error("operands of `{op_name}` are all broadcast along result dimension {dim}")]
    BroadcastResult { op_name: String, dim: usize },
    #[error(
        "lowered kernel requires {count} axes, but a kernel has at most {}",
        AxisId::MAX
    )]
    TooManyAxes { count: usize },
}

// =======================================================================
// The pass
// =======================================================================

/// Lowers every op of `graph` as the table in the [module docs](self) says.
///
/// Kernels that are already in the graph are left alone, so lowering twice is the same as
/// lowering once.
///
/// # Errors
///
/// Returns [`LowerErr::UnsupportedOp`] for an op that is not in the table, and for a broadcast or
/// constant whose reader cannot read through it (see [`views`]). The other variants of [`LowerErr`] say which
/// op they reject.
pub fn lower_graph(ctx: &mut Context, graph: GraphOp, opts: &LowerOptions) -> Result<IRStatus> {
    let dce_status = remove_dead_ops(ctx, graph)?;
    let mut rewriter = IRRewriter::<DummyListener>::default();

    for op in graph_ops(ctx, graph) {
        if let Some(kernel) = lower_op(ctx, op, opts)? {
            replace_with_kernel(ctx, &mut rewriter, op, kernel);
        }
    }

    // The kernels now read through the views, so most views are dead. A transpose that is not feeds
    // a structured op, or is an output itself, and gets its own kernel.
    remove_dead_ops(ctx, graph)?;
    for op in graph_ops(ctx, graph) {
        if let Some(transpose) = Operation::get_op::<MkgTransposeOp>(op, ctx) {
            let kernel = lower_transpose(ctx, transpose)?;
            replace_with_kernel(ctx, &mut rewriter, op, kernel);
        }
    }

    // What is left is an output itself, or feeds an op that can only read a tensor.
    if let Some(op) = graph_ops(ctx, graph)
        .into_iter()
        .find(|&op| is_view(ctx, op))
    {
        return unsupported(ctx, op);
    }
    Ok(dce_status | rewriter.is_modified().into())
}

/// The kernel that computes `op`, or `None` if `op` stays as it is for now.
fn lower_op(
    ctx: &mut Context,
    op: Ptr<Operation>,
    opts: &LowerOptions,
) -> Result<Option<KernelOp>> {
    if let Some(matmul) = Operation::get_op::<MkgMatmulOp>(op, ctx) {
        lower_matmul(ctx, matmul, opts).map(Some)
    } else if let Some(vecmat) = Operation::get_op::<VecmatOp>(op, ctx) {
        lower_vecmat(ctx, vecmat, opts).map(Some)
    } else if let Some(reduce) = Operation::get_op::<MkgReduceOp>(op, ctx) {
        lower_reduce(ctx, reduce).map(Some)
    } else if is_elementwise(ctx, op) {
        lower_elementwise(ctx, op).map(Some)
    } else if is_view(ctx, op)
        || op_impls::<dyn StructuredOpInterface>(&*Operation::get_op_dyn(op, ctx))
        || Operation::is_op::<ReshapeOp>(op, ctx)
        || Operation::is_op::<OutputOp>(op, ctx)
        || Operation::is_op::<KernelOp>(op, ctx)
    {
        Ok(None)
    } else {
        unsupported(ctx, op)
    }
}

// =======================================================================
// Helpers
// =======================================================================

fn graph_ops(ctx: &Context, graph: GraphOp) -> Vec<Ptr<Operation>> {
    graph.get_entry_block(ctx).iter(ctx).collect()
}

/// Puts `kernel` in the place of `op`. The kernel and every op in its body take the location of
/// `op`, so each can be traced back to the source op it came from.
fn replace_with_kernel(
    ctx: &mut Context,
    rewriter: &mut IRRewriter<DummyListener>,
    op: Ptr<Operation>,
    kernel: KernelOp,
) {
    let loc = op.deref(ctx).loc().clone();
    let body_ops: Vec<_> = kernel.get_body_block(ctx).iter(ctx).collect();
    for new_op in body_ops.into_iter().chain([kernel.get_operation()]) {
        new_op.deref_mut(ctx).set_loc(loc.clone());
    }
    kernel.get_operation().insert_before(ctx, op);
    rewriter.replace_operation(ctx, op, kernel.get_operation());
}

/// The axes `d0..d<count - 1>` of a new kernel.
fn first_axes(count: usize) -> Result<Vec<AxisId>> {
    if count > AxisId::MAX.into() {
        return input_err_noloc!(LowerErr::TooManyAxes { count });
    }
    Ok((0..count).map(|i| AxisId::id(i as u8)).collect())
}

/// Checks that every one of `axes`, which index the result of `op`, indexes one of the `inputs` of
/// its kernel. A field has an axis only if some input has it, so a dimension along which every
/// operand is repeated would be missing from the result.
fn check_covered(
    ctx: &Context,
    op: Ptr<Operation>,
    axes: &[AxisId],
    inputs: &[(Value, AccessMap)],
) -> Result<()> {
    let covered = inputs
        .iter()
        .fold(AxisSet::EMPTY, |axes, (_, map)| axes.union(map.axis_set()));
    if let Some(dim) = axes.iter().position(|&axis| !covered.contains(axis)) {
        let op_name = Operation::get_opid(op, ctx).to_string();
        return input_err_noloc!(LowerErr::BroadcastResult { op_name, dim });
    }
    Ok(())
}

fn unsupported<T>(ctx: &Context, op: Ptr<Operation>) -> Result<T> {
    let op_name = Operation::get_opid(op, ctx).to_string();
    input_err_noloc!(LowerErr::UnsupportedOp { op_name })
}
