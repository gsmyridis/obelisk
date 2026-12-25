//! Lowering pass from `mkg` whole-tensor ops inside `mkg.graph` to 1-op
//! `mkf.kernel` ops.
//!
//! Because `mkf` reuses `mkg.graph` and `mkg.tensor`, outer value types do not
//! change during lowering: each `mkg` op is replaced in-place by an
//! `mkf.kernel` with identical operands and result types.

use common::{DType, Dim, TypeExt};
use dialect_mkg::{
    interfaces::StructuredOpInterface,
    ops::{
        AddOp as MkgAddOp, BroadcastOp as MkgBroadcastOp, CastOp as MkgCastOp,
        ConstOp as MkgConstOp, GraphOp, MatmulOp as MkgMatmulOp, MulOp as MkgMulOp, OutputOp,
        ReduceOp as MkgReduceOp, ReluOp as MkgReluOp, RsqrtOp as MkgRsqrtOp, SiluOp as MkgSiluOp,
        TransposeOp as MkgTransposeOp,
    },
    types::TensorType,
};
use pliron::{
    context::{Context, Ptr},
    input_err_noloc,
    irbuild::{
        IRStatus,
        listener::DummyListener,
        rewriter::{IRRewriter, Rewriter},
    },
    location::Location,
    op::{Op, op_impls},
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    result::Result,
    r#type::Typed,
    value::Value,
};
use thiserror::Error;

use crate::{
    access::{AccessEntry, AccessMap},
    attributes::AccessesAttr,
    axis::{AxisId, AxisSet},
    ops::{
        constant::ConstOp,
        contract::ContractOp,
        elementwise::{AddOp, CastOp, MulOp, ReluOp, RsqrtOp, SiluOp},
        kernel::KernelOp,
        reduce::ReduceOp,
    },
    passes::remove_dead_ops,
};

// =======================================================================
// LowerOptions
// =======================================================================

/// Options controlling `mkg -> mkf` lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowerOptions {
    /// Accumulation dtype used when lowering low-precision contractions
    /// (`f16`, `bf16`, `f8*`). Defaults to `f32`.
    pub low_precision_accum: DType,
}

impl Default for LowerOptions {
    fn default() -> Self {
        Self {
            low_precision_accum: DType::F32,
        }
    }
}

impl LowerOptions {
    /// Picks the dtype an `mkg.matmul` sums its products in. The sum is cast to
    /// `res_dtype` once, at the end.
    ///
    /// Never narrower than the operands or the result: summing 4096 `f32` products
    /// in `f16`, or `si8` products in `si8`, would overflow long before that cast.
    pub fn accum_dtype_for(&self, input_dtype: DType, res_dtype: DType) -> DType {
        use DType::*;
        match (input_dtype, res_dtype) {
            (F16 | BF16 | F8E4M3FN | F8E5M2 | F32 | F64, F64) | (F64, _) => F64,
            (F16 | BF16 | F8E4M3FN | F8E5M2, _) => self.low_precision_accum,
            (F32, _) => F32,
            (SI8 | SI16 | SI32, SI64) | (SI64, _) => SI64,
            (SI8 | SI16 | SI32, _) => SI32,
            (UI8 | UI16 | UI32, UI64) | (UI64, _) => UI64,
            (UI8 | UI16 | UI32, _) => UI32,
            (Bool, _) => res_dtype,
        }
    }
}

// =======================================================================
// LowerErr
// =======================================================================

/// Errors produced by `mkg -> mkf` lowering.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LowerErr {
    #[error("LowerMkgToMkf expects an mkg.graph op, got `{op_name}`")]
    NotAGraphOp { op_name: String },
    #[error("unsupported op `{op_name}` in mkg -> mkf lowering")]
    UnsupportedOp { op_name: String },
    #[error("mixed operand dtypes ({lhs}, {rhs}) in mkg.matmul are not supported in V1")]
    MixedMatmulInputDtypes { lhs: DType, rhs: DType },
    #[error("operands of `{op_name}` are all broadcast along result dimension {dim}")]
    BroadcastResult { op_name: String, dim: usize },
    #[error(
        "lowered kernel requires {count} axes, exceeding AxisId::MAX ({})",
        AxisId::MAX
    )]
    TooManyAxes { count: usize },
}

// =======================================================================
// Lower mkg.graph
// =======================================================================

/// Lowers every `mkg` compute op in `graph` into its own 1-op `mkf.kernel`.
///
/// `mkg.broadcast` and `mkg.const` get no kernel. A broadcast folds into the
/// access map of each elementwise kernel that reads it, and a constant is
/// recreated inside the body, so neither is ever written to memory. Any other
/// reader of a broadcast or constant returns [`LowerErr::UnsupportedOp`].
///
/// Existing `mkf.kernel` ops and `mkg.output` are left untouched, making the
/// pass idempotent and safe for incremental lowering. Any other unrecognized op
/// returns [`LowerErr::UnsupportedOp`].
pub fn lower_graph(ctx: &mut Context, graph: GraphOp, opts: &LowerOptions) -> Result<IRStatus> {
    let dce_status = remove_dead_ops(ctx, graph)?;
    let ops: Vec<Ptr<Operation>> = graph.get_entry_block(ctx).iter(ctx).collect();
    let mut rewriter = IRRewriter::<DummyListener>::default();

    for op in ops {
        let kernel = if let Some(matmul) = Operation::get_op::<MkgMatmulOp>(op, ctx) {
            lower_matmul(ctx, matmul, opts)?
        } else if let Some(kind) = Elementwise::of(ctx, op)? {
            lower_elementwise(ctx, op, kind)?
        } else if let Some(reduce) = Operation::get_op::<MkgReduceOp>(op, ctx) {
            lower_reduce(ctx, reduce)?
        } else if is_view(ctx, op)
            || is_structured_op(ctx, op)
            || Operation::is_op::<OutputOp>(op, ctx)
            || Operation::is_op::<KernelOp>(op, ctx)
        {
            continue;
        } else {
            return unsupported(ctx, op);
        };

        let loc = op.deref(ctx).loc().clone();
        inherit_loc(ctx, kernel, &loc);
        let kernel_op = kernel.get_operation();
        kernel_op.insert_before(ctx, op);
        rewriter.replace_operation(ctx, op, kernel_op);
    }

    remove_dead_ops(ctx, graph)?;
    // Any surviving `mkg.transpose` (e.g. a standalone output of an init graph
    // when weight-scale folding is disabled) lowers to an identity kernel with
    // permuted input access map.
    let leftover_transposes: Vec<MkgTransposeOp> = graph
        .get_entry_block(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<MkgTransposeOp>(op, ctx))
        .collect();
    for tr in leftover_transposes {
        let op = tr.get_operation();
        let kernel = lower_transpose(ctx, tr)?;
        let loc = op.deref(ctx).loc().clone();
        inherit_loc(ctx, kernel, &loc);
        let kernel_op = kernel.get_operation();
        kernel_op.insert_before(ctx, op);
        rewriter.replace_operation(ctx, op, kernel_op);
    }

    remove_dead_ops(ctx, graph)?;
    // A view that is still alive feeds an op that cannot absorb it.
    let left = graph
        .get_entry_block(ctx)
        .iter(ctx)
        .find(|&op| is_view(ctx, op));
    if let Some(op) = left {
        return unsupported(ctx, op);
    }

    Ok(
        if rewriter.is_modified() || dce_status == IRStatus::Changed {
            IRStatus::Changed
        } else {
            IRStatus::Unchanged
        },
    )
}

// =======================================================================
// Lower mkg -> mkf
// =======================================================================

/// Pliron [`Pass`] wrapper around [`lower_graph`] for composing into a
/// [`Passes`](pliron::pass::Passes) pipeline.
#[derive(Debug, Default)]
pub struct LowerMkgToMkf {
    pub options: LowerOptions,
}

impl LowerMkgToMkf {
    /// Creates the pass with explicit [`LowerOptions`].
    pub fn new(options: LowerOptions) -> Self {
        Self { options }
    }
}

impl Pass for LowerMkgToMkf {
    fn name(&self) -> &str {
        "lower-mkg-to-mkf"
    }

    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let Some(graph) = Operation::get_op::<GraphOp>(op, ctx) else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(LowerErr::NotAGraphOp { op_name });
        };
        let mut result = PassResult::default();
        result.ir_changed = lower_graph(ctx, graph, &self.options)?;
        Ok(result)
    }
}

/// Gives `kernel` and every op in its body the location of the `mkg` op it
/// replaces, so each `mkf` op can be traced back to its source op.
fn inherit_loc(ctx: &Context, kernel: KernelOp, loc: &Location) {
    kernel.get_operation().deref_mut(ctx).set_loc(loc.clone());
    let body_ops: Vec<Ptr<Operation>> = kernel.get_body_block(ctx).iter(ctx).collect();
    for op in body_ops {
        op.deref_mut(ctx).set_loc(loc.clone());
    }
}

/// Allocates the next positional [`AxisId`].
fn next_axis(next_id: &mut usize) -> Result<AxisId> {
    let idx = *next_id;
    let Some(id) = u8::try_from(idx).ok().and_then(AxisId::new) else {
        return input_err_noloc!(LowerErr::TooManyAxes { count: idx + 1 });
    };
    *next_id += 1;
    Ok(id)
}

fn unsupported<T>(ctx: &Context, op: Ptr<Operation>) -> Result<T> {
    let op_name = Operation::get_opid(op, ctx).to_string();
    input_err_noloc!(LowerErr::UnsupportedOp { op_name })
}

/// Whether `op` only says how to read another value.
fn is_view(ctx: &Context, op: Ptr<Operation>) -> bool {
    Operation::is_op::<MkgBroadcastOp>(op, ctx)
        || Operation::is_op::<MkgConstOp>(op, ctx)
        || Operation::is_op::<MkgTransposeOp>(op, ctx)
}

/// Ops that no `mkf.kernel` can express pass through `mkf` unchanged.
fn is_structured_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    op_impls::<dyn StructuredOpInterface>(&*Operation::get_op_dyn(op, ctx))
}

/// The elementwise `mkg` ops and the `mkf` op each one becomes.
#[derive(Debug, Clone, Copy)]
enum Elementwise {
    Relu,
    Silu,
    Rsqrt,
    Add,
    Mul,
    Cast(DType),
}

impl Elementwise {
    fn of(ctx: &Context, op: Ptr<Operation>) -> Result<Option<Self>> {
        Ok(
            if let Some(cast) = Operation::get_op::<MkgCastOp>(op, ctx) {
                let dtype = TensorType::of_value(ctx, cast.get_result_res(ctx))?.dtype();
                Some(Self::Cast(dtype))
            } else if Operation::is_op::<MkgReluOp>(op, ctx) {
                Some(Self::Relu)
            } else if Operation::is_op::<MkgSiluOp>(op, ctx) {
                Some(Self::Silu)
            } else if Operation::is_op::<MkgRsqrtOp>(op, ctx) {
                Some(Self::Rsqrt)
            } else if Operation::is_op::<MkgAddOp>(op, ctx) {
                Some(Self::Add)
            } else if Operation::is_op::<MkgMulOp>(op, ctx) {
                Some(Self::Mul)
            } else {
                None
            },
        )
    }

    fn build(self, ctx: &mut Context, args: &[Value]) -> Result<Ptr<Operation>> {
        Ok(match (self, args) {
            (Self::Relu, &[x]) => ReluOp::new(ctx, x)?.get_operation(),
            (Self::Silu, &[x]) => SiluOp::new(ctx, x)?.get_operation(),
            (Self::Rsqrt, &[x]) => RsqrtOp::new(ctx, x)?.get_operation(),
            (Self::Cast(dtype), &[x]) => CastOp::new(ctx, x, dtype)?.get_operation(),
            (Self::Add, &[x, y]) => AddOp::new(ctx, x, y)?.get_operation(),
            (Self::Mul, &[x, y]) => MulOp::new(ctx, x, y)?.get_operation(),
            _ => unreachable!("the mkg op has a verified operand count"),
        })
    }
}

/// What an operand is once the broadcasts in front of it are folded away.
enum Source {
    Tensor(Value, AccessMap),
    Const(f64, DType),
}

/// Follows `value` through `mkg.broadcast` ops. `entries[i]` is where dimension
/// `i` of `value` is read; each broadcast on the way selects the entries of its
/// own operand's dimensions.
fn resolve_views(ctx: &Context, mut value: Value, mut entries: Vec<AccessEntry>) -> Result<Source> {
    while let Some(op) = value.defining_op() {
        if let Some(c) = Operation::get_op::<MkgConstOp>(op, ctx) {
            let dtype = TensorType::of_value(ctx, value)?.dtype();
            return Ok(Source::Const(c.value(ctx), dtype));
        }
        if let Some(tr) = Operation::get_op::<MkgTransposeOp>(op, ctx) {
            let input = tr.get_operand_input(ctx);
            let perm = tr.perm(ctx);
            let mut in_entries = vec![AccessEntry::PinnedZero; perm.len()];
            for (res_dim, &in_dim) in perm.iter().enumerate() {
                in_entries[in_dim] = entries[res_dim];
            }
            entries = in_entries;
            value = input;
            continue;
        }
        let Some(broadcast) = Operation::get_op::<MkgBroadcastOp>(op, ctx) else {
            break;
        };
        let input = broadcast.get_operand_input(ctx);
        let (from, to) = (
            TensorType::of_value(ctx, input)?,
            TensorType::of_value(ctx, value)?,
        );
        entries = broadcast
            .dims(ctx)
            .iter()
            .zip(from.shape())
            .map(|(&d, size)| {
                if *size == Dim::ONE && to.shape()[d] != Dim::ONE {
                    AccessEntry::PinnedZero
                } else {
                    entries[d]
                }
            })
            .collect();
        value = input;
    }
    Ok(Source::Tensor(value, AccessMap::new(entries)?))
}

/// Lowers an elementwise op to a 1-op `mkf.kernel` with one axis per result
/// dimension. Operands read the same way (as in `mul(x, x)`) become one.
fn lower_elementwise(ctx: &mut Context, op: Ptr<Operation>, kind: Elementwise) -> Result<KernelOp> {
    let res = op.deref(ctx).get_result(0);
    let res_ty = res.get_type(ctx);
    let rank = TensorType::of_value(ctx, res)?.rank();
    let mut next_id = 0;
    let axes = (0..rank)
        .map(|_| next_axis(&mut next_id))
        .collect::<Result<Vec<_>>>()?;
    let entries: Vec<_> = axes.iter().copied().map(AccessEntry::Axis).collect();

    let operands: Vec<Value> = op.deref(ctx).operands().collect();
    let sources = operands
        .into_iter()
        .map(|v| resolve_views(ctx, v, entries.clone()))
        .collect::<Result<Vec<_>>>()?;

    let mut inputs: Vec<(Value, AccessMap)> = Vec::new();
    for source in &sources {
        if let Source::Tensor(v, access) = source
            && !inputs.iter().any(|(w, a)| w == v && a == access)
        {
            inputs.push((*v, access.clone()));
        }
    }
    let covered = inputs
        .iter()
        .fold(AxisSet::EMPTY, |acc, (_, a)| acc.union(a.axis_set()));
    if let Some(dim) = axes.iter().position(|&a| !covered.contains(a)) {
        let op_name = Operation::get_opid(op, ctx).to_string();
        return input_err_noloc!(LowerErr::BroadcastResult { op_name, dim });
    }

    let (values, accesses): (Vec<_>, Vec<_>) = inputs.iter().cloned().unzip();
    let kernel = KernelOp::new(
        ctx,
        values,
        vec![res_ty],
        AccessesAttr::new(accesses),
        AccessesAttr::new(vec![AccessMap::new(entries)?]),
    )?;
    let body = kernel.get_body_block(ctx);
    let mut args = Vec::with_capacity(sources.len());
    for source in &sources {
        args.push(match source {
            Source::Tensor(v, access) => {
                let index = inputs
                    .iter()
                    .position(|(w, a)| w == v && a == access)
                    .expect("collected above");
                body.deref(ctx).get_argument(index)
            }
            Source::Const(value, dtype) => {
                let c = ConstOp::new(ctx, *value, *dtype);
                c.get_operation().insert_at_back(body, ctx);
                c.get_result_res(ctx)
            }
        });
    }
    let body_op = kind.build(ctx, &args)?;
    body_op.insert_at_back(body, ctx);
    let result = body_op.deref(ctx).get_result(0);
    kernel.set_yield(ctx, vec![result])?;
    Ok(kernel)
}

/// Lowers a standalone `mkg.transpose` into an identity `mkf.kernel` whose
/// input access map encodes the permutation.
fn lower_transpose(ctx: &mut Context, tr: MkgTransposeOp) -> Result<KernelOp> {
    let input = tr.get_operand_input(ctx);
    let res_ty = tr.get_result_res(ctx).get_type(ctx);
    let perm = tr.perm(ctx);
    let mut next_id = 0;
    let out_entries: Vec<AccessEntry> = (0..perm.len())
        .map(|_| next_axis(&mut next_id).map(AccessEntry::Axis))
        .collect::<Result<_>>()?;
    let mut in_entries = vec![AccessEntry::PinnedZero; perm.len()];
    for (res_dim, &in_dim) in perm.iter().enumerate() {
        in_entries[in_dim] = out_entries[res_dim];
    }
    let kernel = KernelOp::new(
        ctx,
        vec![input],
        vec![res_ty],
        AccessesAttr::new(vec![AccessMap::new(in_entries)?]),
        AccessesAttr::new(vec![AccessMap::new(out_entries)?]),
    )?;
    let arg = kernel.get_body_block(ctx).deref(ctx).get_argument(0);
    kernel.set_yield(ctx, vec![arg])?;
    Ok(kernel)
}

/// Lowers `mkg.reduce`. The kept dimensions get the first axes and the
/// reduced ones the last, the order `lower_matmul` uses.
fn lower_reduce(ctx: &mut Context, reduce: MkgReduceOp) -> Result<KernelOp> {
    let input = reduce.get_operand_input(ctx);
    let res_ty = reduce.get_result_res(ctx).get_type(ctx);
    let rank = TensorType::of_value(ctx, input)?.rank();
    let dims = reduce.dims(ctx);

    let mut next_id = 0;
    let mut in_entries = vec![AccessEntry::PinnedZero; rank];
    let mut out_entries = Vec::new();
    let mut reduced = AxisSet::EMPTY;
    for d in (0..rank).filter(|d| !dims.contains(d)) {
        in_entries[d] = AccessEntry::Axis(next_axis(&mut next_id)?);
        out_entries.push(in_entries[d]);
    }
    for &d in &dims {
        let axis = next_axis(&mut next_id)?;
        in_entries[d] = AccessEntry::Axis(axis);
        reduced.insert(axis);
    }

    let kernel = KernelOp::new(
        ctx,
        vec![input],
        vec![res_ty],
        AccessesAttr::new(vec![AccessMap::new(in_entries)?]),
        AccessesAttr::new(vec![AccessMap::new(out_entries)?]),
    )?;
    let body = kernel.get_body_block(ctx);
    let arg = body.deref(ctx).get_argument(0);
    let combined = ReduceOp::new(ctx, reduce.combiner(ctx), arg, reduced)?;
    combined.get_operation().insert_at_back(body, ctx);
    kernel.set_yield(ctx, vec![combined.get_result_res(ctx)])?;
    Ok(kernel)
}

/// Lowers `mkg.matmul` to an `mkf.kernel` containing `mkf.contract` (and an
/// explicit `mkf.cast` when `accum_dtype != result_dtype`).
///
/// Canonical axis order: right-aligned batch axes `d0..`, then `M` (if
/// `lhs.rank() >= 2`), then `N` (if `rhs.rank() >= 2`), then reduction axis `K`
/// last. Broadcasted size-1 batch dimensions map to [`AccessEntry::PinnedZero`].
fn lower_matmul(ctx: &mut Context, matmul: MkgMatmulOp, opts: &LowerOptions) -> Result<KernelOp> {
    let lhs = matmul.get_operand_lhs(ctx);
    let rhs = matmul.get_operand_rhs(ctx);
    let res = matmul.get_result_res(ctx);
    let res_ty = res.get_type(ctx);

    let (lhs_shape, lhs_dtype, rhs_shape, rhs_dtype, res_dtype) = {
        let lhs_t = TensorType::of_value(ctx, lhs)?;
        let rhs_t = TensorType::of_value(ctx, rhs)?;
        let res_t = TensorType::of_value(ctx, res)?;
        (
            lhs_t.shape().to_vec(),
            lhs_t.dtype(),
            rhs_t.shape().to_vec(),
            rhs_t.dtype(),
            res_t.dtype(),
        )
    };

    if lhs_dtype != rhs_dtype {
        return input_err_noloc!(LowerErr::MixedMatmulInputDtypes {
            lhs: lhs_dtype,
            rhs: rhs_dtype,
        });
    }

    let lhs_batch = if lhs_shape.len() > 2 {
        &lhs_shape[..lhs_shape.len() - 2]
    } else {
        &[]
    };
    let rhs_batch = if rhs_shape.len() > 2 {
        &rhs_shape[..rhs_shape.len() - 2]
    } else {
        &[]
    };
    let num_batch = lhs_batch.len().max(rhs_batch.len());

    let mut next_id = 0;
    let mut lhs_entries = Vec::with_capacity(lhs_shape.len());
    let mut rhs_entries = Vec::with_capacity(rhs_shape.len());
    let mut out_entries = Vec::with_capacity(num_batch + 2);

    // 1. Batch axes (right-aligned, literal `1` broadcasts via PinnedZero).
    for b in 0..num_batch {
        let l_dim = b
            .checked_sub(num_batch - lhs_batch.len())
            .map(|i| &lhs_batch[i]);
        let r_dim = b
            .checked_sub(num_batch - rhs_batch.len())
            .map(|i| &rhs_batch[i]);

        let extent_is_one = match (l_dim, r_dim) {
            (Some(l), _) if *l != Dim::ONE => false,
            (_, Some(r)) => *r == Dim::ONE,
            (Some(l), None) => *l == Dim::ONE,
            (None, None) => unreachable!("num_batch is max of batch ranks"),
        };
        let axis_b = next_axis(&mut next_id)?;

        if let Some(l) = l_dim {
            if *l == Dim::ONE && !extent_is_one {
                lhs_entries.push(AccessEntry::PinnedZero);
            } else {
                lhs_entries.push(AccessEntry::Axis(axis_b));
            }
        }
        if let Some(r) = r_dim {
            if *r == Dim::ONE && !extent_is_one {
                rhs_entries.push(AccessEntry::PinnedZero);
            } else {
                rhs_entries.push(AccessEntry::Axis(axis_b));
            }
        }
        out_entries.push(AccessEntry::Axis(axis_b));
    }

    // 2. Free matrix axes: M (if lhs rank >= 2), then N (if rhs rank >= 2).
    if lhs_shape.len() >= 2 {
        let axis_m = next_axis(&mut next_id)?;
        lhs_entries.push(AccessEntry::Axis(axis_m));
        out_entries.push(AccessEntry::Axis(axis_m));
    }
    let axis_n = if rhs_shape.len() >= 2 {
        let id = next_axis(&mut next_id)?;
        out_entries.push(AccessEntry::Axis(id));
        Some(id)
    } else {
        None
    };

    // 3. Reduction axis K (always last, always a real axis even when K == 1).
    let axis_k = next_axis(&mut next_id)?;
    lhs_entries.push(AccessEntry::Axis(axis_k));
    rhs_entries.push(AccessEntry::Axis(axis_k));
    if let Some(id_n) = axis_n {
        rhs_entries.push(AccessEntry::Axis(id_n));
    }

    let kernel = KernelOp::new(
        ctx,
        vec![lhs, rhs],
        vec![res_ty],
        AccessesAttr::new(vec![
            AccessMap::new(lhs_entries)?,
            AccessMap::new(rhs_entries)?,
        ]),
        AccessesAttr::new(vec![AccessMap::new(out_entries)?]),
    )?;

    let body = kernel.get_body_block(ctx);
    let a = body.deref(ctx).get_argument(0);
    let b = body.deref(ctx).get_argument(1);
    let accum_dtype = opts.accum_dtype_for(lhs_dtype, res_dtype);

    let contract = ContractOp::new(ctx, a, b, AxisSet::singleton(axis_k), accum_dtype)?;
    contract.get_operation().insert_at_back(body, ctx);
    let mut yielded = contract.get_result_res(ctx);

    if accum_dtype != res_dtype {
        let cast = CastOp::new(ctx, yielded, res_dtype)?;
        cast.get_operation().insert_at_back(body, ctx);
        yielded = cast.get_result_res(ctx);
    }

    kernel.set_yield(ctx, vec![yielded])?;
    Ok(kernel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::test::parse_type;
    use pliron::{
        common_traits::Verify,
        ident,
        parsable::parse_from_str,
        pass::{AnalysisManager, Pass},
        printable::Printable,
        result::ExpectOk,
    };
    use rstest::rstest;

    /// Lowers a `MatMul -> ReLU` `mkg.graph` via `LowerMkgToMkf`, verifies,
    /// and round-trips through print -> parse -> verify.
    #[test]
    fn lowers_matmul_relu_graph_and_roundtrips() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("mm_relu"), vec![x_ty, w_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [x, w] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));

        let mm = MkgMatmulOp::new(ctx, x, w, DType::F16).expect_ok(ctx);
        mm.get_operation().insert_at_back(entry, ctx);
        let relu = MkgReluOp::new(ctx, mm.get_result_res(ctx)).expect_ok(ctx);
        relu.get_operation().insert_at_back(entry, ctx);
        graph
            .set_output(ctx, vec![relu.get_result_res(ctx)])
            .expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let mut pass = LowerMkgToMkf::default();
        let mut analyses = AnalysisManager::default();
        let res = pass
            .run(graph.get_operation(), ctx, &mut analyses)
            .expect_ok(ctx);
        assert_eq!(res.ir_changed, IRStatus::Changed);

        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        // Print -> parse -> verify full lowered graph.
        let printed = graph.get_operation().disp(ctx).to_string();
        let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
        parsed.deref(ctx).verify(ctx).expect_ok(ctx);

        let pgraph = Operation::get_op::<GraphOp>(parsed, ctx).expect("mkg.graph");
        let ops: Vec<_> = pgraph.get_entry_block(ctx).iter(ctx).collect();
        assert_eq!(ops.len(), 3); // 2 kernels + mkg.output
        let k0 = Operation::get_op::<KernelOp>(ops[0], ctx).expect("matmul kernel");
        let k1 = Operation::get_op::<KernelOp>(ops[1], ctx).expect("relu kernel");
        assert!(Operation::is_op::<OutputOp>(ops[2], ctx));

        // MatMul kernel has contract + cast + yield; ReLU kernel has relu + yield.
        assert_eq!(k0.get_body_block(ctx).iter(ctx).count(), 3);
        assert_eq!(k1.get_body_block(ctx).iter(ctx).count(), 2);
    }

    #[rstest]
    #[case::lhs_batched(
        "mkg.tensor <[H, 16, 64], f16, gpu:0>",
        "mkg.tensor <[64, 32], f16, gpu:0>"
    )]
    #[case::rhs_batched(
        "mkg.tensor <[16, 64], f16, gpu:0>",
        "mkg.tensor <[H, 64, 32], f16, gpu:0>"
    )]
    #[case::broadcast_lhs_one(
        "mkg.tensor <[1, 16, 64], f16, gpu:0>",
        "mkg.tensor <[H, 64, 32], f16, gpu:0>"
    )]
    #[case::vector_matrix("mkg.tensor <[64], f16, gpu:0>", "mkg.tensor <[64, 32], f16, gpu:0>")]
    #[case::dot_product("mkg.tensor <[64], f16, gpu:0>", "mkg.tensor <[64], f16, gpu:0>")]
    #[case::unit_k_outer_product(
        "mkg.tensor <[16, 1], f16, gpu:0>",
        "mkg.tensor <[1, 32], f16, gpu:0>"
    )]
    fn lowers_matmul_shapes_and_verifies(#[case] lhs_str: &str, #[case] rhs_str: &str) {
        let ctx = &mut Context::new();
        let lhs_ty = parse_type(ctx, lhs_str);
        let rhs_ty = parse_type(ctx, rhs_str);

        let graph = GraphOp::new(ctx, ident!("mm"), vec![lhs_ty, rhs_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [lhs, rhs] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));

        let mm = MkgMatmulOp::new(ctx, lhs, rhs, DType::F16).expect_ok(ctx);
        mm.get_operation().insert_at_back(entry, ctx);
        graph
            .set_output(ctx, vec![mm.get_result_res(ctx)])
            .expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let status = lower_graph(ctx, graph, &LowerOptions::default()).expect_ok(ctx);
        assert_eq!(status, IRStatus::Changed);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
    }

    #[test]
    fn lowers_matmul_without_redundant_cast_when_accum_matches_result() {
        let ctx = &mut Context::new();
        let lhs_ty = parse_type(ctx, "mkg.tensor <[B, 64], f16, gpu:0>");
        let rhs_ty = parse_type(ctx, "mkg.tensor <[64, 32], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("mm_f32"), vec![lhs_ty, rhs_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [lhs, rhs] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));

        let mm = MkgMatmulOp::new(ctx, lhs, rhs, DType::F32).expect_ok(ctx);
        mm.get_operation().insert_at_back(entry, ctx);
        graph
            .set_output(ctx, vec![mm.get_result_res(ctx)])
            .expect_ok(ctx);

        lower_graph(ctx, graph, &LowerOptions::default()).expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let kernel_op = entry.iter(ctx).next().unwrap();
        let kernel = Operation::get_op::<KernelOp>(kernel_op, ctx).expect("mkf.kernel");
        // Only `mkf.contract` + `mkf.yield` (no redundant `mkf.cast`).
        assert_eq!(kernel.get_body_block(ctx).iter(ctx).count(), 2);
    }

    /// Catches summing in the narrow result dtype (overflow, rounding every step)
    /// instead of casting once at the end.
    #[rstest]
    #[case::narrow_float_result(DType::F32, DType::F16, DType::F32)]
    #[case::small_int_result(DType::SI8, DType::SI8, DType::SI32)]
    #[case::wide_result(DType::F16, DType::F64, DType::F64)]
    fn accumulates_no_narrower_than_operands_or_result(
        #[case] input: DType,
        #[case] result: DType,
        #[case] accum: DType,
    ) {
        assert_eq!(
            LowerOptions::default().accum_dtype_for(input, result),
            accum
        );
    }

    #[test]
    fn rejects_mixed_operand_dtypes_in_matmul() {
        let ctx = &mut Context::new();
        let lhs_ty = parse_type(ctx, "mkg.tensor <[16, 64], f16, gpu:0>");
        let rhs_ty = parse_type(ctx, "mkg.tensor <[64, 32], f32, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("mixed"), vec![lhs_ty, rhs_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [lhs, rhs] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));

        let mm = MkgMatmulOp::new(ctx, lhs, rhs, DType::F32).expect_ok(ctx);
        mm.get_operation().insert_at_back(entry, ctx);
        graph
            .set_output(ctx, vec![mm.get_result_res(ctx)])
            .expect_ok(ctx);

        let err = lower_graph(ctx, graph, &LowerOptions::default()).unwrap_err();
        assert_eq!(
            err.err.downcast_ref::<LowerErr>(),
            Some(&LowerErr::MixedMatmulInputDtypes {
                lhs: DType::F16,
                rhs: DType::F32,
            })
        );
    }

    #[test]
    fn lowers_rank0_relu_and_is_idempotent() {
        let ctx = &mut Context::new();
        let scalar_ty = parse_type(ctx, "mkg.tensor <[], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("scalar"), vec![scalar_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let x = entry.deref(ctx).get_argument(0);

        let relu = MkgReluOp::new(ctx, x).expect_ok(ctx);
        relu.get_operation().insert_at_back(entry, ctx);
        graph
            .set_output(ctx, vec![relu.get_result_res(ctx)])
            .expect_ok(ctx);

        let opts = LowerOptions::default();
        assert_eq!(
            lower_graph(ctx, graph, &opts).expect_ok(ctx),
            IRStatus::Changed
        );
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        // Re-running on an already-lowered graph leaves it untouched.
        assert_eq!(
            lower_graph(ctx, graph, &opts).expect_ok(ctx),
            IRStatus::Unchanged
        );
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
    }
}
