//! Lowering pass from `mkg` whole-tensor ops inside `mkg.graph` to 1-op
//! `mkf.kernel` ops.
//!
//! Because `mkf` reuses `mkg.graph` and `mkg.tensor`, outer value types do not
//! change during lowering: each `mkg` op is replaced in-place by an
//! `mkf.kernel` with identical operands and result types.

use common::{DType, Dim, TypeExt};
use dialect_mkg::{
    ops::{GraphOp, MatmulOp as MkgMatmulOp, OutputOp, ReluOp as MkgReluOp},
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
    op::Op,
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    result::Result,
    r#type::Typed,
};
use thiserror::Error;

use crate::{
    access::{AccessEntry, AccessMap},
    attributes::AccessesAttr,
    axis::{AxisId, AxisSet},
    ops::{
        contract::ContractOp,
        elementwise::{cast::CastOp, relu::ReluOp},
        kernel::KernelOp,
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
        } else if let Some(relu) = Operation::get_op::<MkgReluOp>(op, ctx) {
            lower_relu(ctx, relu)?
        } else if Operation::is_op::<OutputOp>(op, ctx) || Operation::is_op::<KernelOp>(op, ctx) {
            continue;
        } else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(LowerErr::UnsupportedOp { op_name });
        };

        let loc = op.deref(ctx).loc().clone();
        inherit_loc(ctx, kernel, &loc);
        let kernel_op = kernel.get_operation();
        kernel_op.insert_before(ctx, op);
        rewriter.replace_operation(ctx, op, kernel_op);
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

/// Lowers `mkg.relu` to a 1-op `mkf.kernel` with identity access maps.
fn lower_relu(ctx: &mut Context, relu: MkgReluOp) -> Result<KernelOp> {
    let input = relu.get_operand_input(ctx);
    let res_ty = relu.get_result_res(ctx).get_type(ctx);
    let rank = TensorType::of_value(ctx, input)?.rank();

    let mut next_id = 0;
    let mut entries = Vec::with_capacity(rank);
    for _ in 0..rank {
        entries.push(AccessEntry::Axis(next_axis(&mut next_id)?));
    }

    let access = AccessesAttr::new(vec![AccessMap::new(entries)?]);
    let kernel = KernelOp::new(ctx, vec![input], vec![res_ty], access.clone(), access)?;

    let body = kernel.get_body_block(ctx);
    let arg = body.deref(ctx).get_argument(0);
    let body_relu = ReluOp::new(ctx, arg)?;
    body_relu.get_operation().insert_at_back(body, ctx);
    kernel.set_yield(ctx, vec![body_relu.get_result_res(ctx)])?;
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

    /// Hero 1 (`MatMul1 -> ReLU -> MatMul2`): lowers via `LowerMkgToMkf`,
    /// verifies, and round-trips through print -> parse -> verify.
    #[test]
    fn lowers_hero1_graph_and_roundtrips() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("mlp"), vec![x_ty, w_ty, w_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [x, w1, w2] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));

        let mm1 = MkgMatmulOp::new(ctx, x, w1, DType::F16).expect_ok(ctx);
        mm1.get_operation().insert_at_back(entry, ctx);
        let relu = MkgReluOp::new(ctx, mm1.get_result_res(ctx)).expect_ok(ctx);
        relu.get_operation().insert_at_back(entry, ctx);
        let mm2 = MkgMatmulOp::new(ctx, relu.get_result_res(ctx), w2, DType::F16).expect_ok(ctx);
        mm2.get_operation().insert_at_back(entry, ctx);
        graph
            .set_output(ctx, vec![mm2.get_result_res(ctx)])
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
        assert_eq!(ops.len(), 4); // 3 kernels + mkg.output
        let k0 = Operation::get_op::<KernelOp>(ops[0], ctx).expect("matmul1 kernel");
        let k1 = Operation::get_op::<KernelOp>(ops[1], ctx).expect("relu kernel");
        let k2 = Operation::get_op::<KernelOp>(ops[2], ctx).expect("matmul2 kernel");
        assert!(Operation::is_op::<OutputOp>(ops[3], ctx));

        // MatMul kernels have contract + cast + yield; ReLU kernel has relu + yield.
        assert_eq!(k0.get_body_block(ctx).iter(ctx).count(), 3);
        assert_eq!(k1.get_body_block(ctx).iter(ctx).count(), 2);
        assert_eq!(k2.get_body_block(ctx).iter(ctx).count(), 3);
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
