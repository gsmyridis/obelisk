//! Target-neutral schedule verification for `mkf.kernel` and `mkg.graph` IR.
//!
//! Enforces per-kernel schedule legality (positive tile sizes, exact `grid` /
//! `stream` axis partition, reduction axes in `stream`, `grid` axes present in
//! every yielded output, operand bounds, and legal `reuse` policies) and
//! graph-level synchronization legality (`stream_step` wait eligibility and
//! compile-time constant cross-SM Event trigger counts) in `O(ops + rank)` time
//! without an SMT solver (Design Criterion 5).

use common::{Dim, TypeExt, ir::find_producer_in_block};
use dialect_mkf::{
    access::AccessEntry,
    axis::{AxisId, AxisSet},
    interfaces::ReduceOpInterface,
    ops::kernel::{KernelOp, YieldOp},
};
use dialect_mkg::{
    interfaces::{GridAxis, StructuredOpInterface},
    ops::{GraphOp, OutputOp},
    types::TensorType,
};
use pliron::{
    common_traits::Verify,
    context::{Context, Ptr},
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    verify_err,
};
use thiserror::Error;

use crate::{
    analysis::{
        events::{
            DimAccessPattern, EventPlan, analyze_graph_events, is_schedulable_op,
            op_producer_dim_accesses,
        },
        phases::{PhaseBody, derive_phases},
    },
    attributes::{AxisPlacement, KernelScheduleExt, ReusePolicy, WaitGranularity, op_schedule},
};

// =======================================================================
// Errors
// =======================================================================

/// Errors returned by [`verify_kernel_schedule`] and [`verify_scheduled_graph`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScheduleVerifyErr {
    #[error("mkf.kernel is missing required `schedule` attribute")]
    MissingSchedule,
    #[error("mkf.kernel header is malformed (cannot derive axis extents)")]
    MalformedKernel,
    #[error("op `{op_name}` inside mkg.graph is not a lowered mkf.kernel")]
    UnloweredOpInGraph { op_name: String },
    #[error("axis `{axis}` has non-positive static extent {extent}")]
    NonPositiveAxisExtent { axis: AxisId, extent: i64 },
    #[error("schedule references axis `{axis}` out of bounds for kernel with {num_axes} axes")]
    AxisOutOfBounds { axis: AxisId, num_axes: usize },
    #[error("kernel axis `{axis}` is missing from schedule `grid` and `stream`")]
    MissingAxis { axis: AxisId },
    #[error("reduction axis `{axis}` must be placed in `stream`, not `grid`")]
    ReductionAxisInGrid { axis: AxisId },
    #[error("grid axis `{axis}` is missing from yielded output {output_index}")]
    GridAxisMissingFromOutput { axis: AxisId, output_index: usize },
    #[error(
        "schedule `{clause}` references operand `in {operand_index}`, \
         out of bounds for kernel with {num_inputs} inputs"
    )]
    OperandIndexOutOfBounds {
        clause: &'static str,
        operand_index: usize,
        num_inputs: usize,
    },
    #[error(
        "schedule `reuse` on `in {operand_index}` requires operand to be consumed \
         in >= 2 stream passes, got {pass_count}"
    )]
    ReuseRequiresMultiPass {
        operand_index: usize,
        pass_count: usize,
    },
    #[error(
        "schedule `reuse = retain` on `in {operand_index}` requires static stream extents, \
         but axis `{axis}` has symbolic extent `{symbol}`"
    )]
    RetainRequiresStaticStreamAxis {
        operand_index: usize,
        axis: AxisId,
        symbol: String,
    },
    #[error("schedule `wait = stream_step` on `in {operand_index}` requires a gated operand")]
    StreamStepWaitOnUngatedOperand { operand_index: usize },
    #[error(
        "schedule `wait = stream_step` on `in {operand_index}` requires a consumer stream axis \
         matching a producer grid axis"
    )]
    StreamStepWaitWithoutMatchingProducerGrid { operand_index: usize },
}

// =======================================================================
// Per-Kernel Verification
// =======================================================================

/// Verifies that `kernel` carries a valid `mks.schedule` attribute:
///
/// - Every tile size is strictly positive and `grid` / `stream` axes are unique
///   and disjoint (via [`ScheduleAttr::verify`]).
/// - Every static kernel axis extent is strictly positive.
/// - `grid` and `stream` form an exact partition of the kernel's axes
///   (`grid ∪ stream == {d0..d{N-1}}`).
/// - Every reduction axis eliminated by a `ReduceOpInterface` op is placed in
///   `stream`, not `grid`.
/// - Every `grid` axis appears in every yielded output (`out_accesses`), so
///   distinct Tasks write disjoint output slices.
/// - Every `in <idx>` referenced by `wait` or `reuse` is in bounds for the
///   kernel's inputs.
/// - Every `reuse` entry targets an operand consumed in at least 2 stream
///   passes, and `reuse = retain` requires static extents along every stream
///   axis retained in SMEM across passes.
pub fn verify_kernel_schedule(ctx: &Context, kernel: KernelOp) -> Result<()> {
    let loc = kernel.loc(ctx);
    let Some(schedule) = kernel.schedule(ctx).map(|s| s.clone()) else {
        return verify_err!(loc, ScheduleVerifyErr::MissingSchedule);
    };

    // Positive tile sizes and axis uniqueness / disjointness within `grid` & `stream`.
    schedule.verify(ctx)?;

    let Some(axis_dims) = kernel.axis_dims(ctx) else {
        return verify_err!(loc, ScheduleVerifyErr::MalformedKernel);
    };
    let num_axes = axis_dims.len();

    // Reject zero/negative static extents so tile counts are always well-defined.
    for (idx, dim) in axis_dims.iter().enumerate() {
        if let Dim::Static(n) = *dim
            && n <= 0
        {
            let axis = AxisId::new(idx as u8).expect("verified kernel axis index");
            return verify_err!(
                loc,
                ScheduleVerifyErr::NonPositiveAxisExtent { axis, extent: n }
            );
        }
    }

    // Exact axis partition: `grid ∪ stream == {d0..d{N-1}}` (`grid ∩ stream == ∅` checked above).
    let grid_axes = schedule.grid_axes();
    let stream_axes = schedule.stream_axes();
    let scheduled_axes = grid_axes.union(stream_axes);

    for axis in scheduled_axes {
        if axis.index() >= num_axes {
            return verify_err!(loc, ScheduleVerifyErr::AxisOutOfBounds { axis, num_axes });
        }
    }
    for idx in 0..num_axes {
        let axis = AxisId::new(idx as u8).expect("verified kernel axis index");
        if !scheduled_axes.contains(axis) {
            return verify_err!(loc, ScheduleVerifyErr::MissingAxis { axis });
        }
    }

    // Every axis eliminated by a `ReduceOpInterface` op must be in `stream`, not `grid`.
    let body = kernel.get_body_block(ctx);
    for op in body.iter(ctx) {
        if Operation::is_op::<YieldOp>(op, ctx) {
            continue;
        }
        let op_dyn = Operation::get_op_dyn(op, ctx);
        if let Some(red) = op_cast::<dyn ReduceOpInterface>(&*op_dyn)
            && let Some(reduced) = red.reduced_axes(ctx)
        {
            for axis in reduced {
                if !stream_axes.contains(axis) {
                    return verify_err!(
                        op.deref(ctx).loc(),
                        ScheduleVerifyErr::ReductionAxisInGrid { axis }
                    );
                }
            }
        }
    }

    // Every `grid` axis must appear in every yielded output (`out_accesses`).
    let Some(out_accesses) = kernel.get_attr_out_accesses(ctx) else {
        return verify_err!(loc, ScheduleVerifyErr::MalformedKernel);
    };
    for (output_index, access) in out_accesses.accesses().iter().enumerate() {
        let out_axes = access.axis_set();
        for axis in grid_axes {
            if !out_axes.contains(axis) {
                return verify_err!(
                    loc,
                    ScheduleVerifyErr::GridAxisMissingFromOutput { axis, output_index }
                );
            }
        }
    }
    drop(out_accesses);

    // Operand index bounds for `wait` and `reuse`.
    let num_inputs = kernel.get_operation().deref(ctx).get_num_operands();
    for &operand_index in schedule.wait().keys() {
        if operand_index >= num_inputs {
            return verify_err!(
                loc,
                ScheduleVerifyErr::OperandIndexOutOfBounds {
                    clause: "wait",
                    operand_index,
                    num_inputs,
                }
            );
        }
    }
    for &operand_index in schedule.reuse_policies().keys() {
        if operand_index >= num_inputs {
            return verify_err!(
                loc,
                ScheduleVerifyErr::OperandIndexOutOfBounds {
                    clause: "reuse",
                    operand_index,
                    num_inputs,
                }
            );
        }
    }

    // `reuse` policy legality: requires >= 2 passes, and `retain` requires static
    // extents along every stream axis retained across passes (the multi-pass
    // axis and any stream axes nested inside it) so SMEM size is static.
    if !schedule.reuse_policies().is_empty() {
        let phases = derive_phases(ctx, kernel, &schedule);
        let Some(in_accesses) = kernel.get_attr_in_accesses(ctx) else {
            return verify_err!(loc, ScheduleVerifyErr::MalformedKernel);
        };
        let in_axes_per_opd: Vec<AxisSet> = in_accesses
            .accesses()
            .iter()
            .map(|a| a.axis_set())
            .collect();
        drop(in_accesses);

        for (&operand_index, &policy) in schedule.reuse_policies() {
            let pass_count = phases.input_pass_count(operand_index);
            if pass_count < 2 {
                return verify_err!(
                    loc,
                    ScheduleVerifyErr::ReuseRequiresMultiPass {
                        operand_index,
                        pass_count,
                    }
                );
            }
            if policy == ReusePolicy::Retain {
                let mut retained_stream = AxisSet::EMPTY;
                collect_retained_stream_axes(
                    &phases.root,
                    operand_index,
                    false,
                    &mut retained_stream,
                );
                for axis in retained_stream.intersection(in_axes_per_opd[operand_index]) {
                    if let Dim::Symbolic(sym) = &axis_dims[axis.index()] {
                        return verify_err!(
                            loc,
                            ScheduleVerifyErr::RetainRequiresStaticStreamAxis {
                                operand_index,
                                axis,
                                symbol: sym.to_string(),
                            }
                        );
                    }
                }
            }
        }
    }

    Ok(())
}

/// Collects every stream axis across which `operand_index` would have to be
/// retained in SMEM under `reuse = retain`: any stream level demanding
/// `operand_index` in `>= 2` passes plus any inner stream axes nested beneath it.
fn collect_retained_stream_axes(
    body: &PhaseBody,
    operand_index: usize,
    in_retained_subtree: bool,
    out: &mut AxisSet,
) {
    let PhaseBody::Stream(plan) = body else {
        return;
    };
    let pass_count = plan
        .passes
        .iter()
        .filter(|pass| pass.demanded_inputs.contains(&operand_index))
        .count();
    let retained_here = in_retained_subtree || pass_count >= 2;
    if retained_here {
        out.insert(plan.axis);
    }
    collect_retained_stream_axes(&plan.prologue, operand_index, retained_here, out);
    for pass in &plan.passes {
        collect_retained_stream_axes(&pass.body, operand_index, retained_here, out);
    }
    for inter in &plan.inter_pass {
        collect_retained_stream_axes(inter, operand_index, retained_here, out);
    }
    collect_retained_stream_axes(&plan.epilogue, operand_index, retained_here, out);
}

// =======================================================================
// Graph-Level Verification
// =======================================================================

/// Verifies every `mkf.kernel` in `graph` via [`verify_kernel_schedule`], checks
/// cross-kernel `wait = stream_step` eligibility (operand must be gated and
/// pair a producer `grid` axis with a consumer `stream` axis), and proves
/// compile-time constant cross-SM Event trigger counts across every gated edge,
/// returning the derived [`EventPlan`].
pub fn verify_scheduled_graph(ctx: &Context, graph: GraphOp) -> Result<EventPlan> {
    let entry = graph.get_entry_block(ctx);

    // 1. Every op in `graph` is a scheduled `mkf.kernel`, a scheduled structured op or
    //    `mkg.output`.
    for op in entry.iter(ctx) {
        if Operation::is_op::<OutputOp>(op, ctx) {
            continue;
        }
        if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
            verify_kernel_schedule(ctx, kernel)?;
        } else if is_schedulable_op(ctx, op) {
            verify_structured_op_schedule(ctx, op)?;
        } else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return verify_err!(
                op.deref(ctx).loc(),
                ScheduleVerifyErr::UnloweredOpInGraph { op_name }
            );
        }
    }

    // 2. Cross-kernel `wait = { in p: stream_step }` legality: `in p` must be
    //    gated and carry a consumer `stream` axis matching a producer `grid` axis.
    for op in entry.iter(ctx) {
        let Some(consumer) = Operation::get_op::<KernelOp>(op, ctx) else {
            continue;
        };
        let cons_sched = consumer.schedule(ctx).expect("verified above").clone();

        for (&operand_index, &granularity) in cons_sched.wait() {
            if granularity != WaitGranularity::StreamStep {
                continue;
            }
            let opd_val = op.deref(ctx).get_operand(operand_index);
            let Some((prod_op, prod_res_idx)) = find_producer_in_block(ctx, opd_val, entry) else {
                return verify_err!(
                    consumer.loc(ctx),
                    ScheduleVerifyErr::StreamStepWaitOnUngatedOperand { operand_index }
                );
            };
            let prod_sched = op_schedule(ctx, prod_op).expect("verified above");
            let p_accesses = op_producer_dim_accesses(ctx, prod_op, &prod_sched, prod_res_idx)
                .expect("verified producer");
            let c_entries = consumer
                .get_attr_in_accesses(ctx)
                .expect("verified kernel")
                .accesses()[operand_index]
                .entries()
                .to_vec();

            let has_matching_axis = p_accesses.iter().zip(&c_entries).any(|(p, &c)| {
                let AccessEntry::Axis(ca) = c else {
                    return false;
                };
                matches!(p, DimAccessPattern::Tiled { .. })
                    && matches!(cons_sched.placement(ca), Some(AxisPlacement::Stream { .. }))
            });

            if !has_matching_axis {
                return verify_err!(
                    consumer.loc(ctx),
                    ScheduleVerifyErr::StreamStepWaitWithoutMatchingProducerGrid { operand_index }
                );
            }
        }
    }

    // 3. Static footprint alignment & compile-time constant Event trigger counts.
    analyze_graph_events(ctx, graph)
}

/// The grid must have one axis per result dimension, tiled the way the op allows.
fn verify_structured_op_schedule(ctx: &Context, op: Ptr<Operation>) -> Result<()> {
    let loc = op.deref(ctx).loc().clone();
    let Some(schedule) = op_schedule(ctx, op) else {
        return verify_err!(loc, ScheduleVerifyErr::MissingSchedule);
    };
    schedule.verify(ctx)?;
    let op_dyn = Operation::get_op_dyn(op, ctx);
    let axes = op_cast::<dyn StructuredOpInterface>(&*op_dyn)
        .expect("caller checked the interface")
        .grid_axes(ctx);
    let result = op.deref(ctx).get_result(0);
    let shape = TensorType::of_value(ctx, result)?.shape().to_vec();
    let legal = schedule.stream().is_empty()
        && schedule.grid().len() == axes.len()
        && axes.len() == shape.len()
        && axes
            .iter()
            .zip(&shape)
            .zip(schedule.grid())
            .all(|((axis, extent), at)| match (axis, extent) {
                (GridAxis::Rows, _) => true,
                (GridAxis::Fixed(n), _) | (GridAxis::Whole, Dim::Static(n)) => at.tile_size == *n,
                (GridAxis::Whole, Dim::Symbolic(_)) => false,
            });
    if !legal {
        return verify_err!(loc, ScheduleVerifyErr::MalformedKernel);
    }
    Ok(())
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use common::{
        DType,
        test::{parse_type, parse_values},
    };
    use dialect_mkf::{
        access::{AccessEntry, AccessMap},
        attributes::AccessesAttr,
        axis::{AxisId, AxisSet},
        ops::{
            contract::ContractOp,
            elementwise::{CastOp, ReluOp},
            kernel::KernelOp,
        },
    };
    use dialect_mkg::ops::GraphOp;
    use pliron::{common_traits::Verify, context::Context, ident, op::Op, result::ExpectOk};

    use super::*;
    use crate::attributes::{AxisTile, ScheduleAttr};

    fn ax(n: u8) -> AxisId {
        AxisId::new(n).unwrap()
    }

    fn ae(n: u8) -> AccessEntry {
        AccessEntry::Axis(ax(n))
    }

    fn am(entries: Vec<AccessEntry>) -> AccessMap {
        AccessMap::new(entries).unwrap()
    }

    fn build_matmul_kernel(ctx: &mut Context, m_dim: &str, k_dim: &str, n_dim: &str) -> KernelOp {
        let a_ty = format!("mkg.tensor <[{m_dim}, {k_dim}], f16, gpu:0>");
        let b_ty = format!("mkg.tensor <[{k_dim}, {n_dim}], f16, gpu:0>");
        let y_ty = format!("mkg.tensor <[{m_dim}, {n_dim}], f16, gpu:0>");
        let in_vals = parse_values(ctx, &[&a_ty, &b_ty]);
        let out_ty = parse_type(ctx, &y_ty);
        let kernel = KernelOp::new(
            ctx,
            in_vals,
            vec![out_ty],
            AccessesAttr::new(vec![am(vec![ae(0), ae(2)]), am(vec![ae(2), ae(1)])]),
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]),
        )
        .expect_ok(ctx);

        let body = kernel.get_body_block(ctx);
        let a = body.deref(ctx).get_argument(0);
        let b = body.deref(ctx).get_argument(1);
        let acc = ContractOp::new(ctx, a, b, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
        acc.get_operation().insert_at_back(body, ctx);
        let cast = CastOp::new(ctx, acc.get_result_res(ctx), DType::F16).expect_ok(ctx);
        cast.get_operation().insert_at_back(body, ctx);
        kernel
            .set_yield(ctx, vec![cast.get_result_res(ctx)])
            .expect_ok(ctx);
        kernel.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
        kernel
    }

    fn assert_verify_err(res: Result<()>, expected: ScheduleVerifyErr) {
        let err = res.expect_err("expected verification failure");
        let got = err
            .err
            .downcast_ref::<ScheduleVerifyErr>()
            .unwrap_or_else(|| panic!("expected ScheduleVerifyErr, got: {:?}", err.err));
        assert_eq!(got, &expected);
    }

    /// Per-kernel verifier catches MissingSchedule, missing/out-of-bounds axes,
    /// reduction axis placed in `grid`, `grid` axis missing from a yielded
    /// output, zero static extent, operand index bounds, and `reuse` on a
    /// single-pass operand.
    #[test]
    fn verify_kernel_schedule_enforces_axis_output_operand_and_reuse_rules() {
        let ctx = &mut Context::new();
        let k = build_matmul_kernel(ctx, "B", "4096", "4096");

        // Missing schedule
        assert_verify_err(
            verify_kernel_schedule(ctx, k),
            ScheduleVerifyErr::MissingSchedule,
        );

        // Missing axis d2 from exact grid/stream partition
        k.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![],
            ),
        );
        assert_verify_err(
            verify_kernel_schedule(ctx, k),
            ScheduleVerifyErr::MissingAxis { axis: ax(2) },
        );

        // Out-of-bounds axis d3
        k.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![AxisTile::new(ax(2), 64), AxisTile::new(ax(3), 64)],
            ),
        );
        assert_verify_err(
            verify_kernel_schedule(ctx, k),
            ScheduleVerifyErr::AxisOutOfBounds {
                axis: ax(3),
                num_axes: 3,
            },
        );

        // Reduction axis d2 placed in grid instead of stream
        k.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![
                    AxisTile::new(ax(0), 128),
                    AxisTile::new(ax(1), 128),
                    AxisTile::new(ax(2), 64),
                ],
                vec![],
            ),
        );
        assert_verify_err(
            verify_kernel_schedule(ctx, k),
            ScheduleVerifyErr::ReductionAxisInGrid { axis: ax(2) },
        );

        // Operand index out of bounds
        k.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![AxisTile::new(ax(2), 64)],
            )
            .with_wait(2, WaitGranularity::StreamStep),
        );
        assert_verify_err(
            verify_kernel_schedule(ctx, k),
            ScheduleVerifyErr::OperandIndexOutOfBounds {
                clause: "wait",
                operand_index: 2,
                num_inputs: 2,
            },
        );

        // `reuse` on a single-pass operand
        k.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![AxisTile::new(ax(2), 64)],
            )
            .with_reuse(0, ReusePolicy::Reload),
        );
        assert_verify_err(
            verify_kernel_schedule(ctx, k),
            ScheduleVerifyErr::ReuseRequiresMultiPass {
                operand_index: 0,
                pass_count: 1,
            },
        );

        // Valid schedule passes
        k.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![AxisTile::new(ax(2), 64)],
            ),
        );
        verify_kernel_schedule(ctx, k).expect_ok(ctx);

        // Zero-extent static dim is rejected
        let k_zero = build_matmul_kernel(ctx, "B", "0", "4096");
        k_zero.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![AxisTile::new(ax(2), 64)],
            ),
        );
        assert_verify_err(
            verify_kernel_schedule(ctx, k_zero),
            ScheduleVerifyErr::NonPositiveAxisExtent {
                axis: ax(2),
                extent: 0,
            },
        );

        // Multi-output kernel yielding `{d0, d1}` and `{d0}` cannot put `d1` in grid
        let in_vals = parse_values(
            ctx,
            &[
                "mkg.tensor <[B, 4096], f16, gpu:0>",
                "mkg.tensor <[B], f16, gpu:0>",
            ],
        );
        let out0 = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let out1 = parse_type(ctx, "mkg.tensor <[B], f16, gpu:0>");
        let k_multi = KernelOp::new(
            ctx,
            in_vals,
            vec![out0, out1],
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)]), am(vec![ae(0)])]),
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)]), am(vec![ae(0)])]),
        )
        .expect_ok(ctx);
        let mbody = k_multi.get_body_block(ctx);
        let [marg0, marg1] = [0, 1].map(|i| mbody.deref(ctx).get_argument(i));
        let r0 = ReluOp::new(ctx, marg0).expect_ok(ctx);
        r0.get_operation().insert_at_back(mbody, ctx);
        let r1 = ReluOp::new(ctx, marg1).expect_ok(ctx);
        r1.get_operation().insert_at_back(mbody, ctx);
        k_multi
            .set_yield(ctx, vec![r0.get_result_res(ctx), r1.get_result_res(ctx)])
            .expect_ok(ctx);
        k_multi
            .get_operation()
            .deref(ctx)
            .verify(ctx)
            .expect_ok(ctx);

        k_multi.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![],
            ),
        );
        assert_verify_err(
            verify_kernel_schedule(ctx, k_multi),
            ScheduleVerifyErr::GridAxisMissingFromOutput {
                axis: ax(1),
                output_index: 1,
            },
        );
    }

    /// Graph-level verifier catches `wait = stream_step` on an ungated graph
    /// input and on a gated operand whose producer did not grid-tile the
    /// consumer's stream axis.
    #[test]
    fn verify_scheduled_graph_enforces_stream_step_wait_rules() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");

        let graph =
            GraphOp::new(ctx, ident!("stream_step_test"), vec![x_ty, w_ty, w_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [x, w1, w2] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));

        let mm_in = || AccessesAttr::new(vec![am(vec![ae(0), ae(2)]), am(vec![ae(2), ae(1)])]);
        let mm_out = || AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);

        let k1 = KernelOp::new(ctx, vec![x, w1], vec![x_ty], mm_in(), mm_out()).expect_ok(ctx);
        k1.get_operation().insert_at_back(entry, ctx);
        {
            let b = k1.get_body_block(ctx);
            let [a0, a1] = [0, 1].map(|i| b.deref(ctx).get_argument(i));
            let acc =
                ContractOp::new(ctx, a0, a1, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
            acc.get_operation().insert_at_back(b, ctx);
            let cast = CastOp::new(ctx, acc.get_result_res(ctx), DType::F16).expect_ok(ctx);
            cast.get_operation().insert_at_back(b, ctx);
            k1.set_yield(ctx, vec![cast.get_result_res(ctx)])
                .expect_ok(ctx);
        }

        let r = k1.get_operation().deref(ctx).get_result(0);
        let k2 = KernelOp::new(ctx, vec![r, w2], vec![x_ty], mm_in(), mm_out()).expect_ok(ctx);
        k2.get_operation().insert_at_back(entry, ctx);
        {
            let b = k2.get_body_block(ctx);
            let [a0, a1] = [0, 1].map(|i| b.deref(ctx).get_argument(i));
            let acc =
                ContractOp::new(ctx, a0, a1, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
            acc.get_operation().insert_at_back(b, ctx);
            let cast = CastOp::new(ctx, acc.get_result_res(ctx), DType::F16).expect_ok(ctx);
            cast.get_operation().insert_at_back(b, ctx);
            k2.set_yield(ctx, vec![cast.get_result_res(ctx)])
                .expect_ok(ctx);
        }
        let y = k2.get_operation().deref(ctx).get_result(0);
        graph.set_output(ctx, vec![y]).expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        // Case 1: `stream_step` on ungated `w1` (`in 1` of k1)
        k1.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![AxisTile::new(ax(2), 64)],
            )
            .with_wait(1, WaitGranularity::StreamStep),
        );
        k2.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![AxisTile::new(ax(2), 64)],
            ),
        );
        assert_verify_err(
            verify_scheduled_graph(ctx, graph).map(|_| ()),
            ScheduleVerifyErr::StreamStepWaitOnUngatedOperand { operand_index: 1 },
        );

        // Case 2: producer puts `d1` in `stream` (not `grid`), so consumer's
        // `stream_step` on `in 0` has no matching producer grid axis.
        k1.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128)],
                vec![AxisTile::new(ax(1), 128), AxisTile::new(ax(2), 64)],
            ),
        );
        k2.set_schedule(
            ctx,
            ScheduleAttr::new(
                vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
                vec![AxisTile::new(ax(2), 64)],
            )
            .with_wait(0, WaitGranularity::StreamStep),
        );
        assert_verify_err(
            verify_scheduled_graph(ctx, graph).map(|_| ()),
            ScheduleVerifyErr::StreamStepWaitWithoutMatchingProducerGrid { operand_index: 0 },
        );
    }
}
