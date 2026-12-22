//! Demand-driven (ALAP) Task phase derivation over scheduled `mkf.kernel` ops.
//!
//! An `mkf.kernel` body is a flat, loop-free SSA DAG. Given a [`ScheduleAttr`]
//! with ordered `stream` axes `[s_0, ..., s_{m-1}]` (outer-to-inner),
//! [`derive_phases`] derives each Task's sequential execution structure:
//!
//! - **Prologue:** ops independent of `s` (and inner stream axes) with
//!   `r_depth == 0`, running once before Pass 0.
//! - **Pass `p`:** reductions eliminating `s` at `r_depth == p + 1` plus any
//!   `s`-carrying yielded values at `r_depth == p`, together with all
//!   `s`/inner-stream-carrying ops and inputs demanded backward (ALAP) by them.
//! - **Inter-pass `p -> p + 1`:** non-stream ops with `0 < r_depth < num_passes`
//!   that feed a later pass.
//! - **Epilogue:** non-stream ops running once after the final pass.
//!
//! See `compiler/dialects/dialect-mks/docs/Design.md` §4 for the specification.

use std::collections::{BTreeSet, HashMap, HashSet};

use common::TypeExt;
use dialect_mkf::{
    axis::{AxisId, AxisSet},
    interfaces::ReduceOpInterface,
    ops::kernel::{KernelOp, YieldOp},
    types::FieldType,
};
use pliron::{
    context::{Context, Ptr},
    op::{Op, op_cast},
    operation::Operation,
    value::Value,
};

use crate::attributes::ScheduleAttr;

// =======================================================================
// Data Structures
// =======================================================================

/// Derived Task execution phases for one scheduled `mkf.kernel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelPhases {
    /// Top-level execution structure: [`PhaseBody::Flat`] when no stream axis
    /// is active (e.g. `stream = []`), or nested [`StreamPlan`]s outer-to-inner.
    pub root: PhaseBody,
    /// For each kernel input operand `0..num_inputs`, the maximum number of
    /// distinct passes in any single [`StreamPlan`] that demand that input.
    ///
    /// Used by schedule verification (`reuse = { in p: ... }` requires
    /// `pass_count >= 2`).
    pub input_pass_counts: Vec<usize>,
}

impl KernelPhases {
    /// Returns the derived multi-pass demand count for kernel input `operand_idx`
    /// (`0` if the input is not streamed or out of bounds).
    pub fn input_pass_count(&self, operand_idx: usize) -> usize {
        self.input_pass_counts
            .get(operand_idx)
            .copied()
            .unwrap_or(0)
    }
}

/// Execution body for a Task or for one phase/pass inside a [`StreamPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhaseBody {
    /// No further stream axes: ops execute once in topological order.
    Flat(Vec<Ptr<Operation>>),
    /// One sequential stream level over [`StreamPlan::axis`].
    Stream(Box<StreamPlan>),
}

impl PhaseBody {
    /// Returns `true` if this body executes no ops (`Flat([])`).
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Flat(ops) if ops.is_empty())
    }

    /// Returns the flat op slice if this body is [`PhaseBody::Flat`].
    pub fn as_flat(&self) -> Option<&[Ptr<Operation>]> {
        match self {
            Self::Flat(ops) => Some(ops),
            Self::Stream(_) => None,
        }
    }

    /// Returns the [`StreamPlan`] if this body is [`PhaseBody::Stream`].
    pub fn as_stream(&self) -> Option<&StreamPlan> {
        match self {
            Self::Stream(plan) => Some(plan),
            Self::Flat(_) => None,
        }
    }
}

/// Derived prologue, passes, inter-pass regions, and epilogue for one stream axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamPlan {
    /// Stream axis walked sequentially by this plan.
    pub axis: AxisId,
    /// Ops independent of `axis` with `r_depth == 0`, running once before Pass 0.
    pub prologue: PhaseBody,
    /// Ordered sequential passes `0..passes.len()` over `axis`.
    pub passes: Vec<StreamPass>,
    /// `inter_pass[p]` runs after `passes[p]` and before `passes[p + 1]`.
    /// Always has length `passes.len().saturating_sub(1)`.
    pub inter_pass: Vec<PhaseBody>,
    /// Ops independent of `axis` running once after the final pass.
    pub epilogue: PhaseBody,
}

/// One sequential pass over a stream axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamPass {
    /// Kernel input operand indices (`0..num_inputs`) demanded by this pass
    /// (carrying this stream axis or an inner stream axis).
    pub demanded_inputs: BTreeSet<usize>,
    /// Ops executed inside this pass (either [`PhaseBody::Flat`] or nested
    /// [`PhaseBody::Stream`] for inner stream axes).
    pub body: PhaseBody,
}

// =======================================================================
// Entry Point
// =======================================================================

/// Derives the sequential Task phase structure for a verified `mkf.kernel`
/// under `schedule`.
///
/// Assumes `kernel` is a verified [`KernelOp`] (every body value has
/// [`FieldType`] and the body terminates in [`YieldOp`]). Dead ops unreachable
/// from `mkf.yield` are excluded from all phases.
pub fn derive_phases(ctx: &Context, kernel: KernelOp, schedule: &ScheduleAttr) -> KernelPhases {
    let body = kernel.get_body_block(ctx);
    let num_inputs = body.deref(ctx).get_num_arguments();
    let arg_index: HashMap<Value, usize> = (0..num_inputs)
        .map(|i| (body.deref(ctx).get_argument(i), i))
        .collect();

    let body_ops: Vec<Ptr<Operation>> = body
        .iter(ctx)
        .filter(|&op| !Operation::is_op::<YieldOp>(op, ctx))
        .collect();

    let yield_values: Vec<Value> = kernel
        .yield_op(ctx)
        .map(|y| y.get_operation().deref(ctx).operands().collect())
        .unwrap_or_default();

    let stream_axes: Vec<AxisId> = schedule.stream().iter().map(|e| e.axis).collect();

    let root = derive_level(ctx, &body_ops, &yield_values, &stream_axes, &arg_index);

    let mut input_pass_counts = vec![0usize; num_inputs];
    collect_input_pass_counts(&root, &mut input_pass_counts);

    KernelPhases {
        root,
        input_pass_counts,
    }
}

// =======================================================================
// Recursive Level Derivation
// =======================================================================

fn derive_level(
    ctx: &Context,
    active_ops: &[Ptr<Operation>],
    demanded_outputs: &[Value],
    remaining_stream: &[AxisId],
    arg_index: &HashMap<Value, usize>,
) -> PhaseBody {
    // 1. Keep only ops reachable backward from `demanded_outputs` (in topological order).
    let live_set = compute_live_ops(ctx, active_ops, demanded_outputs);
    let live_ops: Vec<Ptr<Operation>> = active_ops
        .iter()
        .copied()
        .filter(|op| live_set.contains(op))
        .collect();

    let Some((&s, inner)) = remaining_stream.split_first() else {
        return PhaseBody::Flat(live_ops);
    };

    let mut level_axes = AxisSet::singleton(s);
    for &ax in inner {
        level_axes.insert(ax);
    }

    // 2. Forward topological walk: reduction depth `r_depth` along `s`.
    let mut r_depth: HashMap<Ptr<Operation>, usize> = HashMap::with_capacity(live_ops.len());
    let mut reduces_s: HashSet<Ptr<Operation>> = HashSet::new();

    for &op in &live_ops {
        let max_opd_depth = op
            .deref(ctx)
            .operands()
            .filter_map(|v| v.defining_op())
            .filter_map(|def| r_depth.get(&def).copied())
            .max()
            .unwrap_or(0);

        if op_reduces_axis(ctx, op, s) {
            reduces_s.insert(op);
            r_depth.insert(op, max_opd_depth + 1);
        } else {
            r_depth.insert(op, max_opd_depth);
        }
    }

    let value_r_depth = |v: Value| -> usize {
        v.defining_op()
            .and_then(|def| r_depth.get(&def).copied())
            .unwrap_or(0)
    };

    // 3. Collect pass seeds for `s`:
    //    - reductions eliminating `s` seed pass `r_depth - 1`;
    //    - `demanded_outputs` carrying `s` seed pass `r_depth` (e.g. streamed
    //      free outputs with zero reductions, or post-reduction streamed outputs).
    let mut reduction_seeds: Vec<(usize, Ptr<Operation>)> = Vec::new();
    let mut output_seeds: Vec<(usize, Value)> = Vec::new();
    let mut max_pass: Option<usize> = None;

    for &op in &live_ops {
        if reduces_s.contains(&op) {
            let p = r_depth[&op] - 1;
            reduction_seeds.push((p, op));
            max_pass = Some(max_pass.map_or(p, |m| m.max(p)));
        }
    }

    for &val in demanded_outputs {
        if value_axes(ctx, val).contains(s) {
            let p = value_r_depth(val);
            output_seeds.push((p, val));
            max_pass = Some(max_pass.map_or(p, |m| m.max(p)));
        }
    }

    // If nothing at this level carries or reduces `s`, skip `s` and recurse inward.
    let Some(last_pass) = max_pass else {
        return derive_level(ctx, &live_ops, demanded_outputs, inner, arg_index);
    };
    let num_passes = last_pass + 1;

    // 4. Backward ALAP demand propagation per pass `p in 0..num_passes`.
    let mut pass_op_sets: Vec<HashSet<Ptr<Operation>>> = vec![HashSet::new(); num_passes];
    let mut pass_inputs: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_passes];
    let mut pass_seed_outputs: Vec<Vec<Value>> = vec![Vec::new(); num_passes];

    for p in 0..num_passes {
        let mut worklist: Vec<Value> = Vec::new();

        for &(seed_p, red_op) in &reduction_seeds {
            if seed_p == p {
                pass_op_sets[p].insert(red_op);
                let op_ref = red_op.deref(ctx);
                worklist.extend(op_ref.operands());
                for res_idx in 0..op_ref.get_num_results() {
                    push_unique(&mut pass_seed_outputs[p], op_ref.get_result(res_idx));
                }
            }
        }

        for &(seed_p, out_val) in &output_seeds {
            if seed_p == p {
                push_unique(&mut pass_seed_outputs[p], out_val);
                if let Some(&in_idx) = arg_index.get(&out_val) {
                    pass_inputs[p].insert(in_idx);
                } else if let Some(def_op) = out_val.defining_op()
                    && live_set.contains(&def_op)
                    && !reduces_s.contains(&def_op)
                    && pass_op_sets[p].insert(def_op)
                {
                    worklist.extend(def_op.deref(ctx).operands());
                }
            }
        }

        while let Some(val) = worklist.pop() {
            // Values carrying neither `s` nor any inner stream axis live outside
            // this stream loop (prologue or inter-pass): stop tracing backward.
            if value_axes(ctx, val).intersection(level_axes).is_empty() {
                continue;
            }
            if let Some(&in_idx) = arg_index.get(&val) {
                pass_inputs[p].insert(in_idx);
                continue;
            }
            if let Some(def_op) = val.defining_op() {
                if !live_set.contains(&def_op) || reduces_s.contains(&def_op) {
                    continue;
                }
                if pass_op_sets[p].insert(def_op) {
                    worklist.extend(def_op.deref(ctx).operands());
                }
            }
        }
    }

    // 5. Partition non-pass live ops into prologue, inter-pass, and epilogue.
    let mut non_pass_set: HashSet<Ptr<Operation>> = HashSet::new();
    for &op in &live_ops {
        if !pass_op_sets.iter().any(|set| set.contains(&op)) {
            non_pass_set.insert(op);
        }
    }

    // Non-pass ops with `0 < r_depth < num_passes` that transitively feed any
    // pass `q >= 1` belong in `inter_pass[r_depth - 1]`; those that only feed
    // `demanded_outputs` wait until `epilogue`.
    let feeds_later_pass = compute_feeds_later_pass(ctx, &pass_op_sets, &non_pass_set, &r_depth);

    let mut prologue_ops: Vec<Ptr<Operation>> = Vec::new();
    let mut inter_pass_ops: Vec<Vec<Ptr<Operation>>> = vec![Vec::new(); num_passes - 1];
    let mut epilogue_ops: Vec<Ptr<Operation>> = Vec::new();

    for &op in &live_ops {
        if !non_pass_set.contains(&op) {
            continue;
        }
        let d = r_depth[&op];
        if d == 0 {
            prologue_ops.push(op);
        } else if d < num_passes && feeds_later_pass.contains(&op) {
            inter_pass_ops[d - 1].push(op);
        } else {
            epilogue_ops.push(op);
        }
    }

    // A pass may have claimed an op that a non-pass group also needs (e.g. `relu(x)`
    // over an inner stream axis, read by both a hoisted reduction and this pass).
    // Inner-axis tiles are not kept across phases, so each group recomputes them.
    let with_inner_inputs = |group: &[Ptr<Operation>]| -> Vec<Ptr<Operation>> {
        let mut closed: HashSet<Ptr<Operation>> = group.iter().copied().collect();
        let mut worklist: Vec<Ptr<Operation>> = group.to_vec();
        while let Some(op) = worklist.pop() {
            for opd in op.deref(ctx).operands() {
                let axes = value_axes(ctx, opd);
                if axes.contains(s) || axes.intersection(level_axes).is_empty() {
                    continue;
                }
                if let Some(def) = opd.defining_op()
                    && live_set.contains(&def)
                    && !reduces_s.contains(&def)
                    && closed.insert(def)
                {
                    worklist.push(def);
                }
            }
        }
        live_ops
            .iter()
            .copied()
            .filter(|op| closed.contains(op))
            .collect()
    };

    // 6. Recurse into `inner` for prologue, each pass, each inter-pass, and epilogue.
    let prologue_outputs = subgroup_outputs(ctx, &live_ops, demanded_outputs, &prologue_ops);
    let prologue = derive_level(
        ctx,
        &with_inner_inputs(&prologue_ops),
        &prologue_outputs,
        inner,
        arg_index,
    );

    let passes: Vec<StreamPass> = (0..num_passes)
        .map(|p| {
            let pass_ops: Vec<Ptr<Operation>> = live_ops
                .iter()
                .copied()
                .filter(|op| pass_op_sets[p].contains(op))
                .collect();
            let body = derive_level(ctx, &pass_ops, &pass_seed_outputs[p], inner, arg_index);
            StreamPass {
                demanded_inputs: std::mem::take(&mut pass_inputs[p]),
                body,
            }
        })
        .collect();

    let inter_pass: Vec<PhaseBody> = inter_pass_ops
        .into_iter()
        .map(|ops| {
            let outputs = subgroup_outputs(ctx, &live_ops, demanded_outputs, &ops);
            derive_level(ctx, &with_inner_inputs(&ops), &outputs, inner, arg_index)
        })
        .collect();

    let epilogue_outputs = subgroup_outputs(ctx, &live_ops, demanded_outputs, &epilogue_ops);
    let epilogue = derive_level(
        ctx,
        &with_inner_inputs(&epilogue_ops),
        &epilogue_outputs,
        inner,
        arg_index,
    );

    PhaseBody::Stream(Box::new(StreamPlan {
        axis: s,
        prologue,
        passes,
        inter_pass,
        epilogue,
    }))
}

// =======================================================================
// Helpers
// =======================================================================

fn value_axes(ctx: &Context, val: Value) -> AxisSet {
    FieldType::of_value(ctx, val)
        .expect("verified mkf.kernel body values must have mkf.field type")
        .axes()
}

fn op_reduces_axis(ctx: &Context, op: Ptr<Operation>, axis: AxisId) -> bool {
    let op_dyn = Operation::get_op_dyn(op, ctx);
    op_cast::<dyn ReduceOpInterface>(&*op_dyn)
        .and_then(|red| red.reduced_axes(ctx))
        .is_some_and(|axes| axes.contains(axis))
}

fn compute_live_ops(
    ctx: &Context,
    active_ops: &[Ptr<Operation>],
    demanded_outputs: &[Value],
) -> HashSet<Ptr<Operation>> {
    let active_set: HashSet<Ptr<Operation>> = active_ops.iter().copied().collect();
    let mut live: HashSet<Ptr<Operation>> = HashSet::new();
    let mut worklist: Vec<Value> = demanded_outputs.to_vec();

    while let Some(val) = worklist.pop() {
        if let Some(def_op) = val.defining_op()
            && active_set.contains(&def_op)
            && live.insert(def_op)
        {
            worklist.extend(def_op.deref(ctx).operands());
        }
    }
    live
}

fn compute_feeds_later_pass(
    ctx: &Context,
    pass_op_sets: &[HashSet<Ptr<Operation>>],
    non_pass_set: &HashSet<Ptr<Operation>>,
    r_depth: &HashMap<Ptr<Operation>, usize>,
) -> HashSet<Ptr<Operation>> {
    let mut feeds: HashSet<Ptr<Operation>> = HashSet::new();
    let mut worklist: Vec<Ptr<Operation>> = Vec::new();

    for pass_set in pass_op_sets.iter().skip(1) {
        for &op in pass_set {
            for opd in op.deref(ctx).operands() {
                if let Some(def_op) = opd.defining_op()
                    && non_pass_set.contains(&def_op)
                    && r_depth[&def_op] > 0
                    && feeds.insert(def_op)
                {
                    worklist.push(def_op);
                }
            }
        }
    }

    while let Some(op) = worklist.pop() {
        for opd in op.deref(ctx).operands() {
            if let Some(def_op) = opd.defining_op()
                && non_pass_set.contains(&def_op)
                && r_depth[&def_op] > 0
                && feeds.insert(def_op)
            {
                worklist.push(def_op);
            }
        }
    }

    feeds
}

/// Returns every value produced by an op in `group_ops` that is either in
/// `demanded_outputs` or consumed by an op in `live_ops` outside `group_ops`.
fn subgroup_outputs(
    ctx: &Context,
    live_ops: &[Ptr<Operation>],
    demanded_outputs: &[Value],
    group_ops: &[Ptr<Operation>],
) -> Vec<Value> {
    if group_ops.is_empty() {
        return Vec::new();
    }
    let group_set: HashSet<Ptr<Operation>> = group_ops.iter().copied().collect();
    let mut outputs: Vec<Value> = Vec::new();

    for &val in demanded_outputs {
        if val
            .defining_op()
            .is_some_and(|def| group_set.contains(&def))
        {
            push_unique(&mut outputs, val);
        }
    }
    for &op in live_ops {
        if group_set.contains(&op) {
            continue;
        }
        for opd in op.deref(ctx).operands() {
            if opd
                .defining_op()
                .is_some_and(|def| group_set.contains(&def))
            {
                push_unique(&mut outputs, opd);
            }
        }
    }

    outputs
}

fn push_unique(vec: &mut Vec<Value>, val: Value) {
    if !vec.contains(&val) {
        vec.push(val);
    }
}

fn collect_input_pass_counts(body: &PhaseBody, counts: &mut [usize]) {
    let PhaseBody::Stream(plan) = body else {
        return;
    };

    let mut per_input = vec![0usize; counts.len()];
    for pass in &plan.passes {
        for &in_idx in &pass.demanded_inputs {
            if let Some(slot) = per_input.get_mut(in_idx) {
                *slot += 1;
            }
        }
    }
    for (max_count, level_count) in counts.iter_mut().zip(per_input) {
        *max_count = (*max_count).max(level_count);
    }

    collect_input_pass_counts(&plan.prologue, counts);
    for pass in &plan.passes {
        collect_input_pass_counts(&pass.body, counts);
    }
    for inter in &plan.inter_pass {
        collect_input_pass_counts(inter, counts);
    }
    collect_input_pass_counts(&plan.epilogue, counts);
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
        interfaces::ElementwiseOpInterface,
        ops::{
            contract::ContractOp,
            elementwise::{cast::CastOp, relu::ReluOp},
            kernel::KernelOp,
        },
        types::FieldType,
    };
    use pliron::{
        builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
        common_traits::Verify,
        context::Context,
        derive::{op_interface_impl, pliron_op},
        op::Op,
        operation::Operation,
        opts::dce::SideEffects,
        result::{ExpectOk, Result},
        value::Value,
    };

    use super::*;
    use crate::attributes::AxisTile;

    // Test-only elementwise ops exercising 0-ary prologue constants and binary
    // broadcast joins (multi-pass / outer-invariant reduction) before `mkf.const`
    // and `mkf.mul` are added to `dialect-mkf`.
    #[pliron_op(
        name = "test_phases.const",
        format = "` : ` type($0)",
        results = (res: FieldType),
        interfaces = [OneResultInterface, NOpdsInterface<0>, ElementwiseOpInterface],
    )]
    #[derive(Debug)]
    struct TestConstOp;

    impl TestConstOp {
        fn new(ctx: &mut Context, dtype: DType) -> Self {
            let res_ty = FieldType::get(ctx, AxisSet::EMPTY, dtype);
            let op = Operation::new(
                ctx,
                Self::get_concrete_op_info(),
                vec![res_ty.into()],
                vec![],
                vec![],
                0,
            );
            Self { op }
        }
    }

    impl Verify for TestConstOp {
        fn verify(&self, _ctx: &Context) -> Result<()> {
            Ok(())
        }
    }

    #[op_interface_impl]
    impl SideEffects for TestConstOp {
        fn has_side_effects(&self, _: &Context) -> bool {
            false
        }
    }

    #[pliron_op(
        name = "test_phases.mul",
        format = "`(` $0 `, ` $1 `) : ` type($0)",
        operands = (lhs: FieldType, rhs: FieldType),
        results = (res: FieldType),
        interfaces = [OneResultInterface, NOpdsInterface<2>, ElementwiseOpInterface],
    )]
    #[derive(Debug)]
    struct TestMulOp;

    impl TestMulOp {
        fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self {
            let (axes, dtype) = {
                let l = FieldType::of_value(ctx, lhs).expect("lhs field");
                let r = FieldType::of_value(ctx, rhs).expect("rhs field");
                (l.axes().union(r.axes()), l.dtype())
            };
            let res_ty = FieldType::get(ctx, axes, dtype);
            let op = Operation::new(
                ctx,
                Self::get_concrete_op_info(),
                vec![res_ty.into()],
                vec![lhs, rhs],
                vec![],
                0,
            );
            Self { op }
        }
    }

    impl Verify for TestMulOp {
        fn verify(&self, _ctx: &Context) -> Result<()> {
            Ok(())
        }
    }

    #[op_interface_impl]
    impl SideEffects for TestMulOp {
        fn has_side_effects(&self, _: &Context) -> bool {
            false
        }
    }

    fn ax(n: u8) -> AxisId {
        AxisId::new(n).unwrap()
    }

    fn ae(n: u8) -> AccessEntry {
        AccessEntry::Axis(ax(n))
    }

    fn am(entries: Vec<AccessEntry>) -> AccessMap {
        AccessMap::new(entries).unwrap()
    }

    fn build_matmul_relu(
        ctx: &mut Context,
    ) -> (KernelOp, Ptr<Operation>, Ptr<Operation>, Ptr<Operation>) {
        let in_vals = parse_values(
            ctx,
            &[
                "mkg.tensor <[B, 4096], f16, gpu:0>",
                "mkg.tensor <[4096, 4096], f16, gpu:0>",
            ],
        );
        let out_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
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
        let relu = ReluOp::new(ctx, cast.get_result_res(ctx)).expect_ok(ctx);
        relu.get_operation().insert_at_back(body, ctx);
        kernel
            .set_yield(ctx, vec![relu.get_result_res(ctx)])
            .expect_ok(ctx);
        kernel.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        (
            kernel,
            acc.get_operation(),
            cast.get_operation(),
            relu.get_operation(),
        )
    }

    /// Single-pass `MatMul + ReLU`: single pass over `d2`, `contract` in Pass 0
    /// demanding `{0, 1}`, `cast` + `relu` in epilogue, `input_pass_counts = [1, 1]`.
    #[test]
    fn single_pass_contraction_with_epilogue() {
        let ctx = &mut Context::new();
        let (kernel, acc, cast, relu) = build_matmul_relu(ctx);
        let sched = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
            vec![AxisTile::new(ax(2), 64)],
        );

        let phases = derive_phases(ctx, kernel, &sched);
        assert_eq!(phases.input_pass_counts, vec![1, 1]);

        let plan = phases.root.as_stream().expect("StreamPlan over d2");
        assert_eq!(plan.axis, ax(2));
        assert!(plan.prologue.is_empty());
        assert_eq!(plan.passes.len(), 1);
        assert_eq!(plan.passes[0].demanded_inputs, BTreeSet::from([0, 1]));
        assert_eq!(plan.passes[0].body.as_flat(), Some(&[acc][..]));
        assert!(plan.inter_pass.is_empty());
        assert_eq!(plan.epilogue.as_flat(), Some(&[cast, relu][..]));
    }

    /// Pure elementwise kernel with `stream = []` produces a single `Flat` body
    /// and zero stream pass counts (catches empty-stream crashes / bogus StreamPlan).
    #[test]
    fn elementwise_empty_stream_is_flat() {
        let ctx = &mut Context::new();
        let in_vals = parse_values(ctx, &["mkg.tensor <[B, 4096], f32, gpu:0>"]);
        let out_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let kernel = KernelOp::new(
            ctx,
            in_vals,
            vec![out_ty],
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]),
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]),
        )
        .expect_ok(ctx);

        let body = kernel.get_body_block(ctx);
        let x = body.deref(ctx).get_argument(0);
        let cast = CastOp::new(ctx, x, DType::F16).expect_ok(ctx);
        cast.get_operation().insert_at_back(body, ctx);
        let relu = ReluOp::new(ctx, cast.get_result_res(ctx)).expect_ok(ctx);
        relu.get_operation().insert_at_back(body, ctx);
        kernel
            .set_yield(ctx, vec![relu.get_result_res(ctx)])
            .expect_ok(ctx);
        kernel.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let sched = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
            vec![],
        );

        let phases = derive_phases(ctx, kernel, &sched);
        assert_eq!(phases.input_pass_counts, vec![0]);
        assert_eq!(
            phases.root.as_flat(),
            Some(&[cast.get_operation(), relu.get_operation()][..])
        );
    }

    /// Streamed free output (`grid = [d0], stream = [d1]`, zero reductions):
    /// catches seeding passes solely from `ReduceOpInterface` and dropping the op.
    #[test]
    fn streamed_free_output_without_reduction() {
        let ctx = &mut Context::new();
        let in_vals = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"]);
        let out_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let kernel = KernelOp::new(
            ctx,
            in_vals,
            vec![out_ty],
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]),
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]),
        )
        .expect_ok(ctx);

        let body = kernel.get_body_block(ctx);
        let x = body.deref(ctx).get_argument(0);
        let relu = ReluOp::new(ctx, x).expect_ok(ctx);
        relu.get_operation().insert_at_back(body, ctx);
        kernel
            .set_yield(ctx, vec![relu.get_result_res(ctx)])
            .expect_ok(ctx);
        kernel.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let sched = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 128)],
            vec![AxisTile::new(ax(1), 64)],
        );

        let phases = derive_phases(ctx, kernel, &sched);
        assert_eq!(phases.input_pass_counts, vec![1]);

        let plan = phases.root.as_stream().expect("StreamPlan over d1");
        assert_eq!(plan.axis, ax(1));
        assert!(plan.prologue.is_empty());
        assert_eq!(plan.passes.len(), 1);
        assert_eq!(plan.passes[0].demanded_inputs, BTreeSet::from([0]));
        assert_eq!(
            plan.passes[0].body.as_flat(),
            Some(&[relu.get_operation()][..])
        );
        assert!(plan.epilogue.is_empty());
    }

    /// Nested stream `grid = [d0], stream = [d1, d2]` on `MatMul + ReLU`:
    /// catches naive "any stream axis => inside inner loop" (putting `relu` in
    /// `d2`'s pass) and catches double-counting `input_pass_counts` across levels.
    #[test]
    fn nested_stream_axes_places_inner_epilogue_inside_outer_pass() {
        let ctx = &mut Context::new();
        let (kernel, acc, cast, relu) = build_matmul_relu(ctx);
        let sched = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 128)],
            vec![AxisTile::new(ax(1), 128), AxisTile::new(ax(2), 64)],
        );

        let phases = derive_phases(ctx, kernel, &sched);
        assert_eq!(phases.input_pass_counts, vec![1, 1]);

        let outer = phases.root.as_stream().expect("outer StreamPlan over d1");
        assert_eq!(outer.axis, ax(1));
        assert!(outer.prologue.is_empty());
        assert!(outer.epilogue.is_empty());
        assert_eq!(outer.passes.len(), 1);
        assert_eq!(outer.passes[0].demanded_inputs, BTreeSet::from([0, 1]));

        let inner = outer.passes[0]
            .body
            .as_stream()
            .expect("inner StreamPlan over d2");
        assert_eq!(inner.axis, ax(2));
        assert!(inner.prologue.is_empty());
        assert_eq!(inner.passes.len(), 1);
        assert_eq!(inner.passes[0].demanded_inputs, BTreeSet::from([0, 1]));
        assert_eq!(inner.passes[0].body.as_flat(), Some(&[acc][..]));
        assert_eq!(inner.epilogue.as_flat(), Some(&[cast, relu][..]));
    }

    /// 2-pass kernel modeled after uncommuted `RMSNorm -> MatMul` plus a prologue
    /// constant and grid-only epilogue bias:
    /// - Catches forward/ASAP loading of Pass-1-only weight `w` (`in 1`) in Pass 0.
    /// - Catches putting `r_depth == 0` constant `scale` in epilogue instead of prologue.
    /// - Catches dropping `inter_pass[0]` (`cast(ss)` -> `relu`) or placing it in epilogue.
    /// - Verifies `input_pass_counts == [2, 1, 0]` (`x` shared, `w` Pass 1 only, `bias` grid-only).
    #[test]
    fn two_pass_alap_delays_pass1_input_and_separates_all_phases() {
        let ctx = &mut Context::new();
        let in_vals = parse_values(
            ctx,
            &[
                "mkg.tensor <[B, 4096], f16, gpu:0>",    // in 0: x {d0, d2}
                "mkg.tensor <[4096, 4096], f16, gpu:0>", // in 1: w {d2, d1}
                "mkg.tensor <[4096], f16, gpu:0>",       // in 2: bias {d1} (grid-only)
            ],
        );
        let out_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let kernel = KernelOp::new(
            ctx,
            in_vals,
            vec![out_ty],
            AccessesAttr::new(vec![
                am(vec![ae(0), ae(2)]),
                am(vec![ae(2), ae(1)]),
                am(vec![ae(1)]),
            ]),
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]),
        )
        .expect_ok(ctx);

        let body = kernel.get_body_block(ctx);
        let x = body.deref(ctx).get_argument(0);
        let w = body.deref(ctx).get_argument(1);
        let bias = body.deref(ctx).get_argument(2);

        // Prologue: scalar constant (r_depth = 0, no d2), consumed inside Pass 0.
        let scale = TestConstOp::new(ctx, DType::F16);
        scale.get_operation().insert_at_back(body, ctx);

        // Pass 0: xs = x * scale, ss = contract(xs, x) reduce {d2} : {d0}
        let xs = TestMulOp::new(ctx, x, scale.get_result_res(ctx));
        xs.get_operation().insert_at_back(body, ctx);
        let xs_val = xs.get_result_res(ctx);
        let ss =
            ContractOp::new(ctx, xs_val, x, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
        ss.get_operation().insert_at_back(body, ctx);

        // Inter-pass 0 -> 1: ss_f16 = cast(ss), inv = relu(ss_f16) : {d0}
        let ss_f16 = CastOp::new(ctx, ss.get_result_res(ctx), DType::F16).expect_ok(ctx);
        ss_f16.get_operation().insert_at_back(body, ctx);
        let inv = ReluOp::new(ctx, ss_f16.get_result_res(ctx)).expect_ok(ctx);
        inv.get_operation().insert_at_back(body, ctx);

        // Pass 1: nx = x * inv, acc = contract(nx, w) reduce {d2} : {d0, d1}
        let nx = TestMulOp::new(ctx, x, inv.get_result_res(ctx));
        nx.get_operation().insert_at_back(body, ctx);
        let nx_val = nx.get_result_res(ctx);
        let acc =
            ContractOp::new(ctx, nx_val, w, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
        acc.get_operation().insert_at_back(body, ctx);

        // Epilogue: acc_f16 = cast(acc), out = acc_f16 * bias : {d0, d1}
        let acc_f16 = CastOp::new(ctx, acc.get_result_res(ctx), DType::F16).expect_ok(ctx);
        acc_f16.get_operation().insert_at_back(body, ctx);
        let out = TestMulOp::new(ctx, acc_f16.get_result_res(ctx), bias);
        out.get_operation().insert_at_back(body, ctx);

        kernel
            .set_yield(ctx, vec![out.get_result_res(ctx)])
            .expect_ok(ctx);
        kernel.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let sched = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
            vec![AxisTile::new(ax(2), 64)],
        );

        let phases = derive_phases(ctx, kernel, &sched);
        assert_eq!(phases.input_pass_counts, vec![2, 1, 0]);

        let plan = phases.root.as_stream().expect("StreamPlan over d2");
        assert_eq!(plan.axis, ax(2));
        assert_eq!(plan.prologue.as_flat(), Some(&[scale.get_operation()][..]));

        assert_eq!(plan.passes.len(), 2);
        // Pass 0 demands ONLY x (in 0) — w (in 1) must NOT be loaded in Pass 0.
        assert_eq!(plan.passes[0].demanded_inputs, BTreeSet::from([0]));
        assert_eq!(
            plan.passes[0].body.as_flat(),
            Some(&[xs.get_operation(), ss.get_operation()][..])
        );
        // Inter-pass 0 -> 1 holds cast(ss) and relu(ss_f16).
        assert_eq!(plan.inter_pass.len(), 1);
        assert_eq!(
            plan.inter_pass[0].as_flat(),
            Some(&[ss_f16.get_operation(), inv.get_operation()][..])
        );
        // Pass 1 demands x (in 0) and w (in 1), NOT grid-only bias (in 2).
        assert_eq!(plan.passes[1].demanded_inputs, BTreeSet::from([0, 1]));
        assert_eq!(
            plan.passes[1].body.as_flat(),
            Some(&[nx.get_operation(), acc.get_operation()][..])
        );
        // Epilogue holds cast(acc) and out.
        assert_eq!(
            plan.epilogue.as_flat(),
            Some(&[acc_f16.get_operation(), out.get_operation()][..])
        );
    }

    /// Catches losing `r = relu(a)` when both the hoisted `ss` and the `d1` pass read
    /// it: the pass claimed it, and the prologue then reduced a tile nobody computed.
    #[test]
    fn hoisted_reduction_keeps_input_it_shares_with_a_pass() {
        let ctx = &mut Context::new();
        let in_vals = parse_values(
            ctx,
            &[
                "mkg.tensor <[B, 4096], f16, gpu:0>",
                "mkg.tensor <[4096, 4096], f16, gpu:0>",
            ],
        );
        let out_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f32, gpu:0>");
        let kernel = KernelOp::new(
            ctx,
            in_vals,
            vec![out_ty],
            AccessesAttr::new(vec![am(vec![ae(0), ae(2)]), am(vec![ae(2), ae(1)])]),
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]),
        )
        .expect_ok(ctx);
        let body = kernel.get_body_block(ctx);
        let [a, b] = [0, 1].map(|i| body.deref(ctx).get_argument(i));

        let relu = ReluOp::new(ctx, a).expect_ok(ctx);
        relu.get_operation().insert_at_back(body, ctx);
        let r = relu.get_result_res(ctx);
        let d2 = AxisSet::singleton(ax(2));
        let ss = ContractOp::new(ctx, r, r, d2, DType::F32).expect_ok(ctx);
        ss.get_operation().insert_at_back(body, ctx);
        let acc = ContractOp::new(ctx, r, b, d2, DType::F32).expect_ok(ctx);
        acc.get_operation().insert_at_back(body, ctx);
        let out = TestMulOp::new(ctx, acc.get_result_res(ctx), ss.get_result_res(ctx));
        out.get_operation().insert_at_back(body, ctx);
        kernel
            .set_yield(ctx, vec![out.get_result_res(ctx)])
            .expect_ok(ctx);

        let sched = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 128)],
            vec![AxisTile::new(ax(1), 128), AxisTile::new(ax(2), 64)],
        );
        let phases = derive_phases(ctx, kernel, &sched);
        let outer = phases.root.as_stream().expect("outer StreamPlan over d1");
        let hoisted = outer.prologue.as_stream().expect("`ss` streams over d2");
        assert_eq!(
            hoisted.passes[0].body.as_flat(),
            Some(&[relu.get_operation(), ss.get_operation()][..])
        );
    }

    /// Under `stream = [d1, d2]`, an inner `d2`-reduction producing `{d0}` (no
    /// `d1`) is hoisted into `d1`'s prologue (as a `Stream(d2)` plan) rather
    /// than recomputed on every `d1` step or dropped.
    #[test]
    fn hoists_outer_invariant_inner_reduction_into_outer_prologue() {
        let ctx = &mut Context::new();
        let in_vals = parse_values(
            ctx,
            &[
                "mkg.tensor <[B, 4096], f16, gpu:0>",
                "mkg.tensor <[4096, 4096], f16, gpu:0>",
            ],
        );
        let out_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f32, gpu:0>");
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

        let ss = ContractOp::new(ctx, a, a, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
        ss.get_operation().insert_at_back(body, ctx);
        let acc = ContractOp::new(ctx, a, b, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
        acc.get_operation().insert_at_back(body, ctx);
        let out = TestMulOp::new(ctx, acc.get_result_res(ctx), ss.get_result_res(ctx));
        out.get_operation().insert_at_back(body, ctx);

        kernel
            .set_yield(ctx, vec![out.get_result_res(ctx)])
            .expect_ok(ctx);
        kernel.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let sched = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 128)],
            vec![AxisTile::new(ax(1), 128), AxisTile::new(ax(2), 64)],
        );

        let phases = derive_phases(ctx, kernel, &sched);
        let outer = phases.root.as_stream().expect("outer StreamPlan over d1");
        assert_eq!(outer.axis, ax(1));

        // `ss` reduces `d2` into `{d0}` (independent of `d1`), so it runs once
        // in `d1`'s prologue as a `d2` stream.
        let prologue_d2 = outer
            .prologue
            .as_stream()
            .expect("d1 prologue runs StreamPlan over d2 for `ss`");
        assert_eq!(prologue_d2.axis, ax(2));
        assert_eq!(prologue_d2.passes.len(), 1);
        assert_eq!(prologue_d2.passes[0].demanded_inputs, BTreeSet::from([0]));
        assert_eq!(
            prologue_d2.passes[0].body.as_flat(),
            Some(&[ss.get_operation()][..])
        );

        // `d1` Pass 0 runs `d2` Pass 0 (`acc`) + `d2` Epilogue (`out`).
        assert_eq!(outer.passes.len(), 1);
        let inner_d2 = outer.passes[0]
            .body
            .as_stream()
            .expect("d1 pass 0 runs StreamPlan over d2");
        assert_eq!(inner_d2.axis, ax(2));
        assert_eq!(inner_d2.passes.len(), 1);
        assert_eq!(
            inner_d2.passes[0].body.as_flat(),
            Some(&[acc.get_operation()][..])
        );
        assert_eq!(
            inner_d2.epilogue.as_flat(),
            Some(&[out.get_operation()][..])
        );
    }
}
