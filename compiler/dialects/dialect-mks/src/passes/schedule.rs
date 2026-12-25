//! Target-neutral scheduling pass (`ScheduleKernels` / `schedule_graph`).
//!
//! Attaches `#mks.schedule` attributes onto every `mkf.kernel` inside an
//! `mkg.graph` using caller-supplied tunable parameters ([`ScheduleConfig`],
//! Design Criterion 8), then proves all per-kernel and cross-kernel schedule
//! requirements plus compile-time constant cross-SM Event trigger counts via
//! [`verify_scheduled_graph`] (Design Criterion 5).

use std::collections::HashMap;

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
    context::{Context, Ptr},
    input_err_noloc,
    irbuild::IRStatus,
    op::{Op, op_cast},
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    result::Result,
    verify_err,
};
use thiserror::Error;

use crate::{
    analysis::events::{
        DimAccessPattern, align_dim, consumer_dim_access, is_schedulable_op,
        op_producer_dim_accesses,
    },
    attributes::{
        AxisCluster, AxisPlacement, AxisTile, ScheduleAttr, WaitGranularity, op_schedule,
        remove_op_schedule, set_op_schedule,
    },
    verify::verify_scheduled_graph,
};

// =======================================================================
// Errors & Configuration
// =======================================================================

/// Errors returned by [`schedule_graph`] and [`ScheduleKernels`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScheduleErr {
    #[error("ScheduleKernels expects an mkg.graph op, got `{op_name}`")]
    NotAGraphOp { op_name: String },
    #[error("op `{op_name}` inside mkg.graph is not a lowered mkf.kernel")]
    UnloweredOpInGraph { op_name: String },
    #[error("mkf.kernel header is malformed (cannot derive axis extents or accesses)")]
    MalformedKernel,
    #[error("schedule config `{field}` must be > 0, got {value}")]
    NonPositiveConfigTile { field: &'static str, value: i64 },
}

/// Tunable tile-size and synchronization parameters for [`schedule_graph`].
///
/// Keeps tile sizes and cross-SM wait granularity visible as explicit
/// parameters rather than constants baked into the pass (Design Criterion 8).
/// A downstream `TargetSpec` cost model or autotuner constructs this config per
/// target GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleConfig {
    /// Tile size for outer batch/spatial grid axes (`grid[..len - 2]` when
    /// `grid.len() >= 3`).
    pub tile_batch: i64,
    /// Tile size for the row (`M`) grid axis (`grid[len - 2]` when
    /// `grid.len() >= 2`, or `grid[0]` when `grid.len() == 1`).
    pub tile_m: i64,
    /// Tile size for the column (`N`) grid axis (`grid[len - 1]` when
    /// `grid.len() >= 2`).
    pub tile_n: i64,
    /// Rows per Task of a structured op (lookup, attention, argmax), whose rows are independent.
    /// One row per Task spreads a batch over as many SMs as possible. A symbolic batch uses
    /// `tile_m` instead.
    pub tile_row: i64,
    /// Tile size for streamed axes (`stream`, e.g. reduction axis `K`).
    pub tile_k: i64,
    /// Cooperating CTA cluster factor along the row (`M`) grid axis (`1` =
    /// single SM; e.g. `2` for Blackwell 2-CTA cooperative MMA or Hopper 2×1
    /// TMA multicast).
    pub cluster_m: i64,
    /// Cooperating CTA cluster factor along the column (`N`) grid axis (`1` =
    /// single SM).
    pub cluster_n: i64,
    /// When `true`, attaches `wait = { in p: stream_step }` on gated operands
    /// where a consumer `stream` axis meets a producer `grid` axis and static
    /// cross-SM Event alignment holds. When `false`, every gated operand uses
    /// default `task`-level synchronization.
    pub enable_stream_step_wait: bool,
}

impl Default for ScheduleConfig {
    /// Default schedule (`128 × 128 × 64`, single-SM `1 × 1` cluster,
    /// `stream_step` enabled): gives producer `BN = 128 → consumer BK = 64`
    /// single-producer Event alignment (`trigger_count = 1`) for every
    /// symbolic `B` while keeping uniform `128 × 64` (`16 KB` f16) SMEM tiles.
    fn default() -> Self {
        Self {
            tile_batch: 1,
            tile_m: 128,
            tile_n: 128,
            tile_row: 1,
            tile_k: 64,
            cluster_m: 1,
            cluster_n: 1,
            enable_stream_step_wait: true,
        }
    }
}

impl ScheduleConfig {
    fn validate(&self) -> Result<()> {
        for (field, value) in [
            ("tile_batch", self.tile_batch),
            ("tile_m", self.tile_m),
            ("tile_n", self.tile_n),
            ("tile_row", self.tile_row),
            ("tile_k", self.tile_k),
            ("cluster_m", self.cluster_m),
            ("cluster_n", self.cluster_n),
        ] {
            if value <= 0 {
                return input_err_noloc!(ScheduleErr::NonPositiveConfigTile { field, value });
            }
        }
        Ok(())
    }
}

// =======================================================================
// Pass Implementation
// =======================================================================

/// Attaches verified `#mks.schedule` attributes to every `mkf.kernel` in
/// `graph`.
///
/// Three-step pipeline:
/// 1. Partition each kernel's axes into `grid` (`common_output_axes \ reduced`)
///    and `stream` (remaining axes) with positive tile sizes from `config`,
///    guaranteeing exact axis coverage, reduction axes in `stream`, and `grid`
///    axes in every yielded output by construction.
/// 2. If `config.enable_stream_step_wait` is enabled, attach
///    `wait = { in p: stream_step }` on gated edges where a consumer `stream`
///    axis matches a producer `grid` axis and static Event alignment holds.
/// 3. Commit updated attributes (reporting [`IRStatus::Unchanged`] if every
///    kernel already carries the identical schedule) and run
///    [`verify_scheduled_graph`] to prove per-kernel legality, wait/reuse
///    legality, and static Event trigger counts.
pub fn schedule_graph(
    ctx: &mut Context,
    graph: GraphOp,
    config: &ScheduleConfig,
) -> Result<IRStatus> {
    config.validate()?;

    let entry = graph.get_entry_block(ctx);

    // Step 1: collect kernels / structured ops and derive base `grid` / `stream` schedules.
    let mut ops: Vec<Ptr<Operation>> = Vec::new();
    let mut schedules: Vec<ScheduleAttr> = Vec::new();
    let mut op_to_idx: HashMap<Ptr<Operation>, usize> = HashMap::new();

    for op in entry.iter(ctx) {
        if Operation::is_op::<OutputOp>(op, ctx) {
            continue;
        }
        let sched = if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
            build_base_schedule(ctx, kernel, config)?
        } else if is_schedulable_op(ctx, op) {
            build_structured_schedule(ctx, op, config)?
        } else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return verify_err!(
                op.deref(ctx).loc(),
                ScheduleErr::UnloweredOpInGraph { op_name }
            );
        };
        let idx = ops.len();
        op_to_idx.insert(op, idx);
        ops.push(op);
        schedules.push(sched);
    }

    // Step 2: attach `wait = stream_step` on eligible gated edges into `mkf.kernel`s.
    if config.enable_stream_step_wait {
        for cons_idx in 0..ops.len() {
            let cons_op = ops[cons_idx];
            let Some(consumer) = Operation::get_op::<KernelOp>(cons_op, ctx) else {
                continue;
            };
            let mut stream_step_opds = Vec::new();

            for opd_idx in 0..cons_op.deref(ctx).get_num_operands() {
                let val = cons_op.deref(ctx).get_operand(opd_idx);
                let Some((prod_op, prod_res_idx)) = find_producer_in_block(ctx, val, entry) else {
                    continue;
                };
                let Some(&prod_idx) = op_to_idx.get(&prod_op) else {
                    continue;
                };
                if should_use_stream_step_wait(
                    ctx,
                    prod_op,
                    &schedules[prod_idx],
                    prod_res_idx,
                    consumer,
                    &schedules[cons_idx],
                    opd_idx,
                    val,
                )? {
                    stream_step_opds.push(opd_idx);
                }
            }

            if !stream_step_opds.is_empty() {
                let mut updated = schedules[cons_idx].clone();
                for opd_idx in stream_step_opds {
                    updated = updated.with_wait(opd_idx, WaitGranularity::StreamStep);
                }
                schedules[cons_idx] = updated;
            }
        }
    }

    // Step 3: write changed schedules and verify all schedule and static Event rules.
    // On failure, put the old schedules back so a caller can retry another config.
    let mut replaced: Vec<(Ptr<Operation>, Option<ScheduleAttr>)> = Vec::new();
    for (op, sched) in ops.into_iter().zip(schedules) {
        let current = op_schedule(ctx, op);
        if current.as_ref() != Some(&sched) {
            set_op_schedule(ctx, op, sched);
            replaced.push((op, current));
        }
    }
    let changed = !replaced.is_empty();

    if let Err(err) = verify_scheduled_graph(ctx, graph) {
        for (op, previous) in replaced {
            match previous {
                Some(sched) => set_op_schedule(ctx, op, sched),
                None => {
                    remove_op_schedule(ctx, op);
                }
            }
        }
        return Err(err);
    }

    Ok(if changed {
        IRStatus::Changed
    } else {
        IRStatus::Unchanged
    })
}

/// Pliron [`Pass`] wrapper around [`schedule_graph`] for composing into a
/// [`Passes`](pliron::pass::Passes) pipeline (e.g.
/// `LowerMkgToMkf -> FuseKernels -> ScheduleKernels`).
#[derive(Debug, Default)]
pub struct ScheduleKernels {
    pub config: ScheduleConfig,
}

impl ScheduleKernels {
    /// Creates the pass with explicit [`ScheduleConfig`].
    pub const fn new(config: ScheduleConfig) -> Self {
        Self { config }
    }
}

impl Pass for ScheduleKernels {
    fn name(&self) -> &str {
        "schedule-mkf-kernels"
    }

    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let Some(graph) = Operation::get_op::<GraphOp>(op, ctx) else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(ScheduleErr::NotAGraphOp { op_name });
        };
        let mut result = PassResult::default();
        result.ir_changed = schedule_graph(ctx, graph, &self.config)?;
        Ok(result)
    }
}

// =======================================================================
// Helpers
// =======================================================================

fn build_base_schedule(
    ctx: &Context,
    kernel: KernelOp,
    config: &ScheduleConfig,
) -> Result<ScheduleAttr> {
    let loc = kernel.loc(ctx);
    let Some(axis_dims) = kernel.axis_dims(ctx) else {
        return verify_err!(loc, ScheduleErr::MalformedKernel);
    };

    // Common axes across every yielded output so every `grid`
    // axis splits all outputs disjointly.
    let common_output_axes = {
        let Some(out_accesses) = kernel.get_attr_out_accesses(ctx) else {
            return verify_err!(loc, ScheduleErr::MalformedKernel);
        };
        let accesses = out_accesses.accesses();
        if let Some((first, rest)) = accesses.split_first() {
            rest.iter()
                .fold(first.axis_set(), |acc, m| acc.intersection(m.axis_set()))
        } else {
            AxisSet::EMPTY
        }
    };

    // Reduced axes must sit in `stream`, not `grid`.
    let mut reduced = AxisSet::EMPTY;
    let body = kernel.get_body_block(ctx);
    for op in body.iter(ctx) {
        if Operation::is_op::<YieldOp>(op, ctx) {
            continue;
        }
        let op_dyn = Operation::get_op_dyn(op, ctx);
        if let Some(red) = op_cast::<dyn ReduceOpInterface>(&*op_dyn)
            && let Some(axes) = red.reduced_axes(ctx)
        {
            reduced = reduced.union(axes);
        }
    }

    let grid_set = common_output_axes.difference(reduced);
    let mut grid_axes = Vec::new();
    let mut stream_axes = Vec::new();
    for idx in 0..axis_dims.len() {
        let axis = AxisId::new(idx as u8).expect("verified kernel axis index");
        if grid_set.contains(axis) {
            grid_axes.push(axis);
        } else {
            stream_axes.push(axis);
        }
    }

    let grid_len = grid_axes.len();
    let mut grid_tiles = Vec::with_capacity(grid_len);
    let mut cluster_entries = Vec::new();
    for (pos, axis) in grid_axes.into_iter().enumerate() {
        let (tile, cluster_factor) = if grid_len == 1 || pos + 2 == grid_len {
            (config.tile_m, config.cluster_m)
        } else if pos + 1 == grid_len {
            (config.tile_n, config.cluster_n)
        } else {
            (config.tile_batch, 1)
        };
        grid_tiles.push(AxisTile::new(axis, tile));
        if cluster_factor > 1 {
            cluster_entries.push(AxisCluster::new(axis, cluster_factor));
        }
    }

    let stream_tiles = stream_axes
        .into_iter()
        .map(|axis| AxisTile::new(axis, config.tile_k))
        .collect();

    Ok(ScheduleAttr::new(grid_tiles, stream_tiles).with_cluster(cluster_entries))
}

/// Derives the `grid` of a structured op, which has one axis per result dimension.
fn build_structured_schedule(
    ctx: &Context,
    op: Ptr<Operation>,
    config: &ScheduleConfig,
) -> Result<ScheduleAttr> {
    let loc = op.deref(ctx).loc().clone();
    let malformed = || pliron::verify_error!(loc.clone(), ScheduleErr::MalformedKernel);
    let op_dyn = Operation::get_op_dyn(op, ctx);
    let axes = op_cast::<dyn StructuredOpInterface>(&*op_dyn)
        .ok_or_else(malformed)?
        .grid_axes(ctx);
    let result = op.deref(ctx).get_result(0);
    let shape = TensorType::of_value(ctx, result)?.shape().to_vec();
    if axes.len() != shape.len() {
        return Err(malformed());
    }
    let grid = axes
        .into_iter()
        .zip(shape)
        .enumerate()
        .map(|(i, (axis, extent))| {
            let tile = match (axis, extent) {
                (GridAxis::Rows, Dim::Static(_)) => config.tile_row,
                // The next kernel waits for `tile_m` rows at once. With fewer rows per Task the
                // number of Tasks to wait for would depend on the symbol.
                (GridAxis::Rows, Dim::Symbolic(_)) => config.tile_m,
                (GridAxis::Fixed(n), _) | (GridAxis::Whole, Dim::Static(n)) => n,
                (GridAxis::Whole, Dim::Symbolic(_)) => return Err(malformed()),
            };
            let id = u8::try_from(i).map_err(|_| malformed())?;
            Ok(AxisTile::new(AxisId::id(id), tile))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ScheduleAttr::new(grid, vec![]))
}

#[allow(clippy::too_many_arguments)]
fn should_use_stream_step_wait(
    ctx: &Context,
    producer: Ptr<Operation>,
    prod_sched: &ScheduleAttr,
    prod_res_idx: usize,
    consumer: KernelOp,
    cons_sched: &ScheduleAttr,
    cons_opd_idx: usize,
    gated_tensor: pliron::value::Value,
) -> Result<bool> {
    let loc = consumer.loc(ctx);
    let shape = TensorType::of_value(ctx, gated_tensor)
        .map_err(|_| pliron::verify_error!(loc.clone(), ScheduleErr::MalformedKernel))?
        .shape()
        .to_vec();

    let p_accesses =
        op_producer_dim_accesses(ctx, producer, prod_sched, prod_res_idx).ok_or_else(|| {
            pliron::verify_error!(producer.deref(ctx).loc(), ScheduleErr::MalformedKernel)
        })?;

    let c_entries = consumer
        .get_attr_in_accesses(ctx)
        .and_then(|ins| {
            ins.accesses()
                .get(cons_opd_idx)
                .map(|m| m.entries().to_vec())
        })
        .ok_or_else(|| pliron::verify_error!(loc.clone(), ScheduleErr::MalformedKernel))?;

    if p_accesses.len() != shape.len() || c_entries.len() != shape.len() {
        return verify_err!(loc, ScheduleErr::MalformedKernel);
    }

    // `wait = stream_step` requires at least one dimension pairing a producer
    // `grid` axis with a consumer `stream` axis.
    let has_matching_axis = p_accesses.iter().zip(&c_entries).any(|(p, &c)| {
        let AccessEntry::Axis(ca) = c else {
            return false;
        };
        matches!(p, DimAccessPattern::Tiled { .. })
            && matches!(cons_sched.placement(ca), Some(AxisPlacement::Stream { .. }))
    });
    if !has_matching_axis {
        return Ok(false);
    }

    // Every dimension must admit a compile-time constant Event trigger count
    // under `WaitGranularity::StreamStep`.
    for (dim_idx, extent) in shape.iter().enumerate() {
        let prod_acc = p_accesses[dim_idx];
        let Some(cons_acc) =
            consumer_dim_access(c_entries[dim_idx], cons_sched, WaitGranularity::StreamStep)
        else {
            return verify_err!(loc, ScheduleErr::MalformedKernel);
        };
        if align_dim(cons_opd_idx, dim_idx, extent, prod_acc, cons_acc).is_err() {
            return Ok(false);
        }
    }

    Ok(true)
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use common::{DType, test::parse_type};
    use dialect_mkf::{
        access::{AccessEntry, AccessMap},
        attributes::AccessesAttr,
        axis::AxisId,
        ops::{elementwise::ReluOp, kernel::KernelOp},
        passes::{LowerMkgToMkf, LowerOptions, lower_graph},
    };
    use dialect_mkg::ops::{GraphOp, MatmulOp as MkgMatmulOp, OutputOp, ReluOp as MkgReluOp};
    use pliron::{
        common_traits::Verify,
        context::Context,
        ident,
        op::Op,
        operation::Operation,
        parsable::parse_from_str,
        pass::{AnalysisManager, Pass, Passes},
        printable::Printable,
        result::ExpectOk,
    };

    use super::*;
    use crate::{
        analysis::events::{DimTriggerCount, EventSpan},
        attributes::{AxisTile, KernelScheduleExt, ScheduleAttr, WaitGranularity},
        verify::verify_scheduled_graph,
    };

    fn ax(n: u8) -> AxisId {
        AxisId::new(n).unwrap()
    }

    fn ae(n: u8) -> AccessEntry {
        AccessEntry::Axis(ax(n))
    }

    fn am(entries: Vec<AccessEntry>) -> AccessMap {
        AccessMap::new(entries).unwrap()
    }

    /// Schedules two chained contractions (`MatMul1 -> MatMul2` over symbolic `B`)
    /// through `ScheduleKernels`, verifies the attached schedules and cross-SM
    /// Event plan (`trigger_count = 1` with `stream_step`, `32` with `task`),
    /// round-trips `print -> parse -> verify`, and checks pass idempotency.
    #[test]
    fn schedule_kernels_stream_step_task_wait_and_idempotency() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("two_mm"), vec![x_ty, w_ty, w_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [x, w1, w2] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));

        let mm1 = MkgMatmulOp::new(ctx, x, w1, DType::F16).expect_ok(ctx);
        mm1.get_operation().insert_at_back(entry, ctx);
        let mm2 = MkgMatmulOp::new(ctx, mm1.get_result_res(ctx), w2, DType::F16).expect_ok(ctx);
        mm2.get_operation().insert_at_back(entry, ctx);
        graph
            .set_output(ctx, vec![mm2.get_result_res(ctx)])
            .expect_ok(ctx);

        let mut pipeline = Passes::default();
        pipeline.add_pass(LowerMkgToMkf::default());
        pipeline.add_pass(ScheduleKernels::default());

        let mut analyses = AnalysisManager::default();
        let res = pipeline
            .run(graph.get_operation(), ctx, &mut analyses)
            .expect_ok(ctx);
        assert_eq!(res.ir_changed, IRStatus::Changed);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        // Print -> parse -> verify round-trip of the scheduled graph.
        let printed = graph.get_operation().disp(ctx).to_string();
        let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
        parsed.deref(ctx).verify(ctx).expect_ok(ctx);
        let pgraph = Operation::get_op::<GraphOp>(parsed, ctx).expect("parsed mkg.graph");

        // Verify schedules and Event plan on the parsed graph.
        let plan = verify_scheduled_graph(ctx, pgraph).expect_ok(ctx);
        let ops: Vec<_> = pgraph.get_entry_block(ctx).iter(ctx).collect();
        assert_eq!(ops.len(), 3); // MatMul1, MatMul2, mkg.output
        assert!(Operation::is_op::<OutputOp>(ops[2], ctx));

        let k1 = Operation::get_op::<KernelOp>(ops[0], ctx).expect("MatMul1");
        let k2 = Operation::get_op::<KernelOp>(ops[1], ctx).expect("MatMul2");

        let expected_k1 = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 128), AxisTile::new(ax(1), 128)],
            vec![AxisTile::new(ax(2), 64)],
        );
        let expected_k2 = expected_k1
            .clone()
            .with_wait(0, WaitGranularity::StreamStep);
        assert_eq!(k1.schedule(ctx).as_deref(), Some(&expected_k1));
        assert_eq!(k2.schedule(ctx).as_deref(), Some(&expected_k2));

        // Cross-SM Event plan: single gated edge MatMul1 -> MatMul2 (in 0)
        // with `trigger_count = 1` for every symbolic B.
        assert_eq!(plan.edges.len(), 1);
        let edge = &plan.edges[0];
        assert_eq!(edge.producer, ops[0]);
        assert_eq!(edge.consumer, ops[1]);
        assert_eq!(edge.consumer_operand_idx, 0);
        assert_eq!(edge.wait_granularity, WaitGranularity::StreamStep);
        assert_eq!(edge.uniform_trigger_count(), Some(1));
        assert_eq!(edge.dims.len(), 2);
        assert_eq!(edge.dims[0].span, EventSpan::Tiled(128));
        assert_eq!(edge.dims[0].trigger, DimTriggerCount::Uniform(1));
        assert_eq!(edge.dims[1].span, EventSpan::Tiled(128));
        assert_eq!(edge.dims[1].trigger, DimTriggerCount::Uniform(1));

        // Idempotency: re-running with the same config reports Unchanged.
        let second = ScheduleKernels::default()
            .run(pgraph.get_operation(), ctx, &mut analyses)
            .expect_ok(ctx);
        assert_eq!(second.ir_changed, IRStatus::Unchanged);

        // Re-scheduling with task-level wait switches trigger_count to 4096 / 128 = 32.
        let task_cfg = ScheduleConfig {
            enable_stream_step_wait: false,
            ..ScheduleConfig::default()
        };
        let status = schedule_graph(ctx, pgraph, &task_cfg).expect_ok(ctx);
        assert_eq!(status, IRStatus::Changed);
        let task_plan = verify_scheduled_graph(ctx, pgraph).expect_ok(ctx);
        assert_eq!(task_plan.edges.len(), 1);
        let task_edge = &task_plan.edges[0];
        assert_eq!(task_edge.wait_granularity, WaitGranularity::Task);
        assert_eq!(task_edge.uniform_trigger_count(), Some(32));
        assert_eq!(task_edge.dims[1].span, EventSpan::WholeDim);
        assert_eq!(task_edge.dims[1].trigger, DimTriggerCount::Uniform(32));
    }

    /// Catches placing a non-common output axis in `grid` on a multi-output
    /// kernel (every `grid` axis must appear in every yielded output).
    #[test]
    fn schedule_places_non_common_output_axis_in_stream() {
        let ctx = &mut Context::new();
        let t2d = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let t1d = parse_type(ctx, "mkg.tensor <[B], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("multi_out"), vec![t2d, t1d]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [a, b] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));

        let k = KernelOp::new(
            ctx,
            vec![a, b],
            vec![t2d, t1d],
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)]), am(vec![ae(0)])]),
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)]), am(vec![ae(0)])]),
        )
        .expect_ok(ctx);
        k.get_operation().insert_at_back(entry, ctx);
        let kb = k.get_body_block(ctx);
        let [karg0, karg1] = [0, 1].map(|i| kb.deref(ctx).get_argument(i));
        let r0 = ReluOp::new(ctx, karg0).expect_ok(ctx);
        r0.get_operation().insert_at_back(kb, ctx);
        let r1 = ReluOp::new(ctx, karg1).expect_ok(ctx);
        r1.get_operation().insert_at_back(kb, ctx);
        k.set_yield(ctx, vec![r0.get_result_res(ctx), r1.get_result_res(ctx)])
            .expect_ok(ctx);
        let y0 = k.get_operation().deref(ctx).get_result(0);
        let y1 = k.get_operation().deref(ctx).get_result(1);
        graph.set_output(ctx, vec![y0, y1]).expect_ok(ctx);

        assert_eq!(
            schedule_graph(ctx, graph, &ScheduleConfig::default()).expect_ok(ctx),
            IRStatus::Changed
        );
        let expected = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 128)],
            vec![AxisTile::new(ax(1), 64)],
        );
        assert_eq!(k.schedule(ctx).as_deref(), Some(&expected));
    }

    /// Catches accepting non-GraphOp targets or non-positive ScheduleConfig tiles.
    #[test]
    fn schedule_kernels_rejects_non_graph_op_and_invalid_config() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let graph = GraphOp::new(ctx, ident!("err"), vec![x_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let x = entry.deref(ctx).get_argument(0);
        let relu = MkgReluOp::new(ctx, x).expect_ok(ctx);
        relu.get_operation().insert_at_back(entry, ctx);

        let mut analyses = AnalysisManager::default();
        let err = ScheduleKernels::default()
            .run(relu.get_operation(), ctx, &mut analyses)
            .err()
            .expect("ScheduleKernels should reject non-GraphOp");
        assert!(matches!(
            err.err.downcast_ref::<ScheduleErr>(),
            Some(ScheduleErr::NotAGraphOp { .. })
        ));

        let bad_cfg = ScheduleConfig {
            tile_k: 0,
            ..ScheduleConfig::default()
        };
        let err = schedule_graph(ctx, graph, &bad_cfg)
            .expect_err("schedule_graph should reject non-positive tile");
        assert_eq!(
            err.err.downcast_ref::<ScheduleErr>(),
            Some(&ScheduleErr::NonPositiveConfigTile {
                field: "tile_k",
                value: 0,
            })
        );
    }

    /// Catches leaving a rejected schedule attached: an autotuner that tries the next
    /// config would then start from an illegal graph.
    #[test]
    fn failed_schedule_leaves_no_attributes_behind() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
        let v_ty = parse_type(ctx, "mkg.tensor <[128, B], f16, gpu:0>");
        let graph = GraphOp::new(ctx, ident!("retry"), vec![x_ty, w_ty, v_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [x, w, v] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));
        let h = MkgMatmulOp::new(ctx, x, w, DType::F16).expect_ok(ctx);
        h.get_operation().insert_at_back(entry, ctx);
        let y = MkgMatmulOp::new(ctx, v, h.get_result_res(ctx), DType::F16).expect_ok(ctx);
        y.get_operation().insert_at_back(entry, ctx);
        graph
            .set_output(ctx, vec![y.get_result_res(ctx)])
            .expect_ok(ctx);
        lower_graph(ctx, graph, &LowerOptions::default()).expect_ok(ctx);

        // Waiting for all of `h` before the stream needs a trigger count that depends
        // on `B`; waiting step by step does not.
        let task_wait = ScheduleConfig {
            enable_stream_step_wait: false,
            ..ScheduleConfig::default()
        };
        schedule_graph(ctx, graph, &task_wait).expect_err("symbolic trigger count");
        for op in entry.iter(ctx) {
            if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
                assert!(kernel.schedule(ctx).is_none());
            }
        }
        schedule_graph(ctx, graph, &ScheduleConfig::default()).expect_ok(ctx);
    }

    /// Catches broken `cluster` attachment, round-trip, or Event alignment for
    /// a Blackwell-style 2-CTA cooperative schedule (`256×256×64`, `cluster_m = 2`).
    #[test]
    fn two_cta_cluster_schedule_preserves_symbolic_unit_events() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("two_mm_2cta"), vec![x_ty, w_ty, w_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [x, w1, w2] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));

        let mm1 = MkgMatmulOp::new(ctx, x, w1, DType::F16).expect_ok(ctx);
        mm1.get_operation().insert_at_back(entry, ctx);
        let mm2 = MkgMatmulOp::new(ctx, mm1.get_result_res(ctx), w2, DType::F16).expect_ok(ctx);
        mm2.get_operation().insert_at_back(entry, ctx);
        graph
            .set_output(ctx, vec![mm2.get_result_res(ctx)])
            .expect_ok(ctx);

        let blackwell_cfg = ScheduleConfig {
            tile_m: 256,
            tile_n: 256,
            tile_k: 64,
            cluster_m: 2,
            cluster_n: 1,
            enable_stream_step_wait: true,
            ..ScheduleConfig::default()
        };

        let mut pipeline = Passes::default();
        pipeline.add_pass(LowerMkgToMkf::default());
        pipeline.add_pass(ScheduleKernels::new(blackwell_cfg));

        let mut analyses = AnalysisManager::default();
        pipeline
            .run(graph.get_operation(), ctx, &mut analyses)
            .expect_ok(ctx);

        // Round-trip print -> parse -> verify.
        let printed = graph.get_operation().disp(ctx).to_string();
        let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
        parsed.deref(ctx).verify(ctx).expect_ok(ctx);
        let pgraph = Operation::get_op::<GraphOp>(parsed, ctx).expect("parsed mkg.graph");

        let plan = verify_scheduled_graph(ctx, pgraph).expect_ok(ctx);
        let ops: Vec<_> = pgraph.get_entry_block(ctx).iter(ctx).collect();
        let k1 = Operation::get_op::<KernelOp>(ops[0], ctx).expect("MatMul1");
        let k2 = Operation::get_op::<KernelOp>(ops[1], ctx).expect("MatMul2");

        let expected_k1 = ScheduleAttr::new(
            vec![AxisTile::new(ax(0), 256), AxisTile::new(ax(1), 256)],
            vec![AxisTile::new(ax(2), 64)],
        )
        .with_cluster(vec![AxisCluster::new(ax(0), 2)]);
        let expected_k2 = expected_k1
            .clone()
            .with_wait(0, WaitGranularity::StreamStep);
        assert_eq!(k1.schedule(ctx).as_deref(), Some(&expected_k1));
        assert_eq!(k2.schedule(ctx).as_deref(), Some(&expected_k2));
        assert_eq!(expected_k1.cta_tile_size(ax(0)), Some(128));
        assert_eq!(expected_k1.cta_tile_size(ax(1)), Some(256));
        assert_eq!(expected_k1.total_cluster_size(), 2);

        // One logical 256×256 Task per Event span (`256 = 4 × 64`) keeps trigger_count == 1.
        assert_eq!(plan.edges.len(), 1);
        assert_eq!(plan.edges[0].uniform_trigger_count(), Some(1));
        assert_eq!(plan.edges[0].dims[0].span, EventSpan::Tiled(256));
        assert_eq!(plan.edges[0].dims[1].span, EventSpan::Tiled(256));
    }
}
