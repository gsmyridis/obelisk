//! The fusion rules: when two kernels may fuse, and how their axes correspond.
//!
//! A rule looks at op interfaces and access maps, never at op names. It answers with the axes of
//! the fused kernel or with `None`, and changes nothing.

use pliron::{
    context::Context,
    op::{Op, op_cast, op_impls},
    operation::Operation,
    value::Value,
};

use super::remap::AxisRemap;
use crate::{access::AccessMap, axis::AxisSet, interfaces::ReduceOpInterface, ops::KernelOp};

/// Whether a producer and a consumer (in that order) may fuse over the consumer's operand with
/// the given index, which is the producer's result.
pub(super) type Rule = fn(&Context, KernelOp, KernelOp, usize) -> Option<FusedAxes>;

/// How the axes of two kernels map to the axes of the kernel they fuse into.
pub(super) struct FusedAxes {
    pub(super) producer: AxisRemap,
    pub(super) consumer: AxisRemap,
}

/// The conditions common to every rule, except that the producer's result must have no other use:
/// then nothing between the two kernels can depend on it, and the fused kernel can stand where
/// `consumer` does. Both kernels are complete and on one device.
///
/// `consumer` must not read positions from the shared tensor, its operand `opd_idx`: a position has
/// to come from memory, and the fused kernel has no such tensor.
///
/// TODO: relax the single-use condition with multi-output fusion.
pub(super) fn is_fusible_edge(
    ctx: &Context,
    producer: KernelOp,
    consumer: KernelOp,
    opd_idx: usize,
) -> bool {
    let op = producer.get_operation().deref(ctx);
    let c_maps = consumer.in_maps(ctx);
    let mut index_operands = c_maps.iter().flat_map(AccessMap::index_operands);
    op.get_num_results() == 1
        && producer.yield_op(ctx).is_some()
        && consumer.yield_op(ctx).is_some()
        && producer.device(ctx) == consumer.device(ctx)
        && !index_operands.any(|operand| operand == opd_idx)
}

/// SF1: `consumer` is elementwise and has no axis beyond those of the shared
/// tensor. An extra axis would recompute `producer` along it.
///
/// The fused kernel uses `producer`'s axes.
pub(super) fn match_epilogue(
    ctx: &Context,
    producer: KernelOp,
    consumer: KernelOp,
    opd_idx: usize,
) -> Option<FusedAxes> {
    if !consumer.is_elementwise(ctx) {
        return None;
    }
    let read = &consumer.in_maps(ctx)[opd_idx];
    let written = &producer.out_maps(ctx)[0];
    let remap = AxisRemap::align(read, written)?;
    maps_every_axis(ctx, &remap, consumer).then(|| FusedAxes {
        producer: AxisRemap::identity(),
        consumer: remap,
    })
}

/// SF2: `producer` is elementwise. Every axis it has is an axis of its result,
/// so the shared tensor alone determines the mapping.
///
/// The fused kernel uses `consumer`'s axes. If `consumer` has more of them,
/// `producer`'s ops run again along those. That costs a few flops per element
/// and saves writing and rereading the whole tensor.
pub(super) fn match_prologue(
    ctx: &Context,
    producer: KernelOp,
    consumer: KernelOp,
    opd_idx: usize,
) -> Option<FusedAxes> {
    if !producer.is_elementwise(ctx) {
        return None;
    }
    let read = &consumer.in_maps(ctx)[opd_idx];
    let written = &producer.out_maps(ctx)[0];
    let remap = AxisRemap::align(written, read)?;
    maps_every_axis(ctx, &remap, producer).then(|| FusedAxes {
        producer: remap,
        consumer: AxisRemap::identity(),
    })
}

/// SF3: both kernels reduce, over the same axis of the same input.
///
/// - Axes of `producer`'s result map through the shared edge. Its reduced axes
///   are not in the result, so they map through an input both kernels read.
/// - Each of those must land on an axis `consumer` reduces too. Otherwise the
///   fused kernel would have to both stream and output it.
/// - The shared edge must not feed a reduction in `consumer`. If it did, the
///   second reduction could only start after the first one ends, and the fused
///   kernel would read its input twice. This also keeps two matmuls in
///   sequence apart.
///
/// The fused kernel uses `consumer`'s axes.
pub(super) fn match_shared_stream(
    ctx: &Context,
    producer: KernelOp,
    consumer: KernelOp,
    opd_idx: usize,
) -> Option<FusedAxes> {
    if producer.is_elementwise(ctx) || feeds_reduction(ctx, consumer, opd_idx) {
        return None;
    }
    let (p_maps, c_maps) = (producer.in_maps(ctx), consumer.in_maps(ctx));
    let edge = AxisRemap::align(&producer.out_maps(ctx)[0], &c_maps[opd_idx])?;
    let p_reduced = reduced_axes(ctx, producer);
    let c_reduced = reduced_axes(ctx, consumer);

    let p_operands: Vec<Value> = producer.get_operation().deref(ctx).operands().collect();
    let c_operands: Vec<Value> = consumer.get_operation().deref(ctx).operands().collect();
    let c_inputs = || c_operands.iter().zip(c_maps.iter());
    let remap = p_operands
        .iter()
        .zip(p_maps.iter())
        .flat_map(|(value, p_map)| {
            c_inputs()
                .filter(move |(other, _)| *other == value)
                .map(move |(_, c_map)| (p_map, c_map))
        })
        .find_map(|(p_map, c_map)| {
            let remap = edge.unify(&AxisRemap::align(p_map, c_map)?)?;
            let streams_match = remap.map_set(p_reduced)?.is_subset(c_reduced);
            (streams_match && maps_every_axis(ctx, &remap, producer)).then_some(remap)
        })?;
    Some(FusedAxes {
        producer: remap,
        consumer: AxisRemap::identity(),
    })
}

/// Whether `remap` has a target for every axis of `kernel`. Its access maps name them all.
fn maps_every_axis(ctx: &Context, remap: &AxisRemap, kernel: KernelOp) -> bool {
    kernel
        .in_maps(ctx)
        .iter()
        .chain(kernel.out_maps(ctx).iter())
        .all(|map| remap.map_set(map.axis_set()).is_some())
}

/// The union of the axes that `kernel`'s reductions eliminate.
pub(super) fn reduced_axes(ctx: &Context, kernel: KernelOp) -> AxisSet {
    kernel
        .get_body_block(ctx)
        .iter(ctx)
        .filter_map(|op| {
            op_cast::<dyn ReduceOpInterface>(&*Operation::get_op_dyn(op, ctx))?.reduced_axes(ctx)
        })
        .fold(AxisSet::EMPTY, AxisSet::union)
}

/// Whether some reduction in `kernel` depends on its operand `opd_idx`.
fn feeds_reduction(ctx: &Context, kernel: KernelOp, opd_idx: usize) -> bool {
    let body = kernel.get_body_block(ctx);
    let mut dependent = vec![body.deref(ctx).get_argument(opd_idx)];
    for op in body.iter(ctx) {
        if !op.deref(ctx).operands().any(|v| dependent.contains(&v)) {
            continue;
        }
        if op_impls::<dyn ReduceOpInterface>(&*Operation::get_op_dyn(op, ctx)) {
            return true;
        }
        dependent.extend(op.deref(ctx).results());
    }
    false
}
