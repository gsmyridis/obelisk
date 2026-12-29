//! Building the fused kernel, once a rule has said how the axes correspond.

use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    irbuild::{
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::{IRRewriter, Rewriter},
    },
    location::Location,
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    r#type::{TypeHandle, Typed},
    value::Value,
};

use super::{remap::AxisRemap, rules::FusedAxes};
use crate::{
    access::AccessMap, attributes::AccessesAttr, interfaces::ReduceOpInterface, ops::KernelOp,
    passes::index_or_push, types::FieldType,
};

/// Replaces `producer` and `consumer` by one kernel that computes both, where operand `opd_idx`
/// of `consumer` is the result of `producer`.
///
/// ```text
/// h = kernel (x, w) { ^(a, b): s = contract (a, b); yield s }
/// y = kernel (h, x) { ^(c, d): t = add (c, d);      yield t }
///
/// y = kernel (x, w) { ^(a, b): s = contract (a, b); t = add (s, a); yield t }
/// ```
///
/// The fused kernel has `producer`'s operands first and `consumer`'s after them. An operand that
/// both read through the same access map appears once.
pub(super) fn fuse_pair(
    ctx: &mut Context,
    rewriter: &mut IRRewriter<DummyListener>,
    producer: KernelOp,
    consumer: KernelOp,
    opd_idx: usize,
    axes: &FusedAxes,
) -> Result<()> {
    let (p_op, c_op) = (producer.get_operation(), consumer.get_operation());

    let mut inputs = translated_inputs(ctx, producer, &axes.producer);
    let num_p_inputs = inputs.len();
    // For each operand of the consumer, the body argument that replaces it. The shared one is
    // replaced by what the producer yields.
    let c_inputs = translated_inputs(ctx, consumer, &axes.consumer);
    let mut c_slots: Vec<Option<usize>> = vec![None; c_inputs.len()];
    // An operand that positions are read from does not read positions itself. With those first, the
    // others can say where their positions are now.
    let (gathering, plain): (Vec<_>, Vec<_>) = (0..c_inputs.len())
        .filter(|&j| j != opd_idx)
        .partition(|&j| c_inputs[j].1.index_operands().next().is_some());
    for j in plain.into_iter().chain(gathering) {
        let (value, map) = &c_inputs[j];
        let map = map.with_index_operands(|operand| {
            c_slots[operand].expect("the fused operand is not one that positions are read from")
        });
        c_slots[j] = Some(index_or_push(&mut inputs, (*value, map)));
    }

    let (operands, in_maps) = inputs.into_iter().unzip();
    let out_maps = translate(&consumer.out_maps(ctx), &axes.consumer);
    let result_types: Vec<TypeHandle> = c_op.deref(ctx).result_types().collect();
    let fused = KernelOp::new(
        ctx,
        operands,
        result_types,
        AccessesAttr::new(in_maps),
        AccessesAttr::new(out_maps),
    )?;
    fused.get_operation().insert_before(ctx, c_op);
    // The kernel as a whole comes from both kernels, and so does its terminator below. The body
    // ops keep the locations they had.
    let loc = fused_loc(p_op.deref(ctx).loc(), c_op.deref(ctx).loc());
    fused.get_operation().deref_mut(ctx).set_loc(loc.clone());

    let body = fused.get_body_block(ctx);
    let args: Vec<Value> = body.deref(ctx).arguments().collect();
    let p_args = args[..num_p_inputs].to_vec();
    let yielded = clone_body(ctx, rewriter, producer, &axes.producer, p_args, body);
    let c_args = c_slots
        .into_iter()
        .map(|slot| slot.map_or(yielded[0], |i| args[i]))
        .collect();
    let yielded = clone_body(ctx, rewriter, consumer, &axes.consumer, c_args, body);
    let yield_op = fused.set_yield(ctx, yielded)?;
    yield_op.get_operation().deref_mut(ctx).set_loc(loc);

    // The consumer goes first: it holds the last use of the producer's result.
    rewriter.replace_operation(ctx, c_op, fused.get_operation());
    rewriter.erase_operation(ctx, p_op);
    Ok(())
}

/// The operands of `kernel` with their access maps, over the fused kernel's axes.
fn translated_inputs(
    ctx: &Context,
    kernel: KernelOp,
    remap: &AxisRemap,
) -> Vec<(Value, AccessMap)> {
    let operands: Vec<Value> = kernel.get_operation().deref(ctx).operands().collect();
    let maps = translate(&kernel.in_maps(ctx), remap);
    operands.into_iter().zip(maps).collect()
}

fn translate(maps: &[AccessMap], remap: &AxisRemap) -> Vec<AccessMap> {
    maps.iter()
        .map(|map| remap.map_access(map).expect("checked by the fusion rule"))
        .collect()
}

/// Appends a copy of `kernel`'s body ops to `target`, with `args` in place of its body arguments
/// and its axes translated by `remap`. Returns what the copy yields.
fn clone_body(
    ctx: &mut Context,
    rewriter: &mut IRRewriter<DummyListener>,
    kernel: KernelOp,
    remap: &AxisRemap,
    args: Vec<Value>,
    target: Ptr<BasicBlock>,
) -> Vec<Value> {
    let mut mapping = IrMapping::new();
    let old_args: Vec<Value> = kernel.get_body_block(ctx).deref(ctx).arguments().collect();
    for (old, new) in old_args.into_iter().zip(args) {
        mapping.map_value(old, new);
    }
    for op in kernel.body_ops(ctx) {
        let copy = clone_operation(op, ctx, rewriter, &mut mapping);
        translate_axes(ctx, copy, remap);
        copy.insert_at_back(target, ctx);
    }
    let yield_op = kernel.yield_op(ctx).expect("checked by the fusion rule");
    yield_op
        .get_operation()
        .deref(ctx)
        .operands()
        .map(|value| {
            mapping
                .lookup_value(value)
                .expect("a body yields only values defined in it")
        })
        .collect()
}

/// Rewrites the axes that a body op mentions: those of its result types, and those it reduces.
fn translate_axes(ctx: &Context, op: Ptr<Operation>, remap: &AxisRemap) {
    let map_set = |axes| remap.map_set(axes).expect("checked by the fusion rule");

    let results: Vec<Value> = op.deref(ctx).results().collect();
    for result in results {
        let field = *result
            .get_type(ctx)
            .deref(ctx)
            .downcast_ref::<FieldType>()
            .expect("a kernel body holds only fields");
        let ty = FieldType::get(ctx, map_set(field.axes()), field.dtype());
        result.set_type(ctx, ty.into());
    }

    let op = Operation::get_op_dyn(op, ctx);
    if let Some(reduction) = op_cast::<dyn ReduceOpInterface>(&*op)
        && let Some(axes) = reduction.reduced_axes(ctx)
    {
        reduction.set_reduced_axes(ctx, map_set(axes));
    }
}

/// The location of an op built from ops at `a` and `b`: `Fused[a, b]`,
/// flattened so that repeated fusion stays one level deep (as MLIR's
/// `FusedLoc::get` does), with unknown parts and duplicates dropped.
pub(super) fn fused_loc(a: &Location, b: &Location) -> Location {
    let mut parts: Vec<Location> = Vec::new();
    for loc in [a, b] {
        let flat = match loc {
            Location::Fused {
                metadata: None,
                locations,
            } => locations.as_slice(),
            other => std::slice::from_ref(other),
        };
        for part in flat {
            if !part.is_unknown() && !parts.contains(part) {
                parts.push(part.clone());
            }
        }
    }
    match parts.len() {
        0 => Location::Unknown,
        1 => parts.remove(0),
        _ => Location::Fused {
            metadata: None,
            locations: parts,
        },
    }
}
