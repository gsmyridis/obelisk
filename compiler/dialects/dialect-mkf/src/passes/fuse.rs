//! Structural fusion passes over `mkf.kernel` ops inside `mkg.graph`.
//!
//! Each rule merges a single-use producer kernel into its consumer, so the
//! tensor between them is never written to HBM:
//!
//! - **SF1 (epilogue):** an elementwise consumer moves into its producer.
//! - **SF2 (prologue):** an elementwise producer moves into its consumer.
//! - **SF3 (shared stream):** two kernels that reduce over the same axis of the
//!   same input become one kernel that reads the input once.
//!
//! The rules look at op interfaces and access maps, never at op names.

use std::collections::HashSet;

use common::ir::find_producer_in_block;
use dialect_mkg::ops::GraphOp;
use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    input_err_noloc,
    irbuild::{
        IRStatus,
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::{IRRewriter, Rewriter},
    },
    location::Location,
    op::{Op, op_cast},
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    result::Result,
    r#type::TypeHandle,
    value::Value,
};
use thiserror::Error;

use crate::{
    access::{AccessMap, AxisRemap},
    attributes::{AccessesAttr, AxisSetAttr},
    axis::AxisSet,
    interfaces::{ATTR_KEY_REDUCE_AXES, ReduceOpInterface},
    ops::kernel::{KernelOp, YieldOp},
    passes::remove_dead_ops,
    types::FieldType,
};

// =======================================================================
// FuseErr
// =======================================================================

/// Errors produced by `mkf` fusion passes.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FuseErr {
    #[error("FuseKernels expects an mkg.graph op, got `{op_name}`")]
    NotAGraphOp { op_name: String },
}

// =======================================================================
// Fuse graph / Pass
// =======================================================================

/// Whether producer and consumer (in that order) may fuse over the consumer's
/// operand with the given index, and how their axes map onto the fused kernel.
type Rule = fn(&Context, KernelOp, KernelOp, usize) -> Option<Fusion>;

/// The fusion rules in priority order.
///
/// SF1 comes first so that an elementwise op between two reductions joins the
/// one that feeds it. There it runs once per result element; in the prologue of
/// the other it would run again for every tile that reads the element.
const RULES: [Rule; 3] = [can_fuse_epilogue, can_fuse_prologue, can_fuse_shared_stream];

/// Applies the fusion rules across `graph` until none applies.
///
/// A rule runs only when no earlier rule applies anywhere. Each fusion removes
/// one kernel, so this terminates.
pub fn fuse_graph(ctx: &mut Context, graph: GraphOp) -> Result<IRStatus> {
    let dce_status = remove_dead_ops(ctx, graph)?;
    let mut rewriter = IRRewriter::<DummyListener>::default();

    let mut rule = 0;
    while rule < RULES.len() {
        if apply_rule(ctx, &mut rewriter, graph, RULES[rule])? {
            rule = 0;
        } else {
            rule += 1;
        }
    }

    Ok(
        if rewriter.is_modified() || dce_status == IRStatus::Changed {
            IRStatus::Changed
        } else {
            IRStatus::Unchanged
        },
    )
}

/// Applies `rule` once to every consumer that existed when the sweep began.
/// Returns whether anything was fused.
fn apply_rule(
    ctx: &mut Context,
    rewriter: &mut IRRewriter<DummyListener>,
    graph: GraphOp,
    rule: Rule,
) -> Result<bool> {
    let entry = graph.get_entry_block(ctx);
    let ops: Vec<Ptr<Operation>> = entry.iter(ctx).collect();
    let mut dead: HashSet<Ptr<Operation>> = HashSet::new();

    for cons_op in ops {
        if dead.contains(&cons_op) {
            continue;
        }
        let Some(consumer) = Operation::get_op::<KernelOp>(cons_op, ctx) else {
            continue;
        };

        let num_opds = cons_op.deref(ctx).get_num_operands();
        for c_opd_idx in 0..num_opds {
            let opd = cons_op.deref(ctx).get_operand(c_opd_idx);
            let Some((prod_op, _)) = find_producer_in_block(ctx, opd, entry) else {
                continue;
            };
            let Some(producer) = Operation::get_op::<KernelOp>(prod_op, ctx) else {
                continue;
            };
            if !is_mergeable_edge(ctx, producer, consumer) {
                continue;
            }
            if let Some(fusion) = rule(ctx, producer, consumer, c_opd_idx) {
                fuse_pair(ctx, rewriter, producer, consumer, c_opd_idx, &fusion)?;
                dead.insert(prod_op);
                dead.insert(cons_op);
                break;
            }
        }
    }
    Ok(!dead.is_empty())
}

/// Pliron [`Pass`] wrapper around [`fuse_graph`] for composing into a
/// [`Passes`](pliron::pass::Passes) pipeline.
#[derive(Debug, Default)]
pub struct FuseKernels;

impl Pass for FuseKernels {
    fn name(&self) -> &str {
        "fuse-mkf-kernels"
    }

    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let Some(graph) = Operation::get_op::<GraphOp>(op, ctx) else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(FuseErr::NotAGraphOp { op_name });
        };
        let mut result = PassResult::default();
        result.ir_changed = fuse_graph(ctx, graph)?;
        Ok(result)
    }
}

// =======================================================================
// Legality & Policy
// =======================================================================

/// How the axes of two kernels map to the axes of the merged one.
struct Fusion {
    producer: AxisRemap,
    consumer: AxisRemap,
}

/// Conditions common to every rule. `producer` has one result with one use,
/// which guarantees dominance and cycle freedom when the merged kernel takes
/// `consumer`'s place, and both kernels are complete and on one device.
///
/// TODO: relax the single-use condition with multi-output fusion.
fn is_mergeable_edge(ctx: &Context, producer: KernelOp, consumer: KernelOp) -> bool {
    let prod_ref = producer.get_operation().deref(ctx);
    prod_ref.get_num_results() == 1
        && prod_ref.get_result(0).num_uses(ctx) == 1
        && producer.yield_op(ctx).is_some()
        && consumer.yield_op(ctx).is_some()
        && producer.unique_device(ctx).is_some()
        && producer.unique_device(ctx) == consumer.unique_device(ctx)
}

/// SF1: `consumer` is elementwise and has no axis beyond those of the shared
/// tensor. An extra axis would recompute `producer` along it.
///
/// The merged kernel uses `producer`'s axes.
fn can_fuse_epilogue(
    ctx: &Context,
    producer: KernelOp,
    consumer: KernelOp,
    c_opd_idx: usize,
) -> Option<Fusion> {
    if !consumer.is_elementwise(ctx) {
        return None;
    }
    let remap = {
        let p_out = producer.get_attr_out_accesses(ctx)?;
        let c_in = consumer.get_attr_in_accesses(ctx)?;
        AxisRemap::align(p_out.accesses().first()?, c_in.accesses().get(c_opd_idx)?)?
    };
    covers_kernel(ctx, consumer, &remap).then(|| Fusion {
        producer: AxisRemap::identity(),
        consumer: remap,
    })
}

/// SF2: `producer` is elementwise. Every axis it has is an axis of its result,
/// so the shared tensor alone determines the mapping.
///
/// The merged kernel uses `consumer`'s axes. If `consumer` has more of them,
/// `producer`'s ops run again along those. That costs a few flops per element
/// and saves writing and rereading the whole tensor.
fn can_fuse_prologue(
    ctx: &Context,
    producer: KernelOp,
    consumer: KernelOp,
    c_opd_idx: usize,
) -> Option<Fusion> {
    if !producer.is_elementwise(ctx) {
        return None;
    }
    let remap = {
        let p_out = producer.get_attr_out_accesses(ctx)?;
        let c_in = consumer.get_attr_in_accesses(ctx)?;
        AxisRemap::align(c_in.accesses().get(c_opd_idx)?, p_out.accesses().first()?)?
    };
    covers_kernel(ctx, producer, &remap).then(|| Fusion {
        producer: remap,
        consumer: AxisRemap::identity(),
    })
}

/// SF3: both kernels reduce, over the same axis of the same input.
///
/// - Axes of `producer`'s result map through the shared edge. Its reduced axes
///   are not in the result, so they map through an input both kernels read.
/// - Each of those must land on an axis `consumer` reduces too. Otherwise the
///   merged kernel would have to both stream and output it.
/// - The shared edge must not feed a reduction in `consumer`. If it did, the
///   second reduction could only start after the first one ends, and the merged
///   kernel would read its input twice. This also keeps two matmuls in
///   sequence apart.
///
/// The merged kernel uses `consumer`'s axes.
fn can_fuse_shared_stream(
    ctx: &Context,
    producer: KernelOp,
    consumer: KernelOp,
    c_opd_idx: usize,
) -> Option<Fusion> {
    if producer.is_elementwise(ctx) || feeds_reduction(ctx, consumer, c_opd_idx) {
        return None;
    }
    let c_reduced = reduced_axes(ctx, consumer);
    let edge = {
        let p_out = producer.get_attr_out_accesses(ctx)?;
        let c_in = consumer.get_attr_in_accesses(ctx)?;
        AxisRemap::align(c_in.accesses().get(c_opd_idx)?, p_out.accesses().first()?)?
    };

    let p_in = producer.get_attr_in_accesses(ctx)?;
    let c_in = consumer.get_attr_in_accesses(ctx)?;
    let p_opds: Vec<Value> = producer.get_operation().deref(ctx).operands().collect();
    let c_opds: Vec<Value> = consumer.get_operation().deref(ctx).operands().collect();
    let remap = p_opds
        .iter()
        .zip(p_in.accesses())
        .flat_map(|p| c_opds.iter().zip(c_in.accesses()).map(move |c| (p, c)))
        .filter(|((p_val, _), (c_val, _))| p_val == c_val)
        .find_map(|((_, p_acc), (_, c_acc))| {
            let remap = edge.unify(&AxisRemap::align(c_acc, p_acc)?)?;
            let reduced = remap.apply_set(reduced_axes(ctx, producer))?;
            (reduced.is_subset(c_reduced) && covers_kernel(ctx, producer, &remap)).then_some(remap)
        })?;
    Some(Fusion {
        producer: remap,
        consumer: AxisRemap::identity(),
    })
}

/// Whether `remap` gives every axis of `kernel` a target.
fn covers_kernel(ctx: &Context, kernel: KernelOp, remap: &AxisRemap) -> bool {
    let (Some(ins), Some(outs)) = (
        kernel.get_attr_in_accesses(ctx),
        kernel.get_attr_out_accesses(ctx),
    ) else {
        return false;
    };
    ins.accesses()
        .iter()
        .chain(outs.accesses())
        .all(|acc| remap.apply_to(acc).is_some())
}

/// The union of the axes that `kernel`'s reductions eliminate.
fn reduced_axes(ctx: &Context, kernel: KernelOp) -> AxisSet {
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
    let mut tainted = vec![body.deref(ctx).get_argument(opd_idx)];
    for op in body.iter(ctx) {
        if !op.deref(ctx).operands().any(|v| tainted.contains(&v)) {
            continue;
        }
        if op_cast::<dyn ReduceOpInterface>(&*Operation::get_op_dyn(op, ctx)).is_some() {
            return true;
        }
        tainted.extend(op.deref(ctx).results());
    }
    false
}

// =======================================================================
// Mechanical Rewrite (inline producer into consumer)
// =======================================================================

/// Merges `producer` and `consumer` along `consumer`'s operand `c_opd_idx`
/// and translates both to the merged kernel's axes, inserting the fused kernel
/// at `consumer`'s position and erasing both original kernels.
fn fuse_pair(
    ctx: &mut Context,
    rewriter: &mut IRRewriter<DummyListener>,
    producer: KernelOp,
    consumer: KernelOp,
    c_opd_idx: usize,
    fusion: &Fusion,
) -> Result<KernelOp> {
    // Get producer information
    let prod_op = producer.get_operation();
    let p_operands: Vec<Value> = prod_op.deref(ctx).operands().collect();
    let p_in_accesses = producer
        .get_attr_in_accesses(ctx)
        .expect("checked by the fusion rule")
        .accesses()
        .iter()
        .map(|acc| {
            fusion
                .producer
                .apply_to(acc)
                .expect("checked by the fusion rule")
        })
        .collect::<Vec<_>>();

    let p_body = producer.get_body_block(ctx);
    let p_body_ops: Vec<Ptr<Operation>> = p_body
        .iter(ctx)
        .filter(|&op| !Operation::is_op::<YieldOp>(op, ctx))
        .collect();

    let p_yield_val = producer
        .yield_op(ctx)
        .expect("checked by the fusion rule")
        .get_operation()
        .deref(ctx)
        .get_operand(0);

    // Get consumer information
    let cons_op = consumer.get_operation();

    let c_operands: Vec<Value> = cons_op.deref(ctx).operands().collect();
    let c_result_types: Vec<TypeHandle> = cons_op.deref(ctx).result_types().collect();

    let c_in_accesses = consumer
        .get_attr_in_accesses(ctx)
        .expect("checked by the fusion rule")
        .accesses()
        .to_vec();
    let c_out_accesses = consumer
        .get_attr_out_accesses(ctx)
        .expect("checked by the fusion rule")
        .accesses()
        .to_vec();

    let c_body = consumer.get_body_block(ctx);
    let c_body_ops: Vec<Ptr<Operation>> = c_body
        .iter(ctx)
        .filter(|&op| !Operation::is_op::<YieldOp>(op, ctx))
        .collect();
    let c_yield_vals: Vec<Value> = consumer
        .yield_op(ctx)
        .expect("checked by the fusion rule")
        .get_operation()
        .deref(ctx)
        .operands()
        .collect();

    // Build merged operands and in_accesses
    let p_n_operands = p_operands.len();
    let mut merged_operands = p_operands;
    let mut merged_in_accesses = p_in_accesses;
    let mut c_arg_slot: Vec<Option<usize>> = Vec::with_capacity(c_operands.len());

    for (j, (opd, acc)) in c_operands.into_iter().zip(c_in_accesses).enumerate() {
        if j == c_opd_idx {
            c_arg_slot.push(None);
            continue;
        }
        let remapped_acc = fusion
            .consumer
            .apply_to(&acc)
            .expect("checked by the fusion rule");
        if let Some(existing) = merged_operands
            .iter()
            .zip(&merged_in_accesses)
            .position(|(&v, a)| v == opd && *a == remapped_acc)
        {
            // Deduplicate identical (Value, AccessMap) pairs
            c_arg_slot.push(Some(existing));
        } else {
            let slot = merged_operands.len();
            merged_operands.push(opd);
            merged_in_accesses.push(remapped_acc);
            c_arg_slot.push(Some(slot));
        }
    }

    // Build results and out accesses
    // NOTE: for now the result type is assumed to be the consumer's (V1)
    let merged_result_types = c_result_types;
    let merged_out_accesses: Vec<AccessMap> = c_out_accesses
        .iter()
        .map(|acc| {
            fusion
                .consumer
                .apply_to(acc)
                .expect("checked by the fusion rule")
        })
        .collect();

    // Build the fused kernel
    let merged = KernelOp::new(
        ctx,
        merged_operands,
        merged_result_types,
        AccessesAttr::new(merged_in_accesses),
        AccessesAttr::new(merged_out_accesses),
    )?;
    merged.get_operation().insert_before(ctx, cons_op);
    // Record that the merged kernel comes from both kernels. The cloned body
    // ops below keep their own locations.
    let loc = fused_loc(prod_op.deref(ctx).loc(), cons_op.deref(ctx).loc());
    merged.get_operation().deref_mut(ctx).set_loc(loc.clone());

    let merged_body = merged.get_body_block(ctx);

    // - Clone producer's body ops into `merged_body`
    let mut p_mapper = IrMapping::new();
    for i in 0..p_n_operands {
        let p_arg = p_body.deref(ctx).get_argument(i);
        let m_arg = merged_body.deref(ctx).get_argument(i);
        p_mapper.map_value(p_arg, m_arg);
    }
    for src_op in p_body_ops {
        clone_body_op_remapped(
            ctx,
            rewriter,
            src_op,
            &fusion.producer,
            &mut p_mapper,
            merged_body,
        );
    }
    let p_yielded = p_mapper
        .lookup_value(p_yield_val)
        .expect("producer yield operand must be defined in producer body");

    // - Map consumer's block arguments and clone consumer's body ops remapped
    let mut c_mapper = IrMapping::new();
    for (j, slot) in c_arg_slot.into_iter().enumerate() {
        let c_arg = c_body.deref(ctx).get_argument(j);
        let mapped = match slot {
            None => p_yielded,
            Some(k) => merged_body.deref(ctx).get_argument(k),
        };
        c_mapper.map_value(c_arg, mapped);
    }
    for src_op in c_body_ops {
        clone_body_op_remapped(
            ctx,
            rewriter,
            src_op,
            &fusion.consumer,
            &mut c_mapper,
            merged_body,
        );
    }

    let merged_yields: Vec<Value> = c_yield_vals
        .iter()
        .map(|&v| {
            c_mapper
                .lookup_value(v)
                .expect("consumer yield operand must be defined in consumer body")
        })
        .collect();
    let merged_yield = merged.set_yield(ctx, merged_yields)?;
    // The terminator belongs to the kernel as a whole, as after lowering.
    merged_yield.get_operation().deref_mut(ctx).set_loc(loc);

    // - Replace consumer with merged, then erase the now-dead producer.
    rewriter.replace_operation(ctx, cons_op, merged.get_operation());
    rewriter.erase_operation(ctx, prod_op);

    Ok(merged)
}

/// The location of an op built from ops at `a` and `b`: `Fused[a, b]`,
/// flattened so that repeated fusion stays one level deep (as MLIR's
/// `FusedLoc::get` does), with unknown parts and duplicates dropped.
fn fused_loc(a: &Location, b: &Location) -> Location {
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

/// Clones a flat `mkf` body op into `target_block` via Pliron's
/// [`clone_operation`], remapping its operands via `mapper`,
/// its `FieldType` result axis sets via `remap`, and any `reduce_axes`
/// attribute via `remap` (op-name agnostic).
fn clone_body_op_remapped(
    ctx: &mut Context,
    rewriter: &mut IRRewriter<DummyListener>,
    src_op: Ptr<Operation>,
    remap: &AxisRemap,
    mapper: &mut IrMapping,
    target_block: Ptr<BasicBlock>,
) {
    debug_assert!(
        src_op
            .deref(ctx)
            .operands()
            .all(|v| mapper.lookup_value(v).is_some()),
        "body op operand must be mapped before use"
    );

    let new_op = clone_operation(src_op, ctx, rewriter, mapper);

    let remapped_results: Vec<_> = {
        let op_ref = new_op.deref(ctx);
        op_ref
            .results()
            .zip(op_ref.result_types())
            .map(|(res, ty)| {
                let ty_ref = ty.deref(ctx);
                let field = ty_ref
                    .downcast_ref::<FieldType>()
                    .expect("kernel body op result must be FieldType");
                let remapped_axes = remap
                    .apply_set(field.axes())
                    .expect("axis remap must cover body op result axes");
                (res, remapped_axes, field.dtype())
            })
            .collect()
    };
    for (res, axes, dtype) in remapped_results {
        let new_ty: TypeHandle = FieldType::get(ctx, axes, dtype).into();
        res.set_type(ctx, new_ty);
    }

    let remapped_reduce = new_op
        .deref(ctx)
        .attributes
        .get::<AxisSetAttr>(&ATTR_KEY_REDUCE_AXES)
        .map(|red| {
            remap
                .apply_set(red.axes())
                .expect("axis remap must cover reduce_axes")
        });
    if let Some(axes) = remapped_reduce {
        new_op
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_REDUCE_AXES.clone(), AxisSetAttr::new(axes));
    }

    new_op.insert_at_back(target_block, ctx);
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ops::{
            contract::ContractOp,
            elementwise::{CastOp, ReluOp},
            reduce::ReduceOp,
        },
        passes::lower::{LowerMkgToMkf, lower_graph},
    };
    use common::{DType, test::parse_type, viz::provenance};
    use dialect_mkg::ops::{MatmulOp as MkgMatmulOp, OutputOp, ReluOp as MkgReluOp};
    use pliron::{
        common_traits::Verify,
        ident,
        parsable::parse_from_str,
        pass::{AnalysisManager, Pass},
        printable::Printable,
        result::ExpectOk,
    };
    use rstest::rstest;

    use crate::{access::AccessEntry, axis::AxisId};

    fn access_entry(i: u8) -> AccessEntry {
        AccessEntry::axis(i).unwrap()
    }

    fn access_map(entries: Vec<AccessEntry>) -> AccessMap {
        AccessMap::new(entries).unwrap()
    }

    /// `MatMul1 -> ReLU -> MatMul2`: lowers via `LowerMkgToMkf`, fuses
    /// via `FuseKernels`, verifies 3 -> 2 kernels (MatMul1+ReLU fused, MatMul2
    /// separate), round-trips print -> parse -> verify, and checks idempotence.
    #[test]
    fn fuses_matmul_relu_matmul_and_roundtrips() {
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

        let mut analyses = AnalysisManager::default();
        LowerMkgToMkf::default()
            .run(graph.get_operation(), ctx, &mut analyses)
            .expect_ok(ctx);
        assert_eq!(entry.iter(ctx).count(), 4); // 3 kernels + mkg.output

        let res = FuseKernels
            .run(graph.get_operation(), ctx, &mut analyses)
            .expect_ok(ctx);
        assert_eq!(res.ir_changed, IRStatus::Changed);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        // Print -> parse -> verify fused graph.
        let printed = graph.get_operation().disp(ctx).to_string();
        let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
        parsed.deref(ctx).verify(ctx).expect_ok(ctx);

        let pgraph = Operation::get_op::<GraphOp>(parsed, ctx).expect("mkg.graph");
        let ops: Vec<_> = pgraph.get_entry_block(ctx).iter(ctx).collect();
        assert_eq!(ops.len(), 3); // MatMul1+ReLU, MatMul2, mkg.output

        let k0 = Operation::get_op::<KernelOp>(ops[0], ctx).expect("fused MatMul1+ReLU");
        let k1 = Operation::get_op::<KernelOp>(ops[1], ctx).expect("MatMul2");
        assert!(Operation::is_op::<OutputOp>(ops[2], ctx));

        // k0: contract, cast, relu, yield (4 ops)
        // k1: contract, cast, yield (3 ops)
        let k0_body: Vec<_> = k0.get_body_block(ctx).iter(ctx).collect();
        assert_eq!(k0_body.len(), 4);
        assert!(Operation::is_op::<ContractOp>(k0_body[0], ctx));
        assert!(Operation::is_op::<CastOp>(k0_body[1], ctx));
        assert!(Operation::is_op::<ReluOp>(k0_body[2], ctx));
        assert!(Operation::is_op::<YieldOp>(k0_body[3], ctx));

        assert_eq!(k1.get_body_block(ctx).iter(ctx).count(), 3);

        // Idempotence: second run fuses nothing.
        let res2 = FuseKernels
            .run(graph.get_operation(), ctx, &mut analyses)
            .expect_ok(ctx);
        assert_eq!(res2.ir_changed, IRStatus::Unchanged);
    }

    /// Catches a dead second reader of `h` making its producer look multi-use, which
    /// blocks fusion and leaves a kernel writing a buffer nobody reads.
    #[test]
    fn dead_reader_does_not_block_fusion() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
        let graph = GraphOp::new(ctx, ident!("dead"), vec![x_ty, w_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [x, w] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));

        let mm = MkgMatmulOp::new(ctx, x, w, DType::F16).expect_ok(ctx);
        mm.get_operation().insert_at_back(entry, ctx);
        let h = mm.get_result_res(ctx);
        let [_dead, live] = [(); 2].map(|()| {
            let relu = MkgReluOp::new(ctx, h).expect_ok(ctx);
            relu.get_operation().insert_at_back(entry, ctx);
            relu.get_result_res(ctx)
        });
        graph.set_output(ctx, vec![live]).expect_ok(ctx);

        lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
        fuse_graph(ctx, graph).expect_ok(ctx);
        assert_eq!(entry.iter(ctx).count(), 2); // fused kernel + mkg.output
    }

    /// Source locations survive `lower -> fuse`: the fused kernel records both
    /// sources, while each body op keeps its own, and the unfused kernel keeps
    /// its single source.
    #[test]
    fn lower_and_fuse_preserve_provenance() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
        let graph = GraphOp::new(ctx, ident!("mlp"), vec![x_ty, w_ty, w_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [x, w1, w2] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));

        let place = |ctx: &Context, op: Ptr<Operation>, name: &str| {
            op.deref_mut(ctx).set_loc(named_loc(name));
            op.insert_at_back(entry, ctx);
        };
        let mm1 = MkgMatmulOp::new(ctx, x, w1, DType::F16).expect_ok(ctx);
        place(ctx, mm1.get_operation(), "matmul1");
        let relu = MkgReluOp::new(ctx, mm1.get_result_res(ctx)).expect_ok(ctx);
        place(ctx, relu.get_operation(), "relu1");
        let mm2 = MkgMatmulOp::new(ctx, relu.get_result_res(ctx), w2, DType::F16).expect_ok(ctx);
        place(ctx, mm2.get_operation(), "matmul2");
        graph
            .set_output(ctx, vec![mm2.get_result_res(ctx)])
            .expect_ok(ctx);

        lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
        fuse_graph(ctx, graph).expect_ok(ctx);

        let names = |op: Ptr<Operation>| provenance(op.deref(ctx).loc());
        let ops: Vec<_> = entry.iter(ctx).collect();
        let fused = Operation::get_op::<KernelOp>(ops[0], ctx).expect("fused kernel");
        assert_eq!(names(ops[0]), ["matmul1", "relu1"]);
        let body: Vec<Vec<String>> = fused
            .get_body_block(ctx)
            .iter(ctx)
            .map(|op| provenance(op.deref(ctx).loc()))
            .collect();
        // contract, cast, relu, yield
        assert_eq!(
            body,
            [
                vec!["matmul1"],
                vec!["matmul1"],
                vec!["relu1"],
                vec!["matmul1", "relu1"]
            ]
        );
        assert_eq!(names(ops[1]), ["matmul2"]);
    }

    /// Repeated fusion must not nest `Fused[Fused[..], ..]` or repeat a
    /// source, and unknown parts carry no information.
    #[test]
    fn fused_loc_flattens_dedups_and_drops_unknown() {
        let [a, b, c] = ["a", "b", "c"].map(named_loc);
        let ab = fused_loc(&a, &b);
        assert_eq!(provenance(&ab), ["a", "b"]);

        let abc = fused_loc(&ab, &c);
        let Location::Fused { locations, .. } = &abc else {
            panic!("expected a fused location, got {abc:?}");
        };
        assert_eq!(locations, &[a.clone(), b, c]);

        assert_eq!(fused_loc(&a, &a), a);
        assert_eq!(fused_loc(&Location::Unknown, &a), a);
    }

    fn named_loc(name: &str) -> Location {
        Location::Named {
            name: name.to_string(),
            child_loc: Box::new(Location::Unknown),
        }
    }

    /// Exercises non-identity axis remapping (including axis-ID collision where
    /// producer's `d2` is reduced `K` while consumer's `d2` is free `N`),
    /// transposed consumer accesses, and multi-step epilogue chaining.
    #[test]
    fn remaps_colliding_and_transposed_axes_across_epilogue_chain() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[1, 4096, 1024], f16, gpu:0>");
        let mid_f32_ty = parse_type(ctx, "mkg.tensor <[B, 4096, 1024], f32, gpu:0>");
        let mid_f16_ty = parse_type(ctx, "mkg.tensor <[B, 4096, 1024], f16, gpu:0>");
        let out_t_ty = parse_type(ctx, "mkg.tensor <[1024, 4096, B], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("chain"), vec![x_ty, w_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let [x, w] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));

        // P: d0 = B, d1 = 4096 (M), d2 = 4096 (K, reduced!), d3 = 1024 (N).
        // out_accesses = [[d0, d1, d3]] (f32, no cast yet).
        let p = KernelOp::new(
            ctx,
            vec![x, w],
            vec![mid_f32_ty],
            AccessesAttr::new(vec![
                access_map(vec![access_entry(0), access_entry(1), access_entry(2)]),
                access_map(vec![
                    AccessEntry::PinnedZero,
                    access_entry(2),
                    access_entry(3),
                ]),
            ]),
            AccessesAttr::new(vec![access_map(vec![
                access_entry(0),
                access_entry(1),
                access_entry(3),
            ])]),
        )
        .expect_ok(ctx);
        p.get_operation().insert_at_back(entry, ctx);
        let pb = p.get_body_block(ctx);
        let [pa, pw] = [0, 1].map(|i| pb.deref(ctx).get_argument(i));
        let contract = ContractOp::new(ctx, pa, pw, AxisSet::singleton(AxisId::id(2)), DType::F32)
            .expect_ok(ctx);
        contract.get_operation().insert_at_back(pb, ctx);
        p.set_yield(ctx, vec![contract.get_result_res(ctx)])
            .expect_ok(ctx);

        // C1: in_accesses = [[d0, d1, d2]] where d2 is N (collides with P's reduced d2!).
        // Body: cast(f32 -> f16) + relu.
        let p_res = p.get_operation().deref(ctx).get_result(0);
        let c1_acc = AccessesAttr::new(vec![access_map(vec![
            access_entry(0),
            access_entry(1),
            access_entry(2),
        ])]);
        let c1 = KernelOp::new(ctx, vec![p_res], vec![mid_f16_ty], c1_acc.clone(), c1_acc)
            .expect_ok(ctx);
        c1.get_operation().insert_at_back(entry, ctx);
        let c1b = c1.get_body_block(ctx);
        let c1_arg = c1b.deref(ctx).get_argument(0);
        let cast = CastOp::new(ctx, c1_arg, DType::F16).expect_ok(ctx);
        cast.get_operation().insert_at_back(c1b, ctx);
        let relu1 = ReluOp::new(ctx, cast.get_result_res(ctx)).expect_ok(ctx);
        relu1.get_operation().insert_at_back(c1b, ctx);
        c1.set_yield(ctx, vec![relu1.get_result_res(ctx)])
            .expect_ok(ctx);

        // C2: transposed output! in_accesses = [[d2, d1, d0]], out_accesses = [[d0, d1, d2]].
        let c1_res = c1.get_operation().deref(ctx).get_result(0);
        let c2 = KernelOp::new(
            ctx,
            vec![c1_res],
            vec![out_t_ty],
            AccessesAttr::new(vec![access_map(vec![
                access_entry(2),
                access_entry(1),
                access_entry(0),
            ])]),
            AccessesAttr::new(vec![access_map(vec![
                access_entry(0),
                access_entry(1),
                access_entry(2),
            ])]),
        )
        .expect_ok(ctx);
        c2.get_operation().insert_at_back(entry, ctx);
        let c2b = c2.get_body_block(ctx);
        let c2_arg = c2b.deref(ctx).get_argument(0);
        let relu2 = ReluOp::new(ctx, c2_arg).expect_ok(ctx);
        relu2.get_operation().insert_at_back(c2b, ctx);
        c2.set_yield(ctx, vec![relu2.get_result_res(ctx)])
            .expect_ok(ctx);

        let c2_res = c2.get_operation().deref(ctx).get_result(0);
        graph.set_output(ctx, vec![c2_res]).expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        assert_eq!(fuse_graph(ctx, graph).expect_ok(ctx), IRStatus::Changed);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        // All 3 kernels fuse into 1 kernel + mkg.output.
        let ops: Vec<_> = entry.iter(ctx).collect();
        assert_eq!(ops.len(), 2);
        let fused = Operation::get_op::<KernelOp>(ops[0], ctx).expect("single fused kernel");
        assert_eq!(fused.get_body_block(ctx).iter(ctx).count(), 5); // contract, cast, relu, relu, yield
        assert_eq!(
            fused.get_attr_out_accesses(ctx).unwrap().accesses(),
            &[access_map(vec![
                access_entry(3),
                access_entry(1),
                access_entry(0)
            ])]
        );
    }

    /// When a consumer takes both `P`'s result and an input already used by `P`
    /// with the same remapped access map, the merged kernel deduplicates that
    /// operand into a single block argument.
    #[test]
    fn deduplicates_shared_operand_with_same_access() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("dedup"), vec![x_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let x = entry.deref(ctx).get_argument(0);

        // P: relu(x) with in = [[d0, d1]], out = [[d0, d1]].
        let id_acc = AccessesAttr::new(vec![access_map(vec![access_entry(0), access_entry(1)])]);
        let p = KernelOp::new(ctx, vec![x], vec![x_ty], id_acc.clone(), id_acc).expect_ok(ctx);
        p.get_operation().insert_at_back(entry, ctx);
        let pb = p.get_body_block(ctx);
        let pa = pb.deref(ctx).get_argument(0);
        let r1 = ReluOp::new(ctx, pa).expect_ok(ctx);
        r1.get_operation().insert_at_back(pb, ctx);
        p.set_yield(ctx, vec![r1.get_result_res(ctx)])
            .expect_ok(ctx);

        // C: takes (p_res, x) both with [d0, d1], yields (relu(p_res), x).
        let p_res = p.get_operation().deref(ctx).get_result(0);
        let c = KernelOp::new(
            ctx,
            vec![p_res, x],
            vec![x_ty, x_ty],
            AccessesAttr::new(vec![
                access_map(vec![access_entry(0), access_entry(1)]),
                access_map(vec![access_entry(0), access_entry(1)]),
            ]),
            AccessesAttr::new(vec![
                access_map(vec![access_entry(0), access_entry(1)]),
                access_map(vec![access_entry(0), access_entry(1)]),
            ]),
        )
        .expect_ok(ctx);
        c.get_operation().insert_at_back(entry, ctx);
        let cb = c.get_body_block(ctx);
        let [c0, c1] = [0, 1].map(|i| cb.deref(ctx).get_argument(i));
        let r2 = ReluOp::new(ctx, c0).expect_ok(ctx);
        r2.get_operation().insert_at_back(cb, ctx);
        c.set_yield(ctx, vec![r2.get_result_res(ctx), c1])
            .expect_ok(ctx);

        let c_res0 = c.get_operation().deref(ctx).get_result(0);
        let c_res1 = c.get_operation().deref(ctx).get_result(1);
        graph.set_output(ctx, vec![c_res0, c_res1]).expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        assert_eq!(fuse_graph(ctx, graph).expect_ok(ctx), IRStatus::Changed);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let ops: Vec<_> = entry.iter(ctx).collect();
        assert_eq!(ops.len(), 2);
        let fused = Operation::get_op::<KernelOp>(ops[0], ctx).expect("fused kernel");
        // `x` was deduplicated: merged kernel has 1 operand, not 2.
        assert_eq!(fused.get_operation().deref(ctx).get_num_operands(), 1);
        assert_eq!(fused.get_body_block(ctx).deref(ctx).get_num_arguments(), 1);
    }

    #[derive(Clone, Copy)]
    enum RejectCase {
        MultiUseProducer,
        ConsumerExtraBroadcastAxis,
        PinnedZeroAxisMismatch,
    }

    #[rstest]
    #[case::multi_use_producer(RejectCase::MultiUseProducer)]
    #[case::consumer_extra_broadcast_axis(RejectCase::ConsumerExtraBroadcastAxis)]
    #[case::pinned_zero_axis_mismatch(RejectCase::PinnedZeroAxisMismatch)]
    fn skips_illegal_or_policy_rejected_fusions(#[case] case: RejectCase) {
        let ctx = &mut Context::new();
        match case {
            RejectCase::MultiUseProducer => {
                let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
                let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
                let graph = GraphOp::new(ctx, ident!("multi"), vec![x_ty, w_ty]).expect_ok(ctx);
                let entry = graph.get_entry_block(ctx);
                let [x, w] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));

                let mm = MkgMatmulOp::new(ctx, x, w, DType::F16).expect_ok(ctx);
                mm.get_operation().insert_at_back(entry, ctx);
                let h = mm.get_result_res(ctx);
                let relu = MkgReluOp::new(ctx, h).expect_ok(ctx);
                relu.get_operation().insert_at_back(entry, ctx);
                // `h` has 2 uses: `relu` AND `mkg.output`.
                graph
                    .set_output(ctx, vec![h, relu.get_result_res(ctx)])
                    .expect_ok(ctx);

                lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
                assert_eq!(fuse_graph(ctx, graph).expect_ok(ctx), IRStatus::Unchanged);
                assert_eq!(entry.iter(ctx).count(), 3); // 2 kernels + mkg.output
            }
            RejectCase::ConsumerExtraBroadcastAxis => {
                let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
                let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
                let extra_ty = parse_type(ctx, "mkg.tensor <[H, B, 4096], f16, gpu:0>");
                let graph =
                    GraphOp::new(ctx, ident!("bcast"), vec![x_ty, w_ty, extra_ty]).expect_ok(ctx);
                let entry = graph.get_entry_block(ctx);
                let [x, w, extra] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));

                let mm = MkgMatmulOp::new(ctx, x, w, DType::F16).expect_ok(ctx);
                mm.get_operation().insert_at_back(entry, ctx);
                lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
                let h_kernel_res = entry.iter(ctx).next().unwrap().deref(ctx).get_result(0);

                // Consumer carries an extra axis `d0` (H) not present in `h` (`[d1, d2]`).
                let c = KernelOp::new(
                    ctx,
                    vec![h_kernel_res, extra],
                    vec![extra_ty],
                    AccessesAttr::new(vec![
                        access_map(vec![access_entry(1), access_entry(2)]),
                        access_map(vec![access_entry(0), access_entry(1), access_entry(2)]),
                    ]),
                    AccessesAttr::new(vec![access_map(vec![
                        access_entry(0),
                        access_entry(1),
                        access_entry(2),
                    ])]),
                )
                .expect_ok(ctx);
                c.get_operation().insert_at_back(entry, ctx);
                let cb = c.get_body_block(ctx);
                let c_extra = cb.deref(ctx).get_argument(1);
                let r = ReluOp::new(ctx, c_extra).expect_ok(ctx);
                r.get_operation().insert_at_back(cb, ctx);
                c.set_yield(ctx, vec![r.get_result_res(ctx)]).expect_ok(ctx);

                let c_res = c.get_operation().deref(ctx).get_result(0);
                graph.set_output(ctx, vec![c_res]).expect_ok(ctx);
                graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

                assert_eq!(fuse_graph(ctx, graph).expect_ok(ctx), IRStatus::Unchanged);
            }
            RejectCase::PinnedZeroAxisMismatch => {
                let x_ty = parse_type(ctx, "mkg.tensor <[1, 4096], f16, gpu:0>");
                let graph = GraphOp::new(ctx, ident!("pin"), vec![x_ty]).expect_ok(ctx);
                let entry = graph.get_entry_block(ctx);
                let x = entry.deref(ctx).get_argument(0);

                // P outputs `[0, d0]`.
                let p_acc = AccessesAttr::new(vec![access_map(vec![
                    AccessEntry::PinnedZero,
                    access_entry(0),
                ])]);
                let p =
                    KernelOp::new(ctx, vec![x], vec![x_ty], p_acc.clone(), p_acc).expect_ok(ctx);
                p.get_operation().insert_at_back(entry, ctx);
                let pb = p.get_body_block(ctx);
                let p_arg = pb.deref(ctx).get_argument(0);
                let r1 = ReluOp::new(ctx, p_arg).expect_ok(ctx);
                r1.get_operation().insert_at_back(pb, ctx);
                p.set_yield(ctx, vec![r1.get_result_res(ctx)])
                    .expect_ok(ctx);

                // C reads `[d0, d1]` (real axis where P had PinnedZero).
                let p_res = p.get_operation().deref(ctx).get_result(0);
                let c_acc =
                    AccessesAttr::new(vec![access_map(vec![access_entry(0), access_entry(1)])]);
                let c = KernelOp::new(ctx, vec![p_res], vec![x_ty], c_acc.clone(), c_acc)
                    .expect_ok(ctx);
                c.get_operation().insert_at_back(entry, ctx);
                let cb = c.get_body_block(ctx);
                let c_arg = cb.deref(ctx).get_argument(0);
                let r2 = ReluOp::new(ctx, c_arg).expect_ok(ctx);
                r2.get_operation().insert_at_back(cb, ctx);
                c.set_yield(ctx, vec![r2.get_result_res(ctx)])
                    .expect_ok(ctx);

                let c_res = c.get_operation().deref(ctx).get_result(0);
                graph.set_output(ctx, vec![c_res]).expect_ok(ctx);
                graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

                assert_eq!(fuse_graph(ctx, graph).expect_ok(ctx), IRStatus::Unchanged);
            }
        }
    }

    #[test]
    fn pass_rejects_non_graph_op() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let graph = GraphOp::new(ctx, ident!("g"), vec![x_ty]).expect_ok(ctx);
        let entry = graph.get_entry_block(ctx);
        let x = entry.deref(ctx).get_argument(0);
        let relu = MkgReluOp::new(ctx, x).expect_ok(ctx);
        relu.get_operation().insert_at_back(entry, ctx);

        let mut analyses = AnalysisManager::default();
        let err = FuseKernels
            .run(relu.get_operation(), ctx, &mut analyses)
            .err()
            .expect("FuseKernels should reject non-GraphOp");
        assert!(matches!(
            err.err.downcast_ref::<FuseErr>(),
            Some(FuseErr::NotAGraphOp { .. })
        ));
    }

    /// The SwiGLU block becomes two kernels, using all three rules. Everything
    /// but the down projection runs in one pass over `x`.
    ///
    /// Two, not one: the down projection reduces the axis the other two
    /// produce, so SF3 must decline that edge.
    #[test]
    fn swiglu_fuses_to_two_kernels() {
        let ctx = &mut Context::new();
        let (graph, _) = dialect_mkg::passes::swiglu_fixture(ctx);
        lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
        fuse_graph(ctx, graph).expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let entry = graph.get_entry_block(ctx);
        let x = entry.deref(ctx).get_argument(0);
        let kernels: Vec<KernelOp> = entry
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<KernelOp>(op, ctx))
            .collect();
        let [gate, down] = kernels[..] else {
            panic!("expected 2 kernels, got {}", kernels.len());
        };
        let count = |kernel: KernelOp| {
            let ops: Vec<_> = kernel.get_body_block(ctx).iter(ctx).collect();
            let contracts = ops
                .iter()
                .filter(|&&op| Operation::is_op::<ContractOp>(op, ctx));
            let sums = ops
                .iter()
                .filter(|&&op| Operation::is_op::<ReduceOp>(op, ctx));
            (contracts.count(), sums.count())
        };
        assert_eq!((count(gate), count(down)), ((2, 1), (1, 0)));

        // `x` is read once by the first kernel, and by the residual add.
        let reads = |kernel: KernelOp| {
            let opds: Vec<Value> = kernel.get_operation().deref(ctx).operands().collect();
            (opds.iter().filter(|&&v| v == x).count(), opds.len())
        };
        assert_eq!((reads(gate), reads(down)), ((1, 3), (1, 3)));

        let d2 = AxisSet::singleton(AxisId::new(2).unwrap());
        assert_eq!(reduced_axes(ctx, gate), d2);
    }

    /// `(x * rsqrt(sum_k x^2)) @ w` without scale hoisting. The matmul needs the
    /// finished sum, so one kernel would have to read `x` twice.
    #[test]
    fn shared_stream_declines_dependent_reductions() {
        let ctx = &mut Context::new();
        let text = "
            mkg.graph @g: builtin.function <(X, W) -> (Y)> { ^entry(x: X, w: W):
                sq = mkg.mul (x, x) : X;
                ss = mkg.reduce <add> (sq) dims [1] : (X) -> (S);
                inv = mkg.rsqrt (ss) : S;
                invb = mkg.broadcast (inv) dims [0] : (S) -> (X);
                xn = mkg.mul (x, invb) : X;
                y = mkg.matmul (xn, w) : (X, W) -> (Y);
                mkg.output (y)
            }"
        .replace('X', "mkg.tensor <[B, 64], f32, gpu:0>")
        .replace('W', "mkg.tensor <[64, 32], f32, gpu:0>")
        .replace('Y', "mkg.tensor <[B, 32], f32, gpu:0>")
        .replace('S', "mkg.tensor <[B], f32, gpu:0>");
        let op = parse_from_str(Operation::top_level_parser(), ctx, &text).expect_ok(ctx);
        let graph = Operation::get_op::<GraphOp>(op, ctx).expect("an mkg.graph");
        lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
        fuse_graph(ctx, graph).expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        // The sum with its prologue and epilogue, and the matmul with its own.
        assert_eq!(graph.get_entry_block(ctx).iter(ctx).count(), 3);
    }
}
