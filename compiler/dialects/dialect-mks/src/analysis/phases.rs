//! The phases of a Task: what runs before, inside, between and after its passes over a stream
//! axis.
//!
//! The body of an `mkf.kernel` is a flat DAG of ops. [`derive_phases`] sorts it into loops, given
//! the stream axes of the schedule. For one stream axis `s`:
//!
//! - A **pass** walks over all of `s` once. Reducing over `s` takes a pass, and so does writing
//!   an output that has `s`. A reduction that reads the result of an earlier one needs a later
//!   pass, because that result is only complete once its pass is over. The number of such
//!   reductions on the way to a value is its **reduction depth**.
//! - The **prologue** runs once before the first pass, the **epilogue** once after the last one,
//!   and an **inter-pass** phase between two passes.
//!
//! Ops with `s` go to the passes that need their result, found by walking backward from what the
//! pass produces. A forward walk would put an input into the first pass that could load it, not
//! the first that uses it. Every phase may contain passes over the remaining, inner stream axes.
//!
//! `docs/PhaseDerivation.md` explains the algorithm step by step with examples.

use std::collections::{BTreeSet, HashMap, HashSet};

use common::TypeExt;
use dialect_mkf::{
    axis::{AxisId, AxisSet},
    ops::kernel::{KernelOp, YieldOp},
    types::FieldType,
};
use pliron::{
    context::{Context, Ptr},
    op::Op,
    operation::Operation,
    value::Value,
};

use super::footprint::reduced_axes;
use crate::attributes::ScheduleAttr;

#[cfg(test)]
mod tests;

// =======================================================================
// Phases
// =======================================================================

/// What a Task, or one phase of it, runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhaseBody {
    /// These ops, once and in order. No stream axis is involved.
    Flat(Vec<Ptr<Operation>>),
    /// Passes over a stream axis, with the phases around them.
    Stream(Box<StreamPhases>),
}

/// The phases around and inside the passes over one stream axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamPhases {
    pub axis: AxisId,
    /// Runs once, before `passes[0]`.
    pub prologue: PhaseBody,
    /// Never empty.
    pub passes: Vec<StreamPass>,
    /// `inter_pass[p]` runs once, between `passes[p]` and `passes[p + 1]`.
    pub inter_pass: Vec<PhaseBody>,
    /// Runs once, after the last pass.
    pub epilogue: PhaseBody,
}

/// One walk over all tiles of a stream axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamPass {
    /// Indices of the kernel inputs that this pass loads. Each has this stream axis or one inside
    /// it.
    pub demanded_inputs: BTreeSet<usize>,
    /// What one stream step runs.
    pub body: PhaseBody,
}

impl PhaseBody {
    /// The ops, if no stream axis is involved.
    pub fn as_flat(&self) -> Option<&[Ptr<Operation>]> {
        match self {
            Self::Flat(ops) => Some(ops),
            Self::Stream(_) => None,
        }
    }

    /// How many passes over one stream axis load kernel input `input`.
    ///
    /// For nested stream axes this is the maximum over the axes, not the product: one pass inside
    /// one pass still loads each tile once. It is 0 for an input that is not streamed.
    pub fn pass_count(&self, input: usize) -> usize {
        let Self::Stream(phases) = self else {
            return 0;
        };
        let nested = phases.children().map(|body| body.pass_count(input)).max();
        phases.passes_loading(input).max(nested.unwrap_or(0))
    }
}

impl StreamPhases {
    /// How many passes over this axis load kernel input `input`.
    pub(crate) fn passes_loading(&self, input: usize) -> usize {
        self.passes
            .iter()
            .filter(|pass| pass.demanded_inputs.contains(&input))
            .count()
    }

    /// The body of every phase and every pass.
    pub(crate) fn children(&self) -> impl Iterator<Item = &PhaseBody> {
        [&self.prologue, &self.epilogue]
            .into_iter()
            .chain(&self.inter_pass)
            .chain(self.passes.iter().map(|pass| &pass.body))
    }
}

// =======================================================================
// Derivation
// =======================================================================

type OpPtr = Ptr<Operation>;

/// Derives what one Task of `kernel` runs under `schedule`.
///
/// `kernel` must be verified. Ops that `mkf.yield` does not depend on are left out.
pub fn derive_phases(ctx: &Context, kernel: KernelOp, schedule: &ScheduleAttr) -> PhaseBody {
    let body = kernel.get_body_block(ctx);
    let inputs: Vec<Value> = body.deref(ctx).arguments().collect();
    let input_index: HashMap<Value, usize> = inputs
        .into_iter()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    let ops: Vec<OpPtr> = body
        .iter(ctx)
        .filter(|&op| !Operation::is_op::<YieldOp>(op, ctx))
        .collect();
    let outputs: Vec<Value> = kernel
        .yield_op(ctx)
        .map(|y| y.get_operation().deref(ctx).operands().collect())
        .unwrap_or_default();
    let stream_axes: Vec<AxisId> = schedule.stream().iter().map(|e| e.axis).collect();

    derive_body(ctx, &input_index, &ops, &outputs, &stream_axes)
}

/// Sorts `ops` into the phases that compute `outputs`, with passes over `stream_axes` from the
/// outermost to the innermost.
fn derive_body(
    ctx: &Context,
    input_index: &HashMap<Value, usize>,
    ops: &[OpPtr],
    outputs: &[Value],
    stream_axes: &[AxisId],
) -> PhaseBody {
    let ops = live_ops(ctx, ops, outputs);
    let Some((&axis, inner_axes)) = stream_axes.split_first() else {
        return PhaseBody::Flat(ops);
    };
    let level = StreamLevel::new(ctx, input_index, ops, outputs, axis, inner_axes);
    match level.num_passes() {
        // Nothing here has this axis.
        0 => derive_body(ctx, input_index, &level.ops, outputs, inner_axes),
        num_passes => PhaseBody::Stream(Box::new(level.derive_phases(num_passes))),
    }
}

/// The ops among `ops` that `outputs` depend on, in the same order.
fn live_ops(ctx: &Context, ops: &[OpPtr], outputs: &[Value]) -> Vec<OpPtr> {
    let candidates: HashSet<OpPtr> = ops.iter().copied().collect();
    let live = ops_behind(ctx, outputs.to_vec(), |_, op| candidates.contains(&op));
    in_order(ops, &live)
}

/// Every op that `values` depend on, walking backward for as long as `follow` accepts the value
/// and the op that defines it.
fn ops_behind(
    ctx: &Context,
    values: Vec<Value>,
    follow: impl Fn(Value, OpPtr) -> bool,
) -> HashSet<OpPtr> {
    let mut found = HashSet::new();
    let mut worklist = values;
    while let Some(value) = worklist.pop() {
        if let Some(op) = value.defining_op()
            && follow(value, op)
            && found.insert(op)
        {
            worklist.extend(op.deref(ctx).operands());
        }
    }
    found
}

fn operands_of<'a>(ctx: &Context, ops: impl IntoIterator<Item = &'a OpPtr>) -> Vec<Value> {
    let mut operands = Vec::new();
    for op in ops {
        operands.extend(op.deref(ctx).operands());
    }
    operands
}

/// The ops of `all` that are in `subset`, in the order of `all`.
fn in_order(all: &[OpPtr], subset: &HashSet<OpPtr>) -> Vec<OpPtr> {
    all.iter()
        .copied()
        .filter(|op| subset.contains(op))
        .collect()
}

fn field_axes(ctx: &Context, value: Value) -> AxisSet {
    FieldType::of_value(ctx, value)
        .expect("every value in the body of a verified mkf.kernel is an mkf.field")
        .axes()
}

/// The ops to sort into phases around one stream axis.
struct StreamLevel<'a> {
    ctx: &'a Context,
    input_index: &'a HashMap<Value, usize>,
    /// In topological order, and all needed for `outputs`.
    ops: Vec<OpPtr>,
    outputs: &'a [Value],
    axis: AxisId,
    /// The stream axes inside `axis`, outermost first.
    inner_axes: &'a [AxisId],
    /// `axis` and `inner_axes`. A value without any of them does not change while this level
    /// streams, so it is computed outside of the passes.
    level_axes: AxisSet,
    /// Reduction depth of each op along `axis`: how many reductions over it lie on the way to the
    /// op's result, including the op itself.
    depth: HashMap<OpPtr, usize>,
    /// The ops that reduce `axis`.
    reductions: HashSet<OpPtr>,
}

impl<'a> StreamLevel<'a> {
    fn new(
        ctx: &'a Context,
        input_index: &'a HashMap<Value, usize>,
        ops: Vec<OpPtr>,
        outputs: &'a [Value],
        axis: AxisId,
        inner_axes: &'a [AxisId],
    ) -> Self {
        let mut level = Self {
            ctx,
            input_index,
            ops,
            outputs,
            axis,
            inner_axes,
            level_axes: AxisSet::from_axes(inner_axes).union(AxisSet::singleton(axis)),
            depth: HashMap::new(),
            reductions: HashSet::new(),
        };
        for &op in &level.ops {
            let operands = operands_of(ctx, [&op]);
            let depths = operands.into_iter().map(|v| level.value_depth(v));
            let mut depth = depths.max().unwrap_or(0);
            if reduced_axes(ctx, op).contains(axis) {
                level.reductions.insert(op);
                depth += 1;
            }
            level.depth.insert(op, depth);
        }
        level
    }

    /// Reduction depth of a value. Inputs, and values from outside this level, have depth 0.
    fn value_depth(&self, value: Value) -> usize {
        let op = value.defining_op();
        op.and_then(|op| self.depth.get(&op).copied()).unwrap_or(0)
    }

    /// The outputs that have the stream axis. They are written tile by tile, during a pass.
    fn streamed_outputs(&self) -> impl Iterator<Item = Value> {
        let outputs = self.outputs.iter().copied();
        outputs.filter(|&value| field_axes(self.ctx, value).contains(self.axis))
    }

    fn num_passes(&self) -> usize {
        // A reduction at depth `d` runs in pass `d - 1`, which makes `d` passes. A streamed
        // output at depth `d` needs `d` finished passes and one more to write it.
        let reductions = self.reductions.iter().map(|op| self.depth[op]);
        let outputs = self.streamed_outputs().map(|v| self.value_depth(v) + 1);
        reductions.chain(outputs).max().unwrap_or(0)
    }

    fn derive_phases(&self, num_passes: usize) -> StreamPhases {
        let pass_ops: Vec<HashSet<OpPtr>> = (0..num_passes).map(|p| self.pass_ops(p)).collect();
        let in_some_pass = |op: OpPtr| pass_ops.iter().any(|ops| ops.contains(&op));

        // Ops outside the passes that a later pass reads and that need an earlier one. An op that
        // only feeds the outputs can wait for the epilogue, whatever its depth.
        let read_by_later_passes = operands_of(self.ctx, pass_ops.iter().skip(1).flatten());
        let feeds_later_pass = ops_behind(self.ctx, read_by_later_passes, |_, op| {
            self.depth.get(&op).is_some_and(|&depth| depth > 0) && !in_some_pass(op)
        });

        let mut prologue = Vec::new();
        let mut inter_pass = vec![Vec::new(); num_passes - 1];
        let mut epilogue = Vec::new();
        for &op in self.ops.iter().filter(|&&op| !in_some_pass(op)) {
            match self.depth[&op] {
                0 => prologue.push(op),
                d if d < num_passes && feeds_later_pass.contains(&op) => inter_pass[d - 1].push(op),
                _ => epilogue.push(op),
            }
        }

        StreamPhases {
            axis: self.axis,
            prologue: self.derive_once(&prologue),
            passes: (0..num_passes)
                .map(|p| StreamPass {
                    demanded_inputs: self.pass_inputs(p, &pass_ops[p]),
                    body: self
                        .derive_inner(&in_order(&self.ops, &pass_ops[p]), &self.pass_outputs(p)),
                })
                .collect(),
            inter_pass: inter_pass.iter().map(|ops| self.derive_once(ops)).collect(),
            epilogue: self.derive_once(&epilogue),
        }
    }

    /// What pass `p` exists for: its reductions and the streamed outputs it writes.
    fn pass_outputs(&self, p: usize) -> Vec<Value> {
        let reductions = self.ops.iter().filter(|op| self.reductions.contains(op));
        let reductions = reductions.filter(|op| self.depth[op] == p + 1);
        let results = reductions.map(|op| op.deref(self.ctx).get_result(0));
        let outputs = self
            .streamed_outputs()
            .filter(|&v| self.value_depth(v) == p);
        unique(results.chain(outputs))
    }

    /// The ops of pass `p`: those that compute [`pass_outputs`](Self::pass_outputs) tile by tile.
    ///
    /// Two passes that need the same op both get it. Its result has the stream axis, and keeping
    /// all tiles of it from one pass to the next would take too much SMEM.
    fn pass_ops(&self, p: usize) -> HashSet<OpPtr> {
        ops_behind(self.ctx, self.pass_outputs(p), |value, op| {
            if self.reductions.contains(&op) {
                // A reduction belongs to one pass only. For a later pass its result is ready.
                return self.depth[&op] == p + 1;
            }
            self.depth.contains_key(&op) && self.changes_in_pass(value)
        })
    }

    /// The kernel inputs that `ops`, the ops of pass `p`, stream over.
    fn pass_inputs(&self, p: usize, ops: &HashSet<OpPtr>) -> BTreeSet<usize> {
        // An input that is itself an output has no op that reads it.
        let read = operands_of(self.ctx, ops);
        self.pass_outputs(p)
            .into_iter()
            .chain(read)
            .filter(|&value| self.changes_in_pass(value))
            .filter_map(|value| self.input_index.get(&value).copied())
            .collect()
    }

    /// Whether `value` has a stream axis of this level.
    fn changes_in_pass(&self, value: Value) -> bool {
        let axes = field_axes(self.ctx, value);
        !axes.intersection(self.level_axes).is_empty()
    }

    /// The body of a phase that runs once, outside the passes over this axis.
    fn derive_once(&self, ops: &[OpPtr]) -> PhaseBody {
        self.derive_inner(
            &self.with_inner_inputs(ops),
            &self.results_read_outside(ops),
        )
    }

    fn derive_inner(&self, ops: &[OpPtr], outputs: &[Value]) -> PhaseBody {
        derive_body(self.ctx, self.input_index, ops, outputs, self.inner_axes)
    }

    /// `ops` and the ops that compute their operands along inner stream axes.
    ///
    /// A pass may have claimed such an op, for example a `relu(x)` that both the pass and a
    /// reduction in the prologue read. Tiles of an inner axis are not kept from one phase to the
    /// next, so each phase computes them again.
    fn with_inner_inputs(&self, ops: &[OpPtr]) -> Vec<OpPtr> {
        let mut closed = ops_behind(self.ctx, operands_of(self.ctx, ops), |value, op| {
            self.changes_in_pass(value)
                && !field_axes(self.ctx, value).contains(self.axis)
                && self.depth.contains_key(&op)
                && !self.reductions.contains(&op)
        });
        closed.extend(ops);
        in_order(&self.ops, &closed)
    }

    /// The results of `ops` that are outputs or that an op outside `ops` reads.
    fn results_read_outside(&self, ops: &[OpPtr]) -> Vec<Value> {
        let others = self.ops.iter().filter(|op| !ops.contains(op));
        let read = operands_of(self.ctx, others);
        let escaping = self.outputs.iter().copied().chain(read);
        unique(escaping.filter(|value| value.defining_op().is_some_and(|op| ops.contains(&op))))
    }
}

/// `values` without repetitions, in order of first appearance.
fn unique(values: impl Iterator<Item = Value>) -> Vec<Value> {
    let mut seen = HashSet::new();
    values.filter(|value| seen.insert(*value)).collect()
}
