//! Splits a graph into the part that runs once and the part that runs always.
//!
//! An op that depends only on parameters computes the same result every time.
//! AR2 creates such ops (`g * W`). This transform moves them into a second
//! graph that the host runs once after loading the weights:
//!
//! ```text
//! @mlp      (x, g, W) { W' = mul (W, broadcast g); y = matmul (x, W') }
//! // becomes
//! @mlp_init (g, W)    { W' = mul (W, broadcast g); output W' }
//! @mlp      (x, W')   { y = matmul (x, W') }
//! ```
//!
//! It moves computation without changing it, so every bit of the result stays
//! the same.

use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::SymbolOpInterface,
    common_traits::Named,
    context::{Context, Ptr},
    identifier::Identifier,
    irbuild::{
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::IRRewriter,
    },
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
};

use super::cleanup;
use crate::ops::{BroadcastOp, ConstOp, GraphOp};

/// Where an input of the split main graph comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputSource {
    /// Input `i` of the graph before the split.
    Original(usize),
    /// Result `i` of the init graph.
    Init(usize),
}

/// The init graph and how the two graphs connect.
pub struct InitSplit {
    /// Runs once, before the main graph.
    pub init: GraphOp,
    /// For each input of `init`, its index among the original inputs.
    pub init_inputs: Vec<usize>,
    /// For each input of the main graph, where its value comes from.
    pub main_inputs: Vec<InputSource>,
}

/// Moves every op of `graph` that depends only on parameters into a new graph
/// `@<name>_init`. `graph` is changed in place: the results of the new graph
/// become its last inputs and inputs it no longer reads are dropped.
///
/// Broadcasts and constants are never results of the init graph. Lowering
/// folds them into the kernel that reads them, so storing one would only add a
/// buffer.
///
/// Returns `None`, leaving `graph` alone, if there is nothing to move.
/// `params[i]` says whether graph input `i` is a parameter.
pub fn split_init(ctx: &mut Context, graph: GraphOp, params: &[bool]) -> Result<Option<InitSplit>> {
    let entry = graph.get_entry_block(ctx);
    let args: Vec<Value> = entry.deref(ctx).arguments().collect();
    let ops: Vec<Ptr<Operation>> = entry.iter(ctx).collect();

    // Values fixed before the graph runs, in program order.
    let mut fixed: Vec<Value> = args
        .iter()
        .zip(params)
        .filter(|(_, is_param)| **is_param)
        .map(|(&v, _)| v)
        .collect();
    let mut init_ops = Vec::new();
    for &op in &ops {
        let op_ref = op.deref(ctx);
        if op_ref.get_num_results() > 0 && op_ref.operands().all(|v| fixed.contains(&v)) {
            fixed.extend(op_ref.results());
            init_ops.push(op);
        }
    }

    // A fixed value is stored if an op that stays reads it. A view stays when
    // its reader does, so it passes the need on to its own operand.
    let is_view = |ctx: &Context, op| {
        Operation::is_op::<BroadcastOp>(op, ctx) || Operation::is_op::<ConstOp>(op, ctx)
    };
    let mut stays: Vec<Ptr<Operation>> = Vec::new();
    let mut stored: Vec<Value> = Vec::new();
    for &op in ops.iter().rev() {
        let results: Vec<Value> = op.deref(ctx).results().collect();
        let read_later = results
            .iter()
            .flat_map(|r| r.uses(ctx))
            .any(|u| stays.contains(&u.user_op()));
        if !init_ops.contains(&op) || (is_view(ctx, op) && read_later) {
            stays.push(op);
        } else if read_later {
            stored.extend(results);
        }
    }
    if stored.is_empty() {
        return Ok(None);
    }
    stored.reverse();

    // The init graph: every op a stored value depends on.
    let mut needed: Vec<Value> = stored.clone();
    let mut cloned = Vec::new();
    for &op in init_ops.iter().rev() {
        let op_ref = op.deref(ctx);
        if op_ref.results().any(|r| needed.contains(&r)) {
            needed.extend(op_ref.operands());
            cloned.push(op);
        }
    }
    cloned.reverse();
    let init_inputs: Vec<usize> = (0..args.len())
        .filter(|&i| needed.contains(&args[i]))
        .collect();
    let types = init_inputs.iter().map(|&i| args[i].get_type(ctx)).collect();
    let name = Identifier::try_from(format!("{}_init", graph.get_symbol_name(ctx)))?;
    let init = GraphOp::new(ctx, name, types)?;
    let init_entry = init.get_entry_block(ctx);
    let mut map = IrMapping::new();
    for (new, &old) in init_inputs.iter().enumerate() {
        let arg = init_entry.deref(ctx).get_argument(new);
        map.map_value(args[old], arg);
        copy_name(ctx, args[old], arg);
    }
    let mut rewriter = IRRewriter::<DummyListener>::default();
    for op in cloned {
        let new = clone_operation(op, ctx, &mut rewriter, &mut map);
        new.insert_at_back(init_entry, ctx);
    }
    let results = stored
        .iter()
        .map(|&v| map.lookup_value(v).expect("cloned above"))
        .collect();
    init.set_output(ctx, results)?;

    // The main graph reads the stored values as inputs.
    for &value in &stored {
        let ty = value.get_type(ctx);
        let index = BasicBlock::push_argument(entry, ctx, ty);
        let arg = entry.deref(ctx).get_argument(index);
        copy_name(ctx, value, arg);
        value.replace_some_uses_with(ctx, |_, u| stays.contains(&u.user_op()), &arg);
    }
    cleanup(ctx, graph)?;

    let mut main_inputs: Vec<InputSource> = (0..args.len())
        .map(InputSource::Original)
        .chain((0..stored.len()).map(InputSource::Init))
        .collect();
    for i in (0..main_inputs.len()).rev() {
        // An unread activation stays: it is part of the caller's signature.
        let fixed = params.get(i).copied().unwrap_or(true);
        if fixed && !entry.deref(ctx).get_argument(i).is_used(ctx) {
            BasicBlock::remove_argument(entry, ctx, i);
            main_inputs.remove(i);
        }
    }
    graph.sync_input_types(ctx);

    Ok(Some(InitSplit {
        init,
        init_inputs,
        main_inputs,
    }))
}

/// Gives `to` the name of `from`, if it has one.
fn copy_name(ctx: &Context, from: Value, to: Value) {
    if let Some(name) = from.given_name(ctx) {
        to.set_name(ctx, Some(name));
    }
}
