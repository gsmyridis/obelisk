//! The verifier of `mkg.graph`: the signature, then the body against it.

use std::collections::HashSet;

use common::{Dim, ir::is_defined_inside};
use pliron::{
    builtin::type_interfaces::FunctionTypeInterface,
    common_traits::{Named, Verify},
    context::{Context, Ptr},
    graph::walkers::{
        IRNode, WALKCONFIG_PREORDER_FORWARD,
        interruptible::{WalkResult, immutable::walk_op, walk_advance, walk_break},
    },
    identifier::Identifier,
    op::Op,
    operation::Operation,
    result::{Error, Result},
    r#type::{TypeHandle, Typed},
    verify_err, verify_error,
};

use super::{GraphErr, GraphOp, first_non_tensor};
use crate::types::TensorType;

impl Verify for GraphOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(signature) = self.signature(ctx) else {
            return verify_err!(loc, GraphErr::SignatureNotFunction);
        };
        let (inputs, results) = {
            let signature = signature.deref(ctx);
            (signature.arg_types(), signature.res_types())
        };

        if let Some(index) = first_non_tensor(ctx, &inputs) {
            return verify_err!(loc, GraphErr::NonTensorInput { index });
        }
        if let Some(index) = first_non_tensor(ctx, &results) {
            return verify_err!(loc, GraphErr::NonTensorResult { index });
        }

        let entry_types: Vec<_> = self
            .get_entry_block(ctx)
            .deref(ctx)
            .arguments()
            .map(|arg| arg.get_type(ctx))
            .collect();
        if entry_types != inputs {
            return verify_err!(loc, GraphErr::EntryArgsMismatch);
        }

        let Some(output) = self.output(ctx) else {
            return verify_err!(loc, GraphErr::MissingOutput);
        };
        let output_types: Vec<_> = output
            .get_operation()
            .deref(ctx)
            .operand_types(ctx)
            .collect();
        if output_types != results {
            return verify_err!(output.loc(ctx), GraphErr::OutputTypesMismatch);
        }

        // Output operands are body values, and the check above ties them to
        // the result types. So checking the body also covers the results.
        let mut state = BodyCheck {
            graph: self.op,
            bound: symbols_of(ctx, &inputs),
        };
        match walk_op(
            ctx,
            &mut state,
            &WALKCONFIG_PREORDER_FORWARD,
            self.op,
            check_body_op,
        ) {
            WalkResult::Break(err) => Err(err),
            WalkResult::Continue(_) => Ok(()),
        }
    }
}

/// State for walking a graph body in [`GraphOp::verify`].
struct BodyCheck {
    graph: Ptr<Operation>,
    /// Dimension symbols bound by the graph's inputs.
    bound: HashSet<Identifier>,
}

/// Checks one op nested in the graph: it uses only values defined inside the
/// graph, and its results use only bound dimension symbols.
fn check_body_op(ctx: &Context, state: &mut BodyCheck, node: IRNode) -> WalkResult<Error> {
    let IRNode::Operation(op) = node else {
        return walk_advance();
    };
    if op == state.graph {
        return walk_advance();
    }
    let op = op.deref(ctx);

    for value in op.operands() {
        if !is_defined_inside(ctx, value, state.graph) {
            let value = value.unique_name(ctx).to_string();
            return walk_break(verify_error!(op.loc(), GraphErr::UsesOuterValue { value }));
        }
    }
    for ty in op.result_types() {
        let ty = ty.deref(ctx);
        let Some(tensor) = ty.downcast_ref::<TensorType>() else {
            continue;
        };
        for dim in tensor.shape() {
            if let Dim::Symbolic(symbol) = dim
                && !state.bound.contains(symbol)
            {
                let symbol = symbol.clone();
                return walk_break(verify_error!(op.loc(), GraphErr::UnboundSymbol { symbol }));
            }
        }
    }
    walk_advance()
}

/// The dimension symbols that appear in `types`.
fn symbols_of(ctx: &Context, types: &[TypeHandle]) -> HashSet<Identifier> {
    let mut symbols = HashSet::new();
    for ty in types {
        if let Some(tensor) = ty.deref(ctx).downcast_ref::<TensorType>() {
            for dim in tensor.shape() {
                if let Dim::Symbolic(symbol) = dim {
                    symbols.insert(symbol.clone());
                }
            }
        }
    }
    symbols
}
