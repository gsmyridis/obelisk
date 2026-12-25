//! `mkg.graph` and its terminator `mkg.output`.

use std::collections::HashSet;

use pliron::{
    attribute::AttributeDict,
    basic_block::BasicBlock,
    builtin::{
        attr_interfaces::TypedAttrInterface,
        attributes::TypeAttr,
        op_interfaces::{
            ATTR_KEY_SYM_NAME, IsTerminatorInterface, IsolatedFromAboveInterface, NOpdsInterface,
            NResultsInterface, NResultsVerifyErr, OneRegionInterface, SingleBlockRegionInterface,
            SymbolOpInterface,
        },
        type_interfaces::FunctionTypeInterface,
        types::FunctionType,
    },
    combine::{Parser, optional, token},
    common_traits::{Named, Verify},
    context::{Context, Ptr},
    derive::pliron_op,
    graph::walkers::{
        IRNode, WALKCONFIG_PREORDER_FORWARD,
        interruptible::{WalkResult, immutable::walk_op, walk_advance, walk_break},
    },
    ident,
    identifier::Identifier,
    input_err, input_err_noloc,
    irfmt::{
        parsers::{spaced, type_parser},
        printers::op::{region, typed_symb_op_header},
    },
    location::Location,
    op::{Op, OpObj},
    operation::Operation,
    parsable::{Parsable, ParseResult, StateStream, StreamLocation},
    printable::{self, Printable, indented_nl},
    region::Region,
    result::{Error, Result},
    r#type::{TypeHandle, Typed, TypedHandle},
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use common::Dim;

use crate::types::TensorType;

use graph_op_attr_names::ATTR_KEY_MKG_GRAPH_TYPE;

// =======================================================================
// Errors
// =======================================================================

/// Errors from the `mkg.graph` and `mkg.output` verifiers and builders.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GraphVerifyErr {
    #[error("mkg.graph signature must be a builtin.function type")]
    SignatureNotFunction,
    #[error("mkg.graph input {index} is not an mkg.tensor")]
    NonTensorInput { index: usize },
    #[error("mkg.graph result {index} is not an mkg.tensor")]
    NonTensorResult { index: usize },
    #[error("mkg.graph entry block arguments do not match the signature's inputs")]
    EntryArgsMismatch,
    #[error("mkg.graph body must end in mkg.output")]
    MissingOutput,
    #[error("mkg.graph already has an mkg.output")]
    OutputAlreadySet,
    #[error("mkg.output operand types do not match the graph's result types")]
    OutputTypesMismatch,
    #[error("dimension symbol `{symbol}` is not bound by any mkg.graph input")]
    UnboundSymbol { symbol: Identifier },
    #[error("mkg.graph body uses `{value}`, which is defined outside the graph")]
    UsesOuterValue { value: String },
    #[error("mkg.output must be directly inside an mkg.graph")]
    OutputOutsideGraph,
}

// =======================================================================
// GraphOp (`mkg.graph`)
// =======================================================================

/// A whole tensor program: the unit that is compiled.
///
/// The signature is a `builtin.function` type. The single body block takes
/// the inputs as arguments and ends in an [`OutputOp`] that returns the
/// results:
///
/// ```text
/// mkg.graph @mlp: builtin.function <(mkg.tensor <[B, 4096], f16, gpu:0>,
///                                    mkg.tensor <[4096, 4096], f16, gpu:0>)
///                                -> (mkg.tensor <[B, 4096], f16, gpu:0>)> {
///   ^entry(x: ..., w: ...):
///     v1 = mkg.matmul (x, w) : ...
///     v2 = mkg.relu (v1) : ...
///     mkg.output (v2)
/// }
/// ```
///
/// The body is an ordinary SSA block, not an MLIR "graph region". Every value
/// is defined before it is used, so the ops are already in a topological
/// order and the dataflow is acyclic.
///
/// Contract with the caller:
/// - Inputs are read-only and every result is a fresh buffer. No result
///   aliases an input.
/// - Dimension symbols are bound by the inputs. A symbol used by two inputs
///   denotes one size, and the caller must pass equal sizes; the host checks
///   this once at launch, never inside a kernel.
///
/// The verifier checks that:
/// - every input and result is an `mkg.tensor`;
/// - the entry block's arguments have the input types;
/// - the body ends in `mkg.output`, whose operands have the result types;
/// - every dimension symbol in the body also appears in some input type, so
///   each symbolic size can be read from an input's shape at launch;
/// - the body uses no value defined outside the graph. Pliron's
///   `IsolatedFromAboveInterface` declares this but does not check it.
#[pliron_op(
    name = "mkg.graph",
    interfaces = [
        OneRegionInterface,
        SingleBlockRegionInterface,
        SymbolOpInterface,
        IsolatedFromAboveInterface,
        NOpdsInterface<0>,
        NResultsInterface<0>,
    ],
    attributes = (mkg_graph_type: TypeAttr),
)]
pub struct GraphOp;

impl GraphOp {
    /// Creates a graph with the given inputs and no outputs yet.
    ///
    /// The body is an empty `entry` block whose arguments are the inputs.
    /// Build the body, then close it with [`GraphOp::set_output`]. The new
    /// op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an input is not a tensor.
    pub fn new(ctx: &mut Context, name: Identifier, inputs: Vec<TypeHandle>) -> Result<Self> {
        if let Some(index) = first_non_tensor(ctx, &inputs) {
            return input_err_noloc!(GraphVerifyErr::NonTensorInput { index });
        }
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![], vec![], 1);
        let region = op.deref(ctx).get_region(0);
        let body = BasicBlock::new(ctx, Some(ident!("entry")), inputs.clone());
        body.insert_at_front(region, ctx);

        let graph = Self { op };
        graph.set_symbol_name(ctx, name);
        graph.set_signature(ctx, inputs, vec![]);
        Ok(graph)
    }

    /// Ends the body with `mkg.output(values)` and makes the types of
    /// `values` the graph's result types.
    ///
    /// The result types are set here, not in [`GraphOp::new`], because a
    /// front end tracing a program only knows them once it has built the
    /// body.
    ///
    /// # Errors
    ///
    /// Returns an error if the graph already has an output.
    pub fn set_output(&self, ctx: &mut Context, values: Vec<Value>) -> Result<OutputOp> {
        let body = self.get_entry_block(ctx);
        if body.deref(ctx).get_terminator(ctx).is_some() {
            return input_err_noloc!(GraphVerifyErr::OutputAlreadySet);
        }
        let results = values.iter().map(|v| v.get_type(ctx)).collect();
        let op = Operation::new(
            ctx,
            OutputOp::get_concrete_op_info(),
            vec![],
            values,
            vec![],
            0,
        );
        op.insert_at_back(body, ctx);

        let inputs = self.input_types(ctx);
        self.set_signature(ctx, inputs, results);
        Ok(OutputOp { op })
    }

    /// The `entry` block. Its arguments are the graph's inputs.
    pub fn get_entry_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }

    /// The graph's signature, or `None` if the signature attribute is
    /// missing or is not a function type (the verifier rejects both).
    pub fn signature(&self, ctx: &Context) -> Option<TypedHandle<FunctionType>> {
        let ty = TypedAttrInterface::get_type(&*self.get_attr_mkg_graph_type(ctx)?, ctx);
        TypedHandle::from_handle(ty, ctx).ok()
    }

    /// The input types, from the signature.
    ///
    /// # Panics
    ///
    /// Panics if the graph has no valid signature.
    pub fn input_types(&self, ctx: &Context) -> Vec<TypeHandle> {
        self.expect_signature(ctx).deref(ctx).arg_types()
    }

    /// The result types, from the signature.
    ///
    /// # Panics
    ///
    /// Panics if the graph has no valid signature.
    pub fn result_types(&self, ctx: &Context) -> Vec<TypeHandle> {
        self.expect_signature(ctx).deref(ctx).res_types()
    }

    /// Makes the signature's inputs match the entry block's arguments, after a
    /// pass added or removed arguments.
    pub(crate) fn sync_input_types(&self, ctx: &mut Context) {
        let inputs = self
            .get_entry_block(ctx)
            .deref(ctx)
            .arguments()
            .map(|arg| arg.get_type(ctx))
            .collect();
        let results = self.result_types(ctx);
        self.set_signature(ctx, inputs, results);
    }

    fn expect_signature(&self, ctx: &Context) -> TypedHandle<FunctionType> {
        self.signature(ctx)
            .expect("mkg.graph must have a function-type signature")
    }

    fn set_signature(&self, ctx: &mut Context, inputs: Vec<TypeHandle>, results: Vec<TypeHandle>) {
        let ty = FunctionType::get(ctx, inputs, results);
        self.set_attr_mkg_graph_type(ctx, TypeAttr::new(ty.into()));
    }

    /// The output op ending the body, if there is one.
    fn output(&self, ctx: &Context) -> Option<OutputOp> {
        let terminator = self.get_entry_block(ctx).deref(ctx).get_terminator(ctx)?;
        Operation::get_op::<OutputOp>(terminator, ctx)
    }
}

impl Typed for GraphOp {
    /// The signature type.
    ///
    /// # Panics
    ///
    /// Panics if the signature attribute is missing.
    fn get_type(&self, ctx: &Context) -> TypeHandle {
        let attr = self
            .get_attr_mkg_graph_type(ctx)
            .expect("mkg.graph must have a signature attribute");
        TypedAttrInterface::get_type(&*attr, ctx)
    }
}

// =======================================================================
// GraphOp Verification
// =======================================================================

impl Verify for GraphOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(signature) = self.signature(ctx) else {
            return verify_err!(loc, GraphVerifyErr::SignatureNotFunction);
        };
        let (inputs, results) = {
            let signature = signature.deref(ctx);
            (signature.arg_types(), signature.res_types())
        };

        if let Some(index) = first_non_tensor(ctx, &inputs) {
            return verify_err!(loc, GraphVerifyErr::NonTensorInput { index });
        }
        if let Some(index) = first_non_tensor(ctx, &results) {
            return verify_err!(loc, GraphVerifyErr::NonTensorResult { index });
        }

        let entry_types: Vec<_> = self
            .get_entry_block(ctx)
            .deref(ctx)
            .arguments()
            .map(|arg| arg.get_type(ctx))
            .collect();
        if entry_types != inputs {
            return verify_err!(loc, GraphVerifyErr::EntryArgsMismatch);
        }

        let Some(output) = self.output(ctx) else {
            return verify_err!(loc, GraphVerifyErr::MissingOutput);
        };
        let output_types: Vec<_> = output
            .get_operation()
            .deref(ctx)
            .operand_types(ctx)
            .collect();
        if output_types != results {
            return verify_err!(output.loc(ctx), GraphVerifyErr::OutputTypesMismatch);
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
        if !defined_under(ctx, value, state.graph) {
            let value = value.unique_name(ctx).to_string();
            return walk_break(verify_error!(
                op.loc(),
                GraphVerifyErr::UsesOuterValue { value }
            ));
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
                return walk_break(verify_error!(
                    op.loc(),
                    GraphVerifyErr::UnboundSymbol { symbol }
                ));
            }
        }
    }
    walk_advance()
}

/// Whether `value` is defined in a region nested, at any depth, in `ancestor`.
fn defined_under(ctx: &Context, value: Value, ancestor: Ptr<Operation>) -> bool {
    let mut region = value.get_parent_region(ctx);
    while let Some(r) = region {
        let parent = r.deref(ctx).get_parent_op();
        if parent == ancestor {
            return true;
        }
        region = parent.deref(ctx).get_parent_region(ctx);
    }
    false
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

fn first_non_tensor(ctx: &Context, types: &[TypeHandle]) -> Option<usize> {
    types
        .iter()
        .position(|ty| !ty.deref(ctx).is::<TensorType>())
}

// =======================================================================
// GraphOp Printing & Parsing
// =======================================================================

// The printed form follows `builtin.func`:
// `mkg.graph @name: <signature> [attributes] { <body> }`. The symbol name and
// signature are written in the header, so they are left out of the
// attribute dictionary.

impl Printable for GraphOp {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        typed_symb_op_header(self).fmt(ctx, state, f)?;
        write!(f, " ")?;
        let mut other_attributes = self.op.deref(ctx).attributes.clone_skip_outlined(ctx);
        other_attributes
            .0
            .retain(|key, _| key != &ATTR_KEY_MKG_GRAPH_TYPE && key != &ATTR_KEY_SYM_NAME);
        if !other_attributes.0.is_empty() {
            let _indent = state.indent();
            write!(f, "{}", indented_nl(state))?;
            other_attributes.fmt(ctx, state, f)?;
        }
        region(self).fmt(ctx, state, f)
    }
}

impl Parsable for GraphOp {
    type Arg = Vec<(Identifier, Location)>;
    type Parsed = OpObj;

    fn parse<'a>(
        state_stream: &mut StateStream<'a>,
        results: Self::Arg,
    ) -> ParseResult<'a, Self::Parsed> {
        if !results.is_empty() {
            input_err!(state_stream.loc(), NResultsVerifyErr(0, results.len()))?
        }

        let op = Operation::new(
            state_stream.state.ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![],
            vec![],
            0,
        );

        let mut parser = (
            spaced(token('@').with(Identifier::parser(()))).skip(spaced(token(':'))),
            spaced(type_parser()),
            spaced(optional(AttributeDict::parser(()))),
            spaced(Region::parser(op)),
        );

        parser
            .parse_stream(state_stream)
            .map(|(name, signature, attributes, _region)| -> OpObj {
                let ctx = &mut state_stream.state.ctx;
                op.deref_mut(ctx).attributes = attributes.unwrap_or_default();
                let graph = Self { op };
                graph.set_symbol_name(ctx, name);
                graph.set_attr_mkg_graph_type(ctx, TypeAttr::new(signature));
                OpObj::new(graph)
            })
            .into()
    }
}

// =======================================================================
// OutputOp (`mkg.output`)
// =======================================================================

/// Ends an [`GraphOp`] body and names the values the graph returns.
///
/// ```text
/// mkg.output (v2)
/// ```
///
/// The operand types must equal the graph's result types. That check lives
/// in the graph's verifier, which owns the signature; this op only checks
/// that it is inside a graph.
#[pliron_op(
    name = "mkg.output",
    format = "`(` operands(CharSpace(`,`)) `)`",
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
)]
pub struct OutputOp;

impl Verify for OutputOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let parent = self.get_operation().deref(ctx).get_parent_op(ctx);
        if !parent.is_some_and(|p| Operation::is_op::<GraphOp>(p, ctx)) {
            return verify_err!(self.loc(ctx), GraphVerifyErr::OutputOutsideGraph);
        }
        Ok(())
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::ReluOp;
    use common::test::{parse_type, parse_values};
    use pliron::{builtin::ops::FuncOp, result::ExpectOk};

    const X: &str = "mkg.tensor <[B, 4096], f16, gpu:0>";

    /// A graph with the given inputs and an empty body.
    fn graph(ctx: &mut Context, inputs: &[&str]) -> GraphOp {
        let inputs = inputs.iter().map(|t| parse_type(ctx, t)).collect();
        GraphOp::new(ctx, ident!("g"), inputs).expect_ok(ctx)
    }

    /// Appends `relu(value)` to the graph body, with result type `result`.
    /// Built raw so the result type can be one `ReluOp::new` would not pick.
    fn append_relu(ctx: &mut Context, graph: GraphOp, value: Value, result: &str) -> Value {
        let result = parse_type(ctx, result);
        let op = Operation::new(
            ctx,
            ReluOp::get_concrete_op_info(),
            vec![result],
            vec![value],
            vec![],
            0,
        );
        op.insert_at_back(graph.get_entry_block(ctx), ctx);
        op.deref(ctx).get_result(0)
    }

    fn input(ctx: &Context, graph: GraphOp, index: usize) -> Value {
        graph.get_entry_block(ctx).deref(ctx).get_argument(index)
    }

    /// Runs only the graph's own verifier, not those of the ops in its body,
    /// so that a body op's own checks cannot mask the graph's.
    fn graph_error(ctx: &Context, graph: GraphOp) -> GraphVerifyErr {
        let err = graph
            .verify(ctx)
            .expect_err("the graph verifier should reject");
        err.err
            .downcast_ref::<GraphVerifyErr>()
            .unwrap_or_else(|| panic!("expected a GraphVerifyErr, got: {}", err.err))
            .clone()
    }

    #[test]
    fn verify_rejects_output_types_differing_from_signature() {
        let ctx = &mut Context::new();
        let g = graph(ctx, &[X]);
        let x = input(ctx, g, 0);
        g.set_output(ctx, vec![x]).expect_ok(ctx);
        let inputs = g.input_types(ctx);
        let wrong = parse_type(ctx, "mkg.tensor <[B, 4096], f32, gpu:0>");
        g.set_signature(ctx, inputs, vec![wrong]);

        assert_eq!(graph_error(ctx, g), GraphVerifyErr::OutputTypesMismatch);
    }

    /// E.g. a pass that changes an input's type in the signature but not on
    /// the block argument.
    #[test]
    fn verify_rejects_entry_args_differing_from_signature() {
        let ctx = &mut Context::new();
        let g = graph(ctx, &[X]);
        let x = input(ctx, g, 0);
        g.set_output(ctx, vec![x]).expect_ok(ctx);
        let x_ty = parse_type(ctx, X);
        let other = parse_type(ctx, "mkg.tensor <[B, 4096], f32, gpu:0>");
        g.set_signature(ctx, vec![other], vec![x_ty]);

        assert_eq!(graph_error(ctx, g), GraphVerifyErr::EntryArgsMismatch);
    }

    #[test]
    fn verify_rejects_non_tensor_input() {
        let ctx = &mut Context::new();
        let g = graph(ctx, &[X]);
        let x = input(ctx, g, 0);
        g.set_output(ctx, vec![x]).expect_ok(ctx);
        let int = parse_type(ctx, "builtin.integer si64");
        let x_ty = parse_type(ctx, X);
        g.set_signature(ctx, vec![int], vec![x_ty]);

        assert_eq!(
            graph_error(ctx, g),
            GraphVerifyErr::NonTensorInput { index: 0 }
        );
    }

    /// `N` appears in a body op's result and in the graph's result, but no
    /// input binds it, so its size would be unknown at launch.
    #[test]
    fn verify_rejects_symbol_not_bound_by_inputs() {
        let ctx = &mut Context::new();
        let g = graph(ctx, &[X]);
        let x = input(ctx, g, 0);
        let y = append_relu(ctx, g, x, "mkg.tensor <[N, 4096], f16, gpu:0>");
        g.set_output(ctx, vec![y]).expect_ok(ctx);

        assert_eq!(
            graph_error(ctx, g),
            GraphVerifyErr::UnboundSymbol {
                symbol: ident!("N")
            }
        );
    }

    #[test]
    fn verify_rejects_value_defined_outside_graph() {
        let ctx = &mut Context::new();
        let outer = parse_values(ctx, &[X])[0];
        let g = graph(ctx, &[X]);
        let y = append_relu(ctx, g, outer, X);
        g.set_output(ctx, vec![y]).expect_ok(ctx);

        assert!(matches!(
            graph_error(ctx, g),
            GraphVerifyErr::UsesOuterValue { .. }
        ));
    }

    #[test]
    fn verify_rejects_output_outside_graph() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, X);
        let func_ty = FunctionType::get(ctx, vec![x_ty], vec![]);
        let func = FuncOp::new(ctx, ident!("f"), func_ty);
        let block = func.get_entry_block(ctx);
        let x = block.deref(ctx).get_argument(0);
        let op = Operation::new(
            ctx,
            OutputOp::get_concrete_op_info(),
            vec![],
            vec![x],
            vec![],
            0,
        );
        op.insert_at_back(block, ctx);

        let err = op.deref(ctx).verify(ctx).expect_err("should reject");
        assert_eq!(
            err.err.downcast_ref::<GraphVerifyErr>(),
            Some(&GraphVerifyErr::OutputOutsideGraph)
        );
    }
}
