//! `mkg.graph` and its terminator `mkg.output`.

use common::DType;
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attr_interfaces::TypedAttrInterface,
        attributes::TypeAttr,
        op_interfaces::{
            IsTerminatorInterface, IsolatedFromAboveInterface, NOpdsInterface, NResultsInterface,
            OneRegionInterface, SingleBlockRegionInterface, SymbolOpInterface,
        },
        type_interfaces::FunctionTypeInterface,
        types::FunctionType,
    },
    common_traits::Verify,
    context::{Context, Ptr},
    derive::pliron_op,
    ident,
    identifier::Identifier,
    input_err_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::{TypeHandle, Typed, TypedHandle},
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::types::TensorType;

mod text;
mod verify;

#[cfg(test)]
mod tests;

// =======================================================================
// Errors
// =======================================================================

/// Errors from the `mkg.graph` and `mkg.output` verifiers and builders.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GraphErr {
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
    #[error(
        "`{dtype}` holds weights in groups, so only a product can read them, as its right operand, directly or after an mkg.take"
    )]
    PackedValue { dtype: DType },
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
/// - Every result is a fresh buffer. No result aliases an input.
/// - Inputs are read-only, except those that an op updates in place, as
///   [`CacheAppendOp`](super::CacheAppendOp) does with its cache. The caller sees
///   their new contents after a run.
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
            return input_err_noloc!(GraphErr::NonTensorInput { index });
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
    /// Returns an error if the graph already has an output. Values that are not
    /// tensors are left to the verifier.
    pub fn set_output(&self, ctx: &mut Context, values: Vec<Value>) -> Result<OutputOp> {
        let body = self.get_entry_block(ctx);
        if body.deref(ctx).get_terminator(ctx).is_some() {
            return input_err_noloc!(GraphErr::OutputAlreadySet);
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

/// The position of the first type that is not an `mkg.tensor`.
fn first_non_tensor(ctx: &Context, types: &[TypeHandle]) -> Option<usize> {
    types
        .iter()
        .position(|ty| !ty.deref(ctx).is::<TensorType>())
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
            return verify_err!(self.loc(ctx), GraphErr::OutputOutsideGraph);
        }
        Ok(())
    }
}
