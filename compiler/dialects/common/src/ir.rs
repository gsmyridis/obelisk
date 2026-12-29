//! Def-use questions that Pliron does not answer directly, short forms for building and copying
//! ops, and macros for the boilerplate of simple ops.

use std::cell::Ref;

use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    irbuild::{
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::IRRewriter,
    },
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err, verify_error,
};

use crate::TypeExt;

// =======================================================================
// Def-use helpers
// =======================================================================

/// The op that defines `value`, if it is a `T`.
pub fn producer<T: Op>(ctx: &Context, value: Value) -> Option<T> {
    Operation::get_op::<T>(value.defining_op()?, ctx)
}

/// The op directly inside `block` that defines `val`, and which of its results `val` is.
///
/// Returns `None` for block arguments and for values defined in another block.
pub fn find_producer_in_block(
    ctx: &Context,
    val: Value,
    block: Ptr<BasicBlock>,
) -> Option<(Ptr<Operation>, usize)> {
    let producer = val.defining_op()?;
    if producer.deref(ctx).get_parent_block() != Some(block) {
        return None;
    }
    Some((producer, val.find_index(ctx)))
}

/// Whether `value` is defined inside `ancestor`: by an op nested in it at any depth, or as an
/// argument of a block nested in it.
///
/// Verifiers use it to keep a body closed over its own values.
pub fn is_defined_inside(ctx: &Context, value: Value, ancestor: Ptr<Operation>) -> bool {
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

/// The type of the only result of `op`.
///
/// # Errors
///
/// Returns a verifier error if `op` does not have exactly one result, or if the result is not
/// of type `T`.
pub fn single_result_type<'a, T: TypeExt>(ctx: &'a Context, op: &Operation) -> Result<Ref<'a, T>> {
    let n_results = op.get_num_results();
    if n_results != 1 {
        return verify_err!(op.loc().clone(), "op must have 1 result; found {n_results}");
    }
    T::of_value(ctx, op.get_result(0)).map_err(|e| verify_error!(op.loc().clone(), e))
}

// =======================================================================
// Building and copying ops
// =======================================================================

/// Puts a new op at the end of a block.
pub trait AppendTo: Op + Sized {
    /// Inserts the op, which must not be in a block yet, as the last one of `block`.
    fn append_to(self, ctx: &Context, block: Ptr<BasicBlock>) -> Self {
        self.get_operation().insert_at_back(block, ctx);
        self
    }
}

impl<T: Op> AppendTo for T {}

/// Copies `op` with its regions. The copy belongs to no block.
///
/// `map` says what stands for the operands of `op` in the copy, and those that it does not know
/// stay as they are. It learns what stands for the results.
pub fn clone_op(ctx: &mut Context, op: Ptr<Operation>, map: &mut IrMapping) -> Ptr<Operation> {
    let mut rewriter = IRRewriter::<DummyListener>::default();
    clone_operation(op, ctx, &mut rewriter, map)
}

// =======================================================================
// Macros
// =======================================================================

/// Declares that an op does nothing but compute its results, so dead-code elimination may
/// remove it when they are unused.
///
/// Pliron keeps an op that does not say so. Put the call right after the op's definition:
///
/// ```text
/// #[pliron_op(name = "mkg.silu", ...)]
/// pub struct SiluOp;
///
/// impl_no_side_effects!(SiluOp);
/// ```
#[macro_export]
macro_rules! impl_no_side_effects {
    ($op:ty) => {
        #[::pliron::derive::op_interface_impl]
        impl ::pliron::opts::dce::SideEffects for $op {
            fn has_side_effects(&self, _: &::pliron::context::Context) -> bool {
                false
            }
        }
    };
}

/// Implements `new(ctx, input)` for an op with one operand and one result of the same type.
///
/// `$ty` is the operand type the op accepts, e.g. `mkg.tensor`. Put the call right after the
/// op's definition:
///
/// ```text
/// #[pliron_op(name = "mkg.silu", ...)]
/// pub struct SiluOp;
///
/// impl_same_type_unary_op!(SiluOp, TensorType);
/// ```
///
/// The op still has to declare `SameOperandsAndResultType` or check its types itself, because
/// an op parsed from text does not go through `new`.
#[macro_export]
macro_rules! impl_same_type_unary_op {
    ($op:ty, $ty:ty) => {
        impl $op {
            /// Creates the op. The result takes the operand's type. The new op is not
            /// inserted into any block.
            ///
            /// # Errors
            ///
            #[doc = concat!("Returns an error if `input` is not a [`", stringify!($ty), "`].")]
            pub fn new(
                ctx: &mut ::pliron::context::Context,
                input: ::pliron::value::Value,
            ) -> ::pliron::result::Result<Self> {
                <$ty as $crate::TypeExt>::of_value(ctx, input)?;
                let ty = ::pliron::r#type::Typed::get_type(&input, ctx);
                let info = <Self as ::pliron::op::Op>::get_concrete_op_info();
                let op = ::pliron::operation::Operation::new(
                    ctx,
                    info,
                    ::std::vec![ty],
                    ::std::vec![input],
                    ::std::vec![],
                    0,
                );
                Ok(Self { op })
            }
        }
    };
}
