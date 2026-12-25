//! Shared Pliron IR traversal helpers used across Obelisk dialects.

use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    operation::Operation,
    value::Value,
};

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
/// impl_same_type_unary!(SiluOp, TensorType);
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

/// Finds the producing operations of a value in a basic block.
///
/// If `val` is an `OpResult` of an operation directly inside `block`,
/// returns `(defining_op, result_index)`. Block arguments and results
/// defined outside `block` return `None`.
pub fn find_producer_in_block(
    ctx: &Context,
    val: Value,
    block: Ptr<BasicBlock>,
) -> Option<(Ptr<Operation>, usize)> {
    let prod_op = val.defining_op()?;
    let prod_ref = prod_op.deref(ctx);
    if prod_ref.get_parent_block() != Some(block) {
        return None;
    }
    let res_idx = (0..prod_ref.get_num_results()).find(|&r| prod_ref.get_result(r) == val)?;
    Some((prod_op, res_idx))
}
