//! Reading the type of an SSA value as a concrete Rust type.

use std::cell::Ref;

use pliron::{
    context::Context,
    r#type::{Type, Typed, TypedHandle},
    value::Value,
};

/// Adds [`of_value`](TypeExt::of_value) to an IR type. Each dialect implements it, with an empty
/// `impl`, for its own types.
pub trait TypeExt: Type + Sized {
    /// Reads the type of `value` as `Self`, e.g. `TensorType::of_value(ctx, x)?.shape()`.
    ///
    /// # Errors
    ///
    /// Returns an error if `value` has another type.
    fn of_value<'a>(ctx: &'a Context, value: Value) -> pliron::result::Result<Ref<'a, Self>> {
        let handle = TypedHandle::<Self>::from_handle(value.get_type(ctx), ctx)?;
        Ok(handle.deref(ctx))
    }
}
