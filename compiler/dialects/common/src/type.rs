use std::cell::Ref;

use pliron::{
    context::Context,
    r#type::{Type, Typed, TypedHandle},
    value::Value,
};

pub trait TypeExt: Type + Sized {
    /// Converts an SSA value to the type that implements the trait.
    fn of_value<'a>(ctx: &'a Context, value: Value) -> pliron::result::Result<Ref<'a, Self>> {
        let handle = TypedHandle::<Self>::from_handle(value.get_type(ctx), ctx)?;
        Ok(handle.deref(ctx))
    }
}
