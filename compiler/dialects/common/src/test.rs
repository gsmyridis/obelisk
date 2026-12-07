//! Test-fixture helpers for building IR types, shapes, and SSA values.
//!
//! These functions panic on invalid input and are intended only for tests.
//! For fallible parsing, use [`crate::parse::parse_from_str`].

use pliron::{
    basic_block::BasicBlock, context::Context, result::ExpectOk, r#type::TypeHandle, value::Value,
};

use crate::{parse::parse_from_str, shape::Dim};

/// Builds a shape from strings: integers become `Dim::Static`,
/// anything else becomes `Dim::Symbolic`.
pub fn parse_dims(s: &[&str]) -> Vec<Dim> {
    s.iter()
        .map(|d| match d.parse::<i64>() {
            Ok(n) => Dim::Static(n),
            Err(_) => Dim::sym(d),
        })
        .collect()
}

/// Parses a type from its textual form, e.g. `mkg.tensor <[4, 8], f32, gpu:0>`.
///
/// Panics if `text` is not a valid type.
pub fn parse_type(ctx: &mut Context, text: &str) -> TypeHandle {
    parse_from_str::<TypeHandle>(ctx, text).expect_ok(ctx)
}

/// Creates one SSA value per type, as arguments of a detached block.
///
/// Panics if any entry in `types` is not a valid type.
pub fn parse_values(ctx: &mut Context, types: &[&str]) -> Vec<Value> {
    let types = types.iter().map(|t| parse_type(ctx, t)).collect();
    let block = BasicBlock::new(ctx, None, types);
    block.deref(ctx).arguments().collect()
}
