use pliron::{
    basic_block::BasicBlock,
    combine::{Parser, eof},
    context::Context,
    irfmt::parsers::type_parser,
    parsable::parse_from_str,
    result::ExpectOk,
    r#type::TypeHandle,
    value::Value,
};

use crate::shape::Dim;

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
pub fn parse_type(ctx: &mut Context, text: &str) -> TypeHandle {
    parse_from_str(type_parser().and(eof()), ctx, text)
        .map(|(ty, _)| ty)
        .expect_ok(ctx)
}

/// Creates one SSA value per type, as arguments of a detached block.
pub fn parse_values(ctx: &mut Context, types: &[&str]) -> Vec<Value> {
    let types = types.iter().map(|t| parse_type(ctx, t)).collect();
    let block = BasicBlock::new(ctx, None, types);
    block.deref(ctx).arguments().collect()
}
