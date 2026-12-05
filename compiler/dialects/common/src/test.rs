use pliron::{
    basic_block::BasicBlock,
    combine::{Parser, eof},
    context::Context,
    identifier::Identifier,
    irfmt::parsers::type_parser,
    parsable::parse_from_str,
    result::ExpectOk,
    r#type::TypeHandle,
    value::Value,
};

use crate::shape::Dim;

/// Builds a shape from strings: integers become `Dim::Static`,
/// anything else becomes `Dim::Symbolic`.
pub fn dims(s: &[&str]) -> Vec<Dim> {
    s.iter()
        .map(|d| match d.parse::<i64>() {
            Ok(n) => Dim::Static(n),
            Err(_) => sym(d),
        })
        .collect()
}

pub fn sym(name: &str) -> Dim {
    Dim::Symbolic(Identifier::try_from(name).expect("valid identifier"))
}

/// Parses a type from its textual form, e.g. `mkg.tensor <[4, 8], f32, gpu:0>`.
pub fn ty(ctx: &mut Context, text: &str) -> TypeHandle {
    parse_from_str(type_parser().and(eof()), ctx, text)
        .map(|(ty, _)| ty)
        .expect_ok(ctx)
}

/// Creates one SSA value per type, as arguments of a detached block.
pub fn values(ctx: &mut Context, types: &[&str]) -> Vec<Value> {
    let types = types.iter().map(|t| ty(ctx, t)).collect();
    let block = BasicBlock::new(ctx, None, types);
    block.deref(ctx).arguments().collect()
}
