use pliron::{
    combine::{Parser, eof},
    context::Context,
    parsable::Parsable,
};

/// Parses a `Parsable` value from `input`, requiring the entire string to be consumed.
pub fn parse_from_str<P>(ctx: &mut Context, input: &str) -> pliron::result::Result<P::Parsed>
where
    P: Parsable<Arg = ()>,
{
    pliron::parsable::parse_from_str(P::parser(()).and(eof()), ctx, input).map(|(p, _)| p)
}
