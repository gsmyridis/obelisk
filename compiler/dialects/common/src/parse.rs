//! Parsing helpers on top of Pliron's parser combinators.

use pliron::{
    combine::{self, Parser, eof},
    context::Context,
    identifier::Identifier,
    input_error,
    irfmt::parsers::location,
    location::Location,
    parsable::{IntoParseResult, Parsable, StateStream},
};

/// Parses a `Parsable` value from `input`, requiring the entire string to be consumed.
pub fn parse_from_str<P>(ctx: &mut Context, input: &str) -> pliron::result::Result<P::Parsed>
where
    P: Parsable<Arg = ()>,
{
    pliron::parsable::parse_from_str(P::parser(()).and(eof()), ctx, input).map(|(p, _)| p)
}

/// Parses one word of a closed set, such as a dtype, and turns it into a value with `lookup`.
/// `expected` describes the legal words, for the error message on any other word.
///
/// The whole word is read before it is looked up. Trying the keywords one by one would need
/// backtracking, because some share a prefix (`f8E4M3FN` and `f8E5M2`) and a parser that fails
/// after consuming input does not let the next alternative run.
pub fn keyword_parser<'a, T: 'a>(
    expected: &'static str,
    lookup: fn(&str) -> Option<T>,
) -> impl Parser<StateStream<'a>, Output = T> {
    location()
        .and(Identifier::parser(()))
        .then(move |(loc, word): (Location, Identifier)| {
            combine::parser(move |_: &mut StateStream<'a>| {
                lookup(word.as_ref())
                    .ok_or_else(|| input_error!(loc.clone(), "expected {expected}, got `{word}`"))
                    .into_parse_result()
            })
        })
}
