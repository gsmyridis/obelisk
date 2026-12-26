//! Parsing helpers on top of Pliron's parser combinators.

use pliron::{
    combine::{self, Parser, eof},
    context::Context,
    identifier::Identifier,
    input_error,
    irfmt::parsers::location,
    location::Location,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
};

/// Parses a `Parsable` value from `input`, requiring the entire string to be consumed.
pub fn parse_from_str<P>(ctx: &mut Context, input: &str) -> pliron::result::Result<P::Parsed>
where
    P: Parsable<Arg = ()>,
{
    pliron::parsable::parse_from_str(P::parser(()).and(eof()), ctx, input).map(|(p, _)| p)
}

/// Parses one word of a closed set, such as a dtype. `lookup` maps the word to its value, and
/// `what` names the set in the error, which points at the start of the word.
///
/// The whole word is read before it is looked up. Trying the keywords one by one would need
/// backtracking, because some share a prefix (`f8E4M3FN` and `f8E5M2`) and a parser that fails
/// after consuming input does not let the next alternative run.
pub fn parse_keyword<'a, T: 'a>(
    state_stream: &mut StateStream<'a>,
    what: &'static str,
    lookup: fn(&str) -> Option<T>,
) -> ParseResult<'a, T> {
    location()
        .and(Identifier::parser(()))
        .then(|(loc, word): (Location, Identifier)| {
            combine::parser(move |_: &mut StateStream<'a>| {
                lookup(word.as_ref())
                    .ok_or_else(|| input_error!(loc.clone(), "unknown {} `{}`", what, word))
                    .into_parse_result()
            })
        })
        .parse_stream(state_stream)
        .into()
}
