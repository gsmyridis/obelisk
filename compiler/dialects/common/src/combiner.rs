//! How a reduction combines elements.

use std::fmt;

use pliron::{
    combine::{self, Parser},
    identifier::Identifier,
    impl_printable_for_display, input_error,
    irfmt::parsers::location,
    location::Location,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
};

/// The operation a reduction folds its elements with, e.g. the `add` in
/// `mkg.reduce <add>`.
///
/// Every combiner is associative and commutative (up to rounding), so a schedule
/// may split a reduction into tiles and combine the partial results in any
/// order. They differ in the value an empty reduction starts from, in the
/// rewrites that may move an op past them, and in the code they emit. Code that
/// depends on one of these matches on this enum without a wildcard, so a new
/// combiner does not compile until each such place handles it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Combiner {
    /// Sum. Starts from 0.
    Add,
}

impl_printable_for_display!(Combiner);

impl Combiner {
    const ALL: [Combiner; 1] = [Combiner::Add];

    /// The keyword used for this combiner in the textual IR.
    pub const fn keyword(self) -> &'static str {
        match self {
            Combiner::Add => "add",
        }
    }

    /// Inverse of [`Combiner::keyword`].
    pub fn from_keyword(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.keyword() == word)
    }
}

impl fmt::Display for Combiner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.keyword())
    }
}

impl Parsable for Combiner {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        location()
            .and(Identifier::parser(()))
            .then(|(loc, word): (Location, Identifier)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    Combiner::from_keyword(word.as_ref())
                        .ok_or_else(|| input_error!(loc.clone(), "unknown combiner `{}`", word))
                        .into_parse_result()
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}
