use std::fmt;

use arrayvec::ArrayVec;
use pliron::{
    combine::{Parser, choice},
    identifier::Identifier,
    impl_printable_for_display,
    irfmt::parsers::int_parser,
    parsable::{Parsable, ParseResult, StateStream},
};

/// A single tensor dimension.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dim {
    /// Known at compile time.
    Static(i64),
    /// Named, unknown at compile time. Equal names denote equal sizes.
    Symbolic(Identifier),
}

impl_printable_for_display!(Dim);

impl Dim {
    pub const ONE: Dim = Dim::Static(1);

    pub fn sym(name: &str) -> Self {
        Self::Symbolic(Identifier::try_from(name).expect("valid identifier"))
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Static(n) => write!(f, "{n}"),
            Dim::Symbolic(name) => write!(f, "{name}"),
        }
    }
}

impl Parsable for Dim {
    type Arg = ();
    type Parsed = Self;

    // The integer parser fails without consuming input on a letter, so
    // `choice` falls through to the identifier alternative.
    //
    // Negative integers are accepted here on purpose: rejecting them is the
    // verifier's job, which gives a better diagnostic than a parse error.
    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        choice((
            int_parser::<i64>().map(Dim::Static),
            Identifier::parser(()).map(Dim::Symbolic),
        ))
        .parse_stream(state_stream)
        .into()
    }
}

const SHAPE_MAX_RANK: usize = 10;

pub type Shape = ArrayVec<Dim, SHAPE_MAX_RANK>;

pub fn fmt_shape(shape: &[Dim]) -> String {
    let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
    format!("[{}]", dims.join(", "))
}
