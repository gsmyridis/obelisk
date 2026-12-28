//! Tensor sizes.

use std::fmt;

use arrayvec::ArrayVec;
use pliron::{
    combine::{Parser, choice},
    identifier::Identifier,
    impl_printable_for_display,
    irfmt::parsers::int_parser,
    parsable::{Parsable, ParseResult, StateStream},
};

/// The size of one tensor dimension.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dim {
    /// Known at compile time.
    Static(i64),
    /// Named, unknown at compile time. Within one graph, equal names mean equal sizes, and
    /// different names may still turn out equal at run time.
    Symbolic(Identifier),
}

impl_printable_for_display!(Dim);

impl Dim {
    /// A dimension of size 1, the one that an access map may pin to `0`.
    pub const ONE: Dim = Dim::Static(1);

    /// A symbolic dimension called `name`.
    ///
    /// # Panics
    ///
    /// Panics if `name` is not an identifier. Parse a [`Dim`] to handle that as an error.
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

/// Origin of this value is unknown. Pushing one more dimension panics.
const SHAPE_MAX_RANK: usize = 10;

/// A shape under construction, kept on the stack. Finished shapes live in the types, which hand
/// them out as `&[Dim]`.
pub type Shape = ArrayVec<Dim, SHAPE_MAX_RANK>;

/// Formats a shape for an error message, e.g. `[B, 4096]`.
pub fn fmt_shape(shape: &[Dim]) -> String {
    let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
    format!("[{}]", dims.join(", "))
}
