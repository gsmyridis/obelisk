//! Trigger counts along one tensor dimension, and their textual form.

use std::fmt;

use pliron::{
    combine::{self, Parser, token},
    impl_printable_for_display,
    irfmt::parsers::{int_parser, spaced},
    parsable::{Parsable, ParseResult, StateStream},
};

use crate::attributes::keyword_parser;

/// How many producer tiles each Event covers along one tensor dimension.
///
/// The trigger count of an Event is the product of these over the dimensions of the tensor. It is
/// a constant for every value of the symbolic dimensions.
///
/// Printed as `uniform(2)` or `with_tail(2, 1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimTriggerCount {
    /// The same number for every Event, including the last one.
    Uniform(u64),
    /// The last Event covers fewer producer tiles than the others. Waiting for `interior` tiles
    /// there would wait forever.
    WithTail { interior: u64, tail: u64 },
}

impl DimTriggerCount {
    /// The count of every Event but the last.
    pub const fn interior(self) -> u64 {
        match self {
            Self::Uniform(n) | Self::WithTail { interior: n, .. } => n,
        }
    }

    /// The count of the last Event.
    pub const fn tail(self) -> u64 {
        match self {
            Self::Uniform(n) | Self::WithTail { tail: n, .. } => n,
        }
    }
}

impl fmt::Display for DimTriggerCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Uniform(n) => write!(f, "uniform({n})"),
            Self::WithTail { interior, tail } => write!(f, "with_tail({interior}, {tail})"),
        }
    }
}

impl_printable_for_display!(DimTriggerCount);

impl Parsable for DimTriggerCount {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        // Whether the count has a separate tail.
        let keyword = keyword_parser("`uniform` or `with_tail`", |word| match word {
            "uniform" => Some(false),
            "with_tail" => Some(true),
            _ => None,
        });
        let count = || spaced(int_parser::<u64>());
        keyword
            .skip(spaced(token('(')))
            .and(count())
            .then(move |(with_tail, interior)| {
                combine::parser(move |stream: &mut StateStream<'a>| {
                    if with_tail {
                        spaced(token(','))
                            .with(count())
                            .map(|tail| Self::WithTail { interior, tail })
                            .parse_stream(stream)
                            .into()
                    } else {
                        combine::value(Self::Uniform(interior))
                            .parse_stream(stream)
                            .into()
                    }
                })
            })
            .skip(spaced(token(')')))
            .parse_stream(state_stream)
            .into()
    }
}
