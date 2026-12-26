//! Devices.

use std::fmt;

use pliron::{
    combine::{Parser, choice, parser::char::string, token},
    impl_printable_for_display,
    irfmt::parsers::{int_parser, spaced},
    parsable::{Parsable, ParseResult, StateStream},
};

/// Device a tensor lives on, by index: `gpu:0` is `Device::Gpu(0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu(u32),
    Gpu(u32),
}

impl_printable_for_display!(Device);

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Device::Cpu(id) => write!(f, "cpu:{id}"),
            Device::Gpu(id) => write!(f, "gpu:{id}"),
        }
    }
}

impl Parsable for Device {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        // `cpu` and `gpu` differ in their first character, so neither needs to backtrack.
        let kind = choice((
            string("cpu").map(|_| Device::Cpu as fn(u32) -> Device),
            string("gpu").map(|_| Device::Gpu as fn(u32) -> Device),
        ));
        kind.skip(spaced(token(':')))
            .and(int_parser::<u32>())
            .map(|(make, id)| make(id))
            .parse_stream(state_stream)
            .into()
    }
}
