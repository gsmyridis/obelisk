use std::fmt;

use pliron::{
    combine::{self, Parser, many1, parser::char::alpha_num},
    impl_printable_for_display, input_error,
    irfmt::parsers::location,
    location::Location,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
};

/// Element type of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    SI8,
    SI16,
    SI32,
    SI64,
    UI8,
    UI16,
    UI32,
    UI64,
    F16,
    BF16,
    F32,
    F64,
    F8E4M3FN,
    F8E5M2,
}

impl_printable_for_display!(DType);

impl DType {
    const ALL: [DType; 15] = [
        DType::Bool,
        DType::SI8,
        DType::SI16,
        DType::SI32,
        DType::SI64,
        DType::UI8,
        DType::UI16,
        DType::UI32,
        DType::UI64,
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
        DType::F8E4M3FN,
        DType::F8E5M2,
    ];

    /// The keyword used for this dtype in the textual IR.
    pub fn keyword(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::SI8 => "si8",
            DType::SI16 => "si16",
            DType::SI32 => "si32",
            DType::SI64 => "si64",
            DType::UI8 => "ui8",
            DType::UI16 => "ui16",
            DType::UI32 => "ui32",
            DType::UI64 => "ui64",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::F32 => "f32",
            DType::F64 => "f64",
            DType::F8E4M3FN => "f8E4M3FN",
            DType::F8E5M2 => "f8E5M2",
        }
    }

    /// Inverse of [DType::keyword].
    pub fn from_keyword(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.keyword() == word)
    }

    /// Whether this is a floating-point type.
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            DType::F16 | DType::BF16 | DType::F32 | DType::F64 | DType::F8E4M3FN | DType::F8E5M2
        )
    }

    /// Storage width of one element in bytes.
    pub const fn size_bytes(self) -> usize {
        match self {
            DType::Bool | DType::SI8 | DType::UI8 | DType::F8E4M3FN | DType::F8E5M2 => 1,
            DType::SI16 | DType::UI16 | DType::F16 | DType::BF16 => 2,
            DType::SI32 | DType::UI32 | DType::F32 => 4,
            DType::SI64 | DType::UI64 | DType::F64 => 8,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.keyword())
    }
}

impl Parsable for DType {
    type Arg = ();
    type Parsed = Self;

    // Lex a whole alphanumeric word, then look it up. Matching keywords one by
    // one with `string(..)` would need `attempt` everywhere, because e.g.
    // `f8E4M3FN` and `f8E5M2` share a prefix and combine commits on the first
    // consumed character.
    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        location()
            .and(many1::<String, _, _>(alpha_num()))
            .then(|(loc, word): (Location, String)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    DType::from_keyword(&word)
                        .ok_or_else(|| input_error!(loc.clone(), "unknown dtype `{}`", word))
                        .into_parse_result()
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}
