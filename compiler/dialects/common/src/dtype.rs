//! Element types.

use std::fmt;

use pliron::{
    combine::Parser,
    impl_printable_for_display,
    parsable::{Parsable, ParseResult, StateStream},
};

use crate::parse::keyword_parser;

/// Element type of a tensor, field or tile. In the IR it is a keyword such as `bf16`.
///
/// `SI` and `UI` are signed and unsigned integers. `F8E4M3FN` and `F8E5M2` are the two 8-bit
/// floats, named after their exponent and mantissa widths; the `FN` of the first says that it is
/// finite-only, with NaN but no infinities.
///
/// `MXFP4` is the 4-bit float of the Open Compute Project's Microscaling formats. An element is a
/// real number like any other, but it cannot be read alone: 32 consecutive elements along the
/// second-to-last dimension share a scale. So it is only a type for weights, which a product reads
/// as its right operand: see [`DType::is_packed`].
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
    MXFP4,
}

impl_printable_for_display!(DType);

impl DType {
    const ALL: [DType; 16] = [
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
        DType::MXFP4,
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
            DType::MXFP4 => "mxfp4",
        }
    }

    /// Inverse of [`DType::keyword`].
    pub fn from_keyword(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.keyword() == word)
    }

    /// Whether this is a floating-point type that ops compute with, so not a
    /// [packed](Self::is_packed) one.
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            DType::F16 | DType::BF16 | DType::F32 | DType::F64 | DType::F8E4M3FN | DType::F8E5M2
        )
    }

    /// Whether elements can be the row numbers of a gather: 32- and 64-bit integers.
    pub const fn is_index(self) -> bool {
        matches!(self, DType::SI32 | DType::SI64 | DType::UI32 | DType::UI64)
    }

    /// Whether elements are stored in groups, so that one has no address of its own. Only products
    /// read such elements, as their right operand.
    pub const fn is_packed(self) -> bool {
        matches!(self, DType::MXFP4)
    }

    /// Whether a product can have a left operand of this type and a right one of type `rhs`: one of
    /// the same type, or a packed one, which it decodes.
    pub fn multiplies(self, rhs: DType) -> bool {
        !self.is_packed() && (self == rhs || rhs.is_packed())
    }

    /// Bytes that `elements` elements take. Those of a packed type must be whole groups.
    pub const fn bytes_of(self, elements: usize) -> usize {
        match self {
            // 32 codes of 4 bits, and the byte of their scale.
            DType::MXFP4 => elements / 32 * 17,
            _ => elements * self.size_bytes(),
        }
    }

    /// Storage width of one element in bytes.
    ///
    /// # Panics
    ///
    /// Panics for a [packed](Self::is_packed) type, of which only [`bytes_of`](Self::bytes_of) a
    /// group is known.
    pub const fn size_bytes(self) -> usize {
        match self {
            DType::Bool | DType::SI8 | DType::UI8 | DType::F8E4M3FN | DType::F8E5M2 => 1,
            DType::SI16 | DType::UI16 | DType::F16 | DType::BF16 => 2,
            DType::SI32 | DType::UI32 | DType::F32 => 4,
            DType::SI64 | DType::UI64 | DType::F64 => 8,
            DType::MXFP4 => panic!("one element of a packed type has no size"),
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

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        keyword_parser("a dtype", Self::from_keyword)
            .parse_stream(state_stream)
            .into()
    }
}
