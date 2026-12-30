//! Element types.

use crate::keyword_enum;

keyword_enum! {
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
    ///
    /// `AFFINE4` is a 4-bit integer `q` that stands for `scale * q + offset`. 64 consecutive elements
    /// along the second-to-last dimension share the scale and the offset, which are `bf16`. It is packed
    /// too.
    pub enum DType {
        Bool = "bool",
        SI8 = "si8",
        SI16 = "si16",
        SI32 = "si32",
        SI64 = "si64",
        UI8 = "ui8",
        UI16 = "ui16",
        UI32 = "ui32",
        UI64 = "ui64",
        F16 = "f16",
        BF16 = "bf16",
        F32 = "f32",
        F64 = "f64",
        F8E4M3FN = "f8E4M3FN",
        F8E5M2 = "f8E5M2",
        MXFP4 = "mxfp4",
        AFFINE4 = "affine4",
    }
    /// The keyword used for this dtype in the textual IR.
    keyword;
    from_keyword;
    parse as "a dtype";
}

impl DType {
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
        matches!(self, DType::MXFP4 | DType::AFFINE4)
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
            // 64 codes of 4 bits, and two `bf16`.
            DType::AFFINE4 => elements / 64 * 36,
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
            DType::MXFP4 | DType::AFFINE4 => panic!("one element of a packed type has no size"),
        }
    }
}
