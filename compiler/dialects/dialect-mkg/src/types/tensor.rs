//! The type of every value in a graph.

use pliron::{
    common_traits::Verify,
    context::Context,
    r#type::{Type, TypedHandle},
    verify_err_noloc, verify_error_noloc,
};
use pliron_derive::pliron_type;

use common::{DType, Device, Dim, TypeExt};

// ==========================================================================
// Tensor
// ==========================================================================

/// A whole tensor: a value, not a buffer. It has no strides, no layout and no address.
///
/// ```text
/// mkg.tensor <[B, 4096], bf16, gpu:0>
/// mkg.tensor <[], f32, cpu:0>            // rank 0: a scalar
/// ```
///
/// The rank is always known. A dimension is an integer or a symbol, and a size of 0 is allowed.
/// The verifier rejects negative sizes, and shapes whose fixed sizes multiply to more than an
/// `i64` holds.
#[pliron_type(
    name = "mkg.tensor",
    format = "`<` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `, ` $device `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorType {
    shape: Vec<Dim>,
    dtype: DType,
    device: Device,
}

impl TensorType {
    /// The tensor type with these parts. Equal types share one handle, so comparing two handles
    /// compares the types.
    pub fn get(ctx: &Context, shape: Vec<Dim>, dtype: DType, device: Device) -> TypedHandle<Self> {
        Self::instantiate(
            TensorType {
                shape,
                dtype,
                device,
            },
            ctx,
        )
    }

    /// The size of each dimension.
    pub fn shape(&self) -> &[Dim] {
        &self.shape
    }

    /// The number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The type of an element.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Where the tensor lives.
    pub fn device(&self) -> Device {
        self.device
    }
}

impl TypeExt for TensorType {}

impl Verify for TensorType {
    fn verify(&self, _ctx: &Context) -> pliron::result::Result<()> {
        let mut elems: i64 = 1;
        for (i, dim) in self.shape.iter().enumerate() {
            if let Dim::Static(d) = *dim {
                if d < 0 {
                    return verify_err_noloc!("dimension {i} has negative value: {d}");
                } else {
                    elems = elems
                        .checked_mul(d)
                        .ok_or_else(|| verify_error_noloc!("static element count overflows i64"))?;
                }
            }
        }
        Ok(())
    }
}

// ==========================================================================
// Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::{
        parse::parse_from_str,
        test::{parse_dims, parse_type},
    };
    use pliron::{printable::Printable, r#type::TypeHandle};

    /// The parser accepts these shapes, so the verifier is the only check.
    #[test]
    fn verify_rejects_negative_sizes_and_overflow() {
        let ctx = Context::new();
        let max = i64::MAX.to_string();
        for shape in [["-1", "2"], [&max, "2"]] {
            let ty = TensorType::get(&ctx, parse_dims(&shape), DType::F32, Device::Gpu(0));
            assert!(ty.verify(&ctx).is_err(), "should reject {shape:?}");
        }
    }

    #[test]
    fn text_roundtrips() {
        let mut ctx = Context::new();
        for text in [
            "mkg.tensor <[], f32, cpu:0>",
            "mkg.tensor <[batch, _k2, 768], f8E4M3FN, gpu:1>",
        ] {
            let ty = parse_type(&mut ctx, text);
            assert_eq!(ty.disp(&ctx).to_string(), text);
        }
    }

    /// Our own parsers of `Dim`, `DType` and `Device` must reject text, not guess.
    #[test]
    fn rejects_malformed_text() {
        let mut ctx = Context::new();
        for (text, reason) in [
            (
                "mkg.tensor <[3], f31, cpu:0>",
                "expected a dtype, got `f31`",
            ),
            ("mkg.tensor <[3], f32, lpu:0>", ""),
            ("mkg.tensor <[3,], f32, cpu:0>", ""),
        ] {
            let err = parse_from_str::<TypeHandle>(&mut ctx, text).unwrap_err();
            assert!(err.to_string().contains(reason), "{text}: {err}");
        }
    }
}
