//! MKG dialect types.
use std::cell::Ref;

use pliron::{
    common_traits::Verify,
    context::Context,
    r#type::{Type, Typed, TypedHandle},
    value::Value,
    verify_err_noloc, verify_error_noloc,
};
use pliron_derive::pliron_type;

use common::{DType, Device, Dim};

// ==========================================================================
// Tensor
// ==========================================================================

/// An immutable, always-ranked tensor value.
#[pliron_type(
    name = "mkg.tensor",
    format = "`<` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `, ` $device `>`"
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct TensorType {
    shape: Vec<Dim>,
    dtype: DType,
    device: Device,
}

impl TensorType {
    /// Get (or create) the uniqued tensor type.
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

    /// Returns the shape of the `TensorType`.
    pub fn shape(&self) -> &[Dim] {
        &self.shape
    }

    /// Returns the rank of the `TensorType`.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Returns the dtype of the `TensorType`.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the device the `TensorType` is on.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Gets the `TensorType` from an SSA `Value`.
    pub fn of_value<'a>(
        ctx: &'a Context,
        value: Value,
    ) -> pliron::result::Result<Ref<'a, TensorType>> {
        let handle = TypedHandle::from_handle(value.get_type(ctx), ctx)?;
        Ok(handle.deref(ctx))
    }
}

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
    use crate::types::tensor::Device::Gpu;

    use super::*;
    use pliron::{
        combine::{Parser, eof},
        irfmt::parsers::type_parser,
        parsable::parse_from_str,
        printable::Printable,
        result::ExpectOk,
        r#type::TypeHandle,
    };

    fn parse(ctx: &mut Context, input: &str) -> pliron::result::Result<TypeHandle> {
        parse_from_str(type_parser().and(eof()), ctx, input).map(|(ty, _)| ty)
    }

    #[test]
    fn verify_fail_negative_dim() {
        let ctx = Context::new();
        let t = TensorType::get(
            &ctx,
            vec![Dim::Static(-1), Dim::Static(2)],
            DType::F32,
            Device::Gpu(0),
        );
        assert!(
            t.verify(&ctx).is_err(),
            "tensor with negative dimension should fail to verify"
        );
    }

    #[test]
    fn verify_fail_num_elements_overflow() {
        let ctx = Context::new();
        let t = TensorType::get(
            &ctx,
            vec![Dim::Static(i64::MAX), Dim::Static(i64::MAX)],
            DType::F32,
            Gpu(0),
        );
        assert!(t.verify(&ctx).is_err(), "number of elements overflows i64")
    }

    #[test]
    fn roundtrip_canonical_text() {
        let mut ctx = Context::new();
        for input in [
            "mkg.tensor <[], f32, cpu:0>",
            "mkg.tensor <[1, 3, 224, 224], bf16, gpu:0>",
            "mkg.tensor <[batch, seq, 768], f16, gpu:1>",
            "mkg.tensor <[n], f8E4M3FN, cpu:0>",
            "mkg.tensor <[4, _k2], bool, cpu:3>",
        ] {
            let ty = parse(&mut ctx, input).expect_ok(&ctx);
            assert_eq!(ty.disp(&ctx).to_string(), input);
        }
    }

    #[test]
    fn rejects_malformed_input() {
        let mut ctx = Context::new();
        for input in [
            "mkg.tensor <[3], f31, cpu:0>",  // unknown dtype
            "mkg.tensor <[3], f32>",         // missing device
            "mkg.tensor <[3], f32, lpu:0>",  // unknown device kind
            "mkg.tensor <[3,], f32, cpu:0>", // trailing comma
            "mkg.tensor <3, f32, cpu:0>",    // shape not bracketed
        ] {
            assert!(parse(&mut ctx, input).is_err(), "should reject: {input}");
        }
    }

    #[test]
    fn unknown_dtype_error_points_at_the_word() {
        let mut ctx = Context::new();
        let err = parse(&mut ctx, "mkg.tensor <[3], f31, cpu:0>").unwrap_err();
        assert!(err.to_string().contains("unknown dtype `f31`"), "{err}");
    }
}
