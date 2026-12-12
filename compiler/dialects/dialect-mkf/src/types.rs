//! MKF dialect types.

use pliron::{
    context::Context,
    derive::pliron_type,
    r#type::{Type, TypedHandle},
};

use common::{DType, TypeExt};

use crate::axis::AxisSet;

/// Interior value type inside an `mkf.kernel`: a mathematical field varying over
/// an unordered set of kernel axes with one element [`DType`]
/// (e.g. `mkf.field <{d0, d2}, f16>` or rank-0 scalar `mkf.field <{}, f32>`).
///
/// Positional HBM dimension order (including transpose and pinned `0`s) lives
/// exclusively in `mkf.kernel`'s `in_accesses` / `out_accesses`; inside the
/// body, axis order has no semantic meaning. Storing [`AxisSet`] makes
/// duplicates unrepresentable and guarantees that any axis permutation interns
/// to the exact same Pliron [`TypeHandle`](pliron::r#type::TypeHandle).
#[pliron_type(
    name = "mkf.field",
    format = "`<` $axes `, ` $dtype `>`",
    verifier = "succ"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FieldType {
    axes: AxisSet,
    dtype: DType,
}

impl FieldType {
    /// Get (or create) the uniqued field type.
    pub fn get(ctx: &Context, axes: AxisSet, dtype: DType) -> TypedHandle<Self> {
        Self::instantiate(FieldType { axes, dtype }, ctx)
    }

    /// Returns the unordered set of kernel axes this field varies over.
    pub const fn axes(&self) -> AxisSet {
        self.axes
    }

    /// Returns the element [`DType`] of this field.
    pub const fn dtype(&self) -> DType {
        self.dtype
    }
}

impl TypeExt for FieldType {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axis::AxisId;
    use common::{DType, parse::parse_from_str, test::parse_type};
    use pliron::{
        common_traits::Verify, context::Context, printable::Printable, result::ExpectOk,
        r#type::TypeHandle,
    };

    #[test]
    fn field_roundtrips_and_canonicalizes_axis_order() {
        let mut ctx = Context::new();
        let d0 = AxisId::new(0).unwrap();
        let d2 = AxisId::new(2).unwrap();

        for (axes, dtype) in [
            (AxisSet::EMPTY, DType::F32),
            (AxisSet::from_axes(&[d0, d2]), DType::F16),
        ] {
            let field = FieldType::get(&ctx, axes, dtype);
            let printed = field.disp(&ctx).to_string();
            let parsed = parse_type(&mut ctx, &printed);
            parsed.verify(&ctx).expect_ok(&ctx);
            assert_eq!(TypeHandle::from(field), parsed);
        }

        // Permuted textual axis order interns to the exact same canonical TypeHandle.
        let a = parse_type(&mut ctx, "mkf.field <{d0, d2}, f16>");
        let b = parse_type(&mut ctx, "mkf.field <{d2, d0}, f16>");
        assert_eq!(a, b);
    }

    #[test]
    fn field_parse_rejects_duplicate_axis() {
        let mut ctx = Context::new();
        assert!(parse_from_str::<TypeHandle>(&mut ctx, "mkf.field <{d0, d0}, f16>").is_err());
    }
}
