//! `mkf.field`, the type of every value inside a kernel.

use pliron::{
    context::Context,
    derive::pliron_type,
    r#type::{Type, TypedHandle},
};

use common::{DType, TypeExt};

use crate::axis::AxisSet;

/// A value inside an `mkf.kernel`: one element per point of a set of axes.
///
/// ```text
/// mkf.field <{d0, d2}, f16>   varies over d0 and d2
/// mkf.field <{}, f32>         a scalar
/// ```
///
/// The axes are a set, not a list. A field has no layout: the order of a tensor's dimensions
/// lives only in the access maps of the kernel, which is why a transpose needs no op in the
/// body.
#[pliron_type(
    name = "mkf.field",
    format = "`<` $axes `, ` $dtype `>`",
    verifier = "succ"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FieldType {
    pub(crate) axes: AxisSet,
    pub(crate) dtype: DType,
}

impl FieldType {
    /// The field type over `axes`, interned in `ctx`.
    pub fn get(ctx: &Context, axes: AxisSet, dtype: DType) -> TypedHandle<Self> {
        Self::instantiate(FieldType { axes, dtype }, ctx)
    }

    /// The axes this field varies over.
    pub const fn axes(&self) -> AxisSet {
        self.axes
    }

    /// The element type.
    pub const fn dtype(&self) -> DType {
        self.dtype
    }
}

impl TypeExt for FieldType {}
