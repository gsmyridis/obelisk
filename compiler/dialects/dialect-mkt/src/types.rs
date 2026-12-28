//! The `mkt` types.
//!
//! Whole tensors live in HBM and may have symbolic sizes ([`HbmBufferType`]). Everything on the
//! chip has a static shape: a [`TileType`] is a value that ops compute with, a [`PageType`] is the
//! right to use one SMEM slot. Pages and [`TokenType`]s are *linear*: each SSA value of these types
//! is used exactly once (rule T2), so a slot has one owner at any time.

use common::{DType, Device, Dim, TypeExt};
use pliron::{
    common_traits::Verify,
    context::Context,
    derive::pliron_type,
    result::Result,
    r#type::{Type, TypeHandle, TypedHandle},
    verify_err_noloc, verify_error_noloc,
};
use thiserror::Error;

use crate::attributes::BoundExpr;

// =======================================================================
// Errors
// =======================================================================

/// Rule T5 violations in the parameters of an `mkt` type.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TypeErr {
    #[error("{type_name} dimension {dim} must be > 0, got {value}")]
    NonPositiveDim {
        type_name: &'static str,
        dim: usize,
        value: i64,
    },
    #[error("{type_name} static element count overflows i64")]
    ElementCountOverflow { type_name: &'static str },
    #[error("{type_name} channel depth must be >= 1, got 0")]
    ZeroChannelDepth { type_name: &'static str },
}

/// Checks that the static sizes in `shape` are positive and that their product fits an `i64`.
/// `None` stands for a symbolic size.
fn verify_sizes(
    type_name: &'static str,
    shape: impl IntoIterator<Item = Option<i64>>,
) -> Result<()> {
    let mut elements: i64 = 1;
    for (dim, size) in shape.into_iter().enumerate() {
        let Some(value) = size else { continue };
        if value <= 0 {
            return verify_err_noloc!(TypeErr::NonPositiveDim {
                type_name,
                dim,
                value,
            });
        }
        elements = elements
            .checked_mul(value)
            .ok_or_else(|| verify_error_noloc!(TypeErr::ElementCountOverflow { type_name }))?;
    }
    Ok(())
}

// =======================================================================
// Between SMs: HbmBufferType (`mkt.gbuffer`) and EventsType (`mkt.events`)
// =======================================================================

/// A buffer in HBM that holds one whole tensor: `mkt.gbuffer <[B, 4096], f16, gpu:0>`.
///
/// Buffers are logical. Each tensor of the graph gets its own, and nothing says where in memory it
/// is.
#[pliron_type(
    name = "mkt.gbuffer",
    format = "`<` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `, ` $device `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HbmBufferType {
    shape: Vec<Dim>,
    dtype: DType,
    device: Device,
}

impl HbmBufferType {
    /// Returns the type of a buffer for a tensor of this shape and dtype on `device`.
    pub fn get(ctx: &Context, shape: Vec<Dim>, dtype: DType, device: Device) -> TypedHandle<Self> {
        Self::instantiate(
            Self {
                shape,
                dtype,
                device,
            },
            ctx,
        )
    }

    /// The tensor's shape.
    pub fn shape(&self) -> &[Dim] {
        &self.shape
    }

    /// The tensor's element type.
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// The GPU whose HBM holds the buffer.
    pub const fn device(&self) -> Device {
        self.device
    }
}

impl TypeExt for HbmBufferType {}

impl Verify for HbmBufferType {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        let sizes = self.shape.iter().map(|dim| match dim {
            Dim::Static(n) => Some(*n),
            Dim::Symbolic(_) => None,
        });
        verify_sizes("mkt.gbuffer", sizes)
    }
}

/// A grid of Events, one counter per grid point: `mkt.events <[cdiv(B, 128), 32]>`.
#[pliron_type(
    name = "mkt.events",
    format = "`<` `[` vec($bounds, CharSpace(`,`)) `]` `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EventsType {
    bounds: Vec<BoundExpr>,
}

impl EventsType {
    /// Returns the type of a grid with `bounds[i]` Events along dimension `i`.
    pub fn get(ctx: &Context, bounds: Vec<BoundExpr>) -> TypedHandle<Self> {
        Self::instantiate(Self { bounds }, ctx)
    }

    /// The number of Events along each grid dimension.
    pub fn bounds(&self) -> &[BoundExpr] {
        &self.bounds
    }
}

impl TypeExt for EventsType {}

impl Verify for EventsType {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        self.bounds.iter().try_for_each(BoundExpr::verify_bound)
    }
}

// =======================================================================
// On the chip: TileType (`mkt.tile`) and PageType (`mkt.page`)
// =======================================================================

/// Implements everything that a type with a static shape and a dtype needs.
macro_rules! impl_static_shape_type {
    ($ty:ident, $name:literal) => {
        impl $ty {
            /// Returns the type with this shape and dtype.
            pub fn get(ctx: &Context, shape: Vec<i64>, dtype: DType) -> TypedHandle<Self> {
                Self::instantiate(Self { shape, dtype }, ctx)
            }

            /// The number of elements along each dimension.
            pub fn shape(&self) -> &[i64] {
                &self.shape
            }

            /// The element type.
            pub const fn dtype(&self) -> DType {
                self.dtype
            }
        }

        impl TypeExt for $ty {}

        impl Verify for $ty {
            fn verify(&self, _ctx: &Context) -> Result<()> {
                verify_sizes($name, self.shape.iter().copied().map(Some))
            }
        }
    };
}

/// A tile as a value: `mkt.tile <[128, 128], f32>`.
///
/// It says nothing about where the elements are. A target keeps them in registers, or in TMEM
/// where the GPU has it.
#[pliron_type(
    name = "mkt.tile",
    format = "`<` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TileType {
    shape: Vec<i64>,
    dtype: DType,
}

impl_static_shape_type!(TileType, "mkt.tile");

/// Ownership of one SMEM slot that holds a tile: `mkt.page <[128, 64], f16>`. Linear.
#[pliron_type(
    name = "mkt.page",
    format = "`<` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PageType {
    shape: Vec<i64>,
    dtype: DType,
}

impl_static_shape_type!(PageType, "mkt.page");

// =======================================================================
// On the chip: ChannelTxType (`mkt.tx`) and ChannelRxType (`mkt.rx`)
// =======================================================================

/// Implements everything that both ends of a channel need.
macro_rules! impl_channel_endpoint_type {
    ($ty:ident, $name:literal) => {
        impl $ty {
            /// Returns the type of this end of a channel with `depth` slots for pages of this shape
            /// and dtype.
            pub fn get(
                ctx: &Context,
                depth: u32,
                shape: Vec<i64>,
                dtype: DType,
            ) -> TypedHandle<Self> {
                Self::instantiate(
                    Self {
                        depth,
                        shape,
                        dtype,
                    },
                    ctx,
                )
            }

            /// How many pages the channel has.
            pub const fn depth(&self) -> u32 {
                self.depth
            }

            /// The shape of the pages.
            pub fn shape(&self) -> &[i64] {
                &self.shape
            }

            /// The element type of the pages.
            pub const fn dtype(&self) -> DType {
                self.dtype
            }

            /// The type of the pages.
            pub fn page_type(&self, ctx: &Context) -> TypedHandle<PageType> {
                PageType::get(ctx, self.shape.clone(), self.dtype)
            }
        }

        impl TypeExt for $ty {}

        impl Verify for $ty {
            fn verify(&self, _ctx: &Context) -> Result<()> {
                if self.depth == 0 {
                    return verify_err_noloc!(TypeErr::ZeroChannelDepth { type_name: $name });
                }
                verify_sizes($name, self.shape.iter().copied().map(Some))
            }
        }
    };
}

/// The end of a channel that its producer role holds: `mkt.tx <4, [128, 64], f16>`.
#[pliron_type(
    name = "mkt.tx",
    format = "`<` $depth `, ` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChannelTxType {
    depth: u32,
    shape: Vec<i64>,
    dtype: DType,
}

impl_channel_endpoint_type!(ChannelTxType, "mkt.tx");

/// The end of a channel that its consumer role holds: `mkt.rx <4, [128, 64], f16>`.
#[pliron_type(
    name = "mkt.rx",
    format = "`<` $depth `, ` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChannelRxType {
    depth: u32,
    shape: Vec<i64>,
    dtype: DType,
}

impl_channel_endpoint_type!(ChannelRxType, "mkt.rx");

// =======================================================================
// TokenType (`mkt.token`) and CoordType (`mkt.coord`)
// =======================================================================

/// Receipt for a transfer or a matrix product that is still running. Linear: `mkt.wait` redeems
/// it, or `mkt.ch_push_async` hands it to the role that pops the page.
#[pliron_type(name = "mkt.token", format = "", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenType;

impl TokenType {
    /// Returns the type.
    pub fn get(ctx: &Context) -> TypedHandle<Self> {
        Self::instantiate(Self, ctx)
    }
}

impl TypeExt for TokenType {}

/// An index that is known when a Task runs: its position along one grid axis, or the current
/// stream step.
#[pliron_type(name = "mkt.coord", format = "", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CoordType;

impl CoordType {
    /// Returns the type.
    pub fn get(ctx: &Context) -> TypedHandle<Self> {
        Self::instantiate(Self, ctx)
    }
}

impl TypeExt for CoordType {}

// =======================================================================
// Linearity
// =======================================================================

/// Whether values of `ty` must be used exactly once: `mkt.page` and `mkt.token`.
pub fn is_linear_type(ctx: &Context, ty: TypeHandle) -> bool {
    let ty = ty.deref(ctx);
    ty.is::<PageType>() || ty.is::<TokenType>()
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use common::test::parse_type;
    use pliron::{printable::Printable, result::ExpectOk};
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case("mkt.gbuffer <[B, 4096], f16, gpu:0>")]
    #[case("mkt.events <[cdiv(B, 128), 32]>")]
    #[case("mkt.tile <[128, 128], f32>")]
    #[case("mkt.page <[128, 64], f16>")]
    #[case("mkt.token ")]
    #[case("mkt.coord ")]
    #[case("mkt.tx <4, [128, 64], f16>")]
    #[case("mkt.rx <4, [128, 64], f16>")]
    fn types_roundtrip(#[case] text: &str) {
        let ctx = &mut Context::new();
        let ty = parse_type(ctx, text);
        ty.verify(ctx).expect_ok(ctx);
        let printed = ty.disp(ctx).to_string();
        assert_eq!(ty, parse_type(ctx, &printed));
    }

    #[rstest]
    #[case::empty_buffer("mkt.gbuffer <[0], f16, gpu:0>")]
    #[case::overflow_around_a_symbol("mkt.gbuffer <[9223372036854775807, B, 2], f16, gpu:0>")]
    #[case::empty_event_grid("mkt.events <[0]>")]
    #[case::negative_tile("mkt.tile <[128, -4], f32>")]
    #[case::page_too_large("mkt.page <[9223372036854775807, 2], f16>")]
    #[case::channel_without_pages("mkt.tx <0, [128, 64], f16>")]
    #[case::channel_of_empty_pages("mkt.rx <4, [0], f16>")]
    fn types_reject_bad_sizes(#[case] text: &str) {
        let ctx = &mut Context::new();
        assert!(parse_type(ctx, text).verify(ctx).is_err());
    }
}
