//! MKT (`mktgraph`) dialect types: logical HBM buffers, Event families,
//! static on-chip tiles, linear SMEM pages, linear async tokens, directional
//! channel endpoints, and parametric coordinates.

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

/// Errors returned by `dialect-mkt` type verifiers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MktTypeVerifyErr {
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

fn verify_static_shape(type_name: &'static str, shape: &[i64]) -> Result<()> {
    let mut elems: i64 = 1;
    for (dim, &d) in shape.iter().enumerate() {
        if d <= 0 {
            return verify_err_noloc!(MktTypeVerifyErr::NonPositiveDim {
                type_name,
                dim,
                value: d,
            });
        }
        elems = elems.checked_mul(d).ok_or_else(|| {
            verify_error_noloc!(MktTypeVerifyErr::ElementCountOverflow { type_name })
        })?;
    }
    Ok(())
}

// =======================================================================
// Logical HBM Buffer (`mkt.gbuffer`)
// =======================================================================

/// Logical HBM buffer handle (`mkt.gbuffer <[B, 4096], f16, gpu:0>`).
///
/// May carry symbolic dimensions; Stage 1 allocates one logical buffer per
/// crossing tensor and Stage 2 maps non-interfering buffers onto an arena.
#[pliron_type(
    name = "mkt.gbuffer",
    format = "`<` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `, ` $device `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GBufferType {
    shape: Vec<Dim>,
    dtype: DType,
    device: Device,
}

impl GBufferType {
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

    pub fn shape(&self) -> &[Dim] {
        &self.shape
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    pub const fn device(&self) -> Device {
        self.device
    }
}

impl TypeExt for GBufferType {}

impl Verify for GBufferType {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        let mut elems: i64 = 1;
        for (dim, d) in self.shape.iter().enumerate() {
            if let Dim::Static(v) = *d {
                if v <= 0 {
                    return verify_err_noloc!(MktTypeVerifyErr::NonPositiveDim {
                        type_name: "mkt.gbuffer",
                        dim,
                        value: v,
                    });
                }
                elems = elems.checked_mul(v).ok_or_else(|| {
                    verify_error_noloc!(MktTypeVerifyErr::ElementCountOverflow {
                        type_name: "mkt.gbuffer",
                    })
                })?;
            }
        }
        Ok(())
    }
}

// =======================================================================
// Cross-SM Event Family Handle (`mkt.event`)
// =======================================================================

/// Handle to a parametric cross-SM Event family
/// (`mkt.event <[cdiv(B, 128), 32]>`).
#[pliron_type(
    name = "mkt.event",
    format = "`<` `[` vec($bounds, CharSpace(`,`)) `]` `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EventType {
    bounds: Vec<BoundExpr>,
}

impl EventType {
    pub fn get(ctx: &Context, bounds: Vec<BoundExpr>) -> TypedHandle<Self> {
        Self::instantiate(Self { bounds }, ctx)
    }

    pub fn bounds(&self) -> &[BoundExpr] {
        &self.bounds
    }

    pub fn rank(&self) -> usize {
        self.bounds.len()
    }
}

impl TypeExt for EventType {}

impl Verify for EventType {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        for b in &self.bounds {
            b.verify_bound()?;
        }
        Ok(())
    }
}

// =======================================================================
// Static On-Chip Tile (`mkt.tile`)
// =======================================================================

/// Value-semantic static on-chip compute/accumulator tile
/// (`mkt.tile <[128, 128], f32>`). Lowers to registers (Hopper/Ampere) or
/// registers/TMEM (Blackwell).
#[pliron_type(
    name = "mkt.tile",
    format = "`<` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TileType {
    shape: Vec<i64>,
    dtype: DType,
}

impl TileType {
    pub fn get(ctx: &Context, shape: Vec<i64>, dtype: DType) -> TypedHandle<Self> {
        Self::instantiate(Self { shape, dtype }, ctx)
    }

    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    pub const fn dtype(&self) -> DType {
        self.dtype
    }
}

impl TypeExt for TileType {}

impl Verify for TileType {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        verify_static_shape("mkt.tile", &self.shape)
    }
}

// =======================================================================
// Linear SMEM Page (`mkt.page`)
// =======================================================================

/// Linear ownership handle to one static SMEM slot
/// (`mkt.page <[128, 64], f16>`). Every SSA value of this type must be
/// consumed **exactly once** (verified by T2).
#[pliron_type(
    name = "mkt.page",
    format = "`<` `[` vec($shape, CharSpace(`,`)) `]` `, ` $dtype `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PageType {
    shape: Vec<i64>,
    dtype: DType,
}

impl PageType {
    pub fn get(ctx: &Context, shape: Vec<i64>, dtype: DType) -> TypedHandle<Self> {
        Self::instantiate(Self { shape, dtype }, ctx)
    }

    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    pub const fn dtype(&self) -> DType {
        self.dtype
    }
}

impl TypeExt for PageType {}

impl Verify for PageType {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        verify_static_shape("mkt.page", &self.shape)
    }
}

// =======================================================================
// Linear Async Token (`mkt.token`) & Coordinate (`mkt.coord`)
// =======================================================================

/// Linear receipt for an in-flight asynchronous operation (`load_async`,
/// `store_async`, `mma_async`). Must be consumed **exactly once** by `mkt.wait`
/// or `mkt.ch_push_async` (verified by T2).
#[pliron_type(name = "mkt.token", format = "", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenType;

impl TokenType {
    pub fn get(ctx: &Context) -> TypedHandle<Self> {
        Self::instantiate(Self, ctx)
    }
}

impl TypeExt for TokenType {}

/// Parametric integer coordinate (Task grid coordinate or `mkt.for` step index).
#[pliron_type(name = "mkt.coord", format = "", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CoordType;

impl CoordType {
    pub fn get(ctx: &Context) -> TypedHandle<Self> {
        Self::instantiate(Self, ctx)
    }
}

impl TypeExt for CoordType {}

// =======================================================================
// Directional Channel Endpoints (`mkt.tx` / `mkt.rx`)
// =======================================================================

/// Producer endpoint of a bounded FIFO SMEM channel
/// (`mkt.tx <4, [128, 64], f16>`).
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

impl ChannelTxType {
    pub fn get(ctx: &Context, depth: u32, shape: Vec<i64>, dtype: DType) -> TypedHandle<Self> {
        Self::instantiate(
            Self {
                depth,
                shape,
                dtype,
            },
            ctx,
        )
    }

    pub const fn depth(&self) -> u32 {
        self.depth
    }

    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the matching [`PageType`] carried by this channel.
    pub fn page_type(&self, ctx: &Context) -> TypedHandle<PageType> {
        PageType::get(ctx, self.shape.clone(), self.dtype)
    }
}

impl TypeExt for ChannelTxType {}

impl Verify for ChannelTxType {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        if self.depth == 0 {
            return verify_err_noloc!(MktTypeVerifyErr::ZeroChannelDepth {
                type_name: "mkt.tx",
            });
        }
        verify_static_shape("mkt.tx", &self.shape)
    }
}

/// Consumer endpoint of a bounded FIFO SMEM channel
/// (`mkt.rx <4, [128, 64], f16>`).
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

impl ChannelRxType {
    pub fn get(ctx: &Context, depth: u32, shape: Vec<i64>, dtype: DType) -> TypedHandle<Self> {
        Self::instantiate(
            Self {
                depth,
                shape,
                dtype,
            },
            ctx,
        )
    }

    pub const fn depth(&self) -> u32 {
        self.depth
    }

    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the matching [`PageType`] carried by this channel.
    pub fn page_type(&self, ctx: &Context) -> TypedHandle<PageType> {
        PageType::get(ctx, self.shape.clone(), self.dtype)
    }
}

impl TypeExt for ChannelRxType {}

impl Verify for ChannelRxType {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        if self.depth == 0 {
            return verify_err_noloc!(MktTypeVerifyErr::ZeroChannelDepth {
                type_name: "mkt.rx",
            });
        }
        verify_static_shape("mkt.rx", &self.shape)
    }
}

/// Returns `true` if `ty` is a linear `mkt` type (`mkt.page` or `mkt.token`)
/// whose SSA values must be consumed exactly once.
pub fn is_linear_type(ctx: &Context, ty: TypeHandle) -> bool {
    let ty_ref = ty.deref(ctx);
    ty_ref.downcast_ref::<PageType>().is_some() || ty_ref.downcast_ref::<TokenType>().is_some()
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use common::test::parse_type;
    use pliron::{
        common_traits::Verify, context::Context, printable::Printable, result::ExpectOk,
        r#type::TypeHandle,
    };

    use super::*;

    /// Round-trips every `mkt` type through print -> parse -> verify.
    #[test]
    fn mkt_types_roundtrip_and_verify() {
        let ctx = &mut Context::new();
        let types: Vec<TypeHandle> = vec![
            GBufferType::get(
                ctx,
                vec![Dim::sym("B"), Dim::Static(4096)],
                DType::F16,
                Device::Gpu(0),
            )
            .into(),
            EventType::get(
                ctx,
                vec![BoundExpr::cdiv_sym("B", 128), BoundExpr::Static(32)],
            )
            .into(),
            TileType::get(ctx, vec![128, 128], DType::F32).into(),
            PageType::get(ctx, vec![128, 64], DType::F16).into(),
            TokenType::get(ctx).into(),
            CoordType::get(ctx).into(),
            ChannelTxType::get(ctx, 4, vec![128, 64], DType::F16).into(),
            ChannelRxType::get(ctx, 4, vec![128, 64], DType::F16).into(),
        ];

        for ty in types {
            let printed = ty.disp(ctx).to_string();
            let parsed = parse_type(ctx, &printed);
            parsed.verify(ctx).expect_ok(ctx);
            assert_eq!(ty, parsed);
        }
    }

    /// Catches non-positive dimensions, element-count overflow, and zero channel depth.
    #[test]
    fn mkt_types_reject_invalid_shapes_and_zero_depth() {
        let ctx = Context::new();
        assert!(
            GBufferType::get(&ctx, vec![Dim::Static(0)], DType::F16, Device::Gpu(0))
                .verify(&ctx)
                .is_err()
        );
        assert!(
            TileType::get(&ctx, vec![128, -4], DType::F32)
                .verify(&ctx)
                .is_err()
        );
        assert!(
            PageType::get(&ctx, vec![i64::MAX, 2], DType::F16)
                .verify(&ctx)
                .is_err()
        );
        assert!(
            ChannelTxType::get(&ctx, 0, vec![128, 64], DType::F16)
                .verify(&ctx)
                .is_err()
        );
        assert!(
            ChannelRxType::get(&ctx, 0, vec![128, 64], DType::F16)
                .verify(&ctx)
                .is_err()
        );
    }
}
