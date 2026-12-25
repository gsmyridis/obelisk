//! Structured Stage-A `mkt` task operations that do not lower through WGMMA
//! warp specialization: `mkt.gather_rows`, `mkt.decode_attn`, and `mkt.argmax_rows`.

use common::{AttnConfig, DType, Dim, TypeExt};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, NResultsInterface},
    common_traits::Verify,
    context::Context,
    derive::{op_interface, op_interface_impl, pliron_op},
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};

use crate::{
    attributes::{AttnConfigAttr, TileSizeAttr},
    types::{CoordType, GBufferType},
};

// =======================================================================
// StructuredTaskOpInterface
// =======================================================================

/// What a structured op does with one HBM buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HbmAccessKind {
    Load,
    Store,
    /// Reads and overwrites a buffer that belongs to this Task family alone.
    Update,
}

/// Which part of one buffer dimension a Task touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskDim {
    /// All of it, or a part that is only known at run time.
    Whole,
    /// `[coord * size, coord * size + size)`.
    Tile { coord: Value, size: i64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HbmAccess {
    pub kind: HbmAccessKind,
    pub gbuf: Value,
    /// One entry per dimension of `gbuf`.
    pub dims: Vec<TaskDim>,
}

/// A Task body that is a single op with a fixed algorithm, instead of tile ops that
/// `WarpSpecialize` splits into roles.
///
/// The verifier proves such a Task race free from the accesses the op reports, so every buffer
/// operand must appear in them.
#[op_interface]
pub trait StructuredTaskOpInterface {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess>;

    fn verify(_op: &dyn Op, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// An access to all of `gbuf`.
fn whole(ctx: &Context, kind: HbmAccessKind, gbuf: Value) -> HbmAccess {
    let rank = GBufferType::of_value(ctx, gbuf).map_or(0, |t| t.shape().len());
    HbmAccess {
        kind,
        gbuf,
        dims: vec![TaskDim::Whole; rank],
    }
}

// =======================================================================
// GatherRowsOp (`mkt.gather_rows`)
// =======================================================================

/// Gathers `tile_m` rows of `table [V, D]` indexed by `indices [B]` into
/// `out [B, D]` starting at batch tile coordinate `b_coord`.
#[pliron_op(
    name = "mkt.gather_rows",
    format = "`(` $0 `, ` $1 `, ` $2 `, ` $3 `) <tile_m = ` attr($gather_tile_m, $TileSizeAttr) `>`",
    attributes = (gather_tile_m: TileSizeAttr),
    operands = (table: GBufferType, indices: GBufferType, out: GBufferType, b_coord: CoordType),
    interfaces = [NOpdsInterface<4>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct GatherRowsOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for GatherRowsOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let rows = TaskDim::Tile {
            coord: self.get_operand_b_coord(ctx),
            size: self.tile_m(ctx),
        };
        vec![
            whole(ctx, HbmAccessKind::Load, self.get_operand_table(ctx)),
            HbmAccess {
                kind: HbmAccessKind::Load,
                gbuf: self.get_operand_indices(ctx),
                dims: vec![rows],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                gbuf: self.get_operand_out(ctx),
                dims: vec![rows, TaskDim::Whole],
            },
        ]
    }
}

impl GatherRowsOp {
    pub fn new(
        ctx: &mut Context,
        table: Value,
        indices: Value,
        out: Value,
        b_coord: Value,
        tile_m: i64,
    ) -> Result<Self> {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![table, indices, out, b_coord],
            vec![],
            0,
        );
        let this = Self { op };
        this.set_attr_gather_tile_m(ctx, TileSizeAttr::new(tile_m));
        this.verify(ctx)?;
        Ok(this)
    }

    pub fn tile_m(&self, ctx: &Context) -> i64 {
        self.get_attr_gather_tile_m(ctx)
            .expect("verified GatherRowsOp")
            .size()
    }
}

impl Verify for GatherRowsOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(tile_m) = self.get_attr_gather_tile_m(ctx) else {
            return verify_err!(loc, "mkt.gather_rows missing tile_m attribute");
        };
        tile_m.verify(ctx)?;
        let table = GBufferType::of_value(ctx, self.get_operand_table(ctx))?;
        let indices = GBufferType::of_value(ctx, self.get_operand_indices(ctx))?;
        let out = GBufferType::of_value(ctx, self.get_operand_out(ctx))?;
        let _ = CoordType::of_value(ctx, self.get_operand_b_coord(ctx))?;
        if table.shape().len() != 2 || indices.shape().len() != 1 || out.shape().len() != 2 {
            return verify_err!(loc, "mkt.gather_rows expects 2D table, 1D indices, 2D out");
        }
        if out.shape()[0] != indices.shape()[0]
            || out.shape()[1] != table.shape()[1]
            || out.dtype() != table.dtype()
        {
            return verify_err!(loc, "mkt.gather_rows buffer shape/dtype mismatch");
        }
        Ok(())
    }
}

// =======================================================================
// DecodeAttnOp (`mkt.decode_attn`)
// =======================================================================

/// One grouped-query decode attention Task `(b_coord, hkv_coord)`:
/// applies optional per-head QK RMSNorm + split-half RoPE, appends `(K_rot, V)`
/// to `k_cache`/`v_cache` at `pos`, runs online-softmax GQA attention over
/// `0..pos+1`, and stores `[tile_m, G * head_dim]` into `out`.
///
/// Operands:
/// `0`: `qkv`, `1`: `k_cache`, `2`: `v_cache`, `3`: `cos`, `4`: `sin`,
/// `5`: `pos`, `6`: `out`, `7`: `b_coord`, `8`: `hkv_coord`,
/// optional `9`: `q_norm`, `10`: `k_norm`.
#[pliron_op(
    name = "mkt.decode_attn",
    format = "`(` operands(CharSpace(`,`)) `) <tile_m = ` attr($attn_tile_m, $TileSizeAttr) `, config = ` attr($mkt_attn_config, $AttnConfigAttr) `>`",
    attributes = (attn_tile_m: TileSizeAttr, mkt_attn_config: AttnConfigAttr),
    interfaces = [NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct DecodeAttnOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for DecodeAttnOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let cfg = self.config(ctx);
        let rows = TaskDim::Tile {
            coord: self.b_coord(ctx),
            size: self.tile_m(ctx),
        };
        let head = |size| TaskDim::Tile {
            coord: self.hkv_coord(ctx),
            size,
        };
        let access = |kind, gbuf, dims| HbmAccess { kind, gbuf, dims };
        let mut all = vec![
            access(
                HbmAccessKind::Load,
                self.qkv(ctx),
                vec![rows, TaskDim::Whole],
            ),
            access(HbmAccessKind::Load, self.pos(ctx), vec![rows]),
            access(
                HbmAccessKind::Store,
                self.out(ctx),
                vec![rows, head(cfg.group_size() * cfg.head_dim)],
            ),
        ];
        for cache in [self.k_cache(ctx), self.v_cache(ctx)] {
            let rank = GBufferType::of_value(ctx, cache).map_or(0, |t| t.shape().len());
            let mut dims = vec![TaskDim::Whole, head(cfg.head_dim)];
            // Without a batch dimension there is one sequence, so `b_coord` is always 0.
            if rank == 3 {
                dims.insert(0, rows);
            }
            all.push(access(HbmAccessKind::Update, cache, dims));
        }
        let tables = [self.cos(ctx), self.sin(ctx)];
        for table in tables
            .into_iter()
            .chain(self.q_norm(ctx))
            .chain(self.k_norm(ctx))
        {
            all.push(whole(ctx, HbmAccessKind::Load, table));
        }
        all
    }
}

impl DecodeAttnOp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &mut Context,
        qkv: Value,
        k_cache: Value,
        v_cache: Value,
        cos: Value,
        sin: Value,
        pos: Value,
        out: Value,
        b_coord: Value,
        hkv_coord: Value,
        qk_norm: Option<(Value, Value)>,
        tile_m: i64,
        config: AttnConfig,
    ) -> Result<Self> {
        let mut operands = vec![
            qkv, k_cache, v_cache, cos, sin, pos, out, b_coord, hkv_coord,
        ];
        if let Some((qn, kn)) = qk_norm {
            operands.push(qn);
            operands.push(kn);
        }
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            operands,
            vec![],
            0,
        );
        let this = Self { op };
        this.set_attr_attn_tile_m(ctx, TileSizeAttr::new(tile_m));
        this.set_attr_mkt_attn_config(ctx, AttnConfigAttr::new(config));
        this.verify(ctx)?;
        Ok(this)
    }

    pub fn tile_m(&self, ctx: &Context) -> i64 {
        self.get_attr_attn_tile_m(ctx)
            .expect("verified DecodeAttnOp")
            .size()
    }

    pub fn config(&self, ctx: &Context) -> AttnConfig {
        self.get_attr_mkt_attn_config(ctx)
            .expect("verified DecodeAttnOp")
            .config()
    }

    pub fn has_qk_norm(&self, ctx: &Context) -> bool {
        self.get_operation().deref(ctx).get_num_operands() == 11
    }

    pub fn qkv(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    pub fn k_cache(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    pub fn v_cache(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(2)
    }

    pub fn cos(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(3)
    }

    pub fn sin(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(4)
    }

    pub fn pos(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(5)
    }

    pub fn out(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(6)
    }

    pub fn b_coord(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(7)
    }

    pub fn hkv_coord(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(8)
    }

    pub fn q_norm(&self, ctx: &Context) -> Option<Value> {
        self.has_qk_norm(ctx)
            .then(|| self.get_operation().deref(ctx).get_operand(9))
    }

    pub fn k_norm(&self, ctx: &Context) -> Option<Value> {
        self.has_qk_norm(ctx)
            .then(|| self.get_operation().deref(ctx).get_operand(10))
    }
}

fn qkv_rows(ctx: &Context, op: &DecodeAttnOp) -> Result<Dim> {
    let qkv = GBufferType::of_value(ctx, op.qkv(ctx))?;
    match qkv.shape() {
        [rows, _] => Ok(rows.clone()),
        _ => verify_err!(op.loc(ctx), "mkt.decode_attn expects a 2D qkv"),
    }
}

impl Verify for DecodeAttnOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(tile_m) = self.get_attr_attn_tile_m(ctx) else {
            return verify_err!(loc, "mkt.decode_attn missing tile_m attribute");
        };
        tile_m.verify(ctx)?;
        let Some(cfg_attr) = self.get_attr_mkt_attn_config(ctx) else {
            return verify_err!(loc, "mkt.decode_attn missing attn_config attribute");
        };
        cfg_attr.verify(ctx)?;
        let cfg = cfg_attr.config();

        let num = self.get_operation().deref(ctx).get_num_operands();
        if !matches!(num, 9 | 11) {
            return verify_err!(loc, "mkt.decode_attn expects 9 or 11 operands, got {num}");
        }
        let qkv = GBufferType::of_value(ctx, self.qkv(ctx))?;
        for cache in [self.k_cache(ctx), self.v_cache(ctx)] {
            let cache = GBufferType::of_value(ctx, cache)?;
            let kv = Dim::Static(cfg.kv_dim());
            let fits = match cache.shape() {
                [_, cols] => qkv_rows(ctx, self)? == Dim::ONE && *cols == kv,
                [rows, _, cols] => *rows == qkv_rows(ctx, self)? && *cols == kv,
                _ => false,
            };
            if !fits {
                return verify_err!(loc, "mkt.decode_attn cache does not match qkv");
            }
        }
        let _ = GBufferType::of_value(ctx, self.cos(ctx))?;
        let _ = GBufferType::of_value(ctx, self.sin(ctx))?;
        let pos = GBufferType::of_value(ctx, self.pos(ctx))?;
        let out = GBufferType::of_value(ctx, self.out(ctx))?;
        let _ = CoordType::of_value(ctx, self.b_coord(ctx))?;
        let _ = CoordType::of_value(ctx, self.hkv_coord(ctx))?;
        if let (Some(qn), Some(kn)) = (self.q_norm(ctx), self.k_norm(ctx)) {
            let _ = GBufferType::of_value(ctx, qn)?;
            let _ = GBufferType::of_value(ctx, kn)?;
        }
        if qkv.shape().len() != 2
            || qkv.shape()[1] != Dim::Static(cfg.qkv_dim())
            || out.shape().len() != 2
            || out.shape()[0] != qkv.shape()[0]
            || out.shape()[1] != Dim::Static(cfg.out_dim())
            || pos.shape() != [qkv.shape()[0].clone()]
            || pos.dtype() != DType::SI32
        {
            return verify_err!(loc, "mkt.decode_attn buffer shape/dtype mismatch");
        }
        Ok(())
    }
}

// =======================================================================
// ArgmaxRowsOp (`mkt.argmax_rows`)
// =======================================================================

/// Computes `argmax` along the column dimension for `tile_m` rows of
/// `logits [B, V]` and writes `si32` indices into `out [B]`.
#[pliron_op(
    name = "mkt.argmax_rows",
    format = "`(` $0 `, ` $1 `, ` $2 `) <tile_m = ` attr($argmax_tile_m, $TileSizeAttr) `>`",
    attributes = (argmax_tile_m: TileSizeAttr),
    operands = (logits: GBufferType, out: GBufferType, b_coord: CoordType),
    interfaces = [NOpdsInterface<3>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ArgmaxRowsOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for ArgmaxRowsOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let rows = TaskDim::Tile {
            coord: self.get_operand_b_coord(ctx),
            size: self.tile_m(ctx),
        };
        vec![
            HbmAccess {
                kind: HbmAccessKind::Load,
                gbuf: self.get_operand_logits(ctx),
                dims: vec![rows, TaskDim::Whole],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                gbuf: self.get_operand_out(ctx),
                dims: vec![rows],
            },
        ]
    }
}

impl ArgmaxRowsOp {
    pub fn new(
        ctx: &mut Context,
        logits: Value,
        out: Value,
        b_coord: Value,
        tile_m: i64,
    ) -> Result<Self> {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![logits, out, b_coord],
            vec![],
            0,
        );
        let this = Self { op };
        this.set_attr_argmax_tile_m(ctx, TileSizeAttr::new(tile_m));
        this.verify(ctx)?;
        Ok(this)
    }

    pub fn tile_m(&self, ctx: &Context) -> i64 {
        self.get_attr_argmax_tile_m(ctx)
            .expect("verified ArgmaxRowsOp")
            .size()
    }
}

impl Verify for ArgmaxRowsOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(tile_m) = self.get_attr_argmax_tile_m(ctx) else {
            return verify_err!(loc, "mkt.argmax_rows missing tile_m attribute");
        };
        tile_m.verify(ctx)?;
        let logits = GBufferType::of_value(ctx, self.get_operand_logits(ctx))?;
        let out = GBufferType::of_value(ctx, self.get_operand_out(ctx))?;
        let _ = CoordType::of_value(ctx, self.get_operand_b_coord(ctx))?;
        if logits.shape().len() != 2
            || out.shape() != [logits.shape()[0].clone()]
            || out.dtype() != DType::SI32
        {
            return verify_err!(loc, "mkt.argmax_rows buffer shape/dtype mismatch");
        }
        Ok(())
    }
}
