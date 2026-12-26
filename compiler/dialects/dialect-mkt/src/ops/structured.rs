//! Structured ops: a whole Task body in one op with a fixed algorithm.
//!
//! `mkt.gather_rows`, `mkt.decode_attn` and `mkt.argmax_rows` read and write HBM buffers directly.
//! They stay as they are in Stage B. All of them compute `tile_m` rows per Task: the Task at `b_coord`
//! has the rows `[b_coord * tile_m, b_coord * tile_m + tile_m)`, fewer at the end of the buffer.

use common::{AttentionConfig, DType, Dim, TypeExt};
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
    attributes::{AttentionConfigAttr, TileSizeAttr},
    types::{CoordType, HbmBufferType},
};

// =======================================================================
// StructuredTaskOpInterface
// =======================================================================

/// What a structured op does with one HBM buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HbmAccessKind {
    /// Reads it.
    Load,
    /// Overwrites it.
    Store,
    /// Reads it and overwrites some of it. No other `mkt.tasks` may touch the buffer.
    Update,
}

/// The part of one buffer dimension that a Task touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimFootprint {
    /// All of it, or a part that is only known at run time.
    Whole,
    /// `[coord * size, coord * size + size)`.
    Tile { coord: Value, size: i64 },
}

/// The part of one buffer that a Task touches, and how.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HbmAccess {
    pub kind: HbmAccessKind,
    pub buffer: Value,
    /// One entry per dimension of `buffer`.
    pub dims: Vec<DimFootprint>,
}

/// An op that is the whole body of a Task.
///
/// The verifier cannot see inside of such an op. It proves the Task free of races from the accesses
/// that the op reports, so every buffer operand must appear in them.
#[op_interface]
pub trait StructuredTaskOpInterface {
    /// What one Task does to HBM.
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess>;

    fn verify(_op: &dyn Op, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// An access to all of `buffer`.
fn whole(ctx: &Context, kind: HbmAccessKind, buffer: Value) -> HbmAccess {
    let rank = HbmBufferType::of_value(ctx, buffer).map_or(0, |t| t.shape().len());
    HbmAccess {
        kind,
        buffer,
        dims: vec![DimFootprint::Whole; rank],
    }
}

// =======================================================================
// GatherRowsOp (`mkt.gather_rows`)
// =======================================================================

/// Copies rows of a table, such as token embeddings: `out[b, :] = table[indices[b], :]`.
///
/// The shapes are `table [V, D]`, `indices [B]` and `out [B, D]`.
#[pliron_op(
    name = "mkt.gather_rows",
    format = "`(` $0 `, ` $1 `, ` $2 `, ` $3 `) <tile_m = ` attr($gather_tile_m, $TileSizeAttr) `>`",
    attributes = (gather_tile_m: TileSizeAttr),
    operands = (table: HbmBufferType, indices: HbmBufferType, out: HbmBufferType, b_coord: CoordType),
    interfaces = [NOpdsInterface<4>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct GatherRowsOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for GatherRowsOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let rows = DimFootprint::Tile {
            coord: self.get_operand_b_coord(ctx),
            size: self.tile_m(ctx),
        };
        vec![
            whole(ctx, HbmAccessKind::Load, self.get_operand_table(ctx)),
            HbmAccess {
                kind: HbmAccessKind::Load,
                buffer: self.get_operand_indices(ctx),
                dims: vec![rows],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                buffer: self.get_operand_out(ctx),
                dims: vec![rows, DimFootprint::Whole],
            },
        ]
    }
}

impl GatherRowsOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes or dtypes of the buffers do not fit.
    pub fn new(
        ctx: &mut Context,
        table: Value,
        indices: Value,
        out: Value,
        b_coord: Value,
        tile_m: i64,
    ) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(
            ctx,
            info,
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

    /// The number of rows per Task.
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
        let table = HbmBufferType::of_value(ctx, self.get_operand_table(ctx))?;
        let indices = HbmBufferType::of_value(ctx, self.get_operand_indices(ctx))?;
        let out = HbmBufferType::of_value(ctx, self.get_operand_out(ctx))?;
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
// DecodeAttentionOp (`mkt.decode_attn`)
// =======================================================================

/// Attention for one new token per sequence, with grouped queries and a KV cache.
///
/// One Task takes `tile_m` sequences and one KV head, `hkv_coord`, with the group of query heads
/// that share it. For each sequence it
///
/// 1. takes the query, key and value of the new token from `qkv`, and normalizes query and key if
///    there are `q_norm` and `k_norm`,
/// 2. rotates query and key by the angles in `cos` and `sin` for position `pos`,
/// 3. writes the key and value to position `pos` of `k_cache` and `v_cache`,
/// 4. attends to the positions `0..=pos` of the caches, and
/// 5. writes the result to its heads' columns of `out`.
///
/// The operands are, in order: `qkv`, `k_cache`, `v_cache`, `cos`, `sin`, `pos`, `out`, `b_coord`,
/// `hkv_coord`, and optionally `q_norm` and `k_norm`.
#[pliron_op(
    name = "mkt.decode_attn",
    format = "`(` operands(CharSpace(`,`)) `) <tile_m = ` attr($attn_tile_m, $TileSizeAttr) `, config = ` attr($mkt_attn_config, $AttentionConfigAttr) `>`",
    attributes = (attn_tile_m: TileSizeAttr, mkt_attn_config: AttentionConfigAttr),
    interfaces = [NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct DecodeAttentionOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for DecodeAttentionOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let cfg = self.config(ctx);
        let rows = DimFootprint::Tile {
            coord: self.b_coord(ctx),
            size: self.tile_m(ctx),
        };
        let head = |size| DimFootprint::Tile {
            coord: self.hkv_coord(ctx),
            size,
        };
        let access = |kind, buffer, dims| HbmAccess { kind, buffer, dims };
        let mut all = vec![
            access(
                HbmAccessKind::Load,
                self.qkv(ctx),
                vec![rows, DimFootprint::Whole],
            ),
            access(HbmAccessKind::Load, self.pos(ctx), vec![rows]),
            access(
                HbmAccessKind::Store,
                self.out(ctx),
                vec![rows, head(cfg.group_size() * cfg.head_dim)],
            ),
        ];
        for cache in [self.k_cache(ctx), self.v_cache(ctx)] {
            let rank = HbmBufferType::of_value(ctx, cache).map_or(0, |t| t.shape().len());
            let mut dims = vec![DimFootprint::Whole, head(cfg.head_dim)];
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

impl DecodeAttentionOp {
    /// Creates the op.
    ///
    /// `inputs` are `qkv`, `k_cache`, `v_cache`, `cos`, `sin` and `pos`, followed by `q_norm` and
    /// `k_norm` if queries and keys are normalized. `coords` are `b_coord` and `hkv_coord`.
    ///
    /// # Errors
    ///
    /// Returns an error if the number of inputs is wrong or a buffer does not fit `config`.
    pub fn new(
        ctx: &mut Context,
        inputs: &[Value],
        out: Value,
        coords: [Value; 2],
        tile_m: i64,
        config: AttentionConfig,
    ) -> Result<Self> {
        let (always, norms) = inputs.split_at(inputs.len().min(6));
        let operands = [always, &[out], &coords, norms].concat();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], operands, vec![], 0);
        let this = Self { op };
        this.set_attr_attn_tile_m(ctx, TileSizeAttr::new(tile_m));
        this.set_attr_mkt_attn_config(ctx, AttentionConfigAttr::new(config));
        this.verify(ctx)?;
        Ok(this)
    }

    /// The number of rows per Task.
    pub fn tile_m(&self, ctx: &Context) -> i64 {
        self.get_attr_attn_tile_m(ctx)
            .expect("verified DecodeAttentionOp")
            .size()
    }

    /// The head counts and sizes.
    pub fn config(&self, ctx: &Context) -> AttentionConfig {
        self.get_attr_mkt_attn_config(ctx)
            .expect("verified DecodeAttentionOp")
            .config()
    }

    /// Whether queries and keys are normalized.
    pub fn has_qk_norm(&self, ctx: &Context) -> bool {
        self.q_norm(ctx).is_some()
    }

    /// The scale of the query norm, if queries are normalized.
    pub fn q_norm(&self, ctx: &Context) -> Option<Value> {
        self.get_operation().deref(ctx).operands().nth(9)
    }

    /// The scale of the key norm, if keys are normalized.
    pub fn k_norm(&self, ctx: &Context) -> Option<Value> {
        self.get_operation().deref(ctx).operands().nth(10)
    }
}

/// Implements an accessor for each operand that is always there.
macro_rules! impl_operand_accessors {
    ($op:ident: $($(#[$doc:meta])* $name:ident = $index:literal;)*) => {
        impl $op {
            $(
                $(#[$doc])*
                pub fn $name(&self, ctx: &Context) -> Value {
                    self.get_operation().deref(ctx).get_operand($index)
                }
            )*
        }
    };
}

impl_operand_accessors! { DecodeAttentionOp:
    /// Queries, keys and values of the new tokens, side by side.
    qkv = 0;
    /// The rotated keys of all positions.
    k_cache = 1;
    /// The values of all positions.
    v_cache = 2;
    /// The cosine of each rotation angle, by position.
    cos = 3;
    /// The sine of each rotation angle, by position.
    sin = 4;
    /// The position of the new token of each sequence.
    pos = 5;
    /// The result, with the query heads side by side.
    out = 6;
    /// The coordinate that selects the sequences.
    b_coord = 7;
    /// The coordinate that selects the KV head.
    hkv_coord = 8;
}

/// The size of the batch.
fn qkv_rows(ctx: &Context, op: &DecodeAttentionOp) -> Result<Dim> {
    let qkv = HbmBufferType::of_value(ctx, op.qkv(ctx))?;
    match qkv.shape() {
        [rows, _] => Ok(rows.clone()),
        _ => verify_err!(op.loc(ctx), "mkt.decode_attn expects a 2D qkv"),
    }
}

impl Verify for DecodeAttentionOp {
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
        let qkv = HbmBufferType::of_value(ctx, self.qkv(ctx))?;
        for cache in [self.k_cache(ctx), self.v_cache(ctx)] {
            let cache = HbmBufferType::of_value(ctx, cache)?;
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
        let _ = HbmBufferType::of_value(ctx, self.cos(ctx))?;
        let _ = HbmBufferType::of_value(ctx, self.sin(ctx))?;
        let pos = HbmBufferType::of_value(ctx, self.pos(ctx))?;
        let out = HbmBufferType::of_value(ctx, self.out(ctx))?;
        let _ = CoordType::of_value(ctx, self.b_coord(ctx))?;
        let _ = CoordType::of_value(ctx, self.hkv_coord(ctx))?;
        if let (Some(qn), Some(kn)) = (self.q_norm(ctx), self.k_norm(ctx)) {
            let _ = HbmBufferType::of_value(ctx, qn)?;
            let _ = HbmBufferType::of_value(ctx, kn)?;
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

/// Finds the column of the largest element in each row: `out[b] = argmax(logits[b, :])`.
///
/// The shapes are `logits [B, V]` and `out [B]`. The elements of `out` are `si32`.
#[pliron_op(
    name = "mkt.argmax_rows",
    format = "`(` $0 `, ` $1 `, ` $2 `) <tile_m = ` attr($argmax_tile_m, $TileSizeAttr) `>`",
    attributes = (argmax_tile_m: TileSizeAttr),
    operands = (logits: HbmBufferType, out: HbmBufferType, b_coord: CoordType),
    interfaces = [NOpdsInterface<3>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ArgmaxRowsOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for ArgmaxRowsOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let rows = DimFootprint::Tile {
            coord: self.get_operand_b_coord(ctx),
            size: self.tile_m(ctx),
        };
        vec![
            HbmAccess {
                kind: HbmAccessKind::Load,
                buffer: self.get_operand_logits(ctx),
                dims: vec![rows, DimFootprint::Whole],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                buffer: self.get_operand_out(ctx),
                dims: vec![rows],
            },
        ]
    }
}

impl ArgmaxRowsOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes or dtypes of the buffers do not fit.
    pub fn new(
        ctx: &mut Context,
        logits: Value,
        out: Value,
        b_coord: Value,
        tile_m: i64,
    ) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], vec![logits, out, b_coord], vec![], 0);
        let this = Self { op };
        this.set_attr_argmax_tile_m(ctx, TileSizeAttr::new(tile_m));
        this.verify(ctx)?;
        Ok(this)
    }

    /// The number of rows per Task.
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
        let logits = HbmBufferType::of_value(ctx, self.get_operand_logits(ctx))?;
        let out = HbmBufferType::of_value(ctx, self.get_operand_out(ctx))?;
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
