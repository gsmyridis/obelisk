//! Decode attention: one new token per sequence, with grouped queries and a KV cache.
//!
//! `mkt.decode_attn` is a whole Task. If there are more SMs than Tasks, several SMs can share
//! one: an `mkt.decode_attn_part` attends to a slice of the cached tokens, and an
//! `mkt.decode_attn_merge` combines what the parts of a Task found. See
//! [`split_reductions`](mod@crate::passes::split_reductions).

use common::{AttentionConfig, DType, Dim, TypeExt};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, NResultsInterface},
    common_traits::Verify,
    context::{Context, Ptr},
    derive::{op_interface_impl, pliron_op},
    location::Location,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};
use thiserror::Error;

use super::structured::{DimFootprint, HbmAccess, HbmAccessKind, StructuredTaskOpInterface, whole};
use crate::{
    attributes::{AttentionConfigAttr, TileSizeAttr},
    types::{CoordType, HbmBufferType},
};

// =======================================================================
// Errors
// =======================================================================

/// Structural errors of the attention ops.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AttentionOpErr {
    #[error("{op_name} is missing `tile_m` or `config`")]
    MissingAttribute { op_name: String },
    #[error("{op_name} has {found} operands, expected {without_norms} or 2 more")]
    OperandCount {
        op_name: String,
        without_norms: usize,
        found: usize,
    },
    #[error("{op_name}: `{buffer}` must be {expected}")]
    BufferMismatch {
        op_name: String,
        buffer: &'static str,
        expected: String,
    },
}

// =======================================================================
// What the Ops Share
// =======================================================================

/// How many operands every op that reads the caches starts with: `qkv`, `k_cache`, `v_cache`,
/// `cos`, `sin` and `pos`.
const NUM_INPUTS: usize = 6;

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

/// Implements an accessor for each of the first [`NUM_INPUTS`] operands.
macro_rules! impl_input_accessors {
    ($op:ident) => {
        impl_operand_accessors! { $op:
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
        }
    };
}

/// The gains of the query norm and of the key norm: what follows the last coordinate operand.
fn qk_norm(ctx: &Context, op: Ptr<Operation>) -> Option<[Value; 2]> {
    let operands: Vec<Value> = op.deref(ctx).operands().collect();
    let is_coord = |&value: &Value| CoordType::of_value(ctx, value).is_ok();
    let last_coord = operands.iter().rposition(is_coord)?;
    operands[last_coord + 1..].try_into().ok()
}

/// The first [`NUM_INPUTS`] operands of `op`, then the gains if there are norms.
fn attention_inputs(ctx: &Context, op: Ptr<Operation>) -> Vec<Value> {
    let always: Vec<Value> = op.deref(ctx).operands().take(NUM_INPUTS).collect();
    let norms = qk_norm(ctx, op).into_iter().flatten();
    always.into_iter().chain(norms).collect()
}

/// What a Task or a part of one does to `inputs`, as [`attention_inputs`] returns them. `rows` are
/// its sequences, and `tokens` the positions of the caches that it touches.
fn input_accesses(
    ctx: &Context,
    inputs: &[Value],
    config: AttentionConfig,
    rows: DimFootprint,
    hkv_coord: Value,
    tokens: DimFootprint,
) -> Vec<HbmAccess> {
    let &[qkv, k_cache, v_cache, cos, sin, pos, ref norms @ ..] = inputs else {
        unreachable!("the verifier checks the number of operands");
    };
    let load = |buffer, dims| HbmAccess {
        kind: HbmAccessKind::Load,
        buffer,
        dims,
    };
    let mut all = vec![
        load(qkv, vec![rows, DimFootprint::Whole]),
        load(pos, vec![rows]),
    ];
    for buffer in [k_cache, v_cache] {
        let head = DimFootprint::Tile {
            coord: hkv_coord,
            size: config.head_dim,
        };
        let rank = HbmBufferType::of_value(ctx, buffer).map_or(0, |t| t.shape().len());
        // Without a batch dimension there is one sequence, so the row coordinate is always 0.
        let batch = (rank == 3).then_some(rows);
        all.push(HbmAccess {
            kind: HbmAccessKind::Update,
            buffer,
            dims: batch.into_iter().chain([tokens, head]).collect(),
        });
    }
    for &table in [cos, sin].iter().chain(norms) {
        all.push(whole(ctx, HbmAccessKind::Load, table));
    }
    all
}

/// Checks shapes and dtypes for one op.
struct BufferChecks<'a> {
    ctx: &'a Context,
    op_name: String,
    loc: Location,
}

impl<'a> BufferChecks<'a> {
    fn new(ctx: &'a Context, op: &dyn Op) -> Self {
        Self {
            ctx,
            op_name: Operation::get_opid(op.get_operation(), ctx).to_string(),
            loc: op.loc(ctx),
        }
    }

    /// Checks that `value` is a buffer of this shape and dtype.
    fn check(&self, name: &'static str, value: Value, shape: &[Dim], dtype: DType) -> Result<()> {
        let ty = HbmBufferType::of_value(self.ctx, value)?;
        if ty.shape() == shape && ty.dtype() == dtype {
            return Ok(());
        }
        self.mismatch(name, format!("{} {dtype}", common::fmt_shape(shape)))
    }

    fn mismatch<T>(&self, buffer: &'static str, expected: String) -> Result<T> {
        let op_name = self.op_name.clone();
        verify_err!(
            self.loc.clone(),
            AttentionOpErr::BufferMismatch {
                op_name,
                buffer,
                expected,
            }
        )
    }

    /// Returns `tile_m` and the config, once both are there and valid.
    fn attributes(
        &self,
        tile_m: Option<TileSizeAttr>,
        config: Option<AttentionConfigAttr>,
    ) -> Result<(i64, AttentionConfig)> {
        let (Some(tile_m), Some(config)) = (tile_m, config) else {
            let op_name = self.op_name.clone();
            return verify_err!(
                self.loc.clone(),
                AttentionOpErr::MissingAttribute { op_name }
            );
        };
        tile_m.verify(self.ctx)?;
        config.verify(self.ctx)?;
        Ok((tile_m.size(), config.config()))
    }

    /// Checks that `op` has `without_norms` operands or, with norms, two more.
    fn operand_count(&self, op: Ptr<Operation>, without_norms: usize) -> Result<()> {
        let found = op.deref(self.ctx).get_num_operands();
        if found == without_norms || found == without_norms + 2 {
            return Ok(());
        }
        verify_err!(
            self.loc.clone(),
            AttentionOpErr::OperandCount {
                op_name: self.op_name.clone(),
                without_norms,
                found,
            }
        )
    }

    /// Checks `inputs`, as [`attention_inputs`] returns them, against `config` and each other.
    /// Returns the number of sequences and the dtype of the activations.
    fn inputs(&self, inputs: &[Value], config: AttentionConfig) -> Result<(Dim, DType)> {
        let &[qkv, k_cache, v_cache, cos, sin, pos, ref norms @ ..] = inputs else {
            unreachable!("`operand_count` was checked");
        };
        let qkv_ty = HbmBufferType::of_value(self.ctx, qkv)?;
        let dtype = qkv_ty.dtype();
        let rows = match qkv_ty.shape() {
            [rows, cols] if *cols == Dim::Static(config.qkv_dim()) && dtype.is_float() => {
                rows.clone()
            }
            _ => return self.mismatch("qkv", format!("[rows, {}] float", config.qkv_dim())),
        };

        // The kernel reads row `pos` of the rotation tables, so they need a row for every
        // position that the caches have.
        let cache_ty = HbmBufferType::of_value(self.ctx, k_cache)?;
        let kv = Dim::Static(config.kv_dim());
        let tokens = match cache_ty.shape() {
            [tokens, cols] if rows == Dim::ONE && *cols == kv => tokens.clone(),
            [batch, tokens, cols] if *batch == rows && *cols == kv => tokens.clone(),
            _ => return self.mismatch("k_cache", format!("[{rows}, tokens, {kv}] {dtype}")),
        };
        self.check("k_cache", k_cache, cache_ty.shape(), dtype)?;
        self.check("v_cache", v_cache, cache_ty.shape(), dtype)?;
        let angles = [tokens, Dim::Static(config.head_dim / 2)];
        self.check("cos", cos, &angles, DType::F32)?;
        self.check("sin", sin, &angles, DType::F32)?;
        self.check("pos", pos, std::slice::from_ref(&rows), DType::SI32)?;
        for (name, &gain) in ["q_norm", "k_norm"].into_iter().zip(norms) {
            self.check(name, gain, &[Dim::Static(config.head_dim)], dtype)?;
        }
        Ok((rows, dtype))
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
        let config = self.config(ctx);
        let rows = DimFootprint::Tile {
            coord: self.b_coord(ctx),
            size: self.tile_m(ctx),
        };
        let heads = DimFootprint::Tile {
            coord: self.hkv_coord(ctx),
            size: config.group_size() * config.head_dim,
        };
        let inputs = attention_inputs(ctx, self.get_operation());
        let mut all = input_accesses(
            ctx,
            &inputs,
            config,
            rows,
            self.hkv_coord(ctx),
            DimFootprint::Whole,
        );
        all.push(HbmAccess {
            kind: HbmAccessKind::Store,
            buffer: self.out(ctx),
            dims: vec![rows, heads],
        });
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
        let (always, norms) = inputs.split_at(inputs.len().min(NUM_INPUTS));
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

    /// The inputs, in the order in which [`new`](Self::new) takes them.
    pub fn inputs(&self, ctx: &Context) -> Vec<Value> {
        attention_inputs(ctx, self.get_operation())
    }
}

impl_input_accessors!(DecodeAttentionOp);
impl_operand_accessors! { DecodeAttentionOp:
    /// The result, with the query heads side by side.
    out = 6;
    /// The coordinate that selects the sequences.
    b_coord = 7;
    /// The coordinate that selects the KV head.
    hkv_coord = 8;
}

impl Verify for DecodeAttentionOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let checks = BufferChecks::new(ctx, self);
        let tile_m = self.get_attr_attn_tile_m(ctx).map(|a| *a);
        let config = self.get_attr_mkt_attn_config(ctx).map(|a| *a);
        let (_, config) = checks.attributes(tile_m, config)?;
        checks.operand_count(self.get_operation(), NUM_INPUTS + 3)?;
        let _ = CoordType::of_value(ctx, self.b_coord(ctx))?;
        let _ = CoordType::of_value(ctx, self.hkv_coord(ctx))?;

        let inputs = attention_inputs(ctx, self.get_operation());
        let (rows, dtype) = checks.inputs(&inputs, config)?;
        let out = [rows, Dim::Static(config.out_dim())];
        checks.check("out", self.out(ctx), &out, dtype)
    }
}

// =======================================================================
// AttentionPartOp (`mkt.decode_attn_part`)
// =======================================================================

/// One part of an `mkt.decode_attn` with `tile_m = 1`: it attends to a slice of the cached tokens.
///
/// If `partials` is `[rows, kv_heads, parts, group, head_dim + 4]`, part `part_coord` takes the
/// slice with that number out of `parts` slices of the positions `0..pos`. Part 0 also does what
/// concerns the new token: it writes its key and value to position `pos` of the caches and attends
/// to it. So the parts touch different positions, although each position is only known at run
/// time.
///
/// For each query head of the group the part writes `head_dim + 4` numbers: its largest score, the
/// sum of its weights relative to that score, two padding floats for 16-byte vector alignment, and
/// the weighted sum of the values.
///
/// The operands are those of `mkt.decode_attn`, with `partials` instead of `out` and `part_coord`
/// after `hkv_coord`.
#[pliron_op(
    name = "mkt.decode_attn_part",
    format = "`(` operands(CharSpace(`,`)) `) <config = ` attr($attn_part_config, $AttentionConfigAttr) `>`",
    attributes = (attn_part_config: AttentionConfigAttr),
    interfaces = [NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct AttentionPartOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for AttentionPartOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let one = |coord| DimFootprint::Tile { coord, size: 1 };
        let (row, head) = (one(self.b_coord(ctx)), one(self.hkv_coord(ctx)));
        let part = self.part_coord(ctx);
        let inputs = attention_inputs(ctx, self.get_operation());
        let mut all = input_accesses(
            ctx,
            &inputs,
            self.config(ctx),
            row,
            self.hkv_coord(ctx),
            DimFootprint::Slice { coord: part },
        );
        // This store is what ties the number of slices to the grid: it only covers `partials` if
        // the grid has as many parts as `partials`.
        all.push(HbmAccess {
            kind: HbmAccessKind::Store,
            buffer: self.partials(ctx),
            dims: vec![
                row,
                head,
                one(part),
                DimFootprint::Whole,
                DimFootprint::Whole,
            ],
        });
        all
    }
}

impl AttentionPartOp {
    /// Creates the op. `inputs` are those of [`DecodeAttentionOp::new`], and `coords` are `b_coord`,
    /// `hkv_coord` and `part_coord`.
    ///
    /// # Errors
    ///
    /// Returns an error if the number of inputs is wrong or a buffer does not fit `config`.
    pub fn new(
        ctx: &mut Context,
        inputs: &[Value],
        partials: Value,
        coords: [Value; 3],
        config: AttentionConfig,
    ) -> Result<Self> {
        let (always, norms) = inputs.split_at(inputs.len().min(NUM_INPUTS));
        let operands = [always, &[partials], &coords, norms].concat();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], operands, vec![], 0);
        let this = Self { op };
        this.set_attr_attn_part_config(ctx, AttentionConfigAttr::new(config));
        this.verify(ctx)?;
        Ok(this)
    }

    /// The head counts and sizes.
    pub fn config(&self, ctx: &Context) -> AttentionConfig {
        self.get_attr_attn_part_config(ctx)
            .expect("verified AttentionPartOp")
            .config()
    }

    /// The inputs, in the order in which [`new`](Self::new) takes them.
    pub fn inputs(&self, ctx: &Context) -> Vec<Value> {
        attention_inputs(ctx, self.get_operation())
    }
}

impl_input_accessors!(AttentionPartOp);
impl_operand_accessors! { AttentionPartOp:
    /// What the parts of all Tasks found.
    partials = 6;
    /// The coordinate that selects the sequence.
    b_coord = 7;
    /// The coordinate that selects the KV head.
    hkv_coord = 8;
    /// The coordinate that selects the slice of the tokens.
    part_coord = 9;
}

impl Verify for AttentionPartOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let checks = BufferChecks::new(ctx, self);
        let config = self.get_attr_attn_part_config(ctx).map(|a| *a);
        let (_, config) = checks.attributes(Some(TileSizeAttr::new(1)), config)?;
        checks.operand_count(self.get_operation(), NUM_INPUTS + 4)?;
        let _ = CoordType::of_value(ctx, self.b_coord(ctx))?;
        let _ = CoordType::of_value(ctx, self.hkv_coord(ctx))?;
        let _ = CoordType::of_value(ctx, self.part_coord(ctx))?;

        let inputs = attention_inputs(ctx, self.get_operation());
        let (rows, _) = checks.inputs(&inputs, config)?;
        verify_partials(&checks, self.partials(ctx), &rows, config)
    }
}

/// The shape of the buffer that the parts write: `[rows, kv_heads, parts, group, head_dim + 4]`.
pub(crate) fn partials_shape(rows: Dim, parts: Dim, config: AttentionConfig) -> Vec<Dim> {
    vec![
        rows,
        Dim::Static(config.num_kv_heads),
        parts,
        Dim::Static(config.group_size()),
        Dim::Static(config.head_dim + 4),
    ]
}

fn verify_partials(
    checks: &BufferChecks,
    partials: Value,
    rows: &Dim,
    config: AttentionConfig,
) -> Result<()> {
    let ty = HbmBufferType::of_value(checks.ctx, partials)?;
    let Some(parts) = ty.shape().get(2) else {
        return checks.mismatch("partials", "5D".to_string());
    };
    let shape = partials_shape(rows.clone(), parts.clone(), config);
    checks.check("partials", partials, &shape, DType::F32)
}

// =======================================================================
// AttentionMergeOp (`mkt.decode_attn_merge`)
// =======================================================================

/// Combines what all parts of one Task wrote with `mkt.decode_attn_part` into one softmax, and
/// writes the result to the columns of `out` of its query heads.
///
/// The parts are added in the order of their numbers, so the result does not depend on which one
/// finished first.
#[pliron_op(
    name = "mkt.decode_attn_merge",
    format = "`(` $0 `, ` $1 `, ` $2 `, ` $3 `) <config = ` attr($attn_merge_config, $AttentionConfigAttr) `>`",
    attributes = (attn_merge_config: AttentionConfigAttr),
    operands = (partials: HbmBufferType, out: HbmBufferType, b_coord: CoordType, hkv_coord: CoordType),
    interfaces = [NOpdsInterface<4>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct AttentionMergeOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for AttentionMergeOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let config = self.config(ctx);
        let tile = |coord, size| DimFootprint::Tile { coord, size };
        let (b, hkv) = (
            self.get_operand_b_coord(ctx),
            self.get_operand_hkv_coord(ctx),
        );
        let whole = DimFootprint::Whole;
        vec![
            HbmAccess {
                kind: HbmAccessKind::Load,
                buffer: self.get_operand_partials(ctx),
                dims: vec![tile(b, 1), tile(hkv, 1), whole, whole, whole],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                buffer: self.get_operand_out(ctx),
                dims: vec![tile(b, 1), tile(hkv, config.group_size() * config.head_dim)],
            },
        ]
    }
}

impl AttentionMergeOp {
    /// Creates the op. `coords` are `b_coord` and `hkv_coord`.
    ///
    /// # Errors
    ///
    /// Returns an error if a buffer does not fit `config`.
    pub fn new(
        ctx: &mut Context,
        partials: Value,
        out: Value,
        coords: [Value; 2],
        config: AttentionConfig,
    ) -> Result<Self> {
        let operands = vec![partials, out, coords[0], coords[1]];
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], operands, vec![], 0);
        let this = Self { op };
        this.set_attr_attn_merge_config(ctx, AttentionConfigAttr::new(config));
        this.verify(ctx)?;
        Ok(this)
    }

    /// The head counts and sizes.
    pub fn config(&self, ctx: &Context) -> AttentionConfig {
        self.get_attr_attn_merge_config(ctx)
            .expect("verified AttentionMergeOp")
            .config()
    }
}

impl Verify for AttentionMergeOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let checks = BufferChecks::new(ctx, self);
        let config = self.get_attr_attn_merge_config(ctx).map(|a| *a);
        let (_, config) = checks.attributes(Some(TileSizeAttr::new(1)), config)?;
        let _ = CoordType::of_value(ctx, self.get_operand_b_coord(ctx))?;
        let _ = CoordType::of_value(ctx, self.get_operand_hkv_coord(ctx))?;

        let out = HbmBufferType::of_value(ctx, self.get_operand_out(ctx))?;
        let cols = Dim::Static(config.out_dim());
        match out.shape() {
            [rows, n] if *n == cols && out.dtype().is_float() => {
                verify_partials(&checks, self.get_operand_partials(ctx), rows, config)
            }
            _ => checks.mismatch("out", format!("[rows, {cols}] float")),
        }
    }
}
