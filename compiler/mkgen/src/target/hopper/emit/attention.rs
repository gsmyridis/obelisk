//! Decode attention families, whole or split over several SMs (Split-KV).
//!
//! The grid is `[batch rows, KV heads]`. A split Task divides the cached tokens among its parts.
//! Each part writes, for every query head of the group, its peak score, its total weight and
//! its weighted sum of values; the merge combines them into one softmax. See
//! [`split`](super::split).

use common::DType;
use dialect_mkt::BoundExpr;

use super::{
    bool_literal,
    events::{emit_cta_signals, emit_cta_waits},
    family::{Address, LoweredFamily, address_pointer},
    structured::emit_task_loop,
};
use crate::{
    mojo,
    plan::{AttentionTask, MegakernelPlan},
    source::{SourceWriter, emit},
};

/// The addresses of a family before its Events. Split Tasks add their partial results and the part
/// counters.
pub fn addresses(a: &AttentionTask, split: usize) -> Vec<Address> {
    // `OUT_ENTRY` and `CallArgs` rely on this order.
    let gains = a.qk_norm.into_iter().flat_map(|(q, k)| [q, k]);
    let mut addresses: Vec<Address> = [a.qkv, a.k_cache, a.v_cache, a.cos, a.sin, a.pos, a.out]
        .into_iter()
        .chain(gains)
        .map(Address::Buffer)
        .collect();
    if split > 1 {
        let BoundExpr::Static(grid_m) = a.grid_m else {
            unreachable!("`split_factor` only splits static grids");
        };
        let num_tasks = grid_m * a.config.num_kv_heads;
        let group = a.config.num_heads / a.config.num_kv_heads;
        // Per query head: the peak, the total and the sum.
        let num_elems = num_tasks * split as i64 * group * (a.config.head_dim + 2);
        addresses.push(Address::Scratch {
            num_elems: num_elems.to_string(),
        });
        addresses.push(Address::PartCounters { num_tasks });
    }
    addresses
}

const OUT_ENTRY: usize = 6;

/// The most tokens that the KV caches hold. A cache is `[rows, tokens, ..]`, or `[tokens, ..]`
/// for a single row.
pub fn max_tokens(plan: &MegakernelPlan, a: &AttentionTask) -> String {
    let shape = &plan.buffer(a.k_cache).shape;
    mojo::dim(&shape[shape.len() - 2])
}

/// Mojo source of the arguments that whole and split Tasks have in common.
struct CallArgs {
    /// The dtype and the number and size of the heads, which are the first parameters.
    shape: String,
    has_qk_norm: &'static str,
    /// Pointers to the projections and to both caches.
    qkv_and_caches: String,
    /// Pointers to the rotary factors and to the positions.
    rope: String,
    /// Pointers to the gains of the query and key norms.
    gains: String,
    out: String,
    /// The scale of the scores and the epsilon of the norms.
    scalars: String,
}

impl CallArgs {
    fn new(family: &LoweredFamily, a: &AttentionTask) -> Self {
        let config = a.config;
        let dtype = family.plan.buffer(a.qkv).dtype;
        let pointers = |addresses: &[(DType, usize)]| {
            let each = addresses
                .iter()
                .map(|&(dtype, i)| address_pointer(dtype, i));
            each.collect::<Vec<_>>().join(", ")
        };
        // Without QK-norm the kernel never reads the gains, so any address will do.
        let (q_gain, k_gain) = if a.qk_norm.is_some() { (7, 8) } else { (0, 0) };
        Self {
            shape: format!(
                "{}, {}, {}, {}",
                mojo::dtype(dtype),
                config.num_heads,
                config.num_kv_heads,
                config.head_dim
            ),
            has_qk_norm: bool_literal(a.qk_norm.is_some()),
            qkv_and_caches: pointers(&[(dtype, 0), (dtype, 1), (dtype, 2)]),
            rope: pointers(&[(DType::F32, 3), (DType::F32, 4), (DType::SI32, 5)]),
            gains: pointers(&[(dtype, q_gain), (dtype, k_gain)]),
            out: address_pointer(dtype, OUT_ENTRY),
            scalars: format!(
                "Float32({:e}), Float32({:e})",
                config.scale, config.rms_norm_eps
            ),
        }
    }
}

/// Emits the loop over whole Tasks.
pub fn emit_loop(w: &mut SourceWriter, family: &LoweredFamily, a: &AttentionTask) {
    let CallArgs {
        shape,
        has_qk_norm,
        qkv_and_caches,
        rope,
        gains,
        out,
        scalars,
    } = CallArgs::new(family, a);
    let max_tokens = max_tokens(family.plan, a);
    let grid_n = a.config.num_kv_heads;
    emit_task_loop(w, family, &a.grid_m, grid_n, a.tile_m, |w| {
        emit!(
            w,
            r#"
            decode_attention[{shape}, {has_qk_norm}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, LOADS_IN_FLIGHT](
                {qkv_and_caches},
                {rope},
                {gains}, {out},
                pages.unsafe_bitcast[Float32](), row0, row1, {max_tokens}, tj,
                {scalars}, tid,
            )
            "#
        );
    });
}

/// Emits both phases of split Tasks: the loop over parts, then the loop over merges.
pub fn emit_split_loops(w: &mut SourceWriter, family: &LoweredFamily, a: &AttentionTask) {
    let CallArgs {
        shape,
        has_qk_norm,
        qkv_and_caches,
        rope,
        gains,
        out,
        scalars,
    } = CallArgs::new(family, a);
    let max_tokens = max_tokens(family.plan, a);
    let split = family.split;
    let grid_m = mojo::bound(&a.grid_m);
    let grid_n = a.config.num_kv_heads;
    let partials = address_pointer(DType::F32, family.part_counter_entry() - 1);
    let counters = address_pointer(DType::UI32, family.part_counter_entry());
    emit!(
        w,
        r#"
        # Split-KV decode attention: base=[{grid_m}, {grid_n}], split_kv={split}
        var base_tasks = {grid_m} * {grid_n}
        var task = sm_id
        while task < base_tasks * {split}:
            var tile_idx = task % base_tasks
            var split_idx = task // base_tasks
            var ti = tile_idx // {grid_n}
            var tj = tile_idx % {grid_n}
        "#
    );
    w.indented(|w| {
        emit_cta_waits(w, family);
        emit!(
            w,
            r#"
            decode_attention_split[{shape}, {has_qk_norm}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, LOADS_IN_FLIGHT, {split}](
                {qkv_and_caches},
                {rope},
                {gains}, {partials},
                pages.unsafe_bitcast[Float32](), ti, {max_tokens}, tj, tile_idx, split_idx,
                {scalars}, tid,
            )
            if tid == 0:
                event_signal_release({counters}, tile_idx)
            task += num_sms
            "#
        );
    });
    emit!(
        w,
        r#"
        var mtask = sm_id
        while mtask < base_tasks:
            var ti = mtask // {grid_n}
            var tj = mtask % {grid_n}
            if tid == 0:
                event_wait_acquire({counters}, mtask, UInt32({split}))
            barrier()
            decode_attention_merge[{shape}, STRUCTURED_FIRST_WARP, {split}](
                {partials}, {out}, ti, tj, mtask, tid,
            )
        "#
    );
    w.indented(|w| {
        emit_cta_signals(w, family);
        emit!(w, "mtask += num_sms");
    });
}
