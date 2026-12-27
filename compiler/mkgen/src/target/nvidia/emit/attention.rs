//! Decode attention families, whole or split over several SMs (Split-KV).
//!
//! The grid is `[batch rows, KV heads]`. A split Task divides the cached tokens among its parts.
//! Each part writes, for every query head of the group, its peak score, its total weight and
//! its weighted sum of values; the merge combines them into one softmax.

use common::DType;

use super::{
    bool_literal,
    events::{emit_cta_signals, emit_cta_waits, emit_part_signal, emit_parts_wait},
    family::{Address, LoweredFamily, address_pointer},
    recording,
    structured::emit_task_loop,
};
use crate::{
    mojo,
    plan::{AttentionTask, MegakernelPlan, Split},
    source::{SourceWriter, emit},
};

/// The addresses of a family before its Events. Split Tasks add their partial results.
pub fn addresses(a: &AttentionTask, split: Option<&Split>) -> Vec<Address> {
    // `OUT_ENTRY` and `CallArgs` rely on this order.
    let i = &a.inputs;
    let gains = i.qk_norm.into_iter().flat_map(|(q, k)| [q, k]);
    let partials = split.into_iter().flat_map(|split| &split.partials);
    [i.qkv, i.k_cache, i.v_cache, i.cos, i.sin, i.pos, a.out]
        .into_iter()
        .chain(gains)
        .chain(partials.copied())
        .map(Address::Buffer)
        .collect()
}

const OUT_ENTRY: usize = 6;

/// The most tokens that the KV caches hold. A cache is `[rows, tokens, ..]`, or `[tokens, ..]`
/// for a single row.
pub fn max_tokens(plan: &MegakernelPlan, a: &AttentionTask) -> String {
    let shape = &plan.buffer(a.inputs.k_cache).shape;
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
        let dtype = family.plan.buffer(a.inputs.qkv).dtype;
        let pointers = |addresses: &[(DType, usize)]| {
            let each = addresses
                .iter()
                .map(|&(dtype, i)| address_pointer(dtype, i));
            each.collect::<Vec<_>>().join(", ")
        };
        // Without QK-norm the kernel never reads the gains, so any address will do.
        let (q_gain, k_gain) = if a.inputs.qk_norm.is_some() {
            (7, 8)
        } else {
            (0, 0)
        };
        Self {
            shape: format!(
                "{}, {}, {}, {}",
                mojo::dtype(dtype),
                config.num_heads,
                config.num_kv_heads,
                config.head_dim
            ),
            has_qk_norm: bool_literal(a.inputs.qk_norm.is_some()),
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

/// Emits `wait_for_input`, which the kernel calls once it has started its loads of cached tokens.
/// `check_plan` has made sure that they do not depend on the Events.
fn emit_wait_fn(w: &mut SourceWriter, family: &LoweredFamily) {
    w.block("def wait_for_input() {imm}:", |w| {
        emit_cta_waits(w, family);
        emit!(w, "pass");
    });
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
    emit_task_loop(w, family, &a.grid_m, grid_n, a.tile_m, false, |w| {
        emit_wait_fn(w, family);
        emit!(
            w,
            r#"
            decode_attention[{shape}, {has_qk_norm}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, LOADS_IN_FLIGHT](
                {qkv_and_caches},
                {rope},
                {gains}, {out},
                pages.unsafe_bitcast[Float32](), row0, row1, {max_tokens}, tj,
                {scalars}, tid, wait_for_input,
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
    emit!(
        w,
        r#"
        # Split-KV decode attention: base=[{grid_m}, {grid_n}], split_kv={split}
        var base_tasks = {grid_m} * {grid_n}
        var task = sm_id
        while task < base_tasks * {split}:
            var tile_idx = Int(UInt(task) % UInt(base_tasks))
            var split_idx = Int(UInt(task) // UInt(base_tasks))
            var ti = Int(UInt(tile_idx) // UInt({grid_n}))
            var tj = Int(UInt(tile_idx) % UInt({grid_n}))
        "#
    );
    w.indented(|w| {
        recording::emit_start_task(w, family, "task");
        emit_wait_fn(w, family);
        emit!(
            w,
            r#"
            decode_attention_split[{shape}, {has_qk_norm}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, LOADS_IN_FLIGHT, {split}](
                {qkv_and_caches},
                {rope},
                {gains}, {partials},
                pages.unsafe_bitcast[Float32](), ti, {max_tokens}, tj, tile_idx, split_idx,
                {scalars}, tid, wait_for_input,
            )
            "#
        );
        emit_part_signal(w, family);
        recording::emit_end_task(w, family);
        emit!(w, "task += num_sms");
    });
    emit!(w, "var mtask = sm_id");
    emit!(
        w,
        r#"
        while mtask < base_tasks:
            var ti = Int(UInt(mtask) // UInt({grid_n}))
            var tj = Int(UInt(mtask) % UInt({grid_n}))
        "#
    );
    w.indented(|w| {
        recording::emit_start_merge(w, family);
        emit_parts_wait(w, family);
        emit!(
            w,
            r#"
            decode_attention_merge[{shape}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, {split}](
                {partials}, {out}, pages.unsafe_bitcast[Float32](), ti, tj, mtask, tid,
            )
            "#
        );
        emit_cta_signals(w, family);
        recording::emit_end_task(w, family);
        emit!(w, "mtask += num_sms");
    });
}
