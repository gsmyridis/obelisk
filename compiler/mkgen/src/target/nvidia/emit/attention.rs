//! Decode attention families, whole or split over several SMs (Split-KV).
//!
//! The grid is `[batch rows, KV heads]`. A split Task divides the cached tokens among its parts.
//! Each part writes, for every query head of the group, its peak score, its total weight and
//! its weighted sum of values; the merge combines them into one softmax.

use common::{DType, Dim};

use super::{
    bool_literal,
    events::{emit_cta_signals, emit_cta_waits, emit_part_signal, emit_parts_wait},
    family::{Address, LoweredFamily, address_pointer},
    recording,
    structured::emit_task_loop,
};
use crate::{
    mojo,
    plan::{AttentionTask, BufferId, MegakernelPlan, Split},
    source::{SourceWriter, emit},
    target::nvidia::{generation::Generation, limits::PAGE_POOL_BYTES},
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

/// The pages of SMEM through which the cached tokens of a Task go by, each with the keys and the
/// values of as many tokens as all warps process at once.
pub struct CacheRing {
    /// Where the first page starts in the pool. The softmax of every warp comes before it.
    pub offset: usize,
    /// Pages, or 0 if the threads load the caches themselves.
    pub depth: usize,
    page_bytes: usize,
}

impl CacheRing {
    /// Cached tokens that a warp takes from each page. Fewer let pages be free sooner, and more
    /// divide the work of updating the softmax. With 8, a Task of Qwen3-1.7B on a B200 took 1.15 us
    /// for each 64 tokens, twice as long as reading them. With 16 it keeps up with the memory.
    pub const WINDOW: usize = 16;

    /// The cached tokens that a Task has to read at most for the ring to pay off. On a B200, with
    /// 16 rows of Qwen3-1.7B, a step with a ring is 1% slower at 300 tokens, 6% faster at 1088
    /// and 18% faster at 3500. The ring starts with a trip to memory that threads hide behind the
    /// Event wait. A cache is half full on average, so the limit is twice where the two are equal.
    const MIN_TOKENS: i64 = 1025;

    /// As many pages as the pool holds, for Tasks that `warps` warps compute. No pages if the
    /// Tasks read few tokens.
    pub fn of(
        generation: &dyn Generation,
        plan: &MegakernelPlan,
        a: &AttentionTask,
        split: Option<&Split>,
        warps: usize,
    ) -> Self {
        let caches = plan.buffer(a.inputs.k_cache);
        let head_dim = a.config.head_dim as usize;
        let group = (a.config.num_heads / a.config.num_kv_heads) as usize;
        // For each warp and query head: peak, total, two alignment floats, and weighted sum.
        let state_bytes = warps * group * (head_dim + 4) * size_of::<f32>();
        let offset = state_bytes.next_multiple_of(1024);
        let page_bytes = 2 * warps * Self::WINDOW * head_dim * caches.dtype.size_bytes();
        let depth = PAGE_POOL_BYTES.saturating_sub(offset) / page_bytes;
        // With one page, loads and arithmetic would take turns.
        let reads_many = match caches.shape[caches.shape.len() - 2] {
            Dim::Static(tokens) => {
                tokens >= Self::MIN_TOKENS * split.map_or(1, |split| split.num_parts)
            }
            Dim::Symbolic(_) => true,
        };
        let depth = if generation.streams_caches() && reads_many && depth >= 2 {
            depth
        } else {
            0
        };
        Self {
            offset,
            depth,
            page_bytes,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.depth * self.page_bytes
    }
}

/// The caches that TMA reads, in the order of their descriptors.
pub fn described_buffers(a: &AttentionTask) -> [BufferId; 2] {
    [a.inputs.k_cache, a.inputs.v_cache]
}

/// Emits `k<id>_describe`, for the descriptors of both caches.
pub fn emit_describe_fn(w: &mut SourceWriter, family: &LoweredFamily, a: &AttentionTask) {
    let id = family.id;
    let caches = family.plan.buffer(a.inputs.k_cache);
    let dtype = mojo::dtype(caches.dtype);
    let rows = match &caches.shape[..caches.shape.len() - 1] {
        [rows, tokens] => format!("{} * {}", mojo::dim(rows), mojo::dim(tokens)),
        dims => mojo::dim(&dims[0]),
    };
    let head_dim = a.config.head_dim;
    let columns = a.config.num_kv_heads * head_dim;
    emit!(
        w,
        r#"
        @no_inline
        def k{id}_describe(mut errors: DeferredError, ctx: DeviceContext, descs: MutPointer[TMADescriptor, MutAnyOrigin], k_cache: DeviceBuffer[{dtype}], v_cache: DeviceBuffer[{dtype}]{syms}):
            try:
                descs[unsafe_offset=0] = describe_cache[STRUCTURED_WARPS * {window}, {head_dim}](ctx, TileTensor(k_cache, row_major({rows}, {columns})))
                descs[unsafe_offset=1] = describe_cache[STRUCTURED_WARPS * {window}, {head_dim}](ctx, TileTensor(v_cache, row_major({rows}, {columns})))
            except e:
                errors.record(e^)
        "#,
        syms = mojo::sym_params(&family.plan.sym_dims),
        window = CacheRing::WINDOW,
    );
}

/// The number of pages and the window, as parameters of the kernels.
fn ring_params(family: &LoweredFamily) -> String {
    match family.cache_ring {
        0 => "LOADS_IN_FLIGHT, 0".to_string(),
        depth => format!("{}, {depth}", CacheRing::WINDOW),
    }
}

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
    let ring = ring_params(family);
    let grid_n = a.config.num_kv_heads;
    emit_task_loop(w, family, &a.grid_m, grid_n, a.tile_m, false, |w| {
        emit_wait_fn(w, family);
        emit!(
            w,
            r#"
            decode_attention[{shape}, {has_qk_norm}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, {ring}](
                {qkv_and_caches},
                {rope},
                {gains}, {out},
                descs.unsafe_offset(desc_at), mbars,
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
    let ring = ring_params(family);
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
            decode_attention_split[{shape}, {has_qk_norm}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, {ring}, {split}](
                {qkv_and_caches},
                {rope},
                {gains}, {partials},
                descs.unsafe_offset(desc_at), mbars,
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
