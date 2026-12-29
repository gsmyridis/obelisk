//! Decode attention families, whole or split over several SMs (Split-KV).
//!
//! The grid is `[batch rows, KV heads]`. A split Task divides the cached tokens among its parts.
//! Each part writes, for every query head of the group, its peak score, its total weight and
//! its weighted sum of values; the merge combines them into one softmax.

use common::{AttentionConfig, DType, Dim, OptionalInputs};

use super::{
    bool_literal,
    events::emit_cta_waits,
    family::{Address, LoweredFamily, address_pointer},
    structured::{emit_split_task_loops, emit_task_loop},
};
use crate::{
    mojo,
    plan::{AttentionTask, BufferId, MegakernelPlan, Split},
    source::{SourceWriter, emit},
    target::nvidia::{
        generation::Generation,
        limits::{PAGE_POOL_BYTES, THREADS_PER_WARP},
    },
};

/// The addresses of a family before its Events. Split Tasks add their partial results.
pub fn addresses(a: &AttentionTask, split: Option<&Split>) -> Vec<Address> {
    // `OUT_ENTRY` and `CallArgs` rely on this order.
    let i = &a.inputs;
    let optional = OptionalInputs {
        qk_norm: i.qk_norm,
        sinks: i.sinks,
    };
    let partials = split.into_iter().flat_map(|split| &split.partials);
    [i.qkv, i.k_cache, i.v_cache, i.cos, i.sin, i.pos, a.out]
        .into_iter()
        .chain(optional.iter())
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
        let cached = match caches.shape[caches.shape.len() - 2] {
            Dim::Static(tokens) => Some(tokens),
            Dim::Symbolic(_) => None,
        };
        let read = [cached, a.config.sliding_window];
        let min_tokens = Self::MIN_TOKENS * split.map_or(1, |split| split.num_parts);
        let reads_many = read.iter().flatten().all(|&tokens| tokens >= min_tokens);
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

/// The most registers of a thread for what attention keeps per query head: `regs_per_head` in
/// [`window_params`], and one product for every token that is multiplied at once.
///
/// Found by assembling whole models for both generations. Qwen3-8B needs 108 on Blackwell, and
/// its attention does not spill. GPT-OSS 20B would need 120 for 8 tokens at once, and then its megakernel or its
/// attention kernels spill, on both. Nothing between the two was tried.
const MAX_HEAD_REGS: usize = 108;

/// The window, how many of its tokens are multiplied at once and the number of pages, as parameters of
/// the kernels.
fn window_params(family: &LoweredFamily, a: &AttentionTask) -> String {
    let window = match family.cache_ring {
        0 => "LOADS_IN_FLIGHT".to_string(),
        _ => CacheRing::WINDOW.to_string(),
    };
    let elems = a.config.head_dim as usize / THREADS_PER_WARP as usize;
    // Its query and its weighted sum, and the peak, the total and the current score of its softmax.
    let regs_per_head = 2 * elems + 3;
    let most = (MAX_HEAD_REGS / a.config.group_size() as usize).saturating_sub(regs_per_head);
    // The runtime needs a power of two.
    let most = 1 << most.max(1).ilog2();
    format!("{window}, min({window}, {most}), {}", family.cache_ring)
}

/// The most tokens that the KV caches hold. A cache is `[rows, tokens, ..]`, or `[tokens, ..]`
/// for a single row.
pub fn max_tokens(plan: &MegakernelPlan, a: &AttentionTask) -> String {
    let shape = &plan.buffer(a.inputs.k_cache).shape;
    mojo::dim(&shape[shape.len() - 2])
}

/// The sliding window as an argument of the runtime, where 0 means that there is none.
pub fn sliding_window(config: AttentionConfig) -> i64 {
    config.sliding_window.unwrap_or(0)
}

/// Mojo source of the arguments that whole and split Tasks have in common.
struct CallArgs {
    /// The dtype and the number and size of the heads, which are the first parameters.
    shape: String,
    has_qk_norm: &'static str,
    has_sinks: &'static str,
    sliding_window: i64,
    /// Pointers to the projections and to both caches.
    qkv_and_caches: String,
    /// Pointers to the rotary factors and to the positions.
    rope: String,
    /// Pointers to the gains of the query and key norms, and to the sinks.
    optional: String,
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
        // The kernel never reads an input that is not there, so any address will do.
        let has_qk_norm = a.inputs.qk_norm.is_some();
        let (q_gain, k_gain) = if has_qk_norm { (7, 8) } else { (0, 0) };
        let has_sinks = a.inputs.sinks.is_some();
        let sinks = match (has_sinks, has_qk_norm) {
            (false, _) => 0,
            (true, false) => 7,
            (true, true) => 9,
        };
        Self {
            shape: format!(
                "{}, {}, {}, {}",
                mojo::dtype(dtype),
                config.num_heads,
                config.num_kv_heads,
                config.head_dim
            ),
            has_qk_norm: bool_literal(has_qk_norm),
            has_sinks: bool_literal(has_sinks),
            sliding_window: sliding_window(config),
            qkv_and_caches: pointers(&[(dtype, 0), (dtype, 1), (dtype, 2)]),
            rope: pointers(&[(DType::F32, 3), (DType::F32, 4), (DType::SI32, 5)]),
            optional: pointers(&[(dtype, q_gain), (dtype, k_gain), (dtype, sinks)]),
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
        has_sinks,
        sliding_window,
        qkv_and_caches,
        rope,
        optional,
        out,
        scalars,
    } = CallArgs::new(family, a);
    let max_tokens = max_tokens(family.plan, a);
    let ring = window_params(family, a);
    let grid_n = a.config.num_kv_heads;
    emit_task_loop(w, family, &a.grid_m, grid_n, a.tile_m, false, |w| {
        emit_wait_fn(w, family);
        emit!(
            w,
            r#"
            decode_attention[{shape}, {has_qk_norm}, {has_sinks}, {sliding_window}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, {ring}](
                {qkv_and_caches},
                {rope},
                {optional}, {out},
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
        has_sinks,
        sliding_window,
        qkv_and_caches,
        rope,
        optional,
        out,
        scalars,
    } = CallArgs::new(family, a);
    let max_tokens = max_tokens(family.plan, a);
    let ring = window_params(family, a);
    let split = family.split;
    let grid = (&a.grid_m, a.config.num_kv_heads);
    let partials = address_pointer(DType::F32, family.part_counter_entry() - 1);
    let header = format!(
        "Split-KV decode attention: base=[{}, {}], split_kv={split}",
        mojo::bound(grid.0),
        grid.1
    );
    emit_split_task_loops(
        w,
        family,
        &header,
        grid,
        |w| {
            emit_wait_fn(w, family);
            emit!(
                w,
                r#"
                decode_attention_split[{shape}, {has_qk_norm}, {has_sinks}, {sliding_window}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, {ring}, {split}](
                    {qkv_and_caches},
                    {rope},
                    {optional}, {partials},
                    descs.unsafe_offset(desc_at), mbars,
                    pages.unsafe_bitcast[Float32](), ti, {max_tokens}, tj, tile_idx, split_idx,
                    {scalars}, tid, wait_for_input,
                )
                "#
            );
        },
        |w| {
            emit!(
                w,
                r#"
                decode_attention_merge[{shape}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, {split}](
                    {partials}, {out}, pages.unsafe_bitcast[Float32](), ti, tj, mtask, tid,
                )
                "#
            );
        },
    );
}
