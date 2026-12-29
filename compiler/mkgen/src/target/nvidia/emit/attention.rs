//! Decode attention families, whole or split over several SMs (Split-KV).
//!
//! The grid is `[batch rows, KV heads]`. A split Task divides the cached tokens among its parts.
//! Each part writes, for every query head of the group, its peak score, its total weight and
//! its weighted sum of values; the merge combines them into one softmax.

use common::{AttentionConfig, DType, Dim, OptionalInputs};

use super::{
    bool_literal,
    events::emit_cta_waits,
    family::{Address, LoweredFamily},
    structured::{emit_split_task_loops, emit_task_loop},
};
use crate::{
    mojo,
    plan::{AttentionTask, BufferId, MegakernelPlan, Split},
    source::{SourceWriter, emit},
    target::nvidia::{
        generation::Generation,
        limits::{PAGE_POOL_BYTES, THREADS_PER_WARP, WARPS_PER_WG},
    },
};

/// The addresses of a family before its Events. Split Tasks add their partial results.
pub fn addresses(a: &AttentionTask, split: Option<&Split>) -> Vec<Address> {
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

/// The pages of SMEM through which the cached tokens of a Task go by, each with the keys and the
/// values of as many tokens as all warps process at once.
#[derive(Debug, Clone, Copy)]
pub struct CacheRing {
    /// Where the first page starts in the pool. The softmax of every warp comes before it.
    pub offset: usize,
    /// Pages, or 0 if the threads load the caches themselves.
    pub depth: usize,
    /// Whether tensor cores multiply the pages. Otherwise the threads do.
    pub on_tensor_cores: bool,
    page_bytes: usize,
}

impl CacheRing {
    pub const NONE: Self = Self {
        offset: 0,
        depth: 0,
        on_tensor_cores: false,
        page_bytes: 0,
    };

    /// Cached tokens that a warp takes from each page. Fewer let pages be free sooner, and more
    /// divide the work of updating the softmax. With 8, a Task of Qwen3-1.7B on a B200 took 1.15 us
    /// for each 64 tokens, twice as long as reading them. With 16 it keeps up with the memory.
    pub const WINDOW: usize = 16;

    /// The cached tokens that a Task has to read at most for the ring to pay off. On a B200, with
    /// 16 rows of Qwen3-1.7B, a step with a ring is 1% slower at 300 tokens, 6% faster at 1088
    /// and 18% faster at 3500. The ring starts with a trip to memory that threads hide behind the
    /// Event wait. A cache is half full on average, so the limit is twice where the two are equal.
    const MIN_TOKENS: i64 = 1025;

    /// The same for tensor cores. Threads of an H100 took 60 ns for each token of GPT-OSS 20B, which TMA
    /// brings in 10, so the ring should make up for its start after some 50 tokens. Below this limit
    /// that is a small part of a step either way. Not measured.
    const MIN_TOKENS_ON_TENSOR_CORES: i64 = 512;

    /// The most pages for tensor cores: 96 KB on their way, while one is in use. In the time that a load
    /// takes, about 40 KB arrive. Not tuned.
    const MAX_DEPTH_ON_TENSOR_CORES: usize = 4;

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
        let state_floats = warps * group * (head_dim + 4);
        let on_tensor_cores = generation.attends_on_tensor_cores()
            && caches.dtype == DType::BF16
            && fits_tensor_cores(a.config, warps);
        let floats = if on_tensor_cores {
            floats_on_tensor_cores(group, warps)
        } else {
            state_floats
        };
        let offset = (floats * size_of::<f32>()).next_multiple_of(1024);
        let page_bytes = 2 * warps * Self::WINDOW * head_dim * caches.dtype.size_bytes();
        let depth = PAGE_POOL_BYTES.saturating_sub(offset) / page_bytes;
        // With one page, loads and arithmetic would take turns.
        let cached = match caches.shape[caches.shape.len() - 2] {
            Dim::Static(tokens) => Some(tokens),
            Dim::Symbolic(_) => None,
        };
        let read = [cached, a.config.sliding_window];
        let (min_tokens, max_depth) = if on_tensor_cores {
            (
                Self::MIN_TOKENS_ON_TENSOR_CORES,
                Self::MAX_DEPTH_ON_TENSOR_CORES,
            )
        } else {
            (Self::MIN_TOKENS, usize::MAX)
        };
        let min_tokens = min_tokens * split.map_or(1, |split| split.num_parts);
        let reads_many = read.iter().flatten().all(|&tokens| tokens >= min_tokens);
        let streams = on_tensor_cores || generation.streams_caches();
        if streams && reads_many && depth >= 2 {
            Self {
                offset,
                depth: depth.min(max_depth),
                on_tensor_cores,
                page_bytes,
            }
        } else {
            Self {
                offset: (state_floats * size_of::<f32>()).next_multiple_of(1024),
                ..Self::NONE
            }
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.depth * self.page_bytes
    }
}

/// Whether the heads have the shape that `CacheProducts` of the runtime computes: 64 elements, which TMA
/// brings as rows of 128 bytes, and enough query heads per KV head for the 8 columns that WGMMA
/// computes at least. With fewer, threads have less to multiply for each token that they load.
fn fits_tensor_cores(config: AttentionConfig, warps: usize) -> bool {
    config.head_dim == 64
        && matches!(config.group_size(), 8 | 16)
        && warps.is_multiple_of(WARPS_PER_WG as usize)
}

/// What tensor cores need in SMEM besides the ring, in floats, for `group` query heads per KV head:
/// `attention_floats_on_tensor_cores` of the runtime, which the emitted kernel compares.
fn floats_on_tensor_cores(group: usize, warps: usize) -> usize {
    let warpgroups = warps / WARPS_PER_WG as usize;
    let states = (1 + warpgroups) * group * (64 + 4);
    let queries = 64 * group / 2;
    let weights = warpgroups * 3 * 64 * group / 2;
    states.next_multiple_of(256) + queries + weights + warps * group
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
                descs[unsafe_offset=0] = describe_cache[STRUCTURED_WARPS * {window}, {head_dim}, {on_tensor_cores}](ctx, TileTensor(k_cache, row_major({rows}, {columns})))
                descs[unsafe_offset=1] = describe_cache[STRUCTURED_WARPS * {window}, {head_dim}, {on_tensor_cores}](ctx, TileTensor(v_cache, row_major({rows}, {columns})))
            except e:
                errors.record(e^)
        "#,
        syms = mojo::sym_params(&family.plan.sym_dims),
        window = CacheRing::WINDOW,
        on_tensor_cores = bool_literal(family.cache_ring.on_tensor_cores),
    );
}

/// The most registers of a thread for what attention keeps per query head: `regs_per_head` in
/// [`window_params`], and one product for every token that is multiplied at once.
///
/// Found by assembling whole models for both generations. Qwen3-8B needs 108 on Blackwell, and
/// its attention does not spill. GPT-OSS 20B would need 120 for 8 tokens at once, and then its megakernel or its
/// attention kernels spill, on both. Nothing between the two was tried.
const MAX_HEAD_REGS: usize = 108;

/// The window, how many of its tokens are multiplied at once, the number of pages and whether tensor cores
/// multiply them, as parameters of the kernels.
fn window_params(family: &LoweredFamily, a: &AttentionTask) -> String {
    let ring = family.cache_ring;
    let window = match ring.depth {
        0 => "LOADS_IN_FLIGHT".to_string(),
        _ => CacheRing::WINDOW.to_string(),
    };
    let elems = a.config.head_dim as usize / THREADS_PER_WARP as usize;
    // Its query and its weighted sum, and the peak, the total and the current score of its softmax.
    let regs_per_head = 2 * elems + 3;
    let most = (MAX_HEAD_REGS / a.config.group_size() as usize).saturating_sub(regs_per_head);
    // The runtime needs a power of two.
    let most = 1 << most.max(1).ilog2();
    let on_tensor_cores = bool_literal(ring.on_tensor_cores);
    format!(
        "{window}, min({window}, {most}), {}, {on_tensor_cores}",
        ring.depth
    )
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

/// Emits a call of `kernel`, which computes a Task or a part of one.
///
/// `parts` follows the parameters that both have, `out` is what the kernel writes, and `rows` and
/// `slice` are its arguments before and after the length of the caches and the KV head.
fn emit_call(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    a: &AttentionTask,
    [kernel, parts]: [&str; 2],
    out: &str,
    [rows, slice]: [&str; 2],
) {
    let (i, config) = (&a.inputs, a.config);
    let pointers = |buffers: &[BufferId]| {
        let each = buffers.iter().map(|&buffer| family.pointer(buffer));
        each.collect::<Vec<_>>().join(", ")
    };
    // The kernel never reads an input that is not there, so any address will do.
    let (q_gain, k_gain) = i.qk_norm.unwrap_or((i.qkv, i.qkv));
    let sinks = i.sinks.unwrap_or(i.qkv);
    if family.cache_ring.on_tensor_cores {
        emit!(
            w,
            "comptime assert attention_floats_on_tensor_cores[{group}, STRUCTURED_WARPS]() * 4 <= {offset}",
            group = config.group_size(),
            offset = family.cache_ring.offset,
        );
    }
    emit!(
        w,
        r#"
        {kernel}[{shape}, {has_qk_norm}, {has_sinks}, {sliding_window}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, {ring}{parts}](
            {qkv_and_caches},
            {rope},
            {optional}, {out},
            descs.unsafe_offset(desc_at), mbars,
            pages.unsafe_bitcast[Float32](), {rows}, {max_tokens}, tj{slice},
            Float32({scale:e}), Float32({eps:e}), tid, wait_for_input,
        )
        "#,
        shape = shape_params(family, a),
        has_qk_norm = bool_literal(i.qk_norm.is_some()),
        has_sinks = bool_literal(i.sinks.is_some()),
        sliding_window = sliding_window(config),
        ring = window_params(family, a),
        qkv_and_caches = pointers(&[i.qkv, i.k_cache, i.v_cache]),
        rope = pointers(&[i.cos, i.sin, i.pos]),
        optional = pointers(&[q_gain, k_gain, sinks]),
        max_tokens = max_tokens(family.plan, a),
        scale = config.scale,
        eps = config.rms_norm_eps,
    );
}

/// The dtype and the number and size of the heads, which are the first parameters of every kernel.
fn shape_params(family: &LoweredFamily, a: &AttentionTask) -> String {
    let config = a.config;
    format!(
        "{}, {}, {}, {}",
        mojo::dtype(family.plan.buffer(a.inputs.qkv).dtype),
        config.num_heads,
        config.num_kv_heads,
        config.head_dim
    )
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
    let out = family.pointer(a.out);
    emit_task_loop(w, family, a.tile_m, false, |w| {
        emit_wait_fn(w, family);
        let kernel = ["decode_attention", ""];
        emit_call(w, family, a, kernel, &out, ["row0, row1", ""]);
    });
}

/// Emits both phases of split Tasks: the loop over parts, then the loop over merges.
pub fn emit_split_loops(w: &mut SourceWriter, family: &LoweredFamily, a: &AttentionTask) {
    let split = family.split;
    let [grid_m, grid_n] = family.task.grid.each_ref().map(mojo::bound);
    let [partials] = &family.partial_pointers()[..] else {
        unreachable!("the parts of an attention share one buffer");
    };
    let header = format!("Split-KV decode attention: base=[{grid_m}, {grid_n}], split_kv={split}");
    emit_split_task_loops(
        w,
        family,
        &header,
        |w| {
            emit_wait_fn(w, family);
            let kernel = ["decode_attention_split", &format!(", {split}")];
            let slice = ", tile_idx, split_idx";
            emit_call(w, family, a, kernel, partials, ["ti", slice]);
        },
        |w| {
            emit!(
                w,
                r#"
                decode_attention_merge[{shape}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, {split}](
                    {partials}, {out}, pages.unsafe_bitcast[Float32](), ti, tj, mtask, tid,
                )
                "#,
                shape = shape_params(family, a),
                out = family.pointer(a.out),
            );
        },
    );
}
