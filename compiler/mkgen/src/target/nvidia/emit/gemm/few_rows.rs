//! A GEMM Task with fewer rows than tensor cores compute at once.
//!
//! A Task can be as narrow as it takes to give every SM one, because it computes in one of two
//! ways that need no wide tiles ([`Generation::swaps_few_rows`] chooses):
//!
//! - The consumer multiplies in plain arithmetic, with the steps of a page divided among its threads.
//! - Tensor cores multiply `rhsᵀ · lhsᵀ`. The columns of the tile are then the rows of the product, and
//!   its few rows are the columns, of which tensor cores accept as few as 16.
//!
//! What the Task needs before it can multiply is small: the left operand, which stays in SMEM until
//! the end. The right operands are weights, which no Task writes, so the loader fills their rings
//! before it waits for the Events:
//!
//! ```text
//! @loader     b[0..depth] ──▶ wait for Events ──▶ all of a ──▶ b[depth..]
//! @consumer, or tensor cores                         multiply ─▶ shares, products ─┐
//! all threads                                                             barrier ┴▶ epilogue
//! ```
//!
//! If each row has a right operand of its own, such as the weights of an expert, the loader first has
//! to know which. It then waits for that alone before it fills the rings, because the left operand
//! may take longer to be ready.
//!
//! If the products multiply a function of the left operand ([`LhsMap`](crate::plan::LhsMap)), such as
//! one that applies the gains of a norm, the consumer first replaces the elements in SMEM by it. That
//! is once per element, and not again for every vector of columns that a thread sums.
//!
//! `obelisk/mojo/runtime/nvidia/few_rows.mojo` does the arithmetic. The epilogue uses plain loads
//! and stores: a tile of a few hundred elements is not worth a descriptor.

use std::collections::HashSet;

use dialect_mkt::BoundExpr;

use super::{
    super::{
        events::{emit_cta_signals, emit_if_events, emit_task_waits_if},
        family::{Address, LoweredFamily},
        recording::{self, PAGE_WAITS},
    },
    channels::{self, ChannelUse, PlacedChannel, page_stride, side_element, streamed},
    stream::emit_prefetches,
};
use crate::{
    CodegenErr, mojo,
    plan::{BufferId, GemmTask, RhsFormat, TileInput},
    source::{SourceWriter, emit},
    target::nvidia::{
        generation::Generation,
        limits::{
            MAX_SMEM_BYTES, MBARRIER_BYTES, MIN_MMA_ROWS, PAGE_POOL_BYTES, SWIZZLE_SPAN,
            THREADS_PER_WG, TMA_MAX_BOX, WARPS_PER_WG,
        },
    },
};

/// The most rows: the columns of one swapped product.
const MAX_ROWS: i64 = 16;

/// Columns of one vector, `SUM_COLUMNS` in the runtime.
const SUM_COLUMNS: i64 = 4;

/// The most pages of a ring.
///
/// More pages keep more bytes on their way, but too many made decode steps slower on an H100, by
/// up to 7%. With at most 4, 5, 6, 8 and 16 pages, Qwen3-1.7B took 1717, 1703, 1698, 1707 and
/// 1789 us at batch 1, and 1875, 1858, 1860, 1896 and 1987 us at batch 4. For Llama 3.2 1B the
/// order was the same, with less than 1% between 5 and 8. The reason is not known. It is not the size
/// of the pool: 8 pages in a pool as large as for 16 were as fast as in their own.
const MAX_DEPTH: usize = 6;

/// What multiplies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FewRowProducts {
    /// The threads of the consumer.
    Plain,
    /// Tensor cores, with the operands swapped.
    Swapped,
}

impl FewRowProducts {
    /// How `t` is computed, or `None` if it has enough rows for tensor cores.
    pub fn of(generation: &dyn Generation, t: &GemmTask) -> Option<Self> {
        (t.bm < MIN_MMA_ROWS).then(|| {
            let is_plain = t.rhs == RhsFormat::Plain && t.lhs_map.is_none();
            if is_plain && generation.swaps_few_rows(t) {
                Self::Swapped
            } else {
                Self::Plain
            }
        })
    }
}

// =======================================================================
// Layout
// =======================================================================

/// What a Task keeps in the page pool: the left operand, the rings of the right operands, the
/// products (or the shares of their sums), and the row sums of each consumer warp.
pub struct SmemLayout {
    num_steps: usize,
    lhs_bytes: usize,
    depth: usize,
    products_offset: usize,
    row_sums_offset: usize,
    pub total_bytes: usize,
}

impl SmemLayout {
    /// The rings take what the rest leaves of the pool, because every page in them is loaded while
    /// the SM would otherwise only wait.
    pub fn of(products: FewRowProducts, t: &GemmTask) -> Self {
        let num_steps = num_steps(t).unwrap_or(1) as usize;
        let element = t.a.channel.dtype.size_bytes();
        let lhs_bytes = num_steps * (lhs_atom(products, t) * t.bk) as usize * element;
        let step_bytes: usize = t.b.iter().map(|b| page_stride(&b.channel)).sum();
        let products_bytes =
            t.b.len() * (num_shares(products, t) * t.bm * t.bn) as usize * size_of::<f32>();
        let row_sums_bytes =
            t.row_sums.len() * t.bm as usize * WARPS_PER_WG as usize * size_of::<f32>();
        // Swapped products also read what follows the last page, as if it had more columns.
        let read_bytes = match products {
            FewRowProducts::Swapped => (64 * t.bk) as usize * element,
            FewRowProducts::Plain => 0,
        };
        let rest_bytes = (products_bytes + row_sums_bytes).max(read_bytes);

        let depth = PAGE_POOL_BYTES.saturating_sub(lhs_bytes + rest_bytes) / step_bytes.max(1);
        let depth = depth.clamp(1, num_steps.clamp(1, MAX_DEPTH));
        let products_offset = lhs_bytes + depth * step_bytes;
        Self {
            num_steps,
            lhs_bytes,
            depth,
            products_offset,
            row_sums_offset: products_offset + products_bytes,
            total_bytes: products_offset + rest_bytes,
        }
    }
}

/// Rows that the left operand takes in SMEM, `swapped_atom` in the runtime.
fn lhs_atom(products: FewRowProducts, t: &GemmTask) -> i64 {
    match t.bm {
        rows if products == FewRowProducts::Plain => rows,
        ..=8 => 8,
        _ => 16,
    }
}

/// Threads that divide the steps of a page, as `few_row_shares` in the runtime computes it. Tensor
/// cores do not divide them.
fn num_shares(products: FewRowProducts, t: &GemmTask) -> i64 {
    if products == FewRowProducts::Swapped {
        return 1;
    }
    let vecs_per_row = (t.bn / SUM_COLUMNS).max(1) as u32;
    let shares = (THREADS_PER_WG / vecs_per_row)
        .checked_ilog2()
        .map_or(0, |log| 1 << log);
    shares.min(t.bk / steps_at_once(t.rhs))
}

/// The columns that a thread computes of a right operand with a 32-bit word per column. With vectors
/// of 3, all threads have work for a tile of 96 or 192 columns, and with 4 a quarter has none.
fn own_columns(num_shares: i64, t: &GemmTask) -> i64 {
    ((t.bn * num_shares) as u64).div_ceil(THREADS_PER_WG.into()) as i64
}

/// The steps that a thread multiplies at once, which it cannot share with another.
fn steps_at_once(rhs: RhsFormat) -> i64 {
    match rhs {
        RhsFormat::Plain => 4,
        // The codes in a word.
        RhsFormat::Mxfp4 => 8,
    }
}

fn num_steps(t: &GemmTask) -> Option<i64> {
    match t.num_steps {
        BoundExpr::Static(n) => Some(n),
        BoundExpr::CeilDiv { .. } => None,
    }
}

/// Places the left operand, of which SMEM holds all `num_steps` tiles, and then the right operands
/// in rings. The other channels have no pages.
pub fn place_channels<'a>(
    products: FewRowProducts,
    t: &'a GemmTask,
    id: usize,
    written: &HashSet<BufferId>,
) -> Vec<PlacedChannel<'a>> {
    let SmemLayout {
        lhs_bytes, depth, ..
    } = SmemLayout::of(products, t);
    let [lhs, rhs] = match products {
        FewRowProducts::Swapped => [ChannelUse::SwappedLhs, ChannelUse::SwappedRhs],
        FewRowProducts::Plain => [ChannelUse::ResidentLhs, ChannelUse::PlainRhs],
    };
    channels::place(t, id, written, [lhs, rhs], |usage, channel| {
        if usage == lhs {
            (1, lhs_bytes)
        } else if usage == rhs {
            (depth as u32, depth * page_stride(channel))
        } else {
            (0, 0)
        }
    })
}

/// The mbarriers of all pages, where the left operand counts as one page.
pub fn num_mbarriers(products: FewRowProducts, t: &GemmTask) -> u32 {
    2 * (1 + t.b.len() * SmemLayout::of(products, t).depth) as u32
}

/// The addresses that a Task uses without TMA: the side buffers, the result, what the index reads
/// read, and the factors of the left operand.
pub fn addresses(t: &GemmTask) -> Vec<Address> {
    let sides = t.side.iter().map(|side| side.load.buffer);
    let indices = t.index_reads.iter().map(|read| read.buffer);
    let factors = factors(t).iter().map(|factor| factor.load.buffer);
    let buffers = sides.chain([t.store.buffer]).chain(indices).chain(factors);
    buffers.map(Address::Buffer).collect()
}

/// The tiles that the left operand is combined with before it is multiplied.
pub fn factors(t: &GemmTask) -> &[TileInput] {
    t.lhs_map.as_ref().map_or(&[], |map| &map.factors)
}

/// Emits `index<i>` for every index read `i`, whose Events the thread must have seen.
fn emit_index_reads(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    for (i, read) in t.index_reads.iter().enumerate() {
        emit!(
            w,
            "var index{i} = Int({}[unsafe_offset={}])",
            family.pointer(read.buffer),
            mojo::index_element(read)
        );
    }
}

/// Checks the tile sizes, the sizes in SMEM, and that no Task in `written` computes a right operand
/// or a factor of the left one, since those are loaded before the wait.
pub fn check(
    products: FewRowProducts,
    task_name: &str,
    t: &GemmTask,
    written: &HashSet<BufferId>,
) -> Result<(), CodegenErr> {
    let invalid = |detail| Err(CodegenErr::invalid_mma_shape(task_name, t, detail));
    let unsupported =
        |detail: &str| CodegenErr::unsupported(format!("task `@{task_name}` {detail}"));
    if !(1..=MAX_ROWS).contains(&t.bm) {
        return invalid("BM must be a multiple of 64, or at most 16");
    }
    // TMA copies rows of a multiple of 16 bytes.
    if t.bn <= 0 || t.bn % 16 != 0 || t.bn > TMA_MAX_BOX {
        return invalid("with few rows, BN must be a multiple of 16 up to 256");
    }
    if !(t.bk as u64).is_power_of_two() || t.bk > TMA_MAX_BOX || t.bk < 64 {
        return invalid(
            "with few rows, BK must be 64, 128 or 256, whole panels of the left operand",
        );
    }
    if t.rhs == RhsFormat::Mxfp4 && t.bk != 128 {
        return invalid("4-bit weights are streamed in groups of 128 steps");
    }
    if t.consumer.warps != WARPS_PER_WG {
        return Err(unsupported("has few rows, which one warpgroup multiplies"));
    }
    if num_steps(t).is_none() || t.storer.is_none() || !t.step_waits.is_empty() {
        return Err(unsupported(
            "has few rows, so it must have static stream steps, wait once and not be split",
        ));
    }
    let loaded_early = t.b.iter().chain(factors(t));
    if loaded_early
        .into_iter()
        .any(|input| written.contains(&input.load.buffer))
    {
        return Err(unsupported(
            "has few rows and a right operand, or a factor of the left one, that another task writes; those are loaded before the wait",
        ));
    }
    let needed_bytes = SmemLayout::of(products, t).total_bytes
        + num_mbarriers(products, t) as usize * MBARRIER_BYTES
        + SWIZZLE_SPAN;
    if needed_bytes > MAX_SMEM_BYTES {
        return Err(CodegenErr::SmemBudgetExceeded {
            task: task_name.to_string(),
            needed_bytes,
            max_bytes: MAX_SMEM_BYTES,
        });
    }
    Ok(())
}

// =======================================================================
// Templates
// =======================================================================

pub fn emit_constants(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    products: FewRowProducts,
) {
    let id = family.id;
    let layout = SmemLayout::of(products, t);
    emit!(
        w,
        r#"
        comptime K{id}_NUM_STEPS = {num_steps}
        comptime K{id}_SUMS_T = FewRowSums[K{id}_BM, K{id}_BN, K{id}_BK, {products}{steps_at_once}]
        comptime K{id}_VECS_PER_ROW = K{id}_BN // SUM_COLUMNS
        # Vectors of the result that one consumer thread computes.
        comptime K{id}_VECS_PER_THREAD = ceildiv(K{id}_BM * K{id}_VECS_PER_ROW, K{id}_CONSUMER_THREADS)
        "#,
        num_steps = layout.num_steps,
        products = t.b.len(),
        steps_at_once = match t.rhs {
            RhsFormat::Plain => String::new(),
            rhs => format!(
                ", steps_at_once={}, own_columns={}",
                steps_at_once(rhs),
                own_columns(num_shares(products, t), t)
            ),
        },
    );
}

/// Emits the loop over this SM's Tasks. The threads meet after each Task, which costs nothing if
/// the tiles are narrow enough for every SM to have at most one.
pub fn emit_loop(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    products: FewRowProducts,
) {
    let id = family.id;
    let [grid_m, grid_n] = family.task.grid.each_ref().map(mojo::bound);
    emit!(
        w,
        r#"
        # Few rows: grid=[{grid_m}, {grid_n}], products={num_products}
        var wid = Int(warp_id())
        var wg_id = wid >> 2
        var cons_wg = wg_id - SERVICE_WGS
        var tid_in_wg = tid & 127
        var grid_m = {grid_m}
        var grid_n = {grid_n}
        var task = sm_id
        while task < grid_m * grid_n:
            var ti = Int(UInt(task) // UInt(grid_n))
            var tj = Int(UInt(task) % UInt(grid_n))
        "#,
        num_products = t.b.len(),
    );
    w.indented(|w| {
        let layout = SmemLayout::of(products, t);
        recording::emit_start_task(w, family, "task");
        w.block("if tid == 0:", |w| {
            for channel in &family.channels {
                channel.emit_init(w, family.generation, t, "st");
            }
            emit!(w, "fence_new_mbarriers()");
        });
        emit!(w, "barrier()");
        emit!(
            w,
            "var products = pages.unsafe_offset({}).unsafe_bitcast[Float32]()",
            layout.products_offset
        );
        if !t.row_sums.is_empty() {
            emit!(
                w,
                "var warp_sums = pages.unsafe_offset({}).unsafe_bitcast[Float32]()",
                layout.row_sums_offset
            );
        }
        // The epilogue needs them after the barrier, long after they were loaded.
        for i in 0..t.side.len() {
            emit!(
                w,
                "var side{i} = StaticTuple[SIMD[DType.float32, SUM_COLUMNS], K{id}_VECS_PER_THREAD](fill=0)"
            );
        }
        w.block("if wid == 0:", |w| {
            w.block("if elect_one_sync():", |w| emit_loader(w, family, t, products));
        });
        if products == FewRowProducts::Swapped {
            w.block("elif wid == 2:", |w| {
                w.block("if elect_one_sync():", |w| emit_swapped_products(w, family));
            });
        }
        w.block("elif cons_wg == 0:", |w| emit_consumer(w, family, t, products));
        emit!(w, "barrier()");
        w.block("if cons_wg == 0:", |w| emit_epilogue(w, family, t, products));
        emit!(w, "barrier()");
        emit_cta_signals(w, family);
        recording::emit_end_task(w, family);
        emit!(w, "task += num_sms");
    });
}

fn emit_loader(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    products: FewRowProducts,
) {
    let id = family.id;
    let lhs = &family.channels[0];
    emit_prefetches(w, family);
    for channel in streamed(&family.channels) {
        channel.emit_cursor(w, 1);
    }
    let emit_steps = |w: &mut SourceWriter, steps: &str| {
        w.block(&format!("for k in range({steps}):"), |w| {
            for channel in streamed(&family.channels) {
                channel.emit_load(w);
            }
        });
    };
    let is_index_wait = |i: usize| family.index_waits.contains(&i);
    if t.index_reads.is_empty() {
        emit!(w, "# Weights need no Event.");
    } else {
        recording::emit_event_timer(w, family);
        emit!(
            w,
            "# Which weights to load is all that the first loads wait for."
        );
        emit_if_events(w, |w| emit_task_waits_if(w, family, is_index_wait));
        emit_index_reads(w, family, t);
    }
    emit_steps(w, &format!("K{id}_DEPTH_B0"));
    if t.index_reads.is_empty() {
        recording::emit_event_timer(w, family);
    }
    emit_if_events(w, |w| emit_task_waits_if(w, family, |i| !is_index_wait(i)));
    recording::emit_event_waits(w, family);
    emit!(
        w,
        "{}.expect_bytes(K{id}_NUM_STEPS * K{id}_PAGE_A_BYTES)",
        lhs.full()
    );
    w.block(&format!("for k in range(K{id}_NUM_STEPS):"), |w| {
        if products == FewRowProducts::Plain {
            lhs.emit_tile_at(w, "k");
            emit!(
                w,
                "{}.async_copy(smem_a, {}, {})",
                lhs.descriptor_ref(),
                lhs.full(),
                lhs.tma_coords()
            );
            return;
        }
        // One copy per panel, because the rows of the next panel follow those of padding.
        let [row, col] = mojo::tile_origin(lhs.transfer);
        emit!(
            w,
            r#"
            comptime for panel in range(K{id}_BK // 64):
                var smem_a = TileTensor(
                    {page}.unsafe_offset(panel * swapped_atom[K{id}_BM]() * 128).unsafe_bitcast[Scalar[K{id}_A_DTYPE]](),
                    K{id}_A_SMEM_LAYOUT,
                )
                {descriptor}.async_copy(smem_a, {full}, ({col} + panel * 64, {row}))
            "#,
            page = swapped_lhs_page(id, "k"),
            descriptor = lhs.descriptor_ref(),
            full = lhs.full(),
        );
    });
    emit_steps(w, &format!("K{id}_DEPTH_B0, K{id}_NUM_STEPS"));
    if products == FewRowProducts::Swapped {
        family.generation.emit_loader_end(w, family);
    }
}

/// Where the left operand of stream step `k` starts.
fn swapped_lhs_page(id: usize, k: &str) -> String {
    format!("pages.unsafe_offset({k} * swapped_atom[K{id}_BM]() * K{id}_BK * 2)")
}

/// Where product `i` is in tensor memory.
fn product_address(id: usize, i: usize) -> String {
    format!("tensor_memory + UInt32({i} * K{id}_BN)")
}

/// Emits the products of one Task, for the thread that issues them.
fn emit_swapped_products(w: &mut SourceWriter, family: &LoweredFamily) {
    let id = family.id;
    let lhs = &family.channels[0];
    for channel in streamed(&family.channels) {
        channel.emit_cursor(w, 0);
    }
    recording::emit_page_timer(w, family);
    emit!(w, "{}.wait(0)", lhs.full());
    w.block(&format!("for k in range(K{id}_NUM_STEPS):"), |w| {
        for (i, channel) in streamed(&family.channels).enumerate() {
            recording::emit_timed(w, family, PAGE_WAITS, |w| {
                emit!(w, "{}.wait({}_phase)", channel.full(), channel.label);
            });
            emit!(
                w,
                r#"
                multiply_swapped_pages[K{id}_A_DTYPE, K{id}_BM, K{id}_BN, K{id}_BK](
                    pages.unsafe_offset({page}), {lhs}, {product}, accumulate=k > 0
                )
                mma_arrive[1](Pointer(to={empty}))
                "#,
                page = channel.page_offset_at(&format!("{}_stage", channel.label)),
                lhs = swapped_lhs_page(id, "k"),
                product = product_address(id, i),
                empty = channel.empty(),
            );
            channel.emit_advance(w);
        }
    });
    emit!(w, "# The left operand is free once all products are done.");
    emit!(w, "mma_arrive[1](Pointer(to={}))", lhs.empty());
    recording::emit_page_waits(w, family);
}

/// Emits a loop over the vectors of the result tile that this thread computes, around `body`. There,
/// `lr` and `lc` are the row and the first column in the tile, and `goff` the element in the
/// buffer.
fn emit_for_vectors(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    body: impl FnOnce(&mut SourceWriter),
) {
    let id = family.id;
    let [rows, cols] = mojo::matrix_dims(family.plan.buffer(t.store.buffer));
    emit!(
        w,
        r#"
        comptime for v in range(K{id}_VECS_PER_THREAD):
            var idx = v * K{id}_CONSUMER_THREADS + tid_in_wg
            var lr = Int(UInt(idx) // UInt(K{id}_VECS_PER_ROW))
            var lc = Int(UInt(idx) % UInt(K{id}_VECS_PER_ROW)) * SUM_COLUMNS
            var gr = ti * K{id}_BM + lr
            var gc = tj * K{id}_BN + lc
            if lr < K{id}_BM and gr < {rows} and gc < {cols}:
                var goff = gr * {cols} + gc
        "#
    );
    w.indented(|w| w.indented(body));
}

/// Emits the load of vector `v` of side tile `i`, for the body of a loop over the vectors of the result
/// that a thread computes.
pub fn emit_side_load(w: &mut SourceWriter, family: &LoweredFamily, side: &TileInput, i: usize) {
    let [_, cols] = mojo::matrix_dims(family.plan.buffer(side.load.buffer));
    let pointer = family.pointer(side.load.buffer);
    let element = side_element(side, &cols);
    if side.is_per_row() {
        emit!(
            w,
            "side{i}[v] = SIMD[DType.float32, SUM_COLUMNS](widen(load_aligned[1]({pointer}, {element})))"
        );
    } else {
        emit!(
            w,
            "side{i}[v] = widen(load_aligned[SUM_COLUMNS]({pointer}, {element}))"
        );
    }
}

fn emit_consumer(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    products: FewRowProducts,
) {
    let id = family.id;
    let lhs = &family.channels[0];
    if t.lhs_map.is_some() {
        emit_factors(w, family, t);
    }
    emit!(w, "{}.wait(0)", lhs.full());
    if !t.side.is_empty() {
        // The loader waited for the Events of the side tiles, and of what the index reads read,
        // before it loaded the left operand.
        if t.side.iter().any(|side| side.load.matrix.is_some()) {
            emit_index_reads(w, family, t);
        }
        emit_for_vectors(w, family, t, |w| {
            for (i, side) in t.side.iter().enumerate() {
                emit_side_load(w, family, side, i);
            }
        });
    }
    let (lhs_start, tiles) = match products {
        FewRowProducts::Swapped => (
            swapped_lhs_page(id, "0"),
            format!("swapped_atom[K{id}_BM](), 64, K{id}_NUM_STEPS * K{id}_BK // 64"),
        ),
        FewRowProducts::Plain => (
            format!("pages.unsafe_offset({})", lhs.page_offset_at("0")),
            format!("K{id}_BM, K{id}_BK, K{id}_NUM_STEPS"),
        ),
    };
    for i in 0..t.row_sums.len() {
        emit!(
            w,
            r#"
            comptime for row in range(K{id}_BM):
                var part = few_row_sum[k{id}_row_sum{i}, {tiles}]({lhs_start}.unsafe_bitcast[Scalar[K{id}_A_DTYPE]](), row, tid_in_wg)
                if tid_in_wg % 32 == 0:
                    warp_sums[unsafe_offset=({i} * K{id}_BM + row) * 4 + tid_in_wg // 32] = part
            "#
        );
    }
    if t.lhs_map.is_some() {
        emit_lhs_map(w, family, t, &lhs_start);
    }
    if products == FewRowProducts::Swapped {
        emit!(w, "{}.wait(0)", lhs.empty());
        emit!(w, "tcgen05_fence_after()");
        for i in 0..t.b.len() {
            emit!(
                w,
                "store_swapped_product[K{id}_BM, K{id}_BN]({}, tid_in_wg, products.unsafe_offset({i} * K{id}_BM * K{id}_BN))",
                product_address(id, i)
            );
        }
    } else {
        emit_plain_products(w, family, t.rhs);
    }
    recording::emit_computed(w, family);
}

/// Emits the loads of the factors of the left operand, for all threads of the consumer. No Event
/// is needed for them, so they are issued before the left operand is there.
fn emit_factors(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    for (i, factor) in factors(t).iter().enumerate() {
        let [_, cols] = mojo::matrix_dims(family.plan.buffer(factor.load.buffer));
        emit!(
            w,
            "var factor{i} = load_lhs_factor[K{id}_BK, K{id}_NUM_STEPS]({}, {cols}, tid_in_wg)",
            family.pointer(factor.load.buffer),
        );
    }
}

/// Emits what replaces the left operand in SMEM by a function of it, for all threads of the
/// consumer. A thread writes only what it alone has read for the row sums, so those need no barrier
/// before this.
fn emit_lhs_map(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, lhs_start: &str) {
    let id = family.id;
    let args: String = (0..factors(t).len())
        .map(|i| format!(", factor{i}[v]"))
        .collect();
    emit!(
        w,
        r#"
        var smem_lhs = {lhs_start}.unsafe_bitcast[Scalar[K{id}_A_DTYPE]]()
        comptime for v in range(lhs_vecs_per_thread[K{id}_BK, K{id}_NUM_STEPS]()):
            var col = lhs_column(v, tid_in_wg)
            if col < K{id}_NUM_STEPS * K{id}_BK:
                comptime for row in range(K{id}_BM):
                    var at = lhs_offset[K{id}_BM, K{id}_BK](row, col)
                    var mapped = k{id}_lhs_map[LHS_COLUMNS](widen(load_aligned[LHS_COLUMNS](smem_lhs, at)){args})
                    store_aligned[LHS_COLUMNS](smem_lhs, at, mapped.cast[K{id}_A_DTYPE]())
        # The products read what other threads wrote. The service warps take no part.
        named_barrier[K{id}_CONSUMER_THREADS](1)
        "#
    );
}

/// Emits the products of one Task in plain arithmetic, for all threads of the consumer.
fn emit_plain_products(w: &mut SourceWriter, family: &LoweredFamily, rhs: RhsFormat) {
    let id = family.id;
    let add_page = match rhs {
        RhsFormat::Plain => "add_page",
        RhsFormat::Mxfp4 => "add_mxfp4_page",
    };
    let lhs = &family.channels[0];
    for channel in streamed(&family.channels) {
        channel.emit_cursor(w, 0);
    }
    emit!(w, "var sums = K{id}_SUMS_T(tid_in_wg)");
    recording::emit_page_timer(w, family);
    w.block(&format!("for k in range(K{id}_NUM_STEPS):"), |w| {
        for (i, channel) in streamed(&family.channels).enumerate() {
            recording::emit_timed(w, family, PAGE_WAITS, |w| {
                emit!(w, "{}.wait({}_phase)", channel.full(), channel.label);
            });
            emit!(
                w,
                r#"
                sums.{add_page}[i={i}](
                    pages.unsafe_offset({lhs}).unsafe_bitcast[Scalar[K{id}_A_DTYPE]](),
                    pages.unsafe_offset({page}).unsafe_bitcast[Scalar[K{id}_{rhs}_DTYPE]](),
                )
                syncwarp()
                if tid_in_wg % WARP_SIZE == 0:
                    _ = {empty}.arrive()
                "#,
                lhs = lhs.page_offset_at("k"),
                rhs = if rhs == RhsFormat::Plain {
                    "A".to_string()
                } else {
                    channel.upper()
                },
                page = channel.page_offset_at(&format!("{}_stage", channel.label)),
                empty = channel.empty(),
            );
            channel.emit_advance(w);
        }
    });
    recording::emit_consumer_page_waits(w, family);
    emit!(w, "sums.store(products)");
}

fn emit_epilogue(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    products: FewRowProducts,
) {
    let id = family.id;
    // In the order of `GemmTask::epilogue`'s inputs.
    let mut args = Vec::new();
    for i in 0..t.b.len() {
        args.push(match products {
            FewRowProducts::Swapped => {
                format!(
                    "load_aligned[SUM_COLUMNS](products, ({i} * K{id}_BM + lr) * K{id}_BN + lc)"
                )
            }
            FewRowProducts::Plain => {
                format!("K{id}_SUMS_T.total[{i}](products, lr, lc // SUM_COLUMNS)")
            }
        });
    }
    for i in 0..t.row_sums.len() {
        args.push(format!(
            "SIMD[DType.float32, SUM_COLUMNS](load_aligned[4](warp_sums, ({i} * K{id}_BM + lr) * 4).reduce_add())"
        ));
    }
    args.extend((0..t.side.len()).map(|i| format!("side{i}[v]")));
    emit!(w, "var out_ptr = {}", family.pointer(t.store.buffer));
    emit_for_vectors(w, family, t, |w| {
        emit!(
            w,
            r#"
            var value = k{id}_epilogue[SUM_COLUMNS]({args})
            store_aligned[SUM_COLUMNS](out_ptr, goff, value.cast[K{id}_OUT_DTYPE]())
            "#,
            args = args.join(", "),
        );
    });
}
