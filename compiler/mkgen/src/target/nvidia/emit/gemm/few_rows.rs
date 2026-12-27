//! A GEMM Task with fewer rows than tensor cores compute at once.
//!
//! The consumer multiplies in plain arithmetic, so a Task can be as narrow as it takes to give
//! every SM one. What the Task needs before it can multiply is small: the left operand, which
//! stays in SMEM until the end. The right operands are weights, which no Task writes, so the
//! loader fills their rings before it waits for the Events:
//!
//! ```text
//! @loader     b[0..depth] ──▶ wait for Events ──▶ all of a ──▶ b[depth..]
//! @consumer                                          multiply ──────────▶ shares ─┐
//! all threads                                                             barrier ┴▶ epilogue
//! ```
//!
//! `obelisk/mojo/runtime/nvidia/few_rows.mojo` does the arithmetic. The epilogue uses plain loads
//! and stores: a tile of a few hundred elements is not worth a descriptor.

use std::collections::HashSet;

use dialect_mkt::BoundExpr;

use super::{
    super::{
        events::{emit_cta_signals, emit_if_events, emit_task_waits},
        family::{Address, LoweredFamily, address_pointer},
        recording::{self, PAGE_WAITS},
    },
    channels::{PlacedChannel, place_few_row_channels, streamed},
    stream::emit_prefetches,
};
use crate::{
    CodegenErr, mojo,
    plan::{BufferId, GemmTask},
    source::{SourceWriter, emit},
    target::nvidia::limits::{
        MAX_SMEM_BYTES, MBARRIER_BYTES, MIN_MMA_ROWS, PAGE_POOL_BYTES, SWIZZLE_SPAN,
        THREADS_PER_WG, TMA_MAX_BOX, WARPS_PER_WG,
    },
};

/// The most rows. A thread keeps its sums of every row in registers.
const MAX_ROWS: i64 = 16;

/// Columns of one vector, `SUM_COLUMNS` in the runtime.
const SUM_COLUMNS: i64 = 4;

/// The most pages of a ring. Two products then have 66 mbarriers, which leaves room for them
/// next to a full page pool. Never tuned.
const MAX_DEPTH: usize = 16;

/// Whether `t` is computed as this module describes.
pub fn applies(t: &GemmTask) -> bool {
    t.bm < MIN_MMA_ROWS
}

// =======================================================================
// Layout
// =======================================================================

/// What a Task keeps in the page pool: the left operand, the rings of the right operands, the
/// shares of the sums, and the row sums of each consumer warp.
pub struct SmemLayout {
    num_steps: usize,
    depth: usize,
    shares_offset: usize,
    row_sums_offset: usize,
    pub total_bytes: usize,
}

impl SmemLayout {
    /// The rings take what the rest leaves of the pool, because every page in them is loaded while
    /// the SM would otherwise only wait.
    pub fn of(t: &GemmTask) -> Self {
        let num_steps = num_steps(t).unwrap_or(1) as usize;
        let lhs_bytes = num_steps * t.a.channel.page_bytes();
        let step_bytes: usize = t.b.iter().map(|b| b.channel.page_bytes()).sum();
        let shares_bytes = t.b.len() * (num_shares(t) * t.bm * t.bn) as usize * size_of::<f32>();
        let row_sums_bytes =
            t.row_sums.len() * t.bm as usize * WARPS_PER_WG as usize * size_of::<f32>();

        let other_bytes = lhs_bytes + shares_bytes + row_sums_bytes;
        let depth = PAGE_POOL_BYTES.saturating_sub(other_bytes) / step_bytes.max(1);
        let depth = depth.clamp(1, num_steps.clamp(1, MAX_DEPTH));
        let shares_offset = lhs_bytes + depth * step_bytes;
        let row_sums_offset = shares_offset + shares_bytes;
        Self {
            num_steps,
            depth,
            shares_offset,
            row_sums_offset,
            total_bytes: row_sums_offset + row_sums_bytes,
        }
    }
}

/// Threads that divide the steps of a page, as `few_row_shares` in the runtime computes it.
fn num_shares(t: &GemmTask) -> i64 {
    let vecs_per_row = (t.bn / SUM_COLUMNS).max(1) as u32;
    (THREADS_PER_WG / vecs_per_row)
        .checked_ilog2()
        .map_or(0, |log| 1 << log)
}

fn num_steps(t: &GemmTask) -> Option<i64> {
    match t.num_steps {
        BoundExpr::Static(n) => Some(n),
        BoundExpr::CeilDiv { .. } => None,
    }
}

pub fn place_channels(t: &GemmTask, id: usize) -> Vec<PlacedChannel<'_>> {
    let layout = SmemLayout::of(t);
    place_few_row_channels(t, id, layout.num_steps, layout.depth as u32)
}

/// The mbarriers of all pages, where the left operand counts as one page.
pub fn num_mbarriers(t: &GemmTask) -> u32 {
    2 * (1 + t.b.len() * SmemLayout::of(t).depth) as u32
}

/// The addresses that the epilogue uses: the side buffers and the result.
pub fn addresses(t: &GemmTask) -> Vec<Address> {
    let sides = t.side.iter().map(|side| side.load.buffer);
    sides.chain([t.store.buffer]).map(Address::Buffer).collect()
}

/// Checks the tile sizes, the sizes in SMEM, and that no Task in `written` computes a right
/// operand, since those are loaded before the wait.
pub fn check(task_name: &str, t: &GemmTask, written: &HashSet<BufferId>) -> Result<(), CodegenErr> {
    let invalid = |detail| Err(CodegenErr::invalid_mma_shape(task_name, t, detail));
    let unsupported =
        |detail: &str| CodegenErr::unsupported(format!("task `@{task_name}` {detail}"));
    if !(1..=MAX_ROWS).contains(&t.bm) {
        return invalid("BM must be a multiple of 64, or at most 16 to do without tensor cores");
    }
    // TMA copies rows of a multiple of 16 bytes.
    if t.bn <= 0 || t.bn % 8 != 0 || t.bn > TMA_MAX_BOX {
        return invalid("with few rows, BN must be a multiple of 8 up to 256");
    }
    if !(t.bk as u64).is_power_of_two() || t.bk > TMA_MAX_BOX || t.bk % num_shares(t).max(8) != 0 {
        return invalid(
            "with few rows, BK must be a power of two up to 256 that the threads can divide",
        );
    }
    if t.consumer.warps != WARPS_PER_WG {
        return Err(unsupported("has few rows, which one warpgroup multiplies"));
    }
    if num_steps(t).is_none() || t.storer.is_none() || !t.step_waits.is_empty() {
        return Err(unsupported(
            "has few rows, so it must have static stream steps, wait once and not be split",
        ));
    }
    if t.b.iter().any(|b| written.contains(&b.load.buffer)) {
        return Err(unsupported(
            "has few rows and a right operand that another task writes; it is loaded before the wait",
        ));
    }
    let needed_bytes =
        SmemLayout::of(t).total_bytes + num_mbarriers(t) as usize * MBARRIER_BYTES + SWIZZLE_SPAN;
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

pub fn emit_constants(w: &mut SourceWriter, id: usize, t: &GemmTask) {
    let layout = SmemLayout::of(t);
    emit!(
        w,
        r#"
        comptime K{id}_NUM_STEPS = {num_steps}
        comptime K{id}_SUMS_T = FewRowSums[K{id}_BM, K{id}_BN, K{id}_BK, {products}]
        comptime K{id}_VECS_PER_ROW = K{id}_BN // SUM_COLUMNS
        # Vectors of the result that one consumer thread computes.
        comptime K{id}_VECS_PER_THREAD = ceildiv(K{id}_BM * K{id}_VECS_PER_ROW, K{id}_CONSUMER_THREADS)
        "#,
        num_steps = layout.num_steps,
        products = t.b.len(),
    );
}

/// Emits the loop over this SM's Tasks. The threads meet after each Task, which costs nothing if
/// the tiles are narrow enough for every SM to have at most one.
pub fn emit_loop(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let [grid_m, grid_n] = t.grid.each_ref().map(mojo::bound);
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
        let layout = SmemLayout::of(t);
        recording::emit_start_task(w, family, "task");
        w.block("if tid == 0:", |w| {
            for channel in &family.channels {
                channel.emit_init(w, family.generation, t, "st");
            }
        });
        emit!(w, "barrier()");
        emit!(
            w,
            "var shares = pages.unsafe_offset({}).unsafe_bitcast[Float32]()",
            layout.shares_offset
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
            w.block("if elect_one_sync():", |w| emit_loader(w, family));
        });
        w.block("elif cons_wg == 0:", |w| emit_consumer(w, family, t));
        emit!(w, "barrier()");
        w.block("if cons_wg == 0:", |w| emit_epilogue(w, family, t));
        emit!(w, "barrier()");
        emit_cta_signals(w, family);
        recording::emit_end_task(w, family);
        emit!(w, "task += num_sms");
    });
}

fn emit_loader(w: &mut SourceWriter, family: &LoweredFamily) {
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
    emit!(w, "# Weights need no Event.");
    emit_steps(w, &format!("K{id}_DEPTH_B0"));
    recording::emit_event_timer(w, family);
    emit_if_events(w, |w| emit_task_waits(w, family));
    recording::emit_event_waits(w, family);
    emit!(
        w,
        "{}.expect_bytes(K{id}_NUM_STEPS * K{id}_PAGE_A_BYTES)",
        lhs.full()
    );
    w.block(&format!("for k in range(K{id}_NUM_STEPS):"), |w| {
        lhs.emit_tile_at(w, "k");
        emit!(
            w,
            "{}.async_copy(smem_a, {}, {})",
            lhs.descriptor_ref(),
            lhs.full(),
            lhs.tma_coords()
        );
    });
    emit_steps(w, &format!("K{id}_DEPTH_B0, K{id}_NUM_STEPS"));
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
    let shape = &family.plan.buffer(t.store.buffer).shape;
    let [rows, cols] = [mojo::dim(&shape[0]), mojo::dim(&shape[1])];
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

fn emit_consumer(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let lhs = &family.channels[0];
    let lhs_tile = |k: &str| {
        format!(
            "pages.unsafe_offset({}).unsafe_bitcast[Scalar[K{id}_A_DTYPE]]()",
            lhs.page_offset_at(k)
        )
    };
    for channel in streamed(&family.channels) {
        channel.emit_cursor(w, 0);
    }
    emit!(w, "var sums = K{id}_SUMS_T(tid_in_wg)");
    recording::emit_page_timer(w, family);
    recording::emit_timed(w, family, PAGE_WAITS, |w| {
        emit!(w, "{}.wait(0)", lhs.full());
    });
    if !t.side.is_empty() {
        // The loader waited for the Events of the side tiles before it loaded the left operand.
        emit_for_vectors(w, family, t, |w| {
            for (i, side) in t.side.iter().enumerate() {
                emit!(
                    w,
                    "side{i}[v] = load_aligned[SUM_COLUMNS]({}, goff).cast[DType.float32]()",
                    address_pointer(side.channel.dtype, i)
                );
            }
        });
    }
    for i in 0..t.row_sums.len() {
        emit!(
            w,
            r#"
            comptime for row in range(K{id}_BM):
                var part = few_row_sum[k{id}_row_sum{i}, K{id}_BM, K{id}_BK, K{id}_NUM_STEPS]({lhs}, row, tid_in_wg)
                if tid_in_wg % 32 == 0:
                    warp_sums[unsafe_offset=({i} * K{id}_BM + row) * 4 + tid_in_wg // 32] = part
            "#,
            lhs = lhs_tile("0"),
        );
    }
    w.block(&format!("for k in range(K{id}_NUM_STEPS):"), |w| {
        for (i, channel) in streamed(&family.channels).enumerate() {
            recording::emit_timed(w, family, PAGE_WAITS, |w| {
                emit!(w, "{}.wait({}_phase)", channel.full(), channel.label);
            });
            emit!(
                w,
                r#"
                sums.add_page[i={i}](
                    {lhs},
                    pages.unsafe_offset({page}).unsafe_bitcast[Scalar[K{id}_A_DTYPE]](),
                )
                _ = {empty}.arrive()
                "#,
                lhs = lhs_tile("k"),
                page = channel.page_offset_at(&format!("{}_stage", channel.label)),
                empty = channel.empty(),
            );
            channel.emit_advance(w);
        }
    });
    recording::emit_consumer_page_waits(w, family);
    emit!(w, "sums.store(shares)");
    recording::emit_computed(w, family);
}

fn emit_epilogue(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    // In the order of `GemmTask::epilogue`'s inputs.
    let mut args = Vec::new();
    for i in 0..t.b.len() {
        args.push(format!(
            "K{id}_SUMS_T.total[{i}](shares, lr, lc // SUM_COLUMNS)"
        ));
    }
    for i in 0..t.row_sums.len() {
        args.push(format!(
            "SIMD[DType.float32, SUM_COLUMNS](load_aligned[4](warp_sums, ({i} * K{id}_BM + lr) * 4).reduce_add())"
        ));
    }
    args.extend((0..t.side.len()).map(|i| format!("side{i}[v]")));
    emit!(
        w,
        "var out_ptr = {}",
        address_pointer(t.out.dtype, t.side.len())
    );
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
