//! GEMM Tasks whose rows choose a right operand each, computed together if they chose the same.
//!
//! In a mixture of experts, each row reads the weights of the experts that a router chose for it, so a
//! Task has one row. The more rows there are, the more of them choose the same expert, and the more
//! often the same weights are read. This template lets an SM run together all Tasks of a family that
//! read the same tile of the same matrix. It reads that tile once, and tensor cores multiply up to
//! [`MAX_ROWS`] rows about as fast as one:
//!
//! ```text
//! Tasks (row, column tile)          on the SMs
//! row 0 reads matrix 9              group 0 = rows 0, 2     (group 0, tile 0) (group 0, tile 1) ...
//! row 1 reads matrix 4       ──▶    group 1 = row 1         (group 1, tile 0) (group 1, tile 1) ...
//! row 2 reads matrix 9
//! ```
//!
//! Such a pair is a *group tile*. Each SM finds the groups by itself, with `RowGroups` of the runtime,
//! and takes an equal share of consecutive group tiles, so that it mostly keeps its group and with it
//! the left operand.
//!
//! # Why this is safe
//!
//! The proof that the megakernel has no race and no deadlock allows any assignment of Tasks to SMs, as
//! long as every SM finishes its Tasks of one family before it starts those of the next. Here too each
//! Task runs exactly once and signals its Events once. A group tile waits for the Events of all its
//! Tasks before it reads any of their left operands. All of these are signalled by earlier families,
//! none of which waits for this one.
//!
//! # What an SM does
//!
//! Both warpgroups multiply. The threads decode 4-bit weights into registers, from which the tensor
//! cores take them (`Mxfp4Products` in the runtime), and one warpgroup alone would not keep up with the
//! memory. If there are two products, each warpgroup computes one. Otherwise they take the pages of the
//! only one in turns, and the sums of both are added. Each has a ring of pages of its own, which a warp
//! of a third warpgroup fills:
//!
//! ```text
//! warpgroup 0, 1    which matrix? ─▶ groups ─▶ left operand ─┐             ┌▶ epilogue ─▶ signals
//! warp 8                             └▶ page 0, 2, 4 ... ────┴▶ multiply ──┤  on warpgroup 0
//! warp 9                             └▶ page 1, 3, 5 ... ────┴▶ multiply ──┘  on warpgroup 1
//! ```
//!
//! A thread that multiplies must not load: all warps of its warpgroup would wait for it at the next
//! instruction of the tensor cores. In GPT-OSS 20B at batch 16 that made a decode step 0.57 ms longer.
//!
//! The rings of pages run on from one group tile to the next, so the loads never pause.

use std::collections::HashSet;

use common::DType;
use dialect_mkt::BoundExpr;

use super::{
    super::{
        events::{emit_if_events, emit_signals, emit_task_waits_if},
        family::{Address, LoweredFamily},
        recording::{self, PAGE_WAITS},
    },
    channels::{self, ChannelUse, PlacedChannel, page_stride, streamed},
    few_rows::{self, factors},
    stream::emit_prefetches,
};
use crate::{
    CodegenErr, mojo,
    plan::{BufferId, GemmTask, RhsFormat, TaskCoord, TaskFamily, TileInput},
    source::{SourceWriter, emit},
    target::nvidia::{
        cta::SERVICE_WGS,
        generation::Generation,
        limits::{MIN_MMA_ROWS, THREADS_PER_WG, TMA_PAGE_ALIGN, WARPS_PER_WG},
    },
};

/// Columns of a Task.
///
/// With two warpgroups on an H100, tiles of 64, 96 and 128 columns multiply 42, 49 and 50 weights per
/// nanosecond, and the memory delivers 48 to an SM. Narrower tiles divide more evenly among the SMs.
pub const TILE_N: i64 = 96;

/// The most rows of a group. With two shares of a tile, they fill the 16 columns that a product of
/// tensor cores has here. 4 rows took about as long.
const MAX_ROWS: i64 = 8;

/// Shares into which the steps of a page are divided, `num_shares` of `Mxfp4Products`: as many as it
/// takes to fill the rows of an instruction with columns of the tile.
const NUM_SHARES: i64 = 2;
const _: () = assert!(NUM_SHARES * TILE_N % MIN_MMA_ROWS == 0);

/// The warpgroups that multiply: the service warpgroup, which has nothing else to do, and a consumer
/// warpgroup.
const WARPGROUPS: i64 = 2;

/// The registers that the service warpgroup needs to multiply. Its budget for structured Tasks is as
/// large.
const MIN_REGS: u32 = 168;

/// The most rows of the family, over all groups. Each thread compares a row with all before it.
const MAX_GRID_ROWS: i64 = 256;

/// Pages in the ring of each warpgroup. Both together keep 78 KB on their way, more than arrives in
/// the time that a load takes. For GPT-OSS 20B at batch 16 on an H100, 4, 8 and 12 were 1 to 3% slower.
const DEPTH: usize = 6;

// =======================================================================
// Which Tasks
// =======================================================================

/// Whether the Tasks of `task`, whose kind is `t`, are computed this way.
///
/// If every SM has at most one Task anyway, nothing is gained, and the groups would only cost time.
pub fn applies(generation: &dyn Generation, task: &TaskFamily, t: &GemmTask) -> bool {
    let [BoundExpr::Static(rows), BoundExpr::Static(cols)] = &task.grid else {
        return false;
    };
    let is_of_index = |input: &TileInput| matches!(input.load.matrix, Some(m) if m.index_read == 0);
    generation.multiplies_from_registers()
        && rows * cols > i64::from(generation.num_sms())
        && *rows <= MAX_GRID_ROWS
        && task.split.is_none()
        && [t.bm, t.bn, t.bk] == [1, TILE_N, 128]
        && t.rhs == RhsFormat::Mxfp4
        && t.a.channel.dtype == DType::BF16
        && t.a.load.matrix.is_none()
        && t.a.load.offsets[1] == Some((TaskCoord::StreamStep, t.bk))
        && t.index_reads.len() == 1
        && matches!(t.b.len(), 1 | 2)
        && t.b.iter().all(is_of_index)
        && matches!(t.num_steps, BoundExpr::Static(_))
        && t.step_waits.is_empty()
        && t.consumer.warps == WARPS_PER_WG
        && t.loader.regs >= MIN_REGS
}

/// Checks that the left operand can be loaded in vectors, and that no Task in `written` computes a
/// right operand, which is loaded before the wait.
pub fn check(
    task_name: &str,
    t: &GemmTask,
    lhs_cols: Option<i64>,
    written: &HashSet<BufferId>,
) -> Result<(), CodegenErr> {
    let unsupported =
        |detail: &str| CodegenErr::unsupported(format!("task `@{task_name}` {detail}"));
    if lhs_cols.is_none_or(|cols| cols % 8 != 0) {
        return Err(unsupported(
            "has 4-bit weights, so the columns of its left operand must be a multiple of 8",
        ));
    }
    if t.b.iter().any(|b| written.contains(&b.load.buffer)) {
        return Err(unsupported(
            "has 4-bit weights that another task writes; they are loaded before the wait",
        ));
    }
    Ok(())
}

// =======================================================================
// Layout
// =======================================================================

/// What the page pool holds, as offsets in bytes: the left operand of a group in the order for
/// tensor cores, the rings of both warpgroups, the shares of the products, the row sums of every warp,
/// and the groups.
pub struct SmemLayout {
    ring: usize,
    products: usize,
    row_sums: usize,
    groups: usize,
    pub total_bytes: usize,
}

impl SmemLayout {
    pub fn of(task: &TaskFamily, t: &GemmTask) -> Self {
        let lhs_bytes =
            num_steps(t) as usize * lhs_page_elems(t) as usize * DType::BF16.size_bytes();
        let ring = lhs_bytes.next_multiple_of(TMA_PAGE_ALIGN);
        let products = ring + WARPGROUPS as usize * DEPTH * page_stride(&t.b[0].channel);
        let row_sums = products + (WARPGROUPS * share_elems(t)) as usize * size_of::<f32>();
        let warps = WARPGROUPS as usize * WARPS_PER_WG as usize;
        let groups = row_sums + t.row_sums.len() * MAX_ROWS as usize * warps * size_of::<f32>();
        let rows = grid_rows(task);
        let words = rows * (1 + MAX_ROWS) + (rows as u64).div_ceil(32) as i64;
        Self {
            ring,
            products,
            row_sums,
            groups,
            total_bytes: groups + words as usize * size_of::<i32>(),
        }
    }
}

fn num_steps(t: &GemmTask) -> i64 {
    match t.num_steps {
        BoundExpr::Static(n) => n,
        BoundExpr::CeilDiv { .. } => unreachable!("`applies` requires static steps"),
    }
}

fn grid_rows(task: &TaskFamily) -> i64 {
    match task.grid[0] {
        BoundExpr::Static(n) => n,
        BoundExpr::CeilDiv { .. } => unreachable!("`applies` requires a static grid"),
    }
}

/// Elements that the left operand takes for each page, `page_lhs_elems` of `Mxfp4Products`.
fn lhs_page_elems(t: &GemmTask) -> i64 {
    t.bk / NUM_SHARES * (MAX_ROWS * NUM_SHARES)
}

/// Elements of the sums that one warpgroup stores.
fn share_elems(t: &GemmTask) -> i64 {
    NUM_SHARES * MAX_ROWS * t.bn
}

/// Places the right operands. Their pages are not where the channels say, because the ring of a
/// warpgroup may have pages of one product or, in turns with the other warpgroup, of the only one.
pub fn place_channels<'a>(
    t: &'a GemmTask,
    id: usize,
    written: &HashSet<BufferId>,
) -> Vec<PlacedChannel<'a>> {
    let uses = [ChannelUse::ResidentLhs, ChannelUse::PlainRhs];
    channels::place(t, id, written, uses, |usage, channel| match usage {
        ChannelUse::PlainRhs => (DEPTH as u32, DEPTH * page_stride(channel)),
        _ => (0, 0),
    })
}

/// Two for every page of both rings.
pub fn num_mbarriers() -> u32 {
    2 * WARPGROUPS as u32 * DEPTH as u32
}

/// The addresses that a Task uses without TMA, to which the left operand belongs here.
pub fn addresses(t: &GemmTask) -> Vec<Address> {
    let mut addresses = few_rows::addresses(t);
    addresses.push(Address::Buffer(t.a.load.buffer));
    addresses
}

// =======================================================================
// Templates
// =======================================================================

pub fn emit_constants(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    emit!(
        w,
        r#"
        comptime K{id}_A_DTYPE = {lhs_dtype}
        comptime K{id}_NUM_STEPS = {num_steps}
        comptime K{id}_MAX_ROWS = {MAX_ROWS}
        # The warpgroups that multiply, each with a ring of pages of its own.
        comptime K{id}_WARPGROUPS = {WARPGROUPS}
        comptime K{id}_THREADS = K{id}_WARPGROUPS * {THREADS_PER_WG}
        comptime K{id}_DEPTH = {DEPTH}
        comptime K{id}_GROUPS_T = RowGroups[{grid_rows}, K{id}_MAX_ROWS]
        comptime K{id}_CURSOR_T = PageCursor[K{id}_NUM_STEPS, {stride}]
        comptime K{id}_SUMS_T = Mxfp4Products[K{id}_MAX_ROWS, K{id}_BN, 1]
        comptime K{id}_LHS_VECS = lhs_vecs_per_thread[K{id}_BK, K{id}_NUM_STEPS, K{id}_THREADS]()
        comptime K{id}_VECS_PER_ROW = K{id}_BN // SUM_COLUMNS
        # Vectors of the result that one thread computes.
        comptime K{id}_VECS_PER_THREAD = ceildiv(K{id}_MAX_ROWS * K{id}_VECS_PER_ROW, K{id}_THREADS)
        "#,
        lhs_dtype = mojo::dtype(t.a.channel.dtype),
        num_steps = num_steps(t),
        grid_rows = grid_rows(family.task),
        stride = stride(t),
    );
}

/// How many warpgroups take the pages of a product in turns.
fn stride(t: &GemmTask) -> i64 {
    WARPGROUPS / t.b.len() as i64
}

/// Emits the loop over this SM's group tiles.
pub fn emit_loop(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let [grid_m, grid_n] = family.task.grid.each_ref().map(mojo::bound);
    let layout = SmemLayout::of(family.task, t);
    let num_pages = WARPGROUPS as usize * DEPTH;
    // The runtime computes these sizes by itself. If they differed, tensor cores would read what was
    // never written.
    emit!(
        w,
        r#"
        # Rows that share a right operand: grid=[{grid_m}, {grid_n}], products={num_products}
        comptime assert SERVICE_WGS == {SERVICE_WGS}
        comptime assert THREADS_PER_CTA >= K{id}_THREADS + K{id}_WARPGROUPS * WARP_SIZE
        comptime assert K{id}_SUMS_T.page_lhs_elems == {lhs_page_elems}
        comptime assert K{id}_SUMS_T.num_shares == {NUM_SHARES}
        var warpgroup = tid >> 7
        var tid_in_wg = tid & 127
        # The first warps after the warpgroups that multiply load, each for one of them.
        var ring_of = warpgroup if tid < K{id}_THREADS else (tid - K{id}_THREADS) // WARP_SIZE
        var is_loader = tid >= K{id}_THREADS and ring_of < K{id}_WARPGROUPS and tid % WARP_SIZE == 0
        var grid_n = {grid_n}
        var smem_lhs = pages.unsafe_bitcast[BFloat16]()
        var ring = pages.unsafe_offset({ring} + ring_of * K{id}_DEPTH * {page_bytes})
        var products = pages.unsafe_offset({products}).unsafe_bitcast[Float32]()
        var warp_sums = pages.unsafe_offset({row_sums}).unsafe_bitcast[Float32]()
        var groups = K{id}_GROUPS_T(pages.unsafe_offset({groups}).unsafe_bitcast[Int32]())
        var full = mbars.unsafe_offset(ring_of * K{id}_DEPTH)
        var empty = mbars.unsafe_offset({num_pages} + ring_of * K{id}_DEPTH)
        if tid == 0:
            comptime for page in range({num_pages}):
                mbars[unsafe_offset=page].init(1)
                mbars[unsafe_offset={num_pages} + page].init({WARPS_PER_WG})
            fence_new_mbarriers()
        if tid < {grid_m}:
            var ti = tid
        "#,
        num_products = t.b.len(),
        lhs_page_elems = lhs_page_elems(t),
        ring = layout.ring,
        page_bytes = page_stride(&t.b[0].channel),
        products = layout.products,
        row_sums = layout.row_sums,
        groups = layout.groups,
    );
    let is_index_wait = |i: usize| family.index_waits.contains(&i);
    w.indented(|w| {
        recording::emit_event_timer(w, family);
        emit_if_events(w, |w| emit_task_waits_if(w, family, is_index_wait));
        let read = &t.index_reads[0];
        emit!(
            w,
            "groups.set_matrix(ti, Int({}[unsafe_offset={}]))",
            family.pointer(read.buffer),
            mojo::index_element(read)
        );
    });
    emit!(
        w,
        r#"
        groups.build[THREADS_PER_CTA](tid)
        # Every SM has consecutive group tiles, and at most one more than any other.
        var num_tiles = groups.num_groups() * grid_n
        var tile = Int(UInt32(sm_id * num_tiles) // UInt32(num_sms))
        var end_tile = Int(UInt32((sm_id + 1) * num_tiles) // UInt32(num_sms))
        # The page to load next, which only a loader moves.
        var load = K{id}_CURSOR_T(tile, ring_of)
        if is_loader:
        "#
    );
    w.indented(|w| {
        emit_prefetches(w, family);
        w.block(&format!("for slot in range(K{id}_DEPTH):"), |w| {
            emit_load(w, family, t)
        });
    });
    emit!(
        w,
        r#"
        var stage = 0
        var phase: UInt32 = 0
        var group = -1
        var num_rows = 0
        while tile < end_tile:
            var tj = Int(UInt(tile) % UInt(grid_n))
        "#
    );
    w.indented(|w| {
        recording::emit_start_task(
            w,
            family,
            "groups.row(Int(UInt(tile) // UInt(grid_n)), 0) * grid_n + tj",
        );
        w.block("if Int(UInt(tile) // UInt(grid_n)) != group:", |w| {
            emit_new_group(w, family, t)
        });
        emit_sides(w, family, t);
        w.block(&format!("if tid < K{id}_THREADS:"), |w| {
            emit_products(w, family, t)
        });
        w.block("elif is_loader:", |w| emit_refills(w, family, t));
        emit!(w, "barrier()");
        emit_epilogue(w, family, t);
        emit!(w, "barrier()");
        // Each Task signals for itself, so a thread signals for one of them.
        emit_if_events(w, |w| {
            w.block_unless_empty("if tid < num_rows:", |w| {
                if !family.task.signals.is_empty() {
                    emit!(w, "var ti = groups.row(group, tid)");
                }
                emit_signals(w, family);
            });
        });
        recording::emit_end_task(w, family);
        emit!(w, "tile += 1");
    });
}

/// Emits the load of the page at the cursor `load` into page `slot` of the ring, unless the SM has no
/// more. The page must be free.
fn emit_load(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let emit_copy = |w: &mut SourceWriter, channel: &PlacedChannel| {
        let up = channel.upper();
        emit!(
            w,
            r#"
            var page = TileTensor(ring.unsafe_offset(slot * {page_bytes}).unsafe_bitcast[Scalar[K{id}_{up}_DTYPE]](), K{id}_{up}_SMEM_LAYOUT)
            {descriptor}.async_copy[eviction_policy=CacheEviction.EVICT_FIRST](page, full[unsafe_offset=slot], {at})
            "#,
            page_bytes = page_stride(channel.channel),
            descriptor = channel.descriptor_ref(),
            at = channel.tma_coords(),
        );
    };
    emit!(
        w,
        r#"
        if load.tile < end_tile:
            var tj = Int(UInt(load.tile) % UInt(grid_n))
            var index0 = groups.matrix(groups.row(Int(UInt(load.tile) // UInt(grid_n)), 0))
            var k = load.step
            full[unsafe_offset=slot].expect_bytes(K{id}_PAGE_B0_BYTES)
        "#
    );
    w.indented(|w| {
        let rhs: Vec<_> = streamed(&family.channels).collect();
        if t.b.len() == 1 {
            emit_copy(w, rhs[0]);
        } else {
            w.block("if ring_of == 0:", |w| emit_copy(w, rhs[0]));
            w.block("else:", |w| emit_copy(w, rhs[1]));
        }
        emit!(w, "load.advance()");
    });
}

/// Emits the waits for the left operand of a new group, and what brings it into the form that the
/// products read. No thread may still use that of the last group.
fn emit_new_group(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    emit!(
        w,
        r#"
        group = Int(UInt(tile) // UInt(grid_n))
        num_rows = groups.num_members(group)
        "#
    );
    emit_if_events(w, |w| {
        w.block_unless_empty("if tid < num_rows:", |w| {
            let others = |i| !family.index_waits.contains(&i);
            if (0..family.task.task_waits.len()).any(others) {
                emit!(w, "var ti = groups.row(group, tid)");
                recording::emit_event_timer(w, family);
                emit_task_waits_if(w, family, others);
                if family.profile {
                    w.block("if tid == 0:", |w| recording::emit_event_waits(w, family));
                }
            }
        });
        emit!(w, "barrier()");
    });
    for (i, factor) in factors(t).iter().enumerate() {
        let [_, cols] = mojo::matrix_dims(family.plan.buffer(factor.load.buffer));
        emit!(
            w,
            "var factor{i} = load_lhs_factor[K{id}_BK, K{id}_NUM_STEPS, K{id}_THREADS]({}, {cols}, tid)",
            family.pointer(factor.load.buffer),
        );
    }
    let [_, lhs_cols] = mojo::matrix_dims(family.plan.buffer(t.a.load.buffer));
    let [lhs_row, _] = mojo::tile_origin(&t.a.load);
    let elems = "widen(loaded[row][v])";
    let mapped = match &t.lhs_map {
        None => elems.to_string(),
        Some(map) => {
            let args = (0..map.factors.len()).map(|i| format!("factor{i}[v]"));
            format!(
                "k{id}_lhs_map[LHS_COLUMNS]({elems}{})",
                mojo::trailing(args)
            )
        }
    };
    // The loads are issued together, which hides their latency.
    emit!(
        w,
        r#"
        var loaded = StaticTuple[StaticTuple[SIMD[K{id}_A_DTYPE, LHS_COLUMNS], K{id}_LHS_VECS], K{id}_MAX_ROWS](fill={{fill = 0}})
        comptime for row in range(K{id}_MAX_ROWS):
            if row < num_rows and tid < K{id}_THREADS:
                var ti = groups.row(group, row)
                comptime for v in range(K{id}_LHS_VECS):
                    var col = lhs_column[K{id}_THREADS](v, tid)
                    if col < {lhs_cols}:
                        loaded[row][v] = load_aligned[LHS_COLUMNS]({lhs}, ({lhs_row}) * {lhs_cols} + col)
        comptime for row in range(K{id}_MAX_ROWS):
            if row < num_rows and tid < K{id}_THREADS:
        "#,
        lhs = family.pointer(t.a.load.buffer),
    );
    w.indented(|w| {
        w.indented(|w| {
            for i in 0..t.row_sums.len() {
                emit!(w, "var part{i} = Float32(0.0)");
            }
            w.block(&format!("comptime for v in range(K{id}_LHS_VECS):"), |w| {
                emit!(w, "var col = lhs_column[K{id}_THREADS](v, tid)");
                w.block(&format!("if col < K{id}_NUM_STEPS * K{id}_BK:"), |w| {
                    emit!(w, "K{id}_SUMS_T.store_lhs(smem_lhs, row, col, {mapped})");
                    for i in 0..t.row_sums.len() {
                        emit!(
                            w,
                            "part{i} += k{id}_row_sum{i}[LHS_COLUMNS]({elems}).reduce_add()"
                        );
                    }
                });
            });
            for i in 0..t.row_sums.len() {
                emit!(
                    w,
                    r#"
                    part{i} = warp.sum(part{i})
                    if tid % WARP_SIZE == 0:
                        warp_sums[unsafe_offset=({i} * K{id}_MAX_ROWS + row) * 8 + tid // WARP_SIZE] = part{i}
                    "#
                );
            }
        });
    });
    emit!(
        w,
        r#"
        # Tensor cores read through the async proxy.
        fence_async_view_proxy()
        barrier()
        "#
    );
}

/// Emits a loop over the vectors of the results that this thread computes, around `body`. There, `ti`
/// is the row and `gc` the first column in the result, `goff` the element in the buffer, and `member`
/// the position of the row in the group.
fn emit_for_vectors(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    body: impl FnOnce(&mut SourceWriter),
) {
    let id = family.id;
    let [_, cols] = mojo::matrix_dims(family.plan.buffer(t.store.buffer));
    emit!(
        w,
        r#"
        comptime for v in range(K{id}_VECS_PER_THREAD):
            var idx = v * K{id}_THREADS + tid
            var member = Int(UInt(idx) // UInt(K{id}_VECS_PER_ROW))
            var lc = Int(UInt(idx) % UInt(K{id}_VECS_PER_ROW)) * SUM_COLUMNS
            var gc = tj * K{id}_BN + lc
            if member < num_rows and gc < {cols} and tid < K{id}_THREADS:
                # A Task has a single row.
                comptime lr = 0
                var ti = groups.row(group, member)
                var goff = ti * {cols} + gc
        "#
    );
    w.indented(|w| w.indented(body));
}

/// Emits the loads of what only the epilogue reads. They are issued before the products, long before
/// they are needed.
fn emit_sides(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    if t.side.is_empty() {
        return;
    }
    for i in 0..t.side.len() {
        emit!(
            w,
            "var side{i} = StaticTuple[SIMD[DType.float32, SUM_COLUMNS], K{id}_VECS_PER_THREAD](fill=0)"
        );
    }
    emit_for_vectors(w, family, t, |w| {
        if t.side.iter().any(|side| side.load.matrix.is_some()) {
            emit!(w, "var index0 = groups.matrix(ti)");
        }
        for (i, side) in t.side.iter().enumerate() {
            few_rows::emit_side_load(w, family, side, i);
        }
    });
}

/// Emits the products of one group tile, for all threads of a warpgroup.
fn emit_products(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let page_bytes = page_stride(&t.b[0].channel);
    emit!(w, "var sums = K{id}_SUMS_T(tid_in_wg)");
    emit!(w, "var page = K{id}_CURSOR_T(tile, ring_of)");
    recording::emit_page_timer(w, family);
    w.block("while page.tile == tile:", |w| {
        recording::emit_timed(w, family, PAGE_WAITS, |w| {
            emit!(w, "full[unsafe_offset=stage].wait(phase)");
        });
        emit!(
            w,
            r#"
            sums.add_page[0](
                smem_lhs.unsafe_offset(page.step * K{id}_SUMS_T.page_lhs_elems),
                ring.unsafe_offset(stage * {page_bytes}).unsafe_bitcast[UInt32](),
            )
            syncwarp()
            if tid_in_wg % WARP_SIZE == 0:
                _ = empty[unsafe_offset=stage].arrive()
            "#
        );
        emit_next_page(w, id);
    });
    if family.profile {
        w.block("if tid == 0:", |w| recording::emit_page_waits(w, family));
    }
    emit!(
        w,
        "sums.store(products.unsafe_offset(warpgroup * {}))",
        share_elems(t)
    );
    if family.profile {
        w.block("if tid == 0:", |w| {
            recording::emit_stamp(w, family, "COMPUTED")
        });
    }
}

/// Emits the loader's part of one group tile: it refills every page that the tile frees.
fn emit_refills(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    emit!(w, "var page = K{id}_CURSOR_T(tile, ring_of)");
    w.block("while page.tile == tile:", |w| {
        emit!(
            w,
            r#"
            var slot = stage
            empty[unsafe_offset=slot].wait(phase)
            "#
        );
        emit_load(w, family, t);
        emit_next_page(w, id);
    });
}

/// Emits the step to the next page of the tile and of the ring.
fn emit_next_page(w: &mut SourceWriter, id: usize) {
    emit!(
        w,
        r#"
        stage += 1
        if stage == K{id}_DEPTH:
            stage = 0
            phase ^= 1
        page.advance()
        "#
    );
}

fn emit_epilogue(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    // In the order of `GemmTask::epilogue`'s inputs. A product has the shares of all warpgroups that
    // took turns with it.
    let num_shares = NUM_SHARES * stride(t);
    let products = (0..t.b.len()).map(|i| {
        format!(
            "total_of_shares[K{id}_MAX_ROWS, K{id}_BN, {num_shares}, {i}](products, member, lc // SUM_COLUMNS)"
        )
    });
    let row_sums = (0..t.row_sums.len()).map(|i| {
        let at = format!("({i} * K{id}_MAX_ROWS + member) * 8");
        format!(
            "SIMD[DType.float32, SUM_COLUMNS]((load_aligned[4](warp_sums, {at}) + load_aligned[4](warp_sums, {at} + 4)).reduce_add())"
        )
    });
    let sides = (0..t.side.len()).map(|i| format!("side{i}[v]"));
    let args: Vec<String> = products.chain(row_sums).chain(sides).collect();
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
