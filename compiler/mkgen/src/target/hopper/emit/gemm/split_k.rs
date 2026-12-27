//! A GEMM Task that several SMs share along `K`: the [`Split`] of a [`GemmTask`].
//!
//! Part `s` runs its share of the stream steps and writes its products and row sums as `f32` to
//! HBM. The merge adds the parts and runs the epilogue on plain loads and stores, without TMA or
//! SMEM pages.

use common::DType;
use dialect_mkt::BoundExpr;

use super::{
    super::{
        events::{
            emit_cta_signals, emit_if_events, emit_part_signal, emit_parts_wait, emit_task_waits,
        },
        family::{Address, LoweredFamily, address_pointer},
        recording,
    },
    channels::streamed,
    stream::{emit_accumulation, emit_consumer_cursors, emit_load_step, emit_prefetches},
};
use crate::{
    mojo,
    plan::{GemmTask, Split},
    source::{SourceWriter, emit},
};

/// The addresses that a family of split Tasks uses before its Events: the partial products, the
/// partial row sums, the side buffers and the result. Whole Tasks use none.
pub fn addresses(t: &GemmTask, split: Option<&Split>) -> Vec<Address> {
    let Some(split) = split else {
        return Vec::new();
    };
    let sides = t.side.iter().map(|side| side.load.buffer);
    let buffers = split.partials.iter().copied().chain(sides);
    let buffers = buffers.chain([t.store.buffer]);
    buffers.map(Address::Buffer).collect()
}

fn static_bound(bound: &BoundExpr) -> i64 {
    match bound {
        BoundExpr::Static(n) => *n,
        BoundExpr::CeilDiv { .. } => unreachable!("a split Task has static stream steps"),
    }
}

/// Emits both phases: the loop over parts, then the loop over merges.
pub fn emit_loops(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let split = family.split;
    let num_steps = static_bound(&t.num_steps);
    let steps_per_part = num_steps / split;
    let [grid_m, grid_n] = t.grid.each_ref().map(mojo::bound);
    emit!(
        w,
        r#"
        # Split-K GEMM: grid=[{grid_m}, {grid_n}], K={num_steps}, split_k={split}, K_part={steps_per_part}, products={num_products}
        var wid = Int(warp_id())
        var wg_id = wid >> 2
        var grid_m = {grid_m}
        var grid_n = {grid_n}
        var base_tasks = grid_m * grid_n
        var task = sm_id
        while task < base_tasks * {split}:
            var tile_idx = Int(UInt(task) % UInt(base_tasks))
            var s = Int(UInt(task) // UInt(base_tasks))
            var ti = Int(UInt(tile_idx) // UInt(grid_n))
            var tj = Int(UInt(tile_idx) % UInt(grid_n))
            var k_start = s * {steps_per_part}
        "#,
        num_products = t.b.len(),
    );
    w.indented(|w| emit_part(w, family, t, steps_per_part));
    emit!(w, "var mtask = sm_id");
    emit!(
        w,
        r#"
        while mtask < base_tasks:
            var ti = Int(UInt(mtask) // UInt(grid_n))
            var tj = Int(UInt(mtask) % UInt(grid_n))
        "#
    );
    w.indented(|w| emit_merge(w, family, t));
}

/// Rows and columns of the result, as Mojo source.
fn result_size(family: &LoweredFamily, t: &GemmTask) -> [String; 2] {
    let shape = &family.plan.buffer(t.store.buffer).shape;
    [mojo::dim(&shape[0]), mojo::dim(&shape[1])]
}

/// Emits the pointers to the partial products, which both phases use.
fn emit_partial_products(w: &mut SourceWriter, t: &GemmTask) {
    for i in 0..t.b.len() {
        emit!(w, "var pprod{i} = {}", address_pointer(DType::F32, i));
    }
}

/// Emits the pointers to the partial row sums, which both phases use.
fn emit_partial_row_sums(w: &mut SourceWriter, t: &GemmTask) {
    for i in 0..t.row_sums.len() {
        let entry = t.b.len() + i;
        emit!(w, "var prsum{i} = {}", address_pointer(DType::F32, entry));
    }
}

// =======================================================================
// Phase 1: Parts
// =======================================================================

fn emit_part(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, num_steps: i64) {
    recording::emit_start_task(w, family, "task");
    w.blank();
    w.block("if tid == 0:", |w| {
        for channel in &family.channels {
            channel.emit_init(w, "st");
        }
    });
    emit!(w, "barrier()");
    w.blank();
    w.block("if wg_id == 0:", |w| {
        w.block("if wid == 0:", |w| {
            w.block("if elect_one_sync():", |w| {
                emit_part_loader(w, family, t, num_steps);
            });
        });
    });
    w.block("else:", |w| {
        emit!(w, "var cons_wg = wg_id - SERVICE_WGS");
        emit!(w, "var tid_in_wg = tid & 127");
        let header = format!("if cons_wg < K{}_CONSUMER_WGS:", family.id);
        w.block(&header, |w| {
            emit_consumer_cursors(w, family);
            emit_accumulation(w, family, t, &num_steps.to_string(), None);
            recording::emit_computed(w, family);
            emit_store_products(w, family, t);
            if !t.row_sums.is_empty() {
                emit_store_row_sums(w, family, t);
            }
        });
    });
    emit!(w, "barrier()");
    emit_part_signal(w, family);
    recording::emit_end_task(w, family);
    emit!(w, "task += num_sms");
}

fn emit_part_loader(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, num_steps: i64) {
    emit_prefetches(w, family);
    for channel in streamed(&family.channels) {
        channel.emit_cursor(w, 1);
    }
    recording::emit_event_timer(w, family);
    emit_if_events(w, |w| emit_task_waits(w, family));
    w.block(&format!("for k_off in range({num_steps}):"), |w| {
        emit!(w, "var k = k_start + k_off");
        emit_load_step(w, family, t, false);
    });
    recording::emit_event_waits(w, family);
}

fn emit_store_products(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let [rows, cols] = result_size(family, t);
    emit_partial_products(w, t);
    // Each thread's fragments lie on two rows (`row_half` 0 and 1) and come in contiguous even
    // column pairs `(gc, gc + 1)`. Testing row bounds once per row and writing `float2` pairs
    // halves partial store instructions and avoids per-fragment branches.
    emit!(
        w,
        r#"
        comptime for m_iter in range(K{id}_NUM_M_MMAS):
            comptime for row_half in range(2):
                var row_at = wgmma_fragment_coord[row_half * 2](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)[0]
                var gr = ti * K{id}_BM + row_at
                if gr < {rows}:
                    var row_off = (s * {rows} + gr) * {cols}
                    comptime for c_group in range(K{id}_C_FRAG_SIZE // 4):
                        comptime frag = c_group * 4 + row_half * 2
                        var gc = tj * K{id}_BN + wgmma_fragment_coord[frag](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)[1]
                        if gc < {cols}:
        "#,
        id = family.id,
    );
    for i in 0..t.b.len() {
        emit!(
            w,
            "                    store_aligned[2](pprod{i}, row_off + gc, SIMD[DType.float32, 2](rebind[Float32](product{i}[m_iter, frag]), rebind[Float32](product{i}[m_iter, frag + 1])))"
        );
    }
}

/// Emits the store of the row sums. The two threads that share a row add their halves, and the
/// even one stores the sum.
fn emit_store_row_sums(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let [rows, _] = result_size(family, t);
    emit_partial_row_sums(w, t);
    let header = format!("comptime for m_iter in range(K{id}_NUM_M_MMAS):");
    w.block(&header, |w| {
        emit!(
            w,
            "var lr = summed_row(m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)"
        );
        for i in 0..t.row_sums.len() {
            emit!(w, "var h{i} = rebind[Float32](half_sum{i}[m_iter])");
            emit!(w, "var full{i} = h{i} + warp.shuffle_xor(h{i}, UInt32(1))");
        }
        emit!(
            w,
            r#"
            if (tid_in_wg & 1) == 0 and ti * K{id}_BM + lr < {rows}:
                var roff = (s * base_tasks + tile_idx) * K{id}_BM + lr
            "#
        );
        for i in 0..t.row_sums.len() {
            emit!(w, "    prsum{i}[unsafe_offset=roff] = full{i}");
        }
    });
}

// =======================================================================
// Phase 2: Merges
// =======================================================================

fn emit_merge(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    recording::emit_start_merge(w, family);
    emit_parts_wait(w, family);
    emit!(
        w,
        r#"
        var worker = tid - SERVICE_WARPS * 32
        if worker >= 0 and worker < K{id}_CONSUMER_THREADS:
        "#
    );
    w.indented(|w| emit_merge_elements(w, family, t));
    emit!(w, "barrier()");
    emit_cta_signals(w, family);
    recording::emit_end_task(w, family);
    emit!(w, "mtask += num_sms");
}

/// Emits the loop in which the consumer threads share the elements of the tile, 4 columns at a
/// time. A row has a multiple of 4 columns, and each group of 4 is aligned, because `check.rs`
/// only accepts results whose rows take a multiple of 16 bytes.
fn emit_merge_elements(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let [rows, cols] = result_size(family, t);
    let single_row = matches!(
        family.plan.buffer(t.store.buffer).shape[0],
        common::Dim::Static(1)
    );
    let side_entry = t.b.len() + t.row_sums.len();
    emit_partial_products(w, t);
    emit_partial_row_sums(w, t);
    for (i, s) in t.side.iter().enumerate() {
        let pointer = address_pointer(s.channel.dtype, side_entry + i);
        emit!(w, "var side_ptr{i} = {pointer}");
    }
    emit!(
        w,
        r#"
        var out_ptr = {out}
        var row0 = ti * K{id}_BM
        var col0 = tj * K{id}_BN
        var active_rows = min(K{id}_BM, {rows} - row0)
        var active_cols = min(K{id}_BN, {cols} - col0)
        var vec_cols = active_cols >> 2
        var total_vecs = active_rows * vec_cols
        var idx = worker
        while idx < total_vecs:
        "#,
        out = address_pointer(t.out.dtype, side_entry + t.side.len()),
    );
    w.indented(|w| {
        if single_row {
            emit!(
                w,
                r#"
                var lr = 0
                var lc = idx << 2
                "#
            );
        } else {
            emit!(
                w,
                r#"
                var lr = Int(UInt(idx) // UInt(vec_cols))
                var lc = Int(UInt(idx) % UInt(vec_cols)) << 2
                "#
            );
        }
        emit!(
            w,
            r#"
            var gr = row0 + lr
            var gc = col0 + lc
            var goff = gr * {cols} + gc
            "#
        );
        emit_merge_element(w, family, t);
    });
}

/// Emits the vectorized sums over the parts and the epilogue for 4 contiguous elements at `(gr, gc)`.
fn emit_merge_element(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let (id, split) = (family.id, family.split);
    let [rows, cols] = result_size(family, t);
    // In the order of `GemmTask::epilogue`'s inputs.
    let mut args = Vec::new();
    for i in 0..t.b.len() {
        emit!(
            w,
            r#"
            var acc{i} = SIMD[DType.float32, 4](0.0)
            comptime for sp in range({split}):
                acc{i} += load_aligned[4](pprod{i}, (sp * {rows} + gr) * {cols} + gc)
            "#
        );
        args.push(format!("acc{i}"));
    }
    for i in 0..t.row_sums.len() {
        emit!(
            w,
            r#"
            var rsum{i} = Float32(0.0)
            comptime for sp in range({split}):
                rsum{i} += prsum{i}[unsafe_offset=(sp * base_tasks + mtask) * K{id}_BM + lr]
            "#
        );
        args.push(format!("SIMD[DType.float32, 4](rsum{i})"));
    }
    for i in 0..t.side.len() {
        emit!(
            w,
            "var side{i} = load_aligned[4](side_ptr{i}, goff).cast[DType.float32]()"
        );
        args.push(format!("side{i}"));
    }
    emit!(
        w,
        r#"
        var value = k{id}_epilogue[4]({args})
        store_aligned[4](out_ptr, goff, value.cast[K{id}_OUT_DTYPE]())
        idx += K{id}_CONSUMER_THREADS
        "#,
        args = args.join(", "),
    );
}
