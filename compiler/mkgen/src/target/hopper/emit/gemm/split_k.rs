//! A GEMM Task split over several SMs along `K`. See [`split`](super::super::split).
//!
//! Part `s` runs `num_steps / split` stream steps and writes its products and row sums as `f32`
//! to scratch memory. The merge adds the parts and runs the epilogue on plain loads and stores,
//! without TMA or SMEM pages.
//!
//! ```text
//! products   [split, rows, cols] f32, one per product
//! row sums   [split, Tasks, bm]  f32, one per row sum
//! ```

use common::DType;
use dialect_mkt::BoundExpr;

use super::{
    super::{
        events::{emit_cta_signals, emit_if_events, emit_task_waits},
        family::{Address, LoweredFamily, address_pointer},
    },
    channels::streamed,
    stream::{emit_accumulation, emit_load_step, emit_prefetches},
};
use crate::{
    mojo,
    plan::{GemmTask, MegakernelPlan},
    source::{SourceWriter, emit},
};

/// The addresses that a family of split Tasks uses before its Events: the partial products, the
/// partial row sums, the side buffers, the result and the part counters. Whole Tasks use none.
pub fn addresses(plan: &MegakernelPlan, t: &GemmTask, split: usize) -> Vec<Address> {
    if split == 1 {
        return Vec::new();
    }
    let num_tasks = static_bound(&t.grid[0]) * static_bound(&t.grid[1]);
    let result_elems = mojo::num_elems(plan.buffer(t.store.buffer));
    let products = t.b.iter().map(|_| Address::Scratch {
        num_elems: format!("{split} * {result_elems}"),
    });
    let row_sums = t.row_sums.iter().map(|_| Address::Scratch {
        num_elems: (split as i64 * num_tasks * t.bm).to_string(),
    });
    let sides = t.side.iter().map(|s| Address::Buffer(s.load.buffer));
    let result = Address::Buffer(t.store.buffer);
    products
        .chain(row_sums)
        .chain(sides)
        .chain([result, Address::PartCounters { num_tasks }])
        .collect()
}

fn static_bound(bound: &BoundExpr) -> i64 {
    match bound {
        BoundExpr::Static(n) => *n,
        BoundExpr::CeilDiv { .. } => unreachable!("`split_factor` only splits static grids"),
    }
}

/// Emits both phases: the loop over parts, then the loop over merges.
pub fn emit_loops(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let split = family.split;
    let num_steps = static_bound(&t.num_steps);
    let steps_per_part = num_steps / split as i64;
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
            var tile_idx = task % base_tasks
            var s = task // base_tasks
            var ti = tile_idx // grid_n
            var tj = tile_idx % grid_n
            var k_start = s * {steps_per_part}
        "#,
        num_products = t.b.len(),
    );
    w.indented(|w| emit_part(w, family, t, steps_per_part));
    emit!(
        w,
        r#"
        var mtask = sm_id
        while mtask < base_tasks:
            var ti = mtask // grid_n
            var tj = mtask % grid_n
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
            emit_accumulation(w, family, t, &num_steps.to_string());
            emit_store_products(w, family, t);
            if !t.row_sums.is_empty() {
                emit_store_row_sums(w, family, t);
            }
        });
    });
    emit!(
        w,
        r#"
        barrier()
        if tid == 0:
            event_signal_release({counters}, tile_idx)
        task += num_sms
        "#,
        counters = address_pointer(DType::UI32, family.part_counter_entry()),
    );
}

fn emit_part_loader(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, num_steps: i64) {
    emit_prefetches(w, family);
    emit_if_events(w, |w| emit_task_waits(w, family));
    for channel in streamed(&family.channels) {
        channel.emit_cursor(w, 1);
    }
    w.block(&format!("for k_off in range({num_steps}):"), |w| {
        emit!(w, "var k = k_start + k_off");
        emit_load_step(w, family, t, false);
    });
}

fn emit_store_products(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let [rows, cols] = result_size(family, t);
    emit_partial_products(w, t);
    emit!(
        w,
        r#"
        comptime for m_iter in range(K{id}_NUM_M_MMAS):
            comptime for frag in range(K{id}_C_FRAG_SIZE):
                var at = wgmma_fragment_coord[frag](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)
                var gr = ti * K{id}_BM + at[0]
                var gc = tj * K{id}_BN + at[1]
                if gr < {rows} and gc < {cols}:
                    var off = (s * {rows} + gr) * {cols} + gc
        "#,
        id = family.id,
    );
    for i in 0..t.b.len() {
        emit!(
            w,
            "            pprod{i}[unsafe_offset=off] = rebind[Float32](product{i}[m_iter, frag])"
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
    let (id, split) = (family.id, family.split);
    emit!(
        w,
        r#"
        if tid == 0:
            event_wait_acquire({counters}, mtask, UInt32({split}))
        barrier()
        var worker = tid - SERVICE_WARPS * 32
        if worker >= 0 and worker < K{id}_CONSUMER_THREADS:
        "#,
        counters = address_pointer(DType::UI32, family.part_counter_entry()),
    );
    w.indented(|w| emit_merge_elements(w, family, t));
    emit!(w, "barrier()");
    emit_cta_signals(w, family);
    emit!(w, "mtask += num_sms");
}

/// Emits the loop in which the consumer threads share the elements of the tile.
fn emit_merge_elements(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let [rows, cols] = result_size(family, t);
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
        var total_elems = active_rows * active_cols
        var idx = worker
        while idx < total_elems:
            var lr = idx // active_cols
            var lc = idx % active_cols
            var gr = row0 + lr
            var gc = col0 + lc
            var goff = gr * {cols} + gc
        "#,
        out = address_pointer(t.out.dtype, side_entry + t.side.len()),
    );
    w.indented(|w| emit_merge_element(w, family, t));
}

/// Emits the sums over the parts and the epilogue for the element `(gr, gc)`.
fn emit_merge_element(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let (id, split) = (family.id, family.split);
    let [rows, cols] = result_size(family, t);
    // In the order of `GemmTask::epilogue`'s inputs.
    let mut args = Vec::new();
    for i in 0..t.b.len() {
        emit!(
            w,
            r#"
            var acc{i} = Float32(0.0)
            comptime for sp in range({split}):
                acc{i} += pprod{i}[unsafe_offset=(sp * {rows} + gr) * {cols} + gc]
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
        args.push(format!("rsum{i}"));
    }
    for i in 0..t.side.len() {
        emit!(
            w,
            "var side{i} = side_ptr{i}[unsafe_offset=goff].cast[DType.float32]()"
        );
        args.push(format!("side{i}"));
    }
    emit!(
        w,
        r#"
        var value = k{id}_epilogue[1]({args})
        out_ptr[unsafe_offset=goff] = value.cast[K{id}_OUT_DTYPE]()
        idx += K{id}_CONSUMER_THREADS
        "#,
        args = args.join(", "),
    );
}
