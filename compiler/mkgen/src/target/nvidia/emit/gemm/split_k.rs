//! A GEMM Task that several SMs share along `K`: the [`Split`] of a [`GemmTask`].
//!
//! Part `s` runs its share of the stream steps and writes its products and row sums as `f32` to
//! HBM. The merge adds the parts and runs the epilogue on plain loads and stores, without TMA or
//! SMEM pages.

use dialect_mkt::BoundExpr;

use super::{
    super::{
        events::{
            emit_cta_signals, emit_if_events, emit_part_signal, emit_parts_wait, emit_task_waits,
        },
        family::{Address, LoweredFamily},
        recording,
    },
    channels::{side_element, streamed},
    stream::{emit_early_loads, emit_load_step, emit_mbarrier_init, emit_prefetches},
};
use crate::{
    mojo,
    plan::{GemmTask, Split},
    source::{SourceWriter, emit},
    target::nvidia::generation::{Element, ElementBody},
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
    let [grid_m, grid_n] = family.task.grid.each_ref().map(mojo::bound);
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
fn emit_partial_products(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let products = family.partial_pointers().into_iter().take(t.b.len());
    for (i, pointer) in products.enumerate() {
        emit!(w, "var pprod{i} = {pointer}");
    }
}

/// Emits the pointers to the partial row sums, which both phases use.
fn emit_partial_row_sums(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let row_sums = family.partial_pointers().into_iter().skip(t.b.len());
    for (i, pointer) in row_sums.enumerate() {
        emit!(w, "var prsum{i} = {pointer}");
    }
}

// =======================================================================
// Phase 1: Parts
// =======================================================================

fn emit_part(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, num_steps: i64) {
    let generation = family.generation;
    recording::emit_start_task(w, family, "task");
    w.blank();
    w.block("if tid == 0:", |w| emit_mbarrier_init(w, family, t, "st"));
    emit!(w, "barrier()");
    w.blank();
    w.block("if wg_id == 0:", |w| {
        w.block("if wid == 0:", |w| {
            w.block("if elect_one_sync():", |w| {
                emit_part_loader(w, family, t, num_steps);
            });
        });
        generation.emit_service_branches(w, family, t, &|w, start, body| {
            start(w);
            body(w, &num_steps.to_string());
        });
    });
    w.block("else:", |w| {
        emit!(w, "var cons_wg = wg_id - SERVICE_WGS");
        emit!(w, "var tid_in_wg = tid & 127");
        let header = format!("if cons_wg < K{}_CONSUMER_WGS:", family.id);
        w.block(&header, |w| {
            generation.emit_consumer_start(w, family, t, false);
            generation.emit_accumulation(w, family, t, &num_steps.to_string(), None);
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
    emit_early_loads(w, family, &num_steps.to_string(), "k_start + ");
    recording::emit_event_timer(w, family);
    emit_if_events(w, |w| emit_task_waits(w, family));
    w.block(&format!("for k_off in range({num_steps}):"), |w| {
        emit!(w, "var k = k_start + k_off");
        emit_load_step(w, family, t, false, "k_off");
    });
    family.generation.emit_loader_end(w, family);
    recording::emit_event_waits(w, family);
}

fn emit_store_products(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    emit_partial_products(w, family, t);
    let [rows, cols] = result_size(family, t);
    let body = PartialProducts {
        id: family.id,
        rows,
        cols,
    };
    family.generation.emit_for_elements(w, family, t, &body);
}

/// Stores the products of a part, two columns at a time, which halves the number of stores.
struct PartialProducts {
    id: usize,
    rows: String,
    cols: String,
}

impl ElementBody for PartialProducts {
    fn width(&self) -> usize {
        2
    }

    fn emit_row(&self, w: &mut SourceWriter, elements: &mut dyn FnMut(&mut SourceWriter)) {
        let Self { id, rows, cols } = self;
        emit!(
            w,
            r#"
            var gr = ti * K{id}_BM + row_at
            if gr < {rows}:
                var row_off = (s * {rows} + gr) * {cols}
            "#
        );
        w.indented(elements);
    }

    fn emit_element(&self, w: &mut SourceWriter, element: &Element) {
        emit!(w, "var gc = tj * K{}_BN + at[1]", self.id);
        w.block(&format!("if gc < {}:", self.cols), |w| {
            for (i, product) in element.products.iter().enumerate() {
                emit!(w, "store_aligned[2](pprod{i}, row_off + gc, {product})");
            }
        });
    }
}

fn emit_store_row_sums(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let [rows, _] = result_size(family, t);
    emit_partial_row_sums(w, family, t);
    let generation = family.generation;
    generation.emit_for_summed_rows(w, family, t, &|w, row| {
        let condition = row.condition.map_or(String::new(), |c| format!("{c} and "));
        emit!(
            w,
            r#"
            if {condition}ti * K{id}_BM + lr < {rows}:
                var roff = (s * base_tasks + tile_idx) * K{id}_BM + lr
            "#
        );
        for (i, sum) in row.sums.iter().enumerate() {
            emit!(w, "    prsum{i}[unsafe_offset=roff] = {sum}");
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
    emit_partial_products(w, family, t);
    emit_partial_row_sums(w, family, t);
    for (i, s) in t.side.iter().enumerate() {
        let pointer = family.pointer(s.load.buffer);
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
        out = family.pointer(t.store.buffer),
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
    for (i, side) in t.side.iter().enumerate() {
        let at = side_element(side, &cols);
        emit!(w, "var side{i} = widen(load_aligned[4](side_ptr{i}, {at}))");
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
