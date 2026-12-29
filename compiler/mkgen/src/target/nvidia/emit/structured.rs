//! Structured Task families: each Task is one call of a kernel in `runtime.nvidia`. This file
//! has the loops around the calls, and all the calls but that of attention, which is in
//! `attention.rs`.

use std::fmt::Display;

use common::{DType, Dim};
use dialect_mkt::BoundExpr;

use super::{
    events::{emit_cta_signals, emit_cta_waits, emit_part_signal, emit_parts_wait},
    family::{Address, LoweredFamily, address_pointer},
    recording,
};
use crate::{
    mojo,
    plan::{ArgmaxTask, GatherTask, Split, TopKSoftmaxTask},
    source::{SourceWriter, emit},
};

/// Emits the loop over a structured family's Tasks: wait, `call`, signal. The grid is
/// `[grid_m, grid_n]`, and `call` works on the rows `row0..row1` of Task `(ti, tj)`. It must end
/// with a barrier. If not `wait_first`, `call` has to wait for the Events itself.
pub fn emit_task_loop(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    grid_m: &BoundExpr,
    grid_n: impl Display,
    tile_m: i64,
    wait_first: bool,
    call: impl FnOnce(&mut SourceWriter),
) {
    let result = family.plan.buffer(family.task.outputs()[0]);
    emit!(
        w,
        r#"
        var task = sm_id
        while task < {grid_m} * {grid_n}:
            var ti = task // {grid_n}
            var tj = task % {grid_n}
            var row0 = ti * {tile_m}
            var row1 = min(row0 + {tile_m}, {total_rows})
        "#,
        grid_m = mojo::bound(grid_m),
        total_rows = mojo::dim(&result.shape[0]),
    );
    w.indented(|w| {
        recording::emit_start_task(w, family, "task");
        if wait_first {
            emit_cta_waits(w, family);
        }
        call(w);
        emit_cta_signals(w, family);
        recording::emit_end_task(w, family);
        emit!(w, "task += num_sms");
    });
}

/// The addresses of a row lookup before its Events, in the order in which [`emit_gather`] uses them.
pub fn gather_addresses(g: &GatherTask) -> Vec<Address> {
    [g.table, g.indices, g.out].map(Address::Buffer).into()
}

/// The addresses of an argmax before its Events, in the order in which [`emit_argmax`] and
/// [`emit_argmax_split`] use them. Split Tasks add their partial results.
pub fn argmax_addresses(a: &ArgmaxTask, split: Option<&Split>) -> Vec<Address> {
    let partials = split.into_iter().flat_map(|split| &split.partials);
    let buffers = [a.logits, a.out].into_iter().chain(partials.copied());
    buffers.map(Address::Buffer).collect()
}

pub fn emit_gather(w: &mut SourceWriter, family: &LoweredFamily, g: &GatherTask) {
    let (table, indices) = (family.plan.buffer(g.table), family.plan.buffer(g.indices));
    emit_task_loop(w, family, &g.grid_m, 1, g.tile_m, true, |w| {
        emit!(
            w,
            r#"
            gather_rows[{dtype}, {index_dtype}, {width}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP](
                {table}, {indices}, {out}, row0, row1, {cols}, tid
            )
            "#,
            dtype = mojo::dtype(table.dtype),
            index_dtype = mojo::dtype(indices.dtype),
            width = vector_width(table.dtype, &table.shape[1]),
            cols = mojo::dim(&table.shape[1]),
            out = address_pointer(table.dtype, 2),
            table = address_pointer(table.dtype, 0),
            indices = address_pointer(indices.dtype, 1),
        );
    });
}

pub fn emit_argmax(w: &mut SourceWriter, family: &LoweredFamily, a: &ArgmaxTask) {
    let logits = family.plan.buffer(a.logits);
    emit_task_loop(w, family, &a.grid_m, 1, a.tile_m, true, |w| {
        emit!(
            w,
            r#"
            argmax_rows[{dtype}, {width}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, LOADS_IN_FLIGHT](
                {logits}, {out},
                pages.unsafe_bitcast[Float32](), pages.unsafe_offset(STRUCTURED_WARPS * 4).unsafe_bitcast[Int32](),
                row0, row1, {cols}, tid,
            )
            "#,
            dtype = mojo::dtype(logits.dtype),
            width = vector_width(logits.dtype, &logits.shape[1]),
            cols = mojo::dim(&logits.shape[1]),
            out = address_pointer(DType::SI32, 1),
            logits = address_pointer(logits.dtype, 0),
        );
    });
}

/// The addresses of a top-k softmax before its Events, in the order in which [`emit_top_k_softmax`]
/// uses them.
pub fn top_k_softmax_addresses(t: &TopKSoftmaxTask) -> Vec<Address> {
    [t.logits, t.probs, t.indices].map(Address::Buffer).into()
}

pub fn emit_top_k_softmax(w: &mut SourceWriter, family: &LoweredFamily, t: &TopKSoftmaxTask) {
    let logits = family.plan.buffer(t.logits);
    emit_task_loop(w, family, &t.grid_m, 1, t.tile_m, true, |w| {
        emit!(
            w,
            r#"
            top_k_softmax_rows[{dtype}, {cols}, {k}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP](
                {logits}, {probs}, {indices}, row0, row1, tid
            )
            "#,
            dtype = mojo::dtype(logits.dtype),
            cols = mojo::dim(&logits.shape[1]),
            k = mojo::dim(&family.plan.buffer(t.probs).shape[1]),
            logits = address_pointer(logits.dtype, 0),
            probs = address_pointer(DType::F32, 1),
            indices = address_pointer(DType::SI32, 2),
        );
    });
}

/// Emits both phases of Split-Argmax: parts scanning slices of each row across SMs, then merges.
pub fn emit_argmax_split(w: &mut SourceWriter, family: &LoweredFamily, a: &ArgmaxTask) {
    let logits = family.plan.buffer(a.logits);
    let dtype = mojo::dtype(logits.dtype);
    let width = vector_width(logits.dtype, &logits.shape[1]);
    let cols = mojo::dim(&logits.shape[1]);
    let split = family.split;
    let logits_ptr = address_pointer(logits.dtype, 0);
    let out_ptr = address_pointer(DType::SI32, 1);
    let pvals = address_pointer(DType::F32, 2);
    let pidxs = address_pointer(DType::SI32, 3);
    let grid_m = mojo::bound(&a.grid_m);
    emit_split_task_loops(
        w,
        family,
        &format!("Split-Argmax: base=[{grid_m}], split={split}"),
        (&a.grid_m, 1),
        |w| {
            emit_cta_waits(w, family);
            emit!(
                w,
                r#"
                argmax_rows_split[{dtype}, {width}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, LOADS_IN_FLIGHT, {split}](
                    {logits_ptr}, {pvals}, {pidxs},
                    pages.unsafe_bitcast[Float32](), pages.unsafe_offset(STRUCTURED_WARPS * 4).unsafe_bitcast[Int32](),
                    ti, {cols}, split_idx, tid,
                )
                "#
            );
        },
        |w| {
            emit!(
                w,
                r#"
                argmax_rows_merge[STRUCTURED_FIRST_WARP, {split}](
                    {pvals}, {pidxs}, {out_ptr}, ti, tid,
                )
                "#
            );
        },
    );
}

/// Emits both phases of split structured Tasks: the loop over parts, then the loop over merges.
///
/// `grid` is that of the whole Tasks. `part` waits for the Events of the Task and computes a part,
/// and `merge` runs when all parts of its Task are done. Both can use the coordinates `ti` and `tj`.
/// The number of the Task is `tile_idx` in a part and `mtask` in a merge, and that of the part
/// `split_idx`.
pub fn emit_split_task_loops(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    header: &str,
    (grid_m, grid_n): (&BoundExpr, i64),
    part: impl FnOnce(&mut SourceWriter),
    merge: impl FnOnce(&mut SourceWriter),
) {
    let grid_m = mojo::bound(grid_m);
    let coords = |task: &str| match grid_n {
        1 => (task.to_string(), "0".to_string()),
        _ => (
            format!("Int(UInt({task}) // UInt({grid_n}))"),
            format!("Int(UInt({task}) % UInt({grid_n}))"),
        ),
    };
    let base_tasks = match grid_n {
        1 => grid_m,
        _ => format!("{grid_m} * {grid_n}"),
    };
    let split = family.split;
    let (ti, tj) = coords("tile_idx");
    emit!(
        w,
        r#"
        # {header}
        var base_tasks = {base_tasks}
        var task = sm_id
        while task < base_tasks * {split}:
            var tile_idx = Int(UInt(task) % UInt(base_tasks))
            var split_idx = Int(UInt(task) // UInt(base_tasks))
            var ti = {ti}
            var tj = {tj}
        "#
    );
    w.indented(|w| {
        recording::emit_start_task(w, family, "task");
        part(w);
        emit_part_signal(w, family);
        recording::emit_end_task(w, family);
        emit!(w, "task += num_sms");
    });
    let (ti, tj) = coords("mtask");
    emit!(
        w,
        r#"
        var mtask = sm_id
        while mtask < base_tasks:
            var ti = {ti}
            var tj = {tj}
        "#
    );
    w.indented(|w| {
        recording::emit_start_merge(w, family);
        emit_parts_wait(w, family);
        merge(w);
        emit_cta_signals(w, family);
        recording::emit_end_task(w, family);
        emit!(w, "mtask += num_sms");
    });
}

/// Elements per load of a row of `cols` elements: as many as fit in 16 bytes, if that divides
/// the row.
fn vector_width(dtype: DType, cols: &Dim) -> usize {
    let widest = 16 / dtype.size_bytes();
    match cols {
        Dim::Static(n) if (*n as usize).is_multiple_of(widest) => widest,
        _ => 1,
    }
}
