//! Structured Task families: each Task is one call of a kernel in `runtime.hopper`. This file
//! has the loop around the call, and the calls of the row lookup and of argmax; `attention.rs`
//! has the third.

use common::{DType, Dim};
use dialect_mkt::BoundExpr;

use super::{
    events::{emit_cta_signals, emit_cta_waits},
    family::{LoweredFamily, address_pointer},
    recording,
};
use crate::{
    mojo,
    plan::{ArgmaxTask, GatherTask},
    source::{SourceWriter, emit},
};

/// Emits the loop over a structured family's Tasks: wait, `call`, signal. The grid is
/// `[grid_m, grid_n]`, and `call` works on the rows `row0..row1` of Task `(ti, tj)`. It must end
/// with a barrier.
pub fn emit_task_loop(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    grid_m: &BoundExpr,
    grid_n: i64,
    tile_m: i64,
    call: impl FnOnce(&mut SourceWriter),
) {
    let result = family.plan.buffer(family.task.output());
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
        emit_cta_waits(w, family);
        call(w);
        emit_cta_signals(w, family);
        recording::emit_end_task(w, family);
        emit!(w, "task += num_sms");
    });
}

pub fn emit_gather(w: &mut SourceWriter, family: &LoweredFamily, g: &GatherTask) {
    let (table, indices) = (family.plan.buffer(g.table), family.plan.buffer(g.indices));
    emit_task_loop(w, family, &g.grid_m, 1, g.tile_m, |w| {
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
    emit_task_loop(w, family, &a.grid_m, 1, a.tile_m, |w| {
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

/// Elements per load of a row of `cols` elements: as many as fit in 16 bytes, if that divides
/// the row.
fn vector_width(dtype: DType, cols: &Dim) -> usize {
    let widest = 16 / dtype.size_bytes();
    match cols {
        Dim::Static(n) if (*n as usize).is_multiple_of(widest) => widest,
        _ => 1,
    }
}
