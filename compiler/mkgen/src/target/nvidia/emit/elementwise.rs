//! Task families without a matrix product: sums over an axis and elementwise math.
//!
//! Every thread computes whole vectors of the result from HBM, without SMEM. The loads of a vector
//! are independent, so they are under way together.

use super::{
    family::{Address, LoweredFamily, address_pointer},
    structured::emit_task_loop,
};
use crate::{
    CodegenErr, mojo,
    plan::{BufferId, ElementAxis, ElementInput, ElementwiseTask},
    source::{SourceWriter, emit},
};

/// The addresses of a Task before its Events: what the sums read, what the epilogue reads, and the
/// result.
pub fn addresses(e: &ElementwiseTask) -> Vec<Address> {
    let inputs = e.summed.iter().chain(&e.inputs).map(|input| input.buffer);
    inputs.chain([e.out]).map(Address::Buffer).collect()
}

/// Emits `k<id>_sum<i>` and `k<id>_epilogue`, which the kernels and the CPU reference both call.
pub fn emit_math(w: &mut SourceWriter, id: usize, e: &ElementwiseTask) -> Result<(), CodegenErr> {
    let numbered = |name, count| (0..count).map(move |i| format!("{name}{i}"));
    let summed: Vec<String> = numbered("s", e.summed.len()).collect();
    for (i, f) in e.sums.iter().enumerate() {
        mojo::emit_elementwise_fn(w, &format!("k{id}_sum{i}"), &summed, f)?;
        w.blank();
        w.blank();
    }
    let params: Vec<String> = numbered("sum", e.sums.len())
        .chain(numbered("x", e.inputs.len()))
        .collect();
    mojo::emit_elementwise_fn(w, &format!("k{id}_epilogue"), &params, &e.epilogue)?;
    w.blank();
    w.blank();
    Ok(())
}

/// Emits `value`, the elements of the result at row `gr` and column `gc`. `load` spells the load of
/// input `i`, where those of the sums come first.
pub fn emit_value(
    w: &mut SourceWriter,
    id: usize,
    e: &ElementwiseTask,
    width: usize,
    load: impl Fn(usize, &ElementInput) -> String,
) {
    let mut args = Vec::new();
    for i in 0..e.sums.len() {
        emit!(w, "var sum{i} = SIMD[DType.float32, {width}](0)");
        args.push(format!("sum{i}"));
    }
    if !e.sums.is_empty() {
        w.block(&format!("for gs in range({}):", e.num_summed), |w| {
            for (i, input) in e.summed.iter().enumerate() {
                emit!(w, "var s{i} = {}", load(i, input));
            }
            let summed: Vec<String> = (0..e.summed.len()).map(|i| format!("s{i}")).collect();
            for i in 0..e.sums.len() {
                emit!(w, "sum{i} += k{id}_sum{i}[{width}]({})", summed.join(", "));
            }
        });
    }
    for (i, input) in e.inputs.iter().enumerate() {
        emit!(w, "var x{i} = {}", load(e.summed.len() + i, input));
        args.push(format!("x{i}"));
    }
    emit!(
        w,
        "var value = k{id}_epilogue[{width}]({})",
        args.join(", ")
    );
}

pub fn emit_loop(w: &mut SourceWriter, family: &LoweredFamily, e: &ElementwiseTask) {
    let plan = family.plan;
    let out = plan.buffer(e.out);
    let cols = mojo::dim(&out.shape[1]);
    let width = vector_width(family, e);
    let load = |i: usize, input: &ElementInput| {
        let buffer = plan.buffer(input.buffer);
        let (pointer, at) = (
            address_pointer(buffer.dtype, i),
            mojo::element(buffer, input),
        );
        if input.axes.last() == Some(&ElementAxis::Column) {
            format!("widen(load_aligned[{width}]({pointer}, {at}))")
        } else {
            format!("SIMD[DType.float32, {width}](widen(load_aligned[1]({pointer}, {at})))")
        }
    };
    let [grid_m, grid_n] = &e.grid;
    emit_task_loop(w, family, grid_m, mojo::bound(grid_n), e.bm, true, |w| {
        emit!(
            w,
            r#"
            var col0 = tj * {bn}
            var vecs_per_row = (min(col0 + {bn}, {cols}) - col0) // {width}
            var idx = tid - STRUCTURED_FIRST_WARP * WARP_SIZE
            while 0 <= idx < (row1 - row0) * vecs_per_row:
                var gr = row0 + idx // vecs_per_row
                var gc = col0 + idx % vecs_per_row * {width}
            "#,
            bn = e.bn,
        );
        w.indented(|w| {
            emit_value(w, family.id, e, width, load);
            emit!(
                w,
                r#"
                store_aligned[{width}]({out_ptr}, gr * {cols} + gc, value.cast[{dtype}]())
                idx += STRUCTURED_WARPS * WARP_SIZE
                "#,
                out_ptr = address_pointer(out.dtype, e.summed.len() + e.inputs.len()),
                dtype = mojo::dtype(out.dtype),
            );
        });
        emit!(w, "barrier()");
    });
}

/// Elements that a thread computes at once: as many f32 as fit in the 16 bytes of the widest load, if
/// that divides the tile and the rows of every buffer.
fn vector_width(family: &LoweredFamily, e: &ElementwiseTask) -> usize {
    const WIDEST: i64 = 4;
    let divides = |buffer: BufferId| {
        let [_, cols] = mojo::static_matrix(family.plan.buffer(buffer));
        cols.is_some_and(|cols| cols % WIDEST == 0)
    };
    // Rows of inputs that end in columns are as long as those of the result.
    if e.bn % WIDEST == 0 && divides(e.out) {
        WIDEST as usize
    } else {
        1
    }
}
