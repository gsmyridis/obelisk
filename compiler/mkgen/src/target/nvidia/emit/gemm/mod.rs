//! GEMM Task families: matrix products with a fused elementwise epilogue.
//!
//! - [`constants`]: sizes, layouts and descriptor types.
//! - [`channels`]: pages and mbarriers.
//! - [`stream`]: the loader's loop over `K`.
//! - [`whole`]: Tasks that one SM runs.
//! - [`split_k`]: Tasks that several SMs share.
//! - [`few_rows`]: Tasks with so few rows that they use no tensor cores.
//! - [`descriptors`]: the host function that builds the TMA descriptors.

pub mod channels;
pub mod constants;
pub mod descriptors;
pub mod few_rows;
pub mod split_k;
pub mod stream;
pub mod whole;

use common::DType;

use crate::{
    CodegenErr, mojo, plan::GemmTask, source::SourceWriter, target::nvidia::limits::SWIZZLE_SPAN,
};

/// Emits the elementwise math of a family, which the kernels and the CPU reference both call:
/// `k<id>_row_sum<i>` and `k<id>_epilogue`.
pub fn emit_math(w: &mut SourceWriter, id: usize, t: &GemmTask) -> Result<(), CodegenErr> {
    for (i, f) in t.row_sums.iter().enumerate() {
        let name = format!("k{id}_row_sum{i}");
        mojo::emit_elementwise_fn(w, &name, &["a".to_string()], f)?;
        w.blank();
        w.blank();
    }
    let numbered = |name, count| (0..count).map(move |i| format!("{name}{i}"));
    let params: Vec<String> = numbered("product", t.b.len())
        .chain(numbered("row_sum", t.row_sums.len()))
        .chain(numbered("side", t.side.len()))
        .collect();
    mojo::emit_elementwise_fn(w, &format!("k{id}_epilogue"), &params, &t.epilogue)?;
    w.blank();
    w.blank();
    Ok(())
}

/// Elements in one row of a swizzled panel.
fn panel_elems(dtype: DType) -> i64 {
    (SWIZZLE_SPAN / dtype.size_bytes()) as i64
}
