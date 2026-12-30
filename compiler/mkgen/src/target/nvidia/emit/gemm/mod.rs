//! GEMM Task families: matrix products with a fused elementwise epilogue.
//!
//! - [`constants`]: sizes, layouts and descriptor types.
//! - [`channels`]: pages and mbarriers.
//! - [`stream`]: the loader's loop over `K`.
//! - [`whole`]: Tasks that one SM runs.
//! - [`split_k`]: Tasks that several SMs share.
//! - [`few_rows`]: Tasks with fewer rows than tensor cores compute at once.
//! - [`shared_rhs`]: Tasks whose rows choose a right operand each, computed together if they chose
//!   the same.
//! - [`descriptors`]: the host function that builds the TMA descriptors.
//!
//! [`GemmForm`] says which of the four templates a family uses.

pub mod channels;
pub mod constants;
pub mod descriptors;
pub mod few_rows;
pub mod shared_rhs;
pub mod split_k;
pub mod stream;
pub mod whole;

use common::DType;

use self::few_rows::FewRowProducts;
use super::family::LoweredFamily;
use crate::{
    CodegenErr, mojo,
    plan::{GemmTask, TaskFamily},
    source::SourceWriter,
    target::nvidia::{generation::Generation, limits::SWIZZLE_SPAN},
};

/// How the Tasks of a GEMM family are computed. Their pages, mbarriers and template follow from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmForm {
    Whole,
    /// Several SMs share the stream steps of a Task.
    Split,
    FewRows(FewRowProducts),
    /// An SM runs the Tasks of all rows that read the same right operand together.
    SharedRhs,
}

impl GemmForm {
    /// The form of `task`, whose kind is `t`.
    pub fn of(generation: &dyn Generation, task: &TaskFamily, t: &GemmTask) -> Self {
        if shared_rhs::applies(generation, task, t) {
            return Self::SharedRhs;
        }
        match FewRowProducts::of(generation, t) {
            Some(products) => Self::FewRows(products),
            None if task.split.is_some() => Self::Split,
            None => Self::Whole,
        }
    }
}

/// Emits the loops over the family's Tasks.
pub fn emit_loops(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    match GemmForm::of(family.generation, family.task, t) {
        GemmForm::Whole => whole::emit_loop(w, family, t),
        GemmForm::Split => split_k::emit_loops(w, family, t),
        GemmForm::FewRows(products) => few_rows::emit_loop(w, family, t, products),
        GemmForm::SharedRhs => shared_rhs::emit_loop(w, family, t),
    }
}

/// Emits the elementwise math of a family, which the kernels and the CPU reference both call:
/// `k<id>_row_sum<i>`, `k<id>_lhs_map` and `k<id>_epilogue`.
pub fn emit_math(w: &mut SourceWriter, id: usize, t: &GemmTask) -> Result<(), CodegenErr> {
    for (i, f) in t.row_sums.iter().enumerate() {
        let name = format!("k{id}_row_sum{i}");
        mojo::emit_elementwise_fn(w, &name, &["a".to_string()], f)?;
        w.blank();
        w.blank();
    }
    let numbered = |name, count| (0..count).map(move |i| format!("{name}{i}"));
    if let Some(map) = &t.lhs_map {
        let factors = numbered("factor", map.factors.len());
        let params: Vec<String> = std::iter::once("a".to_string()).chain(factors).collect();
        mojo::emit_elementwise_fn(w, &format!("k{id}_lhs_map"), &params, &map.function)?;
        w.blank();
        w.blank();
    }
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
