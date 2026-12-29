//! `audit_<graph>`, for tests: cross-compiles every kernel to the PTX of its target, on any
//! host, and has `runtime.testing` check it, for example for spills.

use super::{
    Emission, bool_literal,
    family::LoweredFamily,
    gemm::{GemmForm, few_rows::FewRowProducts},
};
use crate::source::{SourceWriter, emit};

/// A kernel and what its PTX must contain.
struct AuditedKernel {
    name: String,
    has_events: bool,
    has_gemm: bool,
    has_tma_store: bool,
}

pub fn emit_audit(w: &mut SourceWriter, e: &Emission) {
    let graph = &e.plan.graph_name;
    let arch = e.generation.architecture();
    let form = |family: &LoweredFamily| {
        let gemm = family.task.as_gemm();
        gemm.map(|g| GemmForm::of(family.generation, family.task, g))
    };
    // A GEMM that is split or has few rows writes its result without TMA.
    let stores_by_tma = |family: &LoweredFamily| form(family) == Some(GemmForm::Whole);
    let multiplies_on_tensor_cores = |family: &LoweredFamily| {
        family.cache_ring.on_tensor_cores
            || form(family).is_some_and(|form| form != GemmForm::FewRows(FewRowProducts::Plain))
    };
    let mut kernels = vec![AuditedKernel {
        name: format!("{graph}_megakernel"),
        has_events: !e.plan.events.is_empty() || e.has_splits(),
        has_gemm: e.families.all.iter().any(multiplies_on_tensor_cores),
        has_tma_store: e.families.all.iter().any(stores_by_tma),
    }];
    if e.config.emit_baseline {
        kernels.extend(e.families.distinct().map(|family| AuditedKernel {
            name: format!("{graph}_baseline_k{}", family.id),
            has_events: family.split > 1,
            has_gemm: multiplies_on_tensor_cores(family),
            has_tma_store: stores_by_tma(family),
        }));
    }
    w.block(&format!("def audit_{graph}() raises:"), |w| {
        for (i, kernel) in kernels.iter().enumerate() {
            emit!(
                w,
                r#"
                var ptx_{i} = compile_info[{name}, target=get_gpu_target["{mojo}"]()]()
                audit_ptx("{name}", ptx_{i}.asm, "{ptx}", expect_events={events}, expect_gemm={gemm}, expect_tma_store={store})
                "#,
                mojo = arch.mojo,
                ptx = arch.ptx,
                name = kernel.name,
                events = bool_literal(kernel.has_events),
                gemm = bool_literal(kernel.has_gemm),
                store = bool_literal(kernel.has_tma_store),
            );
        }
    });
}
