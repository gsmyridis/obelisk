//! `audit_<graph>`, for tests: cross-compiles every kernel to `sm_90a` PTX, on any host, and has
//! `obelisk_rt.testing` check it, for example for spills.

use super::{Emission, bool_literal, family::LoweredFamily, split::is_split};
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
    let is_gemm = |family: &LoweredFamily| family.task.as_gemm().is_some();
    // A split GEMM writes its result without TMA.
    let stores_by_tma = |family: &LoweredFamily| is_gemm(family) && !is_split(family);
    let mut kernels = vec![AuditedKernel {
        name: format!("{graph}_megakernel"),
        has_events: !e.plan.events.is_empty() || e.has_splits(),
        has_gemm: e.families.all.iter().any(is_gemm),
        has_tma_store: e.families.all.iter().any(stores_by_tma),
    }];
    if e.config.emit_baseline {
        kernels.extend(e.families.distinct().map(|family| AuditedKernel {
            name: format!("{graph}_baseline_k{}", family.id),
            has_events: is_split(family),
            has_gemm: is_gemm(family),
            has_tma_store: stores_by_tma(family),
        }));
    }
    w.block(&format!("def audit_{graph}() raises:"), |w| {
        for (i, kernel) in kernels.iter().enumerate() {
            emit!(
                w,
                r#"
                var ptx_{i} = compile_info[{name}, target=get_gpu_target["sm_90"]()]()
                audit_ptx("{name}", ptx_{i}.asm, expect_events={events}, expect_gemm={gemm}, expect_tma_store={store})
                "#,
                name = kernel.name,
                events = bool_literal(kernel.has_events),
                gemm = bool_literal(kernel.has_gemm),
                store = bool_literal(kernel.has_tma_store),
            );
        }
    });
}
