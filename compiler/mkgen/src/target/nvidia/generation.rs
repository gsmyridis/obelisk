//! What one generation of NVIDIA GPUs does differently from the next.
//!
//! The megakernel has the same shape on all of them: Tasks, Events, roles, and pages that TMA
//! fills. How matrices are multiplied changes with the hardware, and with it where the products
//! accumulate, which threads take part and how registers are divided. The shared templates call a
//! [`Generation`] for those parts.

use super::{
    cta::CtaLayout,
    emit::{family::LoweredFamily, gemm::channels::PlacedChannel},
};
use crate::{
    CodegenErr,
    plan::{GemmTask, MegakernelPlan},
    source::SourceWriter,
};

/// How a generation is called.
#[derive(Debug, Clone, Copy)]
pub struct Architecture {
    /// Such as `Hopper`.
    pub name: &'static str,
    /// The PTX target of the kernels, such as `sm_90a`.
    pub ptx: &'static str,
    /// What Mojo calls that target, such as `sm_90`.
    pub mojo: &'static str,
    /// The instruction that multiplies matrices, for messages.
    pub mma: &'static str,
}

/// Mojo expressions for one element of the tile. See [`Generation::emit_for_elements`].
pub struct Element {
    /// Its value in each product, as `Float32`.
    pub products: Vec<String>,
    /// The row sums of its row. Empty if they were not asked for.
    pub row_sums: Vec<String>,
}

/// Mojo expressions for one row of the tile. See [`Generation::emit_for_summed_rows`].
pub struct SummedRow {
    /// Whether this thread has to use the sums, if several threads have the same.
    pub condition: Option<&'static str>,
    /// Each row sum, as `Float32`.
    pub sums: Vec<String>,
}

/// The limits and templates that depend on the generation.
pub trait Generation {
    fn architecture(&self) -> Architecture;

    // =======================================================================
    // Limits
    // =======================================================================

    /// The CTA of a megakernel that multiplies no matrices.
    fn cta_without_gemms(&self) -> CtaLayout;

    /// Registers per thread at launch, when all have the same number.
    fn launch_regs(&self, cta: &CtaLayout) -> u32;

    /// Checks how `cta` divides its registers among the warpgroups. That they fit in the register
    /// file is checked for all generations. `task` is the family that an error names.
    fn check_register_split(&self, cta: &CtaLayout, task: &str) -> Result<(), CodegenErr>;

    /// Checks the register budgets, the consumer's warps and the tile of a GEMM, beyond what
    /// all generations require.
    fn check_gemm(&self, task: &str, t: &GemmTask) -> Result<(), CodegenErr>;

    // =======================================================================
    // Around the Tasks
    // =======================================================================

    /// Emits the imports that only this generation's templates use.
    fn emit_imports(&self, w: &mut SourceWriter);

    /// Emits the constants that only this generation's templates use.
    fn emit_constants(&self, w: &mut SourceWriter, plan: &MegakernelPlan, cta: &CtaLayout);

    /// An entry for the `@__llvm_metadata` of every kernel.
    fn kernel_metadata(&self, _cta: &CtaLayout) -> Option<String> {
        None
    }

    /// Emits what every thread does once, before the first Task. `has_gemms` says whether the
    /// kernel multiplies matrices.
    fn emit_kernel_start(&self, w: &mut SourceWriter, has_gemms: bool);

    /// Emits what every thread does once, after the last Task.
    fn emit_kernel_end(&self, _w: &mut SourceWriter, _has_gemms: bool) {}

    /// Name and type of a variable from [`emit_kernel_start`](Self::emit_kernel_start) that GEMM
    /// Tasks take as a parameter.
    fn gemm_parameter(&self) -> Option<(&'static str, &'static str)> {
        None
    }

    // =======================================================================
    // Inside a GEMM Task
    // =======================================================================

    /// Emits the constants of the family that only this generation's templates use.
    fn emit_gemm_constants(&self, w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask);

    /// Mbarriers of a GEMM besides the two of every page. They come after those.
    fn extra_mbarriers(&self) -> u32 {
        0
    }

    /// Emits the initialization of the [`extra_mbarriers`](Self::extra_mbarriers).
    fn emit_extra_mbarrier_init(&self, _w: &mut SourceWriter, _t: &GemmTask) {}

    /// How many arrivals say that the products are done with a page of `channel`, which is
    /// streamed.
    fn page_arrivals(&self, channel: &PlacedChannel, t: &GemmTask) -> String;

    /// Emits branches `elif wid == ...` for service warps that are neither `@loader` nor
    /// `@storer`.
    fn emit_service_branches(
        &self,
        _w: &mut SourceWriter,
        _family: &LoweredFamily,
        _t: &GemmTask,
        _num_steps: &str,
    ) {
    }

    /// Emits what `@loader` does after its last page.
    fn emit_loader_end(&self, _w: &mut SourceWriter, _family: &LoweredFamily) {}

    /// Emits what the consumer threads do while the `num_steps` steps of the stream go by. After
    /// it, they can read the products and the row sums.
    fn emit_accumulation(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        num_steps: &str,
    );

    /// Emits loops over the elements of the tile that this consumer thread holds, around `body`.
    /// There, `at` is the element's row and column in the tile.
    fn emit_for_elements(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        with_row_sums: bool,
        body: &dyn Fn(&mut SourceWriter, &Element),
    );

    /// Emits a loop over the rows of the tile that this consumer thread sums, around `body`.
    /// There, `lr` is the row in the tile.
    fn emit_for_summed_rows(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        body: &dyn Fn(&mut SourceWriter, &SummedRow),
    );
}
