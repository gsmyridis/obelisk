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
    pipeline::ChooseConfigs,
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

/// Mojo expressions for the element at `row_at`, `at[1]` of the tile, or for a vector of
/// elements from there on.
pub struct Element {
    /// Its value in each product, as `Float32`.
    pub products: Vec<String>,
    /// The row sums of its row. Empty if [`ElementBody::uses_row_sums`] is false.
    pub row_sums: Vec<String>,
}

/// What [`Generation::emit_for_elements`] does with the elements that a thread holds. They lie on
/// one or two rows of the tile, and in consecutive pairs of columns.
pub trait ElementBody {
    /// Consecutive columns per element: 1 or 2.
    fn width(&self) -> usize;

    fn uses_row_sums(&self) -> bool {
        false
    }

    /// Emits what holds for a whole row, such as a test of its number, and `elements` inside of
    /// it. The row in the tile is in the variable `row_at`.
    ///
    /// A row beyond the end of the result is then skipped with one test, and not with one for
    /// each of its elements.
    fn emit_row(&self, w: &mut SourceWriter, elements: &mut dyn FnMut(&mut SourceWriter));

    fn emit_element(&self, w: &mut SourceWriter, element: &Element);
}

/// Emits the loop over Tasks, or nothing but the one part of a split Task, around what a service
/// warp does. The first argument runs before the loop, the second for every Task, given the number
/// of its stream steps.
pub type ServiceLoop<'a> =
    dyn Fn(&mut SourceWriter, &dyn Fn(&mut SourceWriter), &dyn Fn(&mut SourceWriter, &str)) + 'a;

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
    // Defaults
    // =======================================================================

    /// SMs of the largest common GPU.
    fn num_sms(&self) -> u32;

    /// Chooses the parameters of the earlier stages.
    fn choose_configs(&self) -> ChooseConfigs;

    /// The default of [`MegakernelConfig::loads_in_flight`](super::MegakernelConfig).
    fn loads_in_flight(&self) -> u32;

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

    /// Whether tensor cores compute the products of `t`, which has few rows, with the operands
    /// swapped. Otherwise the consumer's threads multiply.
    fn swaps_few_rows(&self, _t: &GemmTask) -> bool {
        false
    }

    /// Whether tensor cores take the weights of a product from registers. Then threads only have to
    /// decode those of 4 bits, and not to multiply them.
    fn multiplies_from_registers(&self) -> bool {
        false
    }

    /// Whether attention to cached tokens can run on tensor cores, if its heads have the shape for it
    /// (`CacheRing`). `CacheProducts` in the runtime needs WGMMA.
    fn attends_on_tensor_cores(&self) -> bool {
        false
    }

    /// Whether TMA streams the cached tokens of attention through SMEM, also for threads that then
    /// multiply them. Otherwise the threads load
    /// them into registers, which hold less, so that less is on its way at the same time.
    fn streams_caches(&self) -> bool {
        false
    }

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
    fn extra_mbarriers(&self, _t: &GemmTask) -> u32 {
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
        _emit_loop: &ServiceLoop,
    ) {
    }

    /// Emits what `@loader` does after the last page of the family, or of a split Task's part.
    fn emit_loader_end(&self, _w: &mut SourceWriter, _family: &LoweredFamily) {}

    /// Whether the consumer threads of a whole GEMM keep the row sums for the next Task, which often
    /// has the same rows. That is worth it if they have other work while the products run.
    fn keeps_row_sums(&self) -> bool;

    /// Emits what the consumer threads keep from one Task to the next. With `keep_row_sums` that
    /// includes the row sums.
    fn emit_consumer_start(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        keep_row_sums: bool,
    );

    /// Emits what the consumer threads do while the `num_steps` steps of the stream go by. After
    /// it, they can read the products and the row sums.
    ///
    /// `reuse_row_sums` is a condition under which the kept row sums are still right, because the
    /// Task before had the same rows. Without it the sums are computed anew.
    fn emit_accumulation(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        num_steps: &str,
        reuse_row_sums: Option<&str>,
    );

    /// Emits loops over the elements of the tile that this consumer thread holds, around `body`.
    fn emit_for_elements(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        body: &dyn ElementBody,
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
