//! What Blackwell does its own way: `tcgen05` and tensor memory.
//!
//! One thread issues the products of the whole CTA, and they accumulate in tensor memory, which
//! the kernel allocates once. So a third service warp takes the pages from the loader, and the
//! consumer warpgroup only sums rows meanwhile. Then it reads the products a few columns at a
//! time and runs the epilogue:
//!
//! ```text
//! warp 0  @loader     TMA: HBM -> pages
//! warp 1  @storer     TMA: result page -> HBM
//! warp 2  products    pages -> tensor memory
//! 4 .. 7  @consumer   row sums; then tensor memory -> epilogue -> result page
//! ```
//!
//! Products finish asynchronously. The hardware itself arrives at an mbarrier when all products
//! issued before a commit are done: at the "empty" mbarrier of a page, and, for the last step,
//! at one that says that the results can be read. The order of steps between threads is:
//!
//! ```text
//! warp 2:   mma ... mma, commit ─► products done ─► consumer: read, fence, barrier() ─► next Task
//! warp 2:   commit ─► page empty ─► loader refills it, or drains the ring at the end of the Task
//! ```
//!
//! The loader drains because the next Task initializes the mbarriers again, and NVIDIA does not say
//! that commits arrive in the order they were issued. So the results can be ready while the arrival
//! for a page is still on its way, and it would then count for a page of the next Task. In a
//! simulation with such late arrivals and two Tasks in a row, a third of the runs without the drain
//! read a wrong page or hung, and none with it did.

use super::{
    limits::{MAX_REGS_PER_THREAD, MAX_TENSOR_MEMORY_COLUMNS, MIN_TENSOR_MEMORY_COLUMNS, NUM_SMS},
    policy::choose_configs,
};
use crate::{
    CodegenErr, mojo,
    pipeline::ChooseConfigs,
    plan::{GemmTask, MegakernelPlan, TaskFamily},
    source::{SourceWriter, emit},
    target::nvidia::{
        cta::CtaLayout,
        emit::{
            family::LoweredFamily,
            gemm::channels::{ChannelUse, PlacedChannel, streamed},
            recording::{self, PAGE_WAITS},
        },
        generation::{Architecture, Element, ElementBody, Generation, ServiceLoop, SummedRow},
        limits::{THREADS_PER_WARP, WARPS_PER_WG},
    },
};

pub struct Blackwell;

impl Generation for Blackwell {
    fn architecture(&self) -> Architecture {
        Architecture {
            name: "Blackwell",
            ptx: "sm_100a",
            mojo: "sm_100a",
            mma: "tcgen05",
        }
    }

    // =======================================================================
    // Defaults
    // =======================================================================

    fn num_sms(&self) -> u32 {
        NUM_SMS
    }

    fn choose_configs(&self) -> ChooseConfigs {
        choose_configs
    }

    fn loads_in_flight(&self) -> u32 {
        16
    }

    // =======================================================================
    // Limits
    // =======================================================================

    /// Groups of 8 query heads and windows of 16 tokens fit. Larger ones were not tried.
    fn attention_products(&self) -> usize {
        128
    }

    fn cta_without_gemms(&self) -> CtaLayout {
        CtaLayout {
            consumer_wgs: 1,
            service_regs: MAX_REGS_PER_THREAD,
            consumer_regs: MAX_REGS_PER_THREAD,
            smem_bytes: 0,
        }
    }

    /// Registers do not move between warpgroups, so all threads get what the largest role needs.
    fn launch_regs(&self, cta: &CtaLayout) -> u32 {
        cta.service_regs.max(cta.consumer_regs)
    }

    fn check_register_split(&self, _cta: &CtaLayout, _task: &str) -> Result<(), CodegenErr> {
        Ok(())
    }

    fn check_gemm(&self, task: &str, t: &GemmTask) -> Result<(), CodegenErr> {
        for (role, budget) in t.role_budgets() {
            if !(1..=MAX_REGS_PER_THREAD).contains(&budget.regs) {
                return Err(CodegenErr::unsupported(format!(
                    "task `@{task}` {role} budget of {} registers is not in 1..={MAX_REGS_PER_THREAD}",
                    budget.regs
                )));
            }
        }
        if t.consumer.warps != WARPS_PER_WG {
            return Err(CodegenErr::unsupported(format!(
                "task `@{task}` asks for {} consumer warps; on Blackwell the {WARPS_PER_WG} warps of one warpgroup read tensor memory",
                t.consumer.warps
            )));
        }
        if !matches!(t.bm, 64 | 128) {
            return Err(CodegenErr::invalid_mma_shape(
                task,
                t,
                "BM must be 64 or 128, the rows of one tcgen05.mma",
            ));
        }
        let columns = product_columns(t);
        if columns > MAX_TENSOR_MEMORY_COLUMNS {
            return Err(CodegenErr::unsupported(format!(
                "task `@{task}` accumulates {} product(s) in {columns} columns of tensor memory, of which there are {MAX_TENSOR_MEMORY_COLUMNS}",
                t.b.len()
            )));
        }
        Ok(())
    }

    /// Whether a swapped product takes less time than the consumer's threads.
    ///
    /// The threads take time for each weight that they read, and then for each row. A swapped product
    /// takes the same time for any tile that fits, so it pays for tiles that are wide or high enough.
    /// The numbers are thousandths of a clock per element of the inner dimension. They were fitted to
    /// the timelines of Qwen3-1.7B on a B200, with 1 and 4 rows and tiles of 16 to 48 columns.
    fn swaps_few_rows(&self, t: &GemmTask) -> bool {
        let plain = t.bn * (49 + 15 * t.bm);
        let swapped = 2300 * (t.bn as u64).div_ceil(128) as i64;
        swapped < plain
    }

    fn streams_caches(&self) -> bool {
        true
    }

    // =======================================================================
    // Around the Tasks
    // =======================================================================

    fn emit_imports(&self, w: &mut SourceWriter) {
        w.template(
            r#"
            from max.gpu.compute.arch.mma_nvidia_sm100 import mma_arrive
            from max.gpu.compute.arch.tcgen05 import (
                tcgen05_fence_after,
                tcgen05_fence_before,
                tcgen05_load_wait,
            )
            from runtime.nvidia import (
                LOAD_COLUMNS,
                allocate_tensor_memory,
                cells_per_load,
                free_tensor_memory,
                full_row_sum,
                load_product,
                multiply_pages,
                product_coord,
                row_sum_of_cells,
                shared_row_offset,
                threads_per_row,
            )
            "#,
        );
    }

    fn emit_constants(&self, w: &mut SourceWriter, plan: &MegakernelPlan, _cta: &CtaLayout) {
        let gemms = plan.tasks.iter().filter_map(TaskFamily::as_gemm);
        let columns = gemms.map(|t| num_slots(t) * product_columns(t));
        let columns = columns.max().unwrap_or(0);
        let columns = columns.next_power_of_two().max(MIN_TENSOR_MEMORY_COLUMNS);
        emit!(w, "comptime TENSOR_MEMORY_COLUMNS = {columns}");
    }

    fn emit_kernel_start(&self, w: &mut SourceWriter, has_gemms: bool) {
        if has_gemms {
            w.template(
                r#"
                # Where products accumulate, shared by every Task family.
                var tensor_memory = allocate_tensor_memory[TENSOR_MEMORY_COLUMNS](Int(warp_id()))

                "#,
            );
        }
    }

    fn emit_kernel_end(&self, w: &mut SourceWriter, has_gemms: bool) {
        if has_gemms {
            emit!(
                w,
                "free_tensor_memory[TENSOR_MEMORY_COLUMNS](tensor_memory, Int(warp_id()))"
            );
        }
    }

    fn gemm_parameter(&self) -> Option<(&'static str, &'static str)> {
        Some(("tensor_memory", "UInt32"))
    }

    // =======================================================================
    // Inside a GEMM Task
    // =======================================================================

    fn emit_gemm_constants(&self, _w: &mut SourceWriter, _family: &LoweredFamily, _t: &GemmTask) {}

    /// For every slot of tensor memory, one mbarrier that says that its products can be read and
    /// one that says that they were.
    fn extra_mbarriers(&self, t: &GemmTask) -> u32 {
        2 * num_slots(t)
    }

    fn emit_extra_mbarrier_init(&self, w: &mut SourceWriter, t: &GemmTask) {
        emit!(
            w,
            r#"
            comptime for slot in range({slots}):
                {done}.init(1)
                {read}.init({threads})
            "#,
            slots = num_slots(t),
            done = products_done(t, "slot"),
            read = products_read(t, "slot"),
            threads = t.consumer.warps * THREADS_PER_WARP,
        );
    }

    /// The commit arrives once. For the row sums, every consumer thread reads the pages of A too.
    fn page_arrivals(&self, channel: &PlacedChannel, t: &GemmTask) -> String {
        if channel.usage == ChannelUse::Lhs && !t.row_sums.is_empty() {
            format!("1 + K{}_CONSUMER_THREADS", channel.id)
        } else {
            "1".to_string()
        }
    }

    fn emit_service_branches(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        emit_loop: &ServiceLoop,
    ) {
        w.block("elif wid == 2:", |w| {
            emit!(w, "# Issues the products (SMEM -> tensor memory)");
            w.block("if elect_one_sync():", |w| {
                emit_loop(
                    w,
                    &|w| {
                        for channel in streamed(&family.channels) {
                            channel.emit_cursor(w, 0);
                        }
                        emit_slot_cursor(w, 1);
                    },
                    &|w, num_steps| emit_products(w, family, t, num_steps),
                );
            });
        });
    }

    fn emit_loader_end(&self, w: &mut SourceWriter, family: &LoweredFamily) {
        emit!(
            w,
            "# The next family reuses the mbarriers, so wait for the arrivals still on their way."
        );
        for channel in streamed(&family.channels) {
            let depth = format!("K{}_DEPTH_{}", channel.id, channel.upper());
            w.block(&format!("for _ in range({depth}):"), |w| {
                emit!(w, "{}.wait({}_phase)", channel.empty(), channel.label);
                channel.emit_advance(w);
            });
        }
    }

    /// The consumer has nothing else to do while the products run. Keeping the sums also made
    /// `ptxas` spill registers in the megakernel of one of the test graphs.
    fn keeps_row_sums(&self) -> bool {
        false
    }

    fn emit_consumer_start(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        _keep_row_sums: bool,
    ) {
        emit_slot_cursor(w, 0);
        if !t.row_sums.is_empty() {
            family.channels[0].emit_cursor(w, 0);
        }
    }

    /// Leaves the row sums in `row_share<i>`. The products stay in tensor memory.
    fn emit_accumulation(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        num_steps: &str,
        _reuse_row_sums: Option<&str>,
    ) {
        if !t.row_sums.is_empty() {
            emit_row_sums(w, family, t, num_steps);
        }
        emit!(w, "{}.wait(slot_phase)", products_done(t, "slot"));
        emit!(w, "tcgen05_fence_after()");
    }

    fn emit_for_elements(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        body: &dyn ElementBody,
    ) {
        let id = family.id;
        let num_row_sums = if body.uses_row_sums() {
            t.row_sums.len()
        } else {
            0
        };
        for i in 0..num_row_sums {
            emit!(
                w,
                "var row_sum{i} = row_sum_of_cells[K{id}_BM](row_share{i}, tid_in_wg)"
            );
        }
        let product = |i: usize| match body.width() {
            1 => format!("product{i}[cell]"),
            _ => format!("SIMD[DType.float32, 2](product{i}[cell], product{i}[cell + 1])"),
        };
        let element = Element {
            products: (0..t.b.len()).map(product).collect(),
            row_sums: (0..num_row_sums)
                .map(|i| format!("row_sum{i}[row_half]"))
                .collect(),
        };
        let header = format!("comptime for first_column in range(0, K{id}_BN, LOAD_COLUMNS):");
        w.block(&header, |w| {
            for i in 0..t.b.len() {
                emit!(
                    w,
                    "var product{i} = load_product[K{id}_BM]({}, first_column, tid_in_wg)",
                    product_address(id, t, i)
                );
            }
            emit!(w, "tcgen05_load_wait()");
            // With 64 rows a thread holds two of them, and its cells take turns between the rows
            // in pairs. See `product_coord`.
            let header = format!("comptime for row_half in range(threads_per_row[K{id}_BM]):");
            w.block(&header, |w| {
                emit!(
                    w,
                    "var row_at = product_coord[K{id}_BM, row_half * 2](first_column, tid_in_wg)[0]"
                );
                body.emit_row(w, &mut |w| {
                    emit!(
                        w,
                        r#"
                        comptime rows_held = threads_per_row[K{id}_BM]
                        comptime for pair in range(cells_per_load[K{id}_BM] // (2 * rows_held)):
                            comptime for p in range(0, 2, {width}):
                                comptime cell = (pair * rows_held + row_half) * 2 + p
                                var at = product_coord[K{id}_BM, cell](first_column, tid_in_wg)
                        "#,
                        width = body.width(),
                    );
                    w.indented(|w| w.indented(|w| body.emit_element(w, &element)));
                });
            });
        });
        // The products that come next in this slot must not overtake the reads.
        emit!(w, "tcgen05_fence_before()");
        emit!(w, "_ = {}.arrive()", products_read(t, "slot"));
        emit_slot_advance(w, t);
    }

    fn emit_for_summed_rows(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        body: &dyn Fn(&mut SourceWriter, &SummedRow),
    ) {
        let id = family.id;
        emit!(w, "var lr = tid_in_wg // threads_per_row[K{id}_BM]");
        for i in 0..t.row_sums.len() {
            emit!(w, "var full{i} = full_row_sum[K{id}_BM](row_share{i})");
        }
        let row = SummedRow {
            condition: (t.bm == 64).then_some("(tid_in_wg & 1) == 0"),
            sums: (0..t.row_sums.len()).map(|i| format!("full{i}")).collect(),
        };
        body(w, &row);
    }
}

/// Columns of tensor memory that the products of one Task take.
fn product_columns(t: &GemmTask) -> u32 {
    t.b.len() as u32 * t.bn as u32
}

/// How many Tasks have products in tensor memory at the same time.
///
/// With two slots the products of the next Task run while the epilogue reads those of this one. A
/// part of a split Task has no next Task, because its threads meet at a barrier.
fn num_slots(t: &GemmTask) -> u32 {
    if t.storer.is_none() {
        1
    } else {
        (MAX_TENSOR_MEMORY_COLUMNS / product_columns(t).max(1)).clamp(1, 2)
    }
}

/// Where product `i` of the current slot of family `id` is in tensor memory.
fn product_address(id: usize, t: &GemmTask, i: usize) -> String {
    let products = t.b.len();
    format!("tensor_memory + UInt32((slot * {products} + {i}) * K{id}_BN)")
}

/// The mbarrier on which the consumer waits for the products in a slot.
fn products_done(t: &GemmTask, slot: &str) -> String {
    format!("mbars[unsafe_offset={} + {slot}]", t.num_page_mbarriers())
}

/// The mbarrier on which the products wait until the consumer has read what was in the slot.
fn products_read(t: &GemmTask, slot: &str) -> String {
    let first = t.num_page_mbarriers() + num_slots(t);
    format!("mbars[unsafe_offset={first} + {slot}]")
}

/// Emits a cursor over the slots, which works as that of a channel's pages.
fn emit_slot_cursor(w: &mut SourceWriter, phase: u32) {
    emit!(w, "var slot = 0");
    emit!(w, "var slot_phase: UInt32 = {phase}");
}

fn emit_slot_advance(w: &mut SourceWriter, t: &GemmTask) {
    emit!(
        w,
        r#"
        slot += 1
        if slot == {}:
            slot = 0
            slot_phase ^= 1
        "#,
        num_slots(t)
    );
}

/// Emits the products of one Task, for the thread that issues them.
fn emit_products(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, num_steps: &str) {
    let id = family.id;
    let channels = streamed(&family.channels);
    let page = |channel: &PlacedChannel| {
        let stage = format!("{}_stage", channel.label);
        format!("pages.unsafe_offset({})", channel.page_offset_at(&stage))
    };
    emit!(w, "{}.wait(slot_phase)", products_read(t, "slot"));
    emit!(w, "tcgen05_fence_after()");
    recording::emit_page_timer(w, family);
    w.block(&format!("for step in range({num_steps}):"), |w| {
        recording::emit_timed(w, family, PAGE_WAITS, |w| {
            for channel in channels.clone() {
                emit!(w, "{}.wait({}_phase)", channel.full(), channel.label);
            }
        });
        let mut operands = channels.clone();
        let a = operands.next().expect("`place_channels` puts A first");
        for (i, b) in operands.enumerate() {
            emit!(
                w,
                r#"
                multiply_pages[K{id}_A_DTYPE, K{id}_BM, K{id}_BN, K{id}_BK]({a}, {b}, {product}, accumulate=step > 0)
                mma_arrive[1](Pointer(to={empty}))
                "#,
                a = page(a),
                b = page(b),
                product = product_address(id, t, i),
                empty = b.empty(),
            );
        }
        emit!(w, "mma_arrive[1](Pointer(to={}))", a.empty());
        for channel in channels.clone() {
            channel.emit_advance(w);
        }
    });
    emit!(w, "mma_arrive[1](Pointer(to={}))", products_done(t, "slot"));
    emit_slot_advance(w, t);
    recording::emit_page_waits(w, family);
}

/// Emits the stream loop of the consumer threads, which sum the rows of A from the pages that
/// the products read at the same time. Rows that are only padding are left out.
fn emit_row_sums(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, num_steps: &str) {
    let id = family.id;
    let a = &family.channels[0];
    let total_rows = mojo::dim(&family.plan.buffer(t.store.buffer).shape[0]);
    emit!(w, "# Row sums of A, computed while the products run.");
    for i in 0..t.row_sums.len() {
        emit!(w, "var row_share{i} = Float32(0)");
    }
    emit!(
        w,
        "var sums_row = ti * K{id}_BM + tid_in_wg // threads_per_row[K{id}_BM] < {total_rows}"
    );
    w.block(&format!("for _ in range({num_steps}):"), |w| {
        emit!(
            w,
            r#"
            {full}.wait(a_phase)
            if sums_row:
                var a_elems = pages.unsafe_offset({offset}).unsafe_bitcast[Scalar[K{id}_A_DTYPE]]()
                comptime for vec in range(K{id}_BK // (threads_per_row[K{id}_BM] * K{id}_VEC_ELEMS)):
                    var a_vec = widen(a_elems.unsafe_load[width=K{id}_VEC_ELEMS, alignment=16](shared_row_offset[K{id}_BM, K{id}_PANEL_ELEMS, vec](tid_in_wg)))
            "#,
            full = a.full(),
            offset = a.page_offset_at("a_stage"),
        );
        for i in 0..t.row_sums.len() {
            emit!(
                w,
                "        row_share{i} += k{id}_row_sum{i}[K{id}_VEC_ELEMS](a_vec).reduce_add()"
            );
        }
        emit!(w, "_ = {}.arrive()", a.empty());
        a.emit_advance(w);
    });
}
