//! What Hopper does its own way: WGMMA.
//!
//! A `wgmma.mma_async` is issued by all threads of a warpgroup and adds to their registers. So
//! the consumer warpgroups issue the products, hold them and need most of the registers, which
//! `setmaxnreg` takes from the service warpgroup.

use super::{
    limits::{NUM_SMS, SETMAXNREG_RANGE, SETMAXNREG_STEP},
    policy::choose_configs,
};
use crate::{
    CodegenErr, mojo,
    pipeline::ChooseConfigs,
    plan::{GemmTask, MegakernelPlan},
    source::{SourceWriter, emit},
    target::nvidia::{
        cta::CtaLayout,
        emit::{
            family::LoweredFamily,
            gemm::channels::{PlacedChannel, streamed},
            recording::{self, PAGE_WAITS},
        },
        generation::{Architecture, Element, ElementBody, Generation, SummedRow},
        limits::{MIN_MMA_ROWS, THREADS_PER_WG, WARPS_PER_WG},
    },
};

pub struct Hopper;

impl Generation for Hopper {
    fn architecture(&self) -> Architecture {
        Architecture {
            name: "Hopper",
            ptx: "sm_90a",
            mojo: "sm_90",
            mma: "WGMMA",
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
        8
    }

    // =======================================================================
    // Limits
    // =======================================================================

    fn cta_without_gemms(&self) -> CtaLayout {
        // The origin of the budgets is not recorded.
        CtaLayout {
            consumer_wgs: 1,
            loader_wgs: 0,
            service_regs: 40,
            consumer_regs: 128,
            smem_bytes: 0,
        }
    }

    /// The average of the budgets, rounded up to what `setmaxnreg` can count. The budgets are
    /// taken from this pool, and a pool that is too small would make the consumers wait for
    /// registers forever.
    fn launch_regs(&self, cta: &CtaLayout) -> u32 {
        cta.regs()
            .div_ceil(cta.threads())
            .next_multiple_of(SETMAXNREG_STEP)
    }

    fn check_register_split(&self, cta: &CtaLayout, task: &str) -> Result<(), CodegenErr> {
        // The kernel shrinks the service warpgroup and grows the consumers, and `setmaxnreg` is
        // undefined in the other direction.
        if cta.service_regs > cta.consumer_regs {
            return Err(CodegenErr::unsupported(format!(
                "task family `@{task}` makes the service warps need {} registers and the consumers {}; Hopper codegen only moves registers to the consumers",
                cta.service_regs, cta.consumer_regs
            )));
        }
        Ok(())
    }

    fn check_gemm(&self, task: &str, t: &GemmTask) -> Result<(), CodegenErr> {
        for (role, budget) in t.role_budgets() {
            let regs = budget.regs;
            if !SETMAXNREG_RANGE.contains(&regs) || !regs.is_multiple_of(SETMAXNREG_STEP) {
                return Err(CodegenErr::unsupported(format!(
                    "task `@{task}` {role} budget of {regs} registers is not a multiple of {SETMAXNREG_STEP} in {SETMAXNREG_RANGE:?}, which setmaxnreg requires"
                )));
            }
        }
        // The consumer warpgroups split the rows of the tile evenly.
        let rows_per_mma = i64::from(t.consumer.warps / WARPS_PER_WG) * MIN_MMA_ROWS;
        if t.bm <= 0 || t.bm % rows_per_mma != 0 {
            return Err(CodegenErr::invalid_mma_shape(
                task,
                t,
                "BM must be a positive multiple of consumer_wgs * 64",
            ));
        }
        // Every consumer thread holds its share of each product, one f32 per register. More than
        // the budget would spill to local memory inside the stream loop.
        let accum_regs = t.b.len() as i64 * (t.bm / rows_per_mma) * fragment_size(t);
        if accum_regs >= i64::from(t.consumer.regs) {
            return Err(CodegenErr::unsupported(format!(
                "task `@{task}` accumulates {} product(s) in {accum_regs} registers per thread, over its budget of {}",
                t.b.len(),
                t.consumer.regs
            )));
        }
        Ok(())
    }

    fn multiplies_from_registers(&self) -> bool {
        true
    }

    fn attends_on_tensor_cores(&self) -> bool {
        true
    }

    // =======================================================================
    // Around the Tasks
    // =======================================================================

    fn emit_imports(&self, w: &mut SourceWriter) {
        w.template(
            r#"
            from max.gpu.intrinsics import warpgroup_reg_alloc, warpgroup_reg_dealloc
            from layout import stack_allocation
            from layout.tensor_core_async import TensorCoreAsync
            from runtime.nvidia import (
                MAX_REGISTERS_METADATA,
                Mxfp4Products,
                PageCursor,
                RowGroups,
                half_row_offset,
                share_row_sum,
                summed_row,
                total_of_shares,
                wgmma_fragment_coord,
            )
            "#,
        );
    }

    fn emit_constants(&self, w: &mut SourceWriter, _plan: &MegakernelPlan, cta: &CtaLayout) {
        emit!(w, "comptime SERVICE_REGS = {}", cta.service_regs);
        emit!(w, "comptime CONSUMER_REGS = {}", cta.consumer_regs);
    }

    fn kernel_metadata(&self, cta: &CtaLayout) -> Option<String> {
        // `setmaxnreg` draws from the registers that all threads together have at launch.
        Some(format!(
            "MAX_REGISTERS_METADATA=__mlir_attr.`{} : i32`",
            self.launch_regs(cta)
        ))
    }

    fn emit_kernel_start(&self, w: &mut SourceWriter, _has_gemms: bool) {
        w.template(
            r#"
            # Move registers from the service warpgroup to the consumers, once.
            if Int(warp_id()) < SERVICE_WARPS:
                warpgroup_reg_dealloc[SERVICE_REGS]()
            else:
                warpgroup_reg_alloc[CONSUMER_REGS]()

            "#,
        );
    }

    // =======================================================================
    // Inside a GEMM Task
    // =======================================================================

    fn emit_gemm_constants(&self, w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
        let id = family.id;
        let consumer_wgs = i64::from(t.consumer.warps / WARPS_PER_WG);
        emit!(
            w,
            r#"
            comptime K{id}_NUM_M_MMAS = {num_m_mmas}
            comptime K{id}_C_FRAG_SIZE = {fragment}
            comptime K{id}_C_REG_LAYOUT = row_major[K{id}_NUM_M_MMAS, K{id}_C_FRAG_SIZE]()
            "#,
            num_m_mmas = t.bm / (consumer_wgs * MIN_MMA_ROWS),
            fragment = fragment_size(t),
        );
        if !t.row_sums.is_empty() {
            emit!(
                w,
                "comptime K{id}_ROW_SUM_LAYOUT = row_major[K{id}_NUM_M_MMAS]()"
            );
        }
        emit!(
            w,
            r#"
            comptime K{id}_WGMMA = TensorCoreAsync[
                DType.float32,
                K{id}_A_DTYPE,
                K{id}_A_DTYPE,
                Coord(Idx[64], Idx[K{id}_BN], Idx[16]),
                a_swizzle=TensorMapSwizzle.SWIZZLE_128B,
                b_swizzle=TensorMapSwizzle.SWIZZLE_128B,
                transpose_b=False,
            ]
            "#
        );
    }

    /// Every consumer thread arrives for itself, after `wait_group`.
    fn page_arrivals(&self, channel: &PlacedChannel, _t: &GemmTask) -> String {
        format!("K{}_CONSUMER_THREADS", channel.id)
    }

    fn keeps_row_sums(&self) -> bool {
        true
    }

    fn emit_consumer_start(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        keep_row_sums: bool,
    ) {
        if shared_stream_depth(family).is_some() {
            emit!(w, "var cons_stage = 0");
            emit!(w, "var cons_phase: UInt32 = 0");
        } else {
            for channel in streamed(&family.channels) {
                channel.emit_cursor(w, 0);
            }
        }
        if keep_row_sums {
            emit_row_sum_registers(w, family, t);
        }
    }

    /// Leaves the products in the registers `product<i>` and the row sums in `half_sum<i>`.
    fn emit_accumulation(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        num_steps: &str,
        reuse_row_sums: Option<&str>,
    ) {
        let id = family.id;
        for i in 0..t.b.len() {
            emit!(
                w,
                "var product{i} = {}",
                zeroed_registers(id, "C_REG_LAYOUT")
            );
            emit!(w, "comptime assert product{i}.flat_rank == 2");
        }
        match reuse_row_sums {
            Some(reuse) => w.block(&format!("if not {reuse}:"), |w| {
                for i in 0..t.row_sums.len() {
                    emit!(w, "half_sum{i} = half_sum{i}.fill(0)");
                }
            }),
            None => emit_row_sum_registers(w, family, t),
        }
        let channels = streamed(&family.channels);
        let shared_depth = shared_stream_depth(family);
        let pipelined = channels.clone().all(|c| c.channel.depth >= 2);
        let stage_of = |c: &PlacedChannel| -> String {
            if shared_depth.is_some() {
                "cons_stage".to_string()
            } else {
                format!("{}_stage", c.label)
            }
        };
        let phase_of = |c: &PlacedChannel| -> String {
            if shared_depth.is_some() {
                "cons_phase".to_string()
            } else {
                format!("{}_phase", c.label)
            }
        };
        let prev_stage_expr = |c: &PlacedChannel| -> String {
            let s = stage_of(c);
            let d = c.channel.depth;
            format!("({s} - 1 if {s} > 0 else {})", d - 1)
        };
        recording::emit_page_timer(w, family);
        let loop_var = if pipelined { "step_idx" } else { "_" };
        w.block(&format!("for {loop_var} in range({num_steps}):"), |w| {
            recording::emit_timed(w, family, PAGE_WAITS, |w| {
                for channel in channels.clone() {
                    let s = stage_of(channel);
                    let p = phase_of(channel);
                    emit!(w, "{}.wait({p})", channel.full_at(&s));
                }
            });
            for channel in channels.clone() {
                let s = stage_of(channel);
                channel.emit_tile_at(w, &s);
            }
            emit!(w, "K{id}_WGMMA.arrive()");
            for i in 0..t.b.len() {
                emit!(
                    w,
                    "K{id}_WGMMA.wgmma[num_warp_groups=K{id}_CONSUMER_WGS](smem_a, smem_b{i}, product{i}, cons_wg)"
                );
            }
            emit!(w, "K{id}_WGMMA.commit_group()");
            if !t.row_sums.is_empty() {
                let a_stage = stage_of(&family.channels[0]);
                if let Some(flag) = reuse_row_sums {
                    w.block(&format!("if not {flag}:"), |w| {
                        emit_row_sums(w, family, t, &a_stage)
                    });
                } else {
                    emit_row_sums(w, family, t, &a_stage);
                }
            }
            if pipelined {
                // Keep one WGMMA group in flight across K-steps; compute the previous ring slot on
                // the fly so no extra live registers are held across WGMMA.
                w.block("if step_idx > 0:", |w| {
                    emit!(w, "K{id}_WGMMA.wait_group[1]()");
                    for channel in channels.clone() {
                        emit!(
                            w,
                            "_ = {}.arrive()",
                            channel.empty_at(&prev_stage_expr(channel))
                        );
                    }
                });
            } else {
                emit!(w, "K{id}_WGMMA.wait_group[0]()");
                for channel in channels.clone() {
                    let s = stage_of(channel);
                    emit!(w, "_ = {}.arrive()", channel.empty_at(&s));
                }
            }
            if let Some(depth) = shared_depth {
                emit!(
                    w,
                    r#"
                    cons_stage += 1
                    if cons_stage == {depth}:
                        cons_stage = 0
                        cons_phase ^= 1
                    "#
                );
            } else {
                for channel in channels.clone() {
                    channel.emit_advance(w);
                }
            }
        });
        if pipelined {
            emit!(w, "K{id}_WGMMA.wait_group[0]()");
            for channel in channels {
                emit!(
                    w,
                    "_ = {}.arrive()",
                    channel.empty_at(&prev_stage_expr(channel))
                );
            }
        }
        recording::emit_consumer_page_waits(w, family);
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
        let product = |i: usize| match body.width() {
            1 => format!("rebind[Float32](product{i}[m_iter, frag])"),
            _ => format!(
                "SIMD[DType.float32, 2](rebind[Float32](product{i}[m_iter, frag]), rebind[Float32](product{i}[m_iter, frag + 1]))"
            ),
        };
        let element = Element {
            products: (0..t.b.len()).map(product).collect(),
            row_sums: (0..num_row_sums)
                .map(|i| format!("row_sum{i}[row_half]"))
                .collect(),
        };
        let header = format!("comptime for m_iter in range(K{id}_NUM_M_MMAS):");
        w.block(&header, |w| {
            for i in 0..num_row_sums {
                emit!(
                    w,
                    "var row_sum{i} = share_row_sum(rebind[Float32](half_sum{i}[m_iter]), tid_in_wg)"
                );
            }
            // The two rows that a thread holds are 8 apart.
            w.block("comptime for row_half in range(2):", |w| {
                emit!(
                    w,
                    "var row_at = wgmma_fragment_coord[row_half * 2](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)[0]"
                );
                body.emit_row(w, &mut |w| {
                    emit!(
                        w,
                        r#"
                        comptime for c_group in range(K{id}_C_FRAG_SIZE // 4):
                            comptime for p in range(0, 2, {width}):
                                comptime frag = c_group * 4 + row_half * 2 + p
                                var at = wgmma_fragment_coord[frag](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)
                        "#,
                        width = body.width(),
                    );
                    w.indented(|w| w.indented(|w| body.emit_element(w, &element)));
                });
            });
        });
    }

    /// The two threads that share a row add their halves, and the even one uses the sum.
    fn emit_for_summed_rows(
        &self,
        w: &mut SourceWriter,
        family: &LoweredFamily,
        t: &GemmTask,
        body: &dyn Fn(&mut SourceWriter, &SummedRow),
    ) {
        let id = family.id;
        let header = format!("comptime for m_iter in range(K{id}_NUM_M_MMAS):");
        w.block(&header, |w| {
            emit!(
                w,
                "var lr = summed_row(m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)"
            );
            for i in 0..t.row_sums.len() {
                emit!(w, "var h{i} = rebind[Float32](half_sum{i}[m_iter])");
                emit!(w, "var full{i} = h{i} + warp.shuffle_xor(h{i}, UInt32(1))");
            }
            let row = SummedRow {
                condition: Some("(tid_in_wg & 1) == 0"),
                sums: (0..t.row_sums.len()).map(|i| format!("full{i}")).collect(),
            };
            body(w, &row);
        });
    }
}

/// Registers in which one thread holds its share of one WGMMA.
fn fragment_size(t: &GemmTask) -> i64 {
    MIN_MMA_ROWS * t.bn / i64::from(THREADS_PER_WG)
}

/// Whether all streamed channels have the same ring depth, so the consumer can share one
/// `(cons_stage, cons_phase)` cursor instead of keeping a pair per channel.
fn shared_stream_depth(family: &LoweredFamily) -> Option<u32> {
    let mut depths = streamed(&family.channels).map(|c| c.channel.depth);
    let first = depths.next()?;
    depths.all(|d| d == first).then_some(first)
}

/// Registers of a thread, set to zero, with the layout `K<id>_<layout>`.
fn zeroed_registers(id: usize, layout: &str) -> String {
    format!(
        "stack_allocation[DType.float32, address_space=AddressSpace.local](K{id}_{layout}).fill(0)"
    )
}

fn emit_row_sum_registers(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    for i in 0..t.row_sums.len() {
        emit!(
            w,
            "var half_sum{i} = {}",
            zeroed_registers(family.id, "ROW_SUM_LAYOUT")
        );
        emit!(w, "comptime assert half_sum{i}.flat_rank == 1");
    }
}

/// Emits this step's share of the row sums. WGMMA runs asynchronously, so the warps read the
/// same page while it multiplies. Two threads share a row, and each sums half of it.
///
/// Out-of-bounds padded rows are skipped so inactive warps do not contend for SMEM ports with
/// WGMMA during small-batch decode.
fn emit_row_sums(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, a_stage: &str) {
    let id = family.id;
    let total_rows = mojo::dim(&family.plan.buffer(t.store.buffer).shape[0]);
    if family.split == 1 {
        emit!(w, "# Row sums of A, computed while the products run.");
    }
    emit!(
        w,
        r#"
        var a_elems = pages.unsafe_offset({offset}).unsafe_bitcast[Scalar[K{id}_A_DTYPE]]()
        comptime for m_iter in range(K{id}_NUM_M_MMAS):
            var row = summed_row(m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)
            if ti * K{id}_BM + row < {total_rows}:
                comptime for vec in range(K{id}_BK // (2 * K{id}_VEC_ELEMS)):
                    var a_vec = widen(a_elems.unsafe_load[width=K{id}_VEC_ELEMS, alignment=16](half_row_offset[K{id}_BM, K{id}_PANEL_ELEMS, vec](row, tid_in_wg)))
        "#,
        offset = family.channels[0].page_offset_at(a_stage),
    );
    for i in 0..t.row_sums.len() {
        emit!(
            w,
            "            half_sum{i}[m_iter] += k{id}_row_sum{i}[K{id}_VEC_ELEMS](a_vec).reduce_add()"
        );
    }
}
