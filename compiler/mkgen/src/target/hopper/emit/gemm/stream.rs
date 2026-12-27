//! The stream loop over `K`, which whole and split GEMM Tasks share.
//!
//! The loader and the consumer each run it, one page of every streamed channel per step. A
//! split Task runs only its part of the steps.

use super::{
    super::{
        events::{emit_if_events, emit_step_waits},
        family::LoweredFamily,
        recording::{self, PAGE_WAITS},
    },
    channels::{PlacedChannel, streamed},
};
use crate::{
    plan::GemmTask,
    source::{SourceWriter, emit},
};

/// Emits the fetch of every TMA descriptor of the family, which overlaps the Event waits that
/// follow.
pub fn emit_prefetches(w: &mut SourceWriter, family: &LoweredFamily) {
    for channel in &family.channels {
        emit!(w, "{}.prefetch_descriptor()", channel.descriptor_ref());
    }
}

/// Emits the body of the loader's stream loop, for step `k`.
pub fn emit_load_step(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    wait_once_per_row: bool,
) {
    emit_if_events(w, |w| {
        emit_step_waits(w, family, &t.step_waits, wait_once_per_row);
    });
    for channel in streamed(&family.channels) {
        channel.emit_load(w);
    }
}

/// Whether all streamed channels have the same ring depth, so the consumer can share one
/// `(cons_stage, cons_phase)` cursor instead of keeping a pair per channel.
pub fn shared_stream_depth(family: &LoweredFamily) -> Option<u32> {
    let mut depths = streamed(&family.channels).map(|c| c.channel.depth);
    let first = depths.next()?;
    depths.all(|d| d == first).then_some(first)
}

/// Emits the consumer's stream cursor declarations, initialized to stage 0, phase 0.
pub fn emit_consumer_cursors(w: &mut SourceWriter, family: &LoweredFamily) {
    if shared_stream_depth(family).is_some() {
        emit!(w, "var cons_stage = 0");
        emit!(w, "var cons_phase: UInt32 = 0");
    } else {
        for channel in streamed(&family.channels) {
            channel.emit_cursor(w, 0);
        }
    }
}

/// Emits the consumer's stream loop over `num_steps` steps. It leaves the products in the
/// registers `product<i>` and the row sums in `half_sum<i>`.
///
/// When `reuse_row_sum` is `Some(var)`, the caller owns `half_sum<i>` across Tasks and skips
/// recomputing them whenever `var` is true (same grid row `ti` as the previous Task).
pub fn emit_accumulation(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    num_steps: &str,
    reuse_row_sum: Option<&str>,
) {
    let id = family.id;
    let zeros = |layout: &str| {
        format!(
            "stack_allocation[DType.float32, address_space=AddressSpace.local](K{id}_{layout}).fill(0)"
        )
    };
    for i in 0..t.b.len() {
        emit!(w, "var product{i} = {}", zeros("C_REG_LAYOUT"));
        emit!(w, "comptime assert product{i}.flat_rank == 2");
    }
    if reuse_row_sum.is_none() {
        for i in 0..t.row_sums.len() {
            emit!(w, "var half_sum{i} = {}", zeros("ROW_SUM_LAYOUT"));
            emit!(w, "comptime assert half_sum{i}.flat_rank == 1");
        }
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
            if let Some(flag) = reuse_row_sum {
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
    recording::emit_page_waits(w, family);
}

/// Emits this step's share of the row sums. WGMMA runs asynchronously, so the warps read the
/// same page while it multiplies. Two threads share a row, and each sums half of it.
///
/// Out-of-bounds padded rows are skipped so inactive warps do not contend for SMEM ports with
/// WGMMA during small-batch decode.
fn emit_row_sums(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, a_stage: &str) {
    let id = family.id;
    let total_rows = crate::mojo::dim(&family.plan.buffer(t.store.buffer).shape[0]);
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
                    var a_vec = a_elems.unsafe_load[width=K{id}_VEC_ELEMS, alignment=16](half_row_offset[K{id}_BM, K{id}_PANEL_ELEMS, vec](row, tid_in_wg)).cast[DType.float32]()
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
