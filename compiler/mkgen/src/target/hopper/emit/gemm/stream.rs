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
    channels::streamed,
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

/// Emits the consumer's stream loop over `num_steps` steps. It leaves the products in the
/// registers `product<i>` and the row sums in `half_sum<i>`.
pub fn emit_accumulation(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    num_steps: &str,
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
    for i in 0..t.row_sums.len() {
        emit!(w, "var half_sum{i} = {}", zeros("ROW_SUM_LAYOUT"));
        emit!(w, "comptime assert half_sum{i}.flat_rank == 1");
    }
    let channels = streamed(&family.channels);
    for channel in channels.clone() {
        channel.emit_cursor(w, 0);
    }
    recording::emit_page_timer(w, family);
    w.block(&format!("for _ in range({num_steps}):"), |w| {
        recording::emit_timed(w, family, PAGE_WAITS, |w| {
            for channel in channels.clone() {
                emit!(w, "{}.wait({}_phase)", channel.full(), channel.label);
            }
        });
        for channel in channels.clone() {
            channel.emit_tile(w);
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
            emit_row_sums(w, family, t);
        }
        emit!(w, "K{id}_WGMMA.wait_group[0]()");
        for channel in channels.clone() {
            emit!(w, "_ = {}.arrive()", channel.empty());
        }
        for channel in channels {
            channel.emit_advance(w);
        }
    });
    recording::emit_page_waits(w, family);
}

/// Emits this step's share of the row sums. WGMMA runs asynchronously, so the warps read the
/// same page while it multiplies. Two threads share a row, and each sums half of it.
fn emit_row_sums(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    if family.split == 1 {
        emit!(w, "# Row sums of A, computed while the products run.");
    }
    emit!(
        w,
        r#"
        var a_elems = pages.unsafe_offset({offset}).unsafe_bitcast[Scalar[K{id}_A_DTYPE]]()
        comptime for m_iter in range(K{id}_NUM_M_MMAS):
            var row = summed_row(m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)
            comptime for vec in range(K{id}_BK // (2 * K{id}_VEC_ELEMS)):
                var a_vec = a_elems.unsafe_load[width=K{id}_VEC_ELEMS, alignment=16](half_row_offset[K{id}_BM, K{id}_PANEL_ELEMS, vec](row, tid_in_wg)).cast[DType.float32]()
        "#,
        offset = family.channels[0].page_offset(),
    );
    for i in 0..t.row_sums.len() {
        emit!(
            w,
            "        half_sum{i}[m_iter] += k{id}_row_sum{i}[K{id}_VEC_ELEMS](a_vec).reduce_add()"
        );
    }
}
