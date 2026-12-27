//! A GEMM Task that one SM runs from start to finish, with its three roles overlapping.

use super::{
    super::{
        events::{emit_if_events, emit_signals, emit_task_waits, same_for_row},
        family::LoweredFamily,
        recording,
    },
    channels::{PlacedChannel, sides, streamed},
    stream::{emit_accumulation, emit_load_step, emit_prefetches},
};
use crate::{
    mojo,
    plan::GemmTask,
    source::{SourceWriter, emit},
};

/// Emits the loop over this SM's Tasks.
pub fn emit_loop(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let [grid_m, grid_n] = t.grid.each_ref().map(mojo::bound);
    emit!(
        w,
        r#"
        # grid=[{grid_m}, {grid_n}], K={num_steps}, products={num_products}
        var wid = Int(warp_id())
        var wg_id = wid >> 2
        var grid_m = {grid_m}
        var grid_n = {grid_n}
        "#,
        num_steps = mojo::bound(&t.num_steps),
        num_products = t.b.len(),
    );
    if tracks_row(family, t) {
        emit!(w, "var prev_ti = -1");
    }
    emit!(
        w,
        r#"
        var task = sm_id
        while task < grid_m * grid_n:
            var coords = grouped_task_coord[GROUP_M](task, grid_m, grid_n)
            var ti = coords[0]
            var tj = coords[1]
        "#
    );
    w.indented(|w| emit_task(w, family, t));
}

fn emit_task(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    recording::emit_start_task(w, family, "task");
    w.blank();
    emit!(w, "# Initialize channel mbarriers cleanly for this Task.");
    w.block("if tid == 0:", |w| {
        for channel in &family.channels {
            channel.emit_init(w, "s");
        }
    });
    emit!(w, "barrier()");
    w.blank();
    w.block("if wg_id == 0:", |w| {
        w.block("if wid == 0:", |w| {
            emit!(w, "# @loader role (TMA HBM -> SMEM)");
            w.block("if elect_one_sync():", |w| emit_loader(w, family, t));
        });
        w.block("elif wid == 1:", |w| {
            emit!(
                w,
                "# @storer role (TMA SMEM -> HBM + cross-SM event signal)"
            );
            w.block("if elect_one_sync():", |w| emit_storer(w, family));
        });
    });
    w.block("else:", |w| {
        emit!(
            w,
            r#"
            # @consumer role (Hopper WGMMA + fused epilogue)
            var cons_wg = wg_id - SERVICE_WGS
            var tid_in_wg = tid & 127
            "#
        );
        let header = format!("if cons_wg < K{}_CONSUMER_WGS:", family.id);
        w.block(&header, |w| {
            emit_accumulation(w, family, t, &mojo::bound(&t.num_steps));
            w.blank();
            emit_epilogue(w, family, t);
            recording::emit_computed(w, family);
        });
    });
    emit!(w, "barrier()");
    recording::emit_end_task(w, family);
    emit!(w, "task += num_sms");
}

/// Whether the loader remembers the previous Task's row, to skip waits it already did.
fn tracks_row(family: &LoweredFamily, t: &GemmTask) -> bool {
    same_for_row(&family.task.task_waits) || same_for_row(&t.step_waits)
}

fn emit_loader(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    emit_prefetches(w, family);
    recording::emit_event_timer(w, family);
    emit_if_events(w, |w| {
        if same_for_row(&family.task.task_waits) {
            w.block("if ti != prev_ti:", |w| emit_task_waits(w, family));
        } else {
            emit_task_waits(w, family);
        }
    });
    for channel in sides(&family.channels) {
        channel.emit_load(w);
    }
    for channel in streamed(&family.channels) {
        channel.emit_cursor(w, 1);
    }
    let header = format!("for k in range({}):", mojo::bound(&t.num_steps));
    w.block(&header, |w| {
        emit_load_step(w, family, t, same_for_row(&t.step_waits));
    });
    recording::emit_event_waits(w, family);
    if tracks_row(family, t) {
        emit_if_events(w, |w| emit!(w, "prev_ti = ti"));
    }
}

/// The channel to the storer.
fn out_channel<'c, 'a>(family: &'c LoweredFamily<'a>) -> &'c PlacedChannel<'a> {
    let last = family.channels.last();
    last.expect("`place_channels` puts `out` last in a whole Task")
}

fn emit_storer(w: &mut SourceWriter, family: &LoweredFamily) {
    let out = out_channel(family);
    emit!(w, "{}.wait(0)", out.full());
    out.emit_tile(w);
    emit!(
        w,
        r#"
        {descriptor}.async_store(smem_out, {at})
        {descriptor}.commit_group()
        wait_store_visible()
        _ = {empty}.arrive()
        "#,
        descriptor = out.descriptor_ref(),
        at = out.tma_coords(),
        empty = out.empty(),
    );
    emit_if_events(w, |w| emit_signals(w, family));
}

/// Emits the consumer's work after the stream: the elementwise math, from registers and side
/// tiles to the page that the storer writes to HBM.
fn emit_epilogue(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let out = out_channel(family);
    emit!(
        w,
        "# Epilogue: elementwise math -> SMEM page -> fence -> ch_push"
    );
    for side in sides(&family.channels) {
        emit!(w, "{}.wait(0)", side.full());
        side.emit_tile(w);
        emit!(w, "comptime assert smem_{}.flat_rank == 2", side.label);
    }
    emit!(w, "{}.wait(1)", out.empty());
    out.emit_tile(w);
    emit!(w, "comptime assert smem_out.flat_rank == 2");

    // In the order of `GemmTask::epilogue`'s inputs.
    let products = (0..t.b.len()).map(|i| format!("rebind[Float32](product{i}[m_iter, frag])"));
    let row_sums = (0..t.row_sums.len()).map(|i| format!("row_sum{i}[(frag >> 1) & 1]"));
    let side_tiles = sides(&family.channels).map(|side| {
        format!(
            "rebind[Scalar[K{id}_{}_DTYPE]](smem_{}[at[0], at[1]]).cast[DType.float32]()",
            side.upper(),
            side.label
        )
    });
    let args: Vec<String> = products.chain(row_sums).chain(side_tiles).collect();
    let header = format!("comptime for m_iter in range(K{id}_NUM_M_MMAS):");
    w.block(&header, |w| {
        for i in 0..t.row_sums.len() {
            emit!(
                w,
                "var row_sum{i} = share_row_sum(rebind[Float32](half_sum{i}[m_iter]), tid_in_wg)"
            );
        }
        emit!(
            w,
            r#"
            comptime for frag in range(K{id}_C_FRAG_SIZE):
                var at = wgmma_fragment_coord[frag](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)
                if ti * K{id}_BM + at[0] < {total_rows}:
                    var value = k{id}_epilogue[1]({args})
                    smem_out[at[0], at[1]] = rebind[smem_out.ElementType](value.cast[K{id}_OUT_DTYPE]())
            "#,
            total_rows = mojo::dim(&family.plan.buffer(t.store.buffer).shape[0]),
            args = args.join(", "),
        );
    });
    emit!(w, "fence_async_view_proxy()");
    emit!(w, "_ = {}.arrive()", out.full());
    for side in sides(&family.channels) {
        emit!(w, "_ = {}.arrive()", side.empty());
    }
}
