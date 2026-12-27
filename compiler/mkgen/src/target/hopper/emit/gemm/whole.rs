//! A GEMM Task family that one SM runs from start to finish, with its three roles overlapping
//! persistently across consecutive tiles (no CTA barrier or mbarrier re-init between tiles).

use super::{
    super::{
        events::{emit_if_events, emit_signals, emit_signals_add, emit_task_waits, same_for_row},
        family::LoweredFamily,
        recording,
    },
    channels::{PlacedChannel, sides, streamed},
    stream::{emit_accumulation, emit_consumer_cursors, emit_load_step, emit_prefetches},
};
use crate::{
    mojo,
    plan::GemmTask,
    source::{SourceWriter, emit},
};

/// Emits the persistent role-separated loops over this SM's Tasks.
///
/// Mbarriers are initialized once per Task family rather than per tile, so the loader starts
/// streaming tile `t + 1` while the consumer runs tile `t`'s epilogue and the storer drains
/// tile `t` to HBM.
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
        var total_tasks = grid_m * grid_n
        "#,
        num_steps = mojo::bound(&t.num_steps),
        num_products = t.b.len(),
    );
    w.block("if sm_id < total_tasks:", |w| {
        emit!(w, "# Initialize channel mbarriers once for this family.");
        w.block("if tid == 0:", |w| {
            for channel in &family.channels {
                channel.emit_init(w, "s");
            }
        });
        emit!(w, "barrier()");
        w.blank();
        w.block("if wg_id == 0:", |w| {
            w.block("if wid == 0:", |w| {
                emit!(
                    w,
                    "# @loader role (TMA HBM -> SMEM, persistent across tiles)"
                );
                w.block("if elect_one_sync():", |w| emit_loader_loop(w, family, t));
            });
            w.block("elif wid == 1:", |w| {
                emit!(
                    w,
                    "# @storer role (TMA SMEM -> HBM + cross-SM event signal, persistent)"
                );
                w.block("if elect_one_sync():", |w| emit_storer_loop(w, family));
            });
        });
        w.block("else:", |w| {
            emit!(
                w,
                r#"
                # @consumer role (Hopper WGMMA + fused epilogue, persistent across tiles)
                var cons_wg = wg_id - SERVICE_WGS
                var tid_in_wg = tid & 127
                "#
            );
            let header = format!("if cons_wg < K{}_CONSUMER_WGS:", family.id);
            w.block(&header, |w| emit_consumer_loop(w, family, t));
        });
        emit!(w, "barrier()");
        recording::emit_advance_by(w, family, "(total_tasks - 1 - sm_id) // num_sms + 1");
    });
}

/// Whether the loader remembers the previous Task's row, to skip waits it already did.
fn tracks_row(family: &LoweredFamily, t: &GemmTask) -> bool {
    same_for_row(&family.task.task_waits) || same_for_row(&t.step_waits)
}

fn emit_loader_loop(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    emit_prefetches(w, family);
    for channel in sides(&family.channels) {
        channel.emit_cursor(w, 1);
    }
    for channel in streamed(&family.channels) {
        channel.emit_cursor(w, 1);
    }
    if tracks_row(family, t) {
        emit!(w, "var prev_ti = -1");
    }
    if family.profile {
        emit!(w, "var role_rec = recorder");
    }
    let num_steps = mojo::bound(&t.num_steps);
    emit!(w, "var task = sm_id");
    w.block("while task < total_tasks:", |w| {
        emit!(
            w,
            r#"
            var coords = grouped_task_coord[GROUP_M](task, grid_m, grid_n)
            var ti = coords[0]
            var tj = coords[1]
            "#
        );
        if family.profile {
            emit!(w, "role_rec.start_task(task, 0)");
        }
        recording::emit_event_timer(w, family);
        emit_if_events(w, |w| {
            if same_for_row(&family.task.task_waits) {
                w.block("if ti != prev_ti:", |w| emit_task_waits(w, family));
            } else {
                emit_task_waits(w, family);
            }
        });
        if family.profile && t.step_waits.is_empty() {
            emit!(w, "role_rec.event_waits(event_waits)");
        }
        let header = format!("for k in range({num_steps}):");
        w.block(&header, |w| {
            emit_load_step(w, family, t, same_for_row(&t.step_waits));
        });
        // Waiting for the one page of a side tile before the stream would hold back the stream
        // until the epilogue of the last tile is done.
        for channel in sides(&family.channels) {
            channel.emit_load(w);
        }
        if family.profile {
            if !t.step_waits.is_empty() {
                emit!(w, "role_rec.event_waits(event_waits)");
            }
            emit!(w, "role_rec.advance()");
        }
        if tracks_row(family, t) {
            emit_if_events(w, |w| emit!(w, "prev_ti = ti"));
        }
        emit!(w, "task += num_sms");
    });
}

/// The channel to the storer.
fn out_channel<'c, 'a>(family: &'c LoweredFamily<'a>) -> &'c PlacedChannel<'a> {
    let last = family.channels.last();
    last.expect("`place_channels` puts `out` last in a whole Task")
}

fn emit_storer_loop(w: &mut SourceWriter, family: &LoweredFamily) {
    let out = out_channel(family);
    // When every signal of this family is row-wide (does not depend on `tj`, e.g. `lm_head` ->
    // `argmax`), coalesce all consecutive waves of the same row into one `wait_store_visible()`
    // + one `atom.add.release.gpu.u32(..., delta)`. This avoids 132-SM atomic contention on a
    // single L2 counter and removes per-wave `fence.proxy.async.global` stalls across multi-wave
    // families.
    let coalesce = same_for_row(&family.task.signals);
    out.emit_cursor(w, 0);
    if coalesce {
        emit!(w, "var prev_sig_ti = -1");
        emit!(w, "var pending_sig: UInt32 = 0");
    }
    if family.profile {
        emit!(w, "var role_rec = recorder");
    }
    emit!(w, "var task = sm_id");
    w.block("while task < total_tasks:", |w| {
        emit!(
            w,
            r#"
            var coords = grouped_task_coord[GROUP_M](task, grid_m, grid_n)
            var ti = coords[0]
            var tj = coords[1]
            "#
        );
        if coalesce {
            emit_if_events(w, |w| {
                w.block("if pending_sig > 0 and ti != prev_sig_ti:", |w| {
                    emit!(w, "wait_store_visible()");
                    emit!(w, "var saved_ti = ti");
                    emit!(w, "ti = prev_sig_ti");
                    emit_signals_add(w, family, "pending_sig");
                    emit!(w, "ti = saved_ti");
                    emit!(w, "pending_sig = 0");
                });
            });
        }
        emit!(w, "{}.wait(out_phase)", out.full());
        out.emit_tile(w);
        if coalesce {
            emit!(
                w,
                r#"
                {descriptor}.async_store(smem_out, {at})
                {descriptor}.commit_group()
                wait_store_read()
                "#,
                descriptor = out.descriptor_ref(),
                at = out.tma_coords(),
            );
            if family.profile {
                emit!(w, "role_rec.stamp[RecordField.STORED]()");
                emit!(w, "role_rec.stamp[RecordField.ENDED]()");
                emit!(w, "role_rec.advance()");
            }
            emit_if_events(w, |w| {
                emit!(w, "prev_sig_ti = ti");
                emit!(w, "pending_sig += 1");
            });
        } else {
            emit!(
                w,
                r#"
                {descriptor}.async_store(smem_out, {at})
                {descriptor}.commit_group()
                wait_store_visible()
                "#,
                descriptor = out.descriptor_ref(),
                at = out.tma_coords(),
            );
            if family.profile {
                // `emit_signals` stamps `STORED` through `recorder`; shadow it with `role_rec`.
                emit!(w, "var recorder = role_rec");
                emit_if_events(w, |w| emit_signals(w, family));
                emit!(w, "role_rec.stamp[RecordField.ENDED]()");
                emit!(w, "role_rec.advance()");
            } else {
                emit_if_events(w, |w| emit_signals(w, family));
            }
        }
        emit!(w, "_ = {}.arrive()", out.empty());
        out.emit_advance(w);
        emit!(w, "task += num_sms");
    });
    if coalesce {
        emit!(w, "wait_store_visible()");
        emit_if_events(w, |w| {
            w.block("if pending_sig > 0:", |w| {
                emit!(w, "var ti = prev_sig_ti");
                emit_signals_add(w, family, "pending_sig");
            });
        });
    }
}

fn emit_consumer_loop(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let out = out_channel(family);
    // The next tile of a row has the same row sums. Registers are scarcest in the stream loop,
    // where the accumulators and the row sums are live in any case. Keeping the sums until the
    // next tile only makes them live in the epilogue too, where the addresses of the loop are not.
    let cache_row_sum = !t.row_sums.is_empty();
    emit_consumer_cursors(w, family);
    out.emit_cursor(w, 1);
    if cache_row_sum {
        emit!(w, "var cons_prev_ti = -1");
        for i in 0..t.row_sums.len() {
            emit!(
                w,
                "var half_sum{i} = stack_allocation[DType.float32, address_space=AddressSpace.local](K{id}_ROW_SUM_LAYOUT).fill(0)"
            );
            emit!(w, "comptime assert half_sum{i}.flat_rank == 1");
        }
    }
    if family.profile {
        emit!(w, "var role_rec = recorder");
    }
    emit!(w, "var task = sm_id");
    w.block("while task < total_tasks:", |w| {
        emit!(
            w,
            "var ti = grouped_task_coord[GROUP_M](task, grid_m, grid_n)[0]"
        );
        if family.profile {
            emit!(w, "var recorder = role_rec");
        }
        let reuse = if cache_row_sum {
            emit!(w, "var reuse_row_sum = (ti == cons_prev_ti)");
            w.block("if not reuse_row_sum:", |w| {
                for i in 0..t.row_sums.len() {
                    emit!(w, "half_sum{i} = half_sum{i}.fill(0)");
                }
            });
            Some("reuse_row_sum")
        } else {
            None
        };
        emit_accumulation(w, family, t, &mojo::bound(&t.num_steps), reuse);
        if cache_row_sum {
            emit!(w, "cons_prev_ti = ti");
        }
        w.blank();
        emit_epilogue(w, family, t);
        recording::emit_computed(w, family);
        if family.profile {
            emit!(w, "role_rec.advance()");
        }
        emit!(w, "task += num_sms");
    });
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
    // Side channels flip once per task, opposite `out_phase` (side starts at 0, out starts at 1).
    for side in sides(&family.channels) {
        emit!(w, "{}.wait(out_phase ^ 1)", side.full());
        side.emit_tile(w);
        emit!(w, "comptime assert smem_{}.flat_rank == 2", side.label);
    }
    emit!(w, "{}.wait(out_phase)", out.empty());
    out.emit_tile(w);
    emit!(w, "comptime assert smem_out.flat_rank == 2");

    // In the order of `GemmTask::epilogue`'s inputs.
    let products = (0..t.b.len()).map(|i| format!("rebind[Float32](product{i}[m_iter, frag])"));
    let row_sums = (0..t.row_sums.len()).map(|i| format!("row_sum{i}[row_half]"));
    let side_tiles = sides(&family.channels).map(|side| {
        format!(
            "rebind[Scalar[K{id}_{}_DTYPE]](smem_{}[row_at, at[1]]).cast[DType.float32]()",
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
        // Each thread's fragments lie on two rows (`row_half` 0 and 1, 8 rows apart). Testing
        // row bounds once per row avoids per-fragment branches and skips padded rows cleanly.
        emit!(
            w,
            r#"
            comptime for row_half in range(2):
                var row_at = wgmma_fragment_coord[row_half * 2](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)[0]
                if ti * K{id}_BM + row_at < {total_rows}:
                    comptime for c_group in range(K{id}_C_FRAG_SIZE // 4):
                        comptime for p in range(2):
                            comptime frag = c_group * 4 + row_half * 2 + p
                            var at = wgmma_fragment_coord[frag](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)
                            var value = k{id}_epilogue[1]({args})
                            smem_out[row_at, at[1]] = rebind[smem_out.ElementType](value.cast[K{id}_OUT_DTYPE]())
            "#,
            total_rows = mojo::dim(&family.plan.buffer(t.store.buffer).shape[0]),
            args = args.join(", "),
        );
    });
    emit!(w, "fence_async_view_proxy()");
    emit!(w, "_ = {}.arrive()", out.full());
    out.emit_advance(w);
    for side in sides(&family.channels) {
        emit!(w, "_ = {}.arrive()", side.empty());
    }
}
