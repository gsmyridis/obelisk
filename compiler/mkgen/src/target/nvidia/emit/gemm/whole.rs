//! A GEMM Task family that one SM runs from start to finish, with its three roles overlapping
//! persistently across consecutive tiles (no CTA barrier or mbarrier re-init between tiles).

use super::{
    super::{
        events::{emit_if_events, emit_signals, emit_signals_add, emit_task_waits, same_for_row},
        family::LoweredFamily,
        recording,
    },
    channels::{PlacedChannel, sides, streamed},
    stream::{emit_early_loads, emit_load_step, emit_mbarrier_init, emit_prefetches},
};
use crate::{
    mojo,
    plan::GemmTask,
    source::{SourceWriter, emit},
    target::nvidia::generation::{Element, ElementBody},
};

/// Emits the persistent role-separated loops over this SM's Tasks.
///
/// Mbarriers are initialized once per Task family rather than per tile, so the loader starts
/// streaming tile `t + 1` while the consumer runs tile `t`'s epilogue and the storer drains
/// tile `t` to HBM.
pub fn emit_loop(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let generation = family.generation;
    let [grid_m, grid_n] = family.task.grid.each_ref().map(mojo::bound);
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
        w.block("if tid == 0:", |w| emit_mbarrier_init(w, family, t, "s"));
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
            generation.emit_service_branches(w, family, t, &|w, start, body| {
                emit_products_loop(w, family, t, start, body);
            });
        });
        w.block("else:", |w| {
            emit!(
                w,
                r#"
                # @consumer role ({mma} + fused epilogue, persistent across tiles)
                var cons_wg = wg_id - SERVICE_WGS
                var tid_in_wg = tid & 127
                "#,
                mma = generation.architecture().mma,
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
    recording::emit_role_recorder(w, family);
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
        recording::emit_role_call(w, family, "start_task(task, 0)");
        emit_early_loads(w, family, &num_steps, "");
        recording::emit_event_timer(w, family);
        emit_if_events(w, |w| {
            if same_for_row(&family.task.task_waits) {
                w.block("if ti != prev_ti:", |w| emit_task_waits(w, family));
            } else {
                emit_task_waits(w, family);
            }
        });
        if t.step_waits.is_empty() {
            recording::emit_role_call(w, family, "event_waits(event_waits)");
        }
        let header = format!("for k in range({num_steps}):");
        w.block(&header, |w| {
            emit_load_step(w, family, t, same_for_row(&t.step_waits), "k");
        });
        // Waiting for the one page of a side tile before the stream would hold back the stream
        // until the epilogue of the last tile is done.
        for channel in sides(&family.channels) {
            channel.emit_load(w);
        }
        if !t.step_waits.is_empty() {
            recording::emit_role_call(w, family, "event_waits(event_waits)");
        }
        recording::emit_role_call(w, family, "advance()");
        if tracks_row(family, t) {
            emit_if_events(w, |w| emit!(w, "prev_ti = ti"));
        }
        emit!(w, "task += num_sms");
    });
    family.generation.emit_loader_end(w, family);
}

/// Emits the loop over Tasks of a service warp that issues the products: `start`, and then
/// `body` for each Task.
fn emit_products_loop(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    start: &dyn Fn(&mut SourceWriter),
    body: &dyn Fn(&mut SourceWriter, &str),
) {
    start(w);
    recording::emit_role_recorder(w, family);
    emit!(w, "var task = sm_id");
    w.block("while task < total_tasks:", |w| {
        recording::emit_use_role_recorder(w, family);
        body(w, &mojo::bound(&t.num_steps));
        recording::emit_role_call(w, family, "advance()");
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
    recording::emit_role_recorder(w, family);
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
            recording::emit_role_call(w, family, "stamp[RecordField.STORED]()");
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
            recording::emit_use_role_recorder(w, family);
            emit_if_events(w, |w| emit_signals(w, family));
        }
        recording::emit_role_call(w, family, "stamp[RecordField.ENDED]()");
        recording::emit_role_call(w, family, "advance()");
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
    let out = out_channel(family);
    // The next tile of a row has the same row sums. Registers are scarcest in the stream loop,
    // where the accumulators and the row sums are live in any case. Keeping the sums until the
    // next tile only makes them live in the epilogue too, where the addresses of the loop are not.
    let cache_row_sum = !t.row_sums.is_empty() && family.generation.keeps_row_sums();
    family
        .generation
        .emit_consumer_start(w, family, t, cache_row_sum);
    out.emit_cursor(w, 1);
    if cache_row_sum {
        emit!(w, "var cons_prev_ti = -1");
    }
    recording::emit_role_recorder(w, family);
    emit!(w, "var task = sm_id");
    w.block("while task < total_tasks:", |w| {
        emit!(
            w,
            "var ti = grouped_task_coord[GROUP_M](task, grid_m, grid_n)[0]"
        );
        recording::emit_use_role_recorder(w, family);
        let reuse = if cache_row_sum {
            emit!(w, "var reuse_row_sum = (ti == cons_prev_ti)");
            Some("reuse_row_sum")
        } else {
            None
        };
        let num_steps = mojo::bound(&t.num_steps);
        family
            .generation
            .emit_accumulation(w, family, t, &num_steps, reuse);
        if cache_row_sum {
            emit!(w, "cons_prev_ti = ti");
        }
        w.blank();
        emit_epilogue(w, family, t);
        recording::emit_computed(w, family);
        recording::emit_role_call(w, family, "advance()");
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

    let side_tiles = sides(&family.channels).zip(&t.side).map(|(side, input)| {
        let row = if input.is_per_column() { "0" } else { "row_at" };
        format!(
            "widen(rebind[Scalar[K{id}_{}_DTYPE]](smem_{}[{row}, at[1]]))",
            side.upper(),
            side.label
        )
    });
    let body = EpilogueElements {
        id,
        total_rows: mojo::dim(&family.plan.buffer(t.store.buffer).shape[0]),
        side_tiles: side_tiles.collect(),
    };
    family.generation.emit_for_elements(w, family, t, &body);
    emit!(w, "fence_async_view_proxy()");
    emit!(w, "_ = {}.arrive()", out.full());
    out.emit_advance(w);
    for side in sides(&family.channels) {
        emit!(w, "_ = {}.arrive()", side.empty());
    }
}

/// Computes the elements of the result tile, one at a time.
struct EpilogueElements {
    id: usize,
    total_rows: String,
    /// The elements of the side tiles, as `Float32`.
    side_tiles: Vec<String>,
}

impl ElementBody for EpilogueElements {
    fn width(&self) -> usize {
        1
    }

    fn uses_row_sums(&self) -> bool {
        true
    }

    fn emit_row(&self, w: &mut SourceWriter, elements: &mut dyn FnMut(&mut SourceWriter)) {
        let header = format!("if ti * K{}_BM + row_at < {}:", self.id, self.total_rows);
        w.block(&header, elements);
    }

    fn emit_element(&self, w: &mut SourceWriter, element: &Element) {
        // In the order of `GemmTask::epilogue`'s inputs.
        let args = [&element.products[..], &element.row_sums, &self.side_tiles].concat();
        emit!(
            w,
            r#"
            var value = k{id}_epilogue[1]({args})
            smem_out[row_at, at[1]] = rebind[smem_out.ElementType](value.cast[K{id}_OUT_DTYPE]())
            "#,
            id = self.id,
            args = args.join(", "),
        );
    }
}
