//! Event waits and signals of a Task family.
//!
//! All of them go inside `comptime if with_events:`, because the baseline kernels run one
//! family after another and need none. Only those between the parts of a split Task and its
//! merge are always used.

use common::DType;

use super::{
    family::{LoweredFamily, address_pointer},
    recording::{self, EVENT_WAITS},
};
use crate::{
    mojo,
    plan::{EventRef, TaskCoord},
    source::{SourceWriter, emit},
};

const IF_EVENTS: &str = "comptime if with_events:";

/// Emits what `body` writes for the megakernel only.
pub fn emit_if_events(w: &mut SourceWriter, body: impl FnOnce(&mut SourceWriter)) {
    w.block_unless_empty(IF_EVENTS, body);
}

/// Emits the waits of `wait = task`.
pub fn emit_task_waits(w: &mut SourceWriter, family: &LoweredFamily) {
    emit_task_waits_if(w, family, |_| true);
}

/// Emits those waits of `wait = task` whose position fulfils `condition`.
pub fn emit_task_waits_if(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    condition: impl Fn(usize) -> bool,
) {
    for (i, event) in family.task.task_waits.iter().enumerate() {
        if condition(i) {
            emit_wait(w, family, event, family.task_wait_entry() + i);
        }
    }
}

/// Emits the waits of `wait = stream_step`, for the body of the loader's stream loop.
///
/// One Event may cover several steps, so a wait runs only on the first step that needs it: each
/// wait costs a load from L2 and a proxy fence. With `once_per_row`, a wait is also skipped if
/// the SM's previous Task had the same grid row.
pub fn emit_step_waits(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    waits: &[EventRef],
    once_per_row: bool,
) {
    let is_split = family.split > 1;
    for (i, event) in waits.iter().enumerate() {
        // A split Task starts at step `k_start`, which may lie inside an Event's span.
        let on_first_step = match (steps_per_event(event), is_split) {
            (Some(1), _) => None,
            (Some(d), true) => Some(format!("(k_off == 0 or k % {d} == 0)")),
            (Some(d), false) => Some(format!("k % {d} == 0")),
            (None, true) => Some("k_off == 0".to_string()),
            (None, false) => Some("k == 0".to_string()),
        };
        let on_new_row = once_per_row.then(|| "ti != prev_ti".to_string());
        let conditions: Vec<String> = on_new_row.into_iter().chain(on_first_step).collect();
        let entry = family.step_wait_entry() + i;
        if conditions.is_empty() {
            emit_wait(w, family, event, entry);
        } else {
            w.block(&format!("if {}:", conditions.join(" and ")), |w| {
                emit_wait(w, family, event, entry);
            });
        }
    }
}

/// Emits the family's signals. The Task's writes must be visible before them.
pub fn emit_signals(w: &mut SourceWriter, family: &LoweredFamily) {
    if !family.task.signals.is_empty() {
        recording::emit_stamp(w, family, "STORED");
    }
    for (i, event) in family.task.signals.iter().enumerate() {
        emit!(
            w,
            "event_signal_release({}, {})",
            address_pointer(DType::UI32, family.signal_entry() + i),
            mojo::event_index(&family.plan.events[event.family], event)
        );
    }
}

/// Emits coalesced row-wide signals adding `delta` to each Event counter. The caller must have
/// called `wait_store_visible()` after the last TMA store of row `ti`.
pub fn emit_signals_add(w: &mut SourceWriter, family: &LoweredFamily, delta: &str) {
    for (i, event) in family.task.signals.iter().enumerate() {
        emit!(
            w,
            "event_signal_release_add({}, {}, {delta})",
            address_pointer(DType::UI32, family.signal_entry() + i),
            mojo::event_index(&family.plan.events[event.family], event)
        );
    }
}

/// Whether Tasks of the same grid row wait for the same Events, so that an SM need not repeat
/// them.
pub fn same_for_row(waits: &[EventRef]) -> bool {
    let uses_column = |event: &EventRef| {
        let mut coords = event.coords.iter().flatten();
        coords.any(|&(coord, _)| coord == TaskCoord::GridColumn)
    };
    !waits.is_empty() && !waits.iter().any(uses_column)
}

/// Emits one wait, timed by the `event_waits` of the thread if the Tasks are recorded.
fn emit_wait(w: &mut SourceWriter, family: &LoweredFamily, event: &EventRef, entry: usize) {
    let events = &family.plan.events[event.family];
    recording::emit_timed(w, family, EVENT_WAITS, |w| {
        emit!(
            w,
            "event_wait_acquire({}, {}, {})",
            address_pointer(DType::UI32, entry),
            mojo::event_index(events, event),
            mojo::event_trigger(events, event)
        );
    });
}

/// Stream steps that one Event covers, or `None` if it covers them all.
fn steps_per_event(event: &EventRef) -> Option<i64> {
    let mut coords = event.coords.iter().flatten();
    coords.find_map(|&(coord, divisor)| (coord == TaskCoord::StreamStep).then_some(divisor))
}

// =======================================================================
// On Behalf of the CTA
// =======================================================================

/// Emits the Task waits for code that every thread runs: one thread waits, and a barrier holds
/// the others.
pub fn emit_cta_waits(w: &mut SourceWriter, family: &LoweredFamily) {
    if !family.task.task_waits.is_empty() {
        emit_if_events(w, |w| {
            w.block("if tid == 0:", |w| {
                recording::emit_event_timer(w, family);
                emit_task_waits(w, family);
                recording::emit_event_waits(w, family);
            });
            emit!(w, "barrier()");
        });
    }
}

/// Emits the signals for code that every thread runs. The code before them must end with a
/// barrier, so that the writes of all threads precede the signal of one.
pub fn emit_cta_signals(w: &mut SourceWriter, family: &LoweredFamily) {
    emit_if_events(w, |w| {
        w.block_unless_empty("if tid == 0:", |w| emit_signals(w, family));
    });
}

// =======================================================================
// Between the Parts of a Task and Its Merge
// =======================================================================

/// Emits the signal that a part is done, for code that every thread runs. As with
/// [`emit_cta_signals`], a barrier must come before it.
pub fn emit_part_signal(w: &mut SourceWriter, family: &LoweredFamily) {
    let counters = address_pointer(DType::UI32, family.part_counter_entry());
    w.block("if tid == 0:", |w| {
        recording::emit_stamp(w, family, "STORED");
        emit!(w, "event_signal_release({counters}, tile_idx)");
    });
}

/// Emits the wait of a merge for all its parts, for code that every thread runs.
pub fn emit_parts_wait(w: &mut SourceWriter, family: &LoweredFamily) {
    let counters = address_pointer(DType::UI32, family.part_counter_entry());
    w.block("if tid == 0:", |w| {
        recording::emit_event_timer(w, family);
        recording::emit_timed(w, family, EVENT_WAITS, |w| {
            emit!(
                w,
                "event_wait_acquire({counters}, mtask, UInt32({}))",
                family.split
            );
        });
        recording::emit_event_waits(w, family);
    });
    emit!(w, "barrier()");
}
