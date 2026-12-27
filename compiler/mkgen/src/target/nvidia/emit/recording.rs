//! Task records, for `profile`: when each Task goes through its stages.
//!
//! The templates of the Task families call these functions at the places where a stage ends. If
//! the graph is emitted without `profile` they write nothing, so the kernels that are benchmarked
//! contain no trace of them. `obelisk/mojo/runtime/nvidia/records.mojo` defines the records.
//!
//! ```text
//!              whole GEMM              part of a GEMM        merge, structured Task
//! STARTED      loader                  thread 0              thread 0
//! event waits  loader                  loader                thread 0
//! page waits   consumer                consumer
//! COMPUTED     consumer                consumer
//! STORED       storer                  thread 0              thread 0
//! ENDED        storer                  thread 0              thread 0
//! ```
//!
//! The roles of a whole GEMM each run ahead into the next Task, so at one moment they work on
//! different records. Each has its own position, [`ROLE_RECORDER`], and moves it by itself. In all
//! other Tasks the threads meet at a barrier, and share the position of `recorder`.
//!
//! One thread stamps for its role. For the consumer that is the first of its threads, so with two
//! consumer warpgroups the second is not seen.

use super::family::LoweredFamily;
use crate::{
    mojo,
    plan::{TaskFamily, TaskKind},
    source::{SourceWriter, emit},
};

/// The variable of the thread that waits for Events, a `WaitTimer`.
pub const EVENT_WAITS: &str = "event_waits";
/// The variable of the threads that wait for pages to multiply, a `WaitTimer`.
pub const PAGE_WAITS: &str = "page_waits";

/// The variable of a role that runs ahead of the others: a copy of `recorder` at its own Task.
const ROLE_RECORDER: &str = "role_rec";

const FIRST_CONSUMER_THREAD: &str = "if cons_wg == 0 and tid_in_wg == 0:";

/// The last parameter of `k<id>_tasks`.
pub fn parameter(family: &LoweredFamily) -> &'static str {
    if family.profile {
        ", mut recorder: TaskRecorder"
    } else {
        ""
    }
}

/// The argument for [`parameter`].
pub fn argument(family: &LoweredFamily) -> &'static str {
    if family.profile { ", recorder" } else { "" }
}

// =======================================================================
// Stages of a Task
// =======================================================================

/// Emits the start of a Task or part, whose number is in the variable `task`.
pub fn emit_start_task(w: &mut SourceWriter, family: &LoweredFamily, task: &str) {
    if family.profile {
        emit!(w, "recorder.start_task({task}, tid)");
    }
}

/// Emits advancing the shared `recorder` by `count` Tasks after a persistent role loop finishes.
pub fn emit_advance_by(w: &mut SourceWriter, family: &LoweredFamily, count: &str) {
    if family.profile {
        emit!(w, "recorder.advance({count})");
    }
}

/// Emits the declaration of [`ROLE_RECORDER`].
pub fn emit_role_recorder(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        emit!(w, "var {ROLE_RECORDER} = recorder");
    }
}

/// Emits a call of a method of [`ROLE_RECORDER`], such as `advance()`.
pub fn emit_role_call(w: &mut SourceWriter, family: &LoweredFamily, call: &str) {
    if family.profile {
        emit!(w, "{ROLE_RECORDER}.{call}");
    }
}

/// Makes the code that follows in this block record at the Task of its role, for templates that
/// know only `recorder`.
pub fn emit_use_role_recorder(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        emit!(w, "var recorder = {ROLE_RECORDER}");
    }
}

/// Emits the start of a merge, whose number is in `mtask`.
pub fn emit_start_merge(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        emit!(w, "recorder.start_task[is_merge=True](mtask, tid)");
    }
}

/// Emits the end of a Task, for the place after its last barrier.
pub fn emit_end_task(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        emit!(w, "recorder.end_task(tid)");
    }
}

/// Emits a stamp of the `RecordField` with this name, for code that one thread runs.
pub fn emit_stamp(w: &mut SourceWriter, family: &LoweredFamily, field: &str) {
    if family.profile {
        emit!(w, "recorder.stamp[RecordField.{field}]()");
    }
}

/// Emits the consumer's stamp that its result is complete.
pub fn emit_computed(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        w.block(FIRST_CONSUMER_THREAD, |w| emit_stamp(w, family, "COMPUTED"));
    }
}

// =======================================================================
// Waits
// =======================================================================

/// Emits `body`, which waits, between the calls that time it. `timer` is [`EVENT_WAITS`] or
/// [`PAGE_WAITS`] and must have been declared.
pub fn emit_timed(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    timer: &str,
    body: impl FnOnce(&mut SourceWriter),
) {
    if family.profile {
        emit!(w, "{timer}.begin()");
    }
    body(w);
    if family.profile {
        emit!(w, "{timer}.end()");
    }
}

/// Emits the declaration of [`EVENT_WAITS`].
pub fn emit_event_timer(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        emit!(w, "var {EVENT_WAITS} = WaitTimer[True]()");
    }
}

/// Emits the write of [`EVENT_WAITS`] to the record.
pub fn emit_event_waits(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        emit!(w, "recorder.event_waits({EVENT_WAITS})");
    }
}

/// Emits the declaration of [`PAGE_WAITS`]. The first wait is left out of its total, because the
/// record says when that was over.
pub fn emit_page_timer(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        emit!(w, "var {PAGE_WAITS} = WaitTimer[False]()");
    }
}

/// Emits the write of [`PAGE_WAITS`] to the record, for code that one thread runs.
pub fn emit_page_waits(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        emit!(w, "recorder.page_waits({PAGE_WAITS})");
    }
}

/// As [`emit_page_waits`], for code that all consumer threads run.
pub fn emit_consumer_page_waits(w: &mut SourceWriter, family: &LoweredFamily) {
    if family.profile {
        w.block(FIRST_CONSUMER_THREAD, |w| emit_page_waits(w, family));
    }
}

// =======================================================================
// Host
// =======================================================================

/// Emits the allocation of the records, once `prepared` knows how many SMs there are.
pub fn emit_reservation(w: &mut SourceWriter, families: &[LoweredFamily]) {
    emit!(w, "var tasks_per_sm = 0");
    for family in families {
        let tasks = num_tasks(family.task);
        if family.split > 1 {
            emit!(
                w,
                "tasks_per_sm += ceildiv({tasks} * {}, prepared.num_ctas)",
                family.split
            );
        }
        // Whole Tasks, or merges.
        emit!(w, "tasks_per_sm += ceildiv({tasks}, prepared.num_ctas)");
    }
    emit!(w, "prepared.reserve_records(ctx, tasks_per_sm)");
}

/// The number of Tasks before they are split, as Mojo source.
fn num_tasks(task: &TaskFamily) -> String {
    match &task.kind {
        TaskKind::Gemm(g) => format!("{} * {}", mojo::bound(&g.grid[0]), mojo::bound(&g.grid[1])),
        TaskKind::Attention(a) => {
            format!("{} * {}", mojo::bound(&a.grid_m), a.config.num_kv_heads)
        }
        TaskKind::Gather(g) => mojo::bound(&g.grid_m),
        TaskKind::Argmax(a) => mojo::bound(&a.grid_m),
    }
}
