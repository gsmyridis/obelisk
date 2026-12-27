//! The loader's side of the stream loop over `K`, which whole and split GEMM Tasks share.
//!
//! Each step loads one page of every streamed channel. A split Task runs only its part of the
//! steps. The other side of the loop, which multiplies the pages, depends on the generation.

use super::{
    super::{
        events::{emit_if_events, emit_step_waits},
        family::LoweredFamily,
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

/// Emits the initialization of the mbarriers of a Task or part, for one thread. `page` names the
/// loop variable.
pub fn emit_mbarrier_init(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask, page: &str) {
    for channel in &family.channels {
        channel.emit_init(w, family.generation, t, page);
    }
    family.generation.emit_extra_mbarrier_init(w, t);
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
