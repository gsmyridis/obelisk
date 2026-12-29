//! The loader's side of the stream loop over `K`, which whole and split GEMM Tasks share.
//!
//! Each step loads one page of every streamed channel. A split Task runs only its part of the
//! steps. The other side of the loop, which multiplies the pages, depends on the generation.

use super::{
    super::{
        events::{emit_if_events, emit_step_waits},
        family::LoweredFamily,
    },
    channels::{ChannelUse, PlacedChannel, streamed},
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
    emit!(w, "fence_new_mbarriers()");
}

/// Emits the loads of the right operands that need not wait for the Events, into all pages there
/// are. `num_steps` is the number of stream steps, and `first` the step of the whole Task that this
/// loader starts at.
pub fn emit_early_loads(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    num_steps: &str,
    first: &str,
) {
    if !family.early_weight_loads {
        return;
    }
    let depths = right_operands(family).map(|channel| channel.depth);
    let depth = depths.min().expect("a GEMM has a right operand");
    emit!(
        w,
        r#"
        var early_steps = min({depth}, {num_steps})
        for early in range(early_steps):
            var k = {first}early
        "#
    );
    w.indented(|w| {
        for channel in right_operands(family) {
            channel.emit_load(w);
        }
    });
}

fn right_operands<'c, 'a>(
    family: &'c LoweredFamily<'a>,
) -> impl Iterator<Item = &'c PlacedChannel<'a>> {
    let channels = family.channels.iter();
    channels.filter(|channel| channel.usage == ChannelUse::Rhs)
}

/// Emits the body of the loader's stream loop, for step `k`, which is step `offset` of this loader.
pub fn emit_load_step(
    w: &mut SourceWriter,
    family: &LoweredFamily,
    t: &GemmTask,
    wait_once_per_row: bool,
    offset: &str,
) {
    emit_if_events(w, |w| {
        emit_step_waits(w, family, &t.step_waits, wait_once_per_row);
    });
    if !family.early_weight_loads {
        for channel in streamed(&family.channels) {
            channel.emit_load(w);
        }
        return;
    }
    family.channels[0].emit_load(w);
    w.block(&format!("if {offset} >= early_steps:"), |w| {
        for channel in right_operands(family) {
            channel.emit_load(w);
        }
    });
}
