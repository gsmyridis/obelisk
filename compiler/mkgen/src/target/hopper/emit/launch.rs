//! The host functions that prepare and start a run.
//!
//! `prepare_<graph>` checks the caller's buffers, allocates the intermediate tensors, and fills
//! the two launch tables that the kernels read: TMA descriptors, and the addresses of buffers and
//! Events. The launchers then pass only the tables and the symbolic sizes.

use std::collections::HashMap;

use common::DType;

use super::{
    Emission, emit_title,
    family::{Address, LoweredFamily},
};
use crate::{
    mojo,
    plan::{Buffer, BufferId, MegakernelPlan},
    source::{SourceWriter, emit},
    target::hopper::check::tma_buffers,
};

pub fn emit_launchers(w: &mut SourceWriter, e: &Emission) {
    emit_title(w, "Host Launchers");
    emit_prepare(w, e);
    emit_launch_megakernel(w, e.plan);
    if e.config.emit_baseline {
        emit_launch_baseline(w, e);
    }
}

// =======================================================================
// Launchers
// =======================================================================

const LAUNCH_SIZE: &str =
    "grid_dim=prepared.num_ctas, block_dim=THREADS_PER_CTA, shared_mem_bytes=SMEM_BYTES";

/// The symbolic sizes as kernel arguments.
fn kernel_syms(plan: &MegakernelPlan) -> String {
    let syms = plan.sym_dims.iter();
    mojo::trailing(syms.map(|s| format!("Int64({})", mojo::sym(s))))
}

fn emit_launch_megakernel(w: &mut SourceWriter, plan: &MegakernelPlan) {
    emit!(
        w,
        r#"
        def launch_{name}_megakernel(ctx: DeviceContext, mut prepared: LaunchState{params}) raises:
            """Starts one run. `prepared` and the buffers it was built from must outlive it."""
            prepared.events.enqueue_fill(UInt32(0))
            ctx.enqueue_function[{name}_megakernel](prepared.descs.unsafe_ptr(), prepared.addresses.unsafe_ptr(){syms}, {LAUNCH_SIZE})


        "#,
        name = plan.graph_name,
        params = mojo::sym_params(&plan.sym_dims),
        syms = kernel_syms(plan),
    );
}

fn emit_launch_baseline(w: &mut SourceWriter, e: &Emission) {
    let name = &e.plan.graph_name;
    let syms = kernel_syms(e.plan);
    emit!(
        w,
        r#"
        def launch_{name}_baseline(ctx: DeviceContext, mut prepared: LaunchState{params}) raises:
            """The same run as one kernel per Task family."""
        "#,
        params = mojo::sym_params(&e.plan.sym_dims),
    );
    w.indented(|w| {
        // Only the part counters of split Tasks are used here.
        if e.has_splits() {
            emit!(w, "prepared.events.enqueue_fill(UInt32(0))");
        }
        for (family, desc_at, address_at) in with_cursors(&e.families.all) {
            emit!(
                w,
                "ctx.enqueue_function[{name}_baseline_k{}](prepared.descs.unsafe_ptr(), prepared.addresses.unsafe_ptr(), Int64({desc_at}), Int64({address_at}){syms}, {LAUNCH_SIZE})",
                family.id
            );
        }
    });
    w.blank();
    w.blank();
}

/// Each family with the positions of its first descriptor and its first entry.
fn with_cursors<'c, 'a>(
    families: &'c [LoweredFamily<'a>],
) -> impl Iterator<Item = (&'c LoweredFamily<'a>, usize, usize)> {
    let (mut desc_at, mut address_at) = (0, 0);
    families.iter().map(move |family| {
        let at = (family, desc_at, address_at);
        desc_at += family.channels.len();
        address_at += family.addresses.len();
        at
    })
}

// =======================================================================
// Preparation
// =======================================================================

fn emit_prepare(w: &mut SourceWriter, e: &Emission) {
    emit!(
        w,
        r#"
        def prepare_{name}(ctx: DeviceContext, bufs: Buffers{params}) raises -> LaunchState:
            """Builds what every run on `bufs` shares."""
            var errors = DeferredError()
            errors.check_count("buffers", len(bufs), {num_buffers})
            errors.raise_if_any()
        "#,
        name = e.plan.graph_name,
        params = mojo::sym_params(&e.plan.sym_dims),
        num_buffers = e.plan.external_buffers.len(),
    );
    w.indented(|w| {
        emit_buffer_checks(w, e.plan);
        emit_reservation(w, e);
        let lists = InternalBufferLists::emit(w, e.plan);
        for events in &e.plan.events {
            emit!(w, "prepared.add_events({})", mojo::num_events(events));
        }
        emit_tables(w, e, &lists);
        emit!(w, "errors.raise_if_any()");
        emit!(w, "return prepared^");
    });
    w.blank();
    w.blank();
}

/// Emits checks that reject a wrong size before anything reads or writes out of bounds.
fn emit_buffer_checks(w: &mut SourceWriter, plan: &MegakernelPlan) {
    let tma_buffers = tma_buffers(plan);
    for (id, buffer) in plan.buffers() {
        let name = &buffer.name;
        let elem_bytes = buffer.dtype.size_bytes();
        let num_elems = mojo::num_elems(buffer);
        let len = match id {
            BufferId::External(i) => format!("len(bufs[{i}])"),
            BufferId::Internal(_) => format!("{num_elems} * {elem_bytes}"),
        };
        match buffer.shape.as_slice() {
            [rows, cols] if tma_buffers.contains(&id) => emit!(
                w,
                r#"errors.check_buffer("{name}", {len}, {}, {}, {elem_bytes})"#,
                mojo::dim(rows),
                mojo::dim(cols)
            ),
            _ => emit!(
                w,
                r#"errors.check_length("{name}", {len}, {num_elems}, {elem_bytes})"#
            ),
        }
    }
    emit!(w, "errors.raise_if_any()");
}

/// Emits `prepared`, whose one arena holds all intermediate tensors and scratch, and whose one
/// array holds all Event counters. No offset gets a variable of its own, for the reason in
/// [`InternalBufferLists`].
fn emit_reservation(w: &mut SourceWriter, e: &Emission) {
    emit!(w, "var arena_bytes = 0");
    emit!(w, "var num_counters = 0");
    for buffer in &e.plan.internal_buffers {
        emit!(
            w,
            "arena_bytes += tensor_bytes({}, {})",
            mojo::num_elems(buffer),
            buffer.dtype.size_bytes()
        );
    }
    for events in &e.plan.events {
        let count = mojo::num_events(events);
        emit!(w, "num_counters += event_counters({count})");
    }
    let families = &e.families.all;
    for entry in families.iter().flat_map(|family| &family.addresses) {
        match entry {
            Address::Scratch { num_elems } => {
                emit!(w, "arena_bytes += tensor_bytes({num_elems}, 4)");
            }
            Address::PartCounters { num_tasks } => {
                emit!(w, "num_counters += event_counters({num_tasks})");
            }
            Address::Buffer(_) | Address::Events(_) => {}
        }
    }
    emit!(
        w,
        "var prepared = LaunchState(ctx, {}, {}, num_counters, arena_bytes, NUM_SMS)",
        families.iter().map(|f| f.channels.len()).sum::<usize>(),
        families.iter().map(|f| f.addresses.len()).sum::<usize>()
    );
}

/// Emits the code that fills both launch tables, family by family.
fn emit_tables(w: &mut SourceWriter, e: &Emission, lists: &InternalBufferLists) {
    w.template(
        r#"
        with prepared.descs.map_to_host() as desc_bytes, prepared.addresses.map_to_host() as address_host:
            var descs = desc_bytes.unsafe_ptr().unsafe_bitcast[TMADescriptor]()
            var addresses = address_host.unsafe_ptr()
        "#,
    );
    w.indented(|w| {
        for (family, desc_at, address_at) in with_cursors(&e.families.all) {
            emit!(w, "# @{}", family.task.name);
            if !family.channels.is_empty() {
                let channels = family.channels.iter();
                emit!(
                    w,
                    "k{}_describe(errors, ctx, descs.unsafe_offset({desc_at}){}{})",
                    family.id,
                    mojo::trailing(channels.map(|c| lists.place(e.plan, c.transfer.buffer))),
                    mojo::sym_args(&e.plan.sym_dims)
                );
            }
            for (i, entry) in family.addresses.iter().enumerate() {
                let address = match entry {
                    Address::Buffer(id) => format!("device_address({})", lists.place(e.plan, *id)),
                    Address::Scratch { num_elems } => {
                        format!("prepared.add_partials({num_elems}, 4)")
                    }
                    Address::PartCounters { num_tasks } => {
                        format!("prepared.add_partial_events({num_tasks})")
                    }
                    Address::Events(events) => format!("prepared.event_address({events})"),
                };
                emit!(w, "addresses[unsafe_offset={}] = {address}", address_at + i);
            }
        }
    });
}

/// Where `prepare_<graph>` keeps the intermediate tensors: in one list per dtype.
///
/// Every call that can raise destroys the locals of its function on the error path. With a
/// variable per buffer that cleanup grows with the square of the model's depth, and so does
/// the time Mojo takes to compile it.
struct InternalBufferLists {
    /// The list element that holds each internal buffer, such as `bufs_float16[3]`.
    places: Vec<String>,
}

impl InternalBufferLists {
    /// Emits the lists and the allocation of every internal buffer.
    fn emit(w: &mut SourceWriter, plan: &MegakernelPlan) -> Self {
        let list = |buffer: &Buffer| {
            let dtype = mojo::dtype(buffer.dtype);
            format!("bufs_{}", dtype.trim_start_matches("DType."))
        };
        let mut lengths: HashMap<DType, usize> = HashMap::new();
        for buffer in &plan.internal_buffers {
            if lengths.insert(buffer.dtype, 0).is_none() {
                let dtype = mojo::dtype(buffer.dtype);
                emit!(w, "var {} = List[DeviceBuffer[{dtype}]]()", list(buffer));
            }
        }
        let mut places = Vec::with_capacity(plan.internal_buffers.len());
        for buffer in &plan.internal_buffers {
            let list = list(buffer);
            emit!(
                w,
                "prepared.add_tensor({list}, {})  # {}",
                mojo::num_elems(buffer),
                buffer.name
            );
            let length = lengths.entry(buffer.dtype).or_default();
            places.push(format!("{list}[{length}]"));
            *length += 1;
        }
        Self { places }
    }

    /// An expression for the typed device buffer `id`.
    fn place(&self, plan: &MegakernelPlan, id: BufferId) -> String {
        match id {
            BufferId::External(i) => {
                let dtype = mojo::dtype(plan.external_buffers[i].dtype);
                format!("buffer_as[{dtype}](bufs, {i})")
            }
            BufferId::Internal(i) => self.places[i].clone(),
        }
    }
}
