//! One Task family, ready to emit.
//!
//! [`LoweredFamily`] settles what the plan leaves to the target: over how many SMs a Task is
//! split, where each channel lives in SMEM, and which addresses of the launch tables the family
//! uses. The kernel templates and the host code both read it, so they agree on the layout of
//! the tables.

use common::DType;

use super::{
    attention,
    gemm::{self, channels::PlacedChannel},
    split::split_factor,
    structured,
};
use crate::{
    CodegenErr, mojo,
    plan::{BufferId, EventRef, MegakernelPlan, TaskFamily, TaskKind},
    source::{SourceWriter, emit},
    target::hopper::config::HopperConfig,
};

pub struct LoweredFamily<'a> {
    pub plan: &'a MegakernelPlan,
    pub task: &'a TaskFamily,
    /// Names the family's code: `k<id>_tasks`, `K<id>_BM`. Families with the same code share it.
    pub id: usize,
    /// Number of SMs that share each Task. `1` means the Task is not split.
    pub split: usize,
    /// The channels of a GEMM, in the order of their TMA descriptors. Empty for other kinds.
    pub channels: Vec<PlacedChannel<'a>>,
    /// The family's part of the address table: first buffers and scratch, then the counter of
    /// finished parts if the Tasks are split, then one Event per wait and signal.
    pub addresses: Vec<Address>,
}

/// One 64-bit entry of the address table: an address in HBM.
pub enum Address {
    /// A buffer that the Task accesses without TMA.
    Buffer(BufferId),
    /// `f32` partial results of a split Task. Holds the number of elements, as Mojo source.
    Scratch { num_elems: String },
    /// For a split family, one counter per Task that counts its finished parts.
    PartCounters { num_tasks: i64 },
    /// The first counter of the Event family with this index.
    Events(usize),
}

impl<'a> LoweredFamily<'a> {
    pub fn new(
        plan: &'a MegakernelPlan,
        task: &'a TaskFamily,
        id: usize,
        config: &HopperConfig,
    ) -> Self {
        let split = split_factor(plan, task, config);
        let (channels, mut addresses) = match &task.kind {
            TaskKind::Gemm(g) => (
                gemm::channels::place_channels(g, id, split),
                gemm::split_k::addresses(plan, g, split),
            ),
            TaskKind::Attention(a) => (Vec::new(), attention::addresses(a, split)),
            TaskKind::Gather(g) => (
                Vec::new(),
                [g.table, g.indices, g.out].map(Address::Buffer).into(),
            ),
            TaskKind::Argmax(a) => (Vec::new(), [a.logits, a.out].map(Address::Buffer).into()),
        };
        let steps = task.as_gemm().map_or(&[][..], |g| &g.step_waits);
        let events = task.task_waits.iter().chain(steps).chain(&task.signals);
        addresses.extend(events.map(|event| Address::Events(event.family)));
        Self {
            plan,
            task,
            id,
            split,
            channels,
            addresses,
        }
    }

    fn step_waits(&self) -> &'a [EventRef] {
        self.task.as_gemm().map_or(&[], |g| &g.step_waits)
    }

    /// Position in the address table of the first entry of `task_waits`. The others follow it.
    pub fn task_wait_entry(&self) -> usize {
        self.step_wait_entry() - self.task.task_waits.len()
    }

    /// Position in the address table of the first entry of a GEMM's `step_waits`.
    pub fn step_wait_entry(&self) -> usize {
        self.signal_entry() - self.step_waits().len()
    }

    /// Position in the address table of the first entry of `signals`.
    pub fn signal_entry(&self) -> usize {
        self.addresses.len() - self.task.signals.len()
    }

    /// Position in the address table of a split family's part counters.
    pub fn part_counter_entry(&self) -> usize {
        self.task_wait_entry() - 1
    }

    /// Everything the family's Tasks call: constants, elementwise math, `k<id>_tasks`, and
    /// `k<id>_describe` for its TMA descriptors.
    pub fn code(&self) -> Result<String, CodegenErr> {
        let mut w = SourceWriter::new();
        w.blank();
        if let TaskKind::Gemm(g) = &self.task.kind {
            gemm::constants::emit_constants(&mut w, self, g);
        }
        w.blank();
        if let TaskKind::Gemm(g) = &self.task.kind {
            gemm::emit_math(&mut w, self.id, g)?;
        }
        self.emit_tasks_fn(&mut w);
        w.blank();
        if let TaskKind::Gemm(g) = &self.task.kind {
            gemm::descriptors::emit_describe_fn(&mut w, self, g);
        }
        w.blank();
        Ok(w.finish())
    }

    /// Emits `k<id>_tasks`, which runs this SM's share of the family.
    ///
    /// `desc_at` and `address_at` say where the family's entries start in the launch tables. Without
    /// events, the caller must run the families one after another.
    fn emit_tasks_fn(&self, w: &mut SourceWriter) {
        emit!(
            w,
            r#"
            @always_inline
            def k{id}_tasks[with_events: Bool](
                descs: MutPointer[TMADescriptor, MutAnyOrigin],
                addresses: MutPointer[UInt64, MutAnyOrigin],
                desc_at: Int,
                address_at: Int,
                pages: MutPointer[UInt8, MutAnyOrigin, address_space=AddressSpace.shared],
                mbars: MutPointer[SharedMemBarrier, MutAnyOrigin, address_space=AddressSpace.shared],
                sm_id: Int,
                num_sms: Int,
                tid: Int{syms},
            ):
            "#,
            id = self.id,
            syms = mojo::sym_params(&self.plan.sym_dims),
        );
        w.indented(|w| match &self.task.kind {
            TaskKind::Gemm(g) if self.split > 1 => gemm::split_k::emit_loops(w, self, g),
            TaskKind::Gemm(g) => gemm::whole::emit_loop(w, self, g),
            TaskKind::Attention(a) if self.split > 1 => attention::emit_split_loops(w, self, a),
            TaskKind::Attention(a) => attention::emit_loop(w, self, a),
            TaskKind::Gather(g) => structured::emit_gather(w, self, g),
            TaskKind::Argmax(a) => structured::emit_argmax(w, self, a),
        });
    }

    /// The statement that calls `k<id>_tasks`.
    pub fn call(&self, with_events: &str) -> String {
        format!(
            "k{}_tasks[{with_events}](descs, addresses, desc_at, address_at, pages, mbars, sm_id, num_sms, tid{})",
            self.id,
            mojo::sym_args(&self.plan.sym_dims)
        )
    }
}

/// Address `i` of the running family, as a pointer to `dtype`.
pub fn address_pointer(dtype: DType, i: usize) -> String {
    format!(
        "pointer_at[{}](addresses, address_at + {i})",
        mojo::dtype(dtype)
    )
}
