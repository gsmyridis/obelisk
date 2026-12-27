//! One Task family, ready to emit.
//!
//! [`LoweredFamily`] settles what the plan leaves to the target: where each channel lives in
//! SMEM, and which addresses of the launch tables the family uses. The kernel templates and the host code both read it, so they agree on the layout of
//! the tables.

use common::{DType, Dim};
use dialect_mkt::BoundExpr;

use super::{
    attention,
    gemm::{self, channels::PlacedChannel},
    recording, structured,
};
use crate::{
    CodegenErr, TaskFamilyInfo, mojo,
    plan::{BufferId, EventRef, MegakernelPlan, TaskFamily, TaskKind},
    source::{SourceWriter, emit},
};

pub struct LoweredFamily<'a> {
    pub plan: &'a MegakernelPlan,
    pub task: &'a TaskFamily,
    /// Names the family's code: `k<id>_tasks`, `K<id>_BM`. Families with the same code share it.
    pub id: usize,
    /// Number of parts of each Task. `1` means the Task is not split.
    ///
    /// An SM runs all its parts of a split family first, and then all its merges, as the order of
    /// the two `mkt.tasks` says. So an SM that waits in a merge never holds back a part.
    pub split: i64,
    /// The channels of a GEMM, in the order of their TMA descriptors. Empty for other kinds.
    pub channels: Vec<PlacedChannel<'a>>,
    /// The family's part of the address table: first buffers, then the counters of finished parts
    /// if the Tasks are split, then one Event per wait and signal.
    pub addresses: Vec<Address>,
    /// Where this split family places its merge Tasks across SMs.
    pub merge_placement: MergePlacement,
    /// Whether the Tasks write records. See [`recording`](super::recording).
    pub profile: bool,
}

/// How a split family maps `sm_id` to its initial merge Task index `mtask`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MergePlacement {
    /// Start at `SM 0` (`mtask = sm_id`).
    Low,
    /// Start from the top SM down (`mtask = num_sms - 1 - sm_id`), placing merges onto trailing
    /// SMs left idle by power-of-two split grids or a following under-subscribed family.
    High,
    /// Shift start by `offset` SMs (`SM offset..`) so consecutive `Low` merges hit disjoint SMs.
    Offset(i64),
}

/// One 64-bit entry of the address table: an address in HBM.
pub enum Address {
    /// A buffer that the Task accesses without TMA.
    Buffer(BufferId),
    /// The first counter of the Event family with this index.
    Events(usize),
}

impl<'a> LoweredFamily<'a> {
    pub fn new(plan: &'a MegakernelPlan, task: &'a TaskFamily, id: usize, profile: bool) -> Self {
        let split = task.split.as_ref();
        let (channels, mut addresses) = match &task.kind {
            TaskKind::Gemm(g) => (
                gemm::channels::place_channels(g, id),
                gemm::split_k::addresses(g, split),
            ),
            TaskKind::Attention(a) => (Vec::new(), attention::addresses(a, split)),
            TaskKind::Gather(g) => (
                Vec::new(),
                [g.table, g.indices, g.out].map(Address::Buffer).into(),
            ),
            TaskKind::Argmax(a) => {
                let partials = split.into_iter().flat_map(|s| &s.partials).copied();
                let addrs = [a.logits, a.out]
                    .into_iter()
                    .chain(partials)
                    .map(Address::Buffer)
                    .collect();
                (Vec::new(), addrs)
            }
        };
        addresses.extend(split.map(|split| Address::Events(split.finished_parts)));
        let steps = task.as_gemm().map_or(&[][..], |g| &g.step_waits);
        let events = task.task_waits.iter().chain(steps).chain(&task.signals);
        addresses.extend(events.map(|event| Address::Events(event.family)));
        let merge_placement = choose_merge_placement(plan, task);
        Self {
            plan,
            task,
            id,
            split: split.map_or(1, |split| split.num_parts),
            channels,
            addresses,
            merge_placement,
            profile,
        }
    }

    /// Emits the initial `var mtask = ...` binding for a split family's merge phase.
    pub fn emit_merge_init(&self, w: &mut SourceWriter) {
        match self.merge_placement {
            MergePlacement::Low => emit!(w, "var mtask = sm_id"),
            MergePlacement::High => emit!(w, "var mtask = num_sms - 1 - sm_id"),
            MergePlacement::Offset(shift) => emit!(
                w,
                r#"
                var mshift = {shift} if {shift} < num_sms else 0
                var mtask = sm_id - mshift if sm_id >= mshift else sm_id + num_sms - mshift
                "#
            ),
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
                tid: Int{syms}{recorder},
            ):
            "#,
            id = self.id,
            syms = mojo::sym_params(&self.plan.sym_dims),
            recorder = recording::parameter(self),
        );
        w.indented(|w| match &self.task.kind {
            TaskKind::Gemm(g) if self.split > 1 => gemm::split_k::emit_loops(w, self, g),
            TaskKind::Gemm(g) => gemm::whole::emit_loop(w, self, g),
            TaskKind::Attention(a) if self.split > 1 => attention::emit_split_loops(w, self, a),
            TaskKind::Attention(a) => attention::emit_loop(w, self, a),
            TaskKind::Gather(g) => structured::emit_gather(w, self, g),
            TaskKind::Argmax(a) if self.split > 1 => structured::emit_argmax_split(w, self, a),
            TaskKind::Argmax(a) => structured::emit_argmax(w, self, a),
        });
    }

    /// What the emitted artifact says about the family.
    pub fn info(&self) -> TaskFamilyInfo {
        let kind = match &self.task.kind {
            TaskKind::Gemm(_) => "gemm",
            TaskKind::Attention(_) => "attention",
            TaskKind::Gather(_) => "gather",
            TaskKind::Argmax(_) => "argmax",
        };
        let rhs = self.task.as_gemm().map_or(&[][..], |g| &g.b);
        let bytes = rhs.iter().map(|b| {
            let buffer = self.plan.buffer(b.load.buffer);
            let elems = buffer.shape.iter().map(|dim| match dim {
                Dim::Static(n) => Some(*n as u64),
                Dim::Symbolic(_) => None,
            });
            let elems = elems.product::<Option<u64>>()?;
            Some(elems * buffer.dtype.size_bytes() as u64)
        });
        TaskFamilyInfo {
            name: self.task.name.clone(),
            kind,
            code: self.id,
            weight_bytes: bytes.sum(),
        }
    }

    /// The statement that calls `k<id>_tasks`.
    pub fn call(&self, with_events: &str) -> String {
        format!(
            "k{}_tasks[{with_events}](descs, addresses, desc_at, address_at, pages, mbars, sm_id, num_sms, tid{}{})",
            self.id,
            mojo::sym_args(&self.plan.sym_dims),
            recording::argument(self)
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

/// Static base-task count (before splitting) of `task`, if every grid bound is static.
fn static_base_tasks(task: &TaskFamily) -> Option<i64> {
    let bound = |b: &BoundExpr| match b {
        BoundExpr::Static(n) => Some(*n),
        BoundExpr::CeilDiv { .. } => None,
    };
    match &task.kind {
        TaskKind::Gemm(g) => Some(bound(&g.grid[0])? * bound(&g.grid[1])?),
        TaskKind::Attention(a) => Some(bound(&a.grid_m)? * a.config.num_kv_heads),
        TaskKind::Gather(g) => bound(&g.grid_m),
        TaskKind::Argmax(a) => bound(&a.grid_m),
    }
}

/// Static part count of `task`, if its grid is static.
fn static_part_tasks(task: &TaskFamily) -> Option<i64> {
    let base = static_base_tasks(task)?;
    let split = task.split.as_ref().map_or(1, |s| s.num_parts);
    Some(base * split)
}

/// Chooses SM placement for a split family's merge phase without piling consecutive merges onto
/// the same SMs or waking trailing SMs that do not participate in the split parts (which would
/// otherwise spin on L2 event counters for tens of microseconds), while keeping identical layers'
/// placements identical for code sharing.
fn choose_merge_placement(plan: &MegakernelPlan, task: &TaskFamily) -> MergePlacement {
    if task.split.is_none() {
        return MergePlacement::Low;
    }
    if matches!(task.kind, TaskKind::Argmax(_)) {
        return MergePlacement::High;
    }
    if matches!(task.kind, TaskKind::Attention(_)) {
        // Place Split-KV merges on the last `base_tasks` SMs of the split parts (e.g. SM 120..127),
        // which run the highest (often inactive) splits and do not overlap `Low` GEMM merges.
        if let (Some(parts), Some(base)) = (static_part_tasks(task), static_base_tasks(task))
            && parts > base
        {
            return MergePlacement::Offset(parts - base);
        }
        return MergePlacement::Low;
    }
    if let Some(next) = plan.tasks.get(task.index + 1)
        && let (Some(cur), Some(nxt)) = (static_part_tasks(task), static_part_tasks(next))
        && nxt < cur
    {
        // Hide merges on SMs `nxt..cur` that ran this family's parts and skip the next family
        // (e.g. `o_merge` on SM 96..127 while SM 0..95 run `gate_up`).
        return MergePlacement::Offset(nxt);
    }
    // If the immediately preceding family also ran a `Low` merge, shift past its SMs so the two
    // consecutive merges touch disjoint SM ranges instead of stacking lag on SM 0..31.
    if let Some(prev_idx) = task.index.checked_sub(1) {
        let prev = &plan.tasks[prev_idx];
        if prev.split.is_some()
            && choose_merge_placement(plan, prev) == MergePlacement::Low
            && let Some(prev_base) = static_base_tasks(prev)
            && prev_base > 0
        {
            return MergePlacement::Offset(prev_base);
        }
    }
    MergePlacement::Low
}
