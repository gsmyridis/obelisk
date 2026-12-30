//! One Task family, ready to emit.
//!
//! [`LoweredFamily`] settles what the plan leaves to the target: where each channel lives in
//! SMEM, and which addresses of the launch tables the family uses. The kernel
//! templates and the host code both read it, so they agree on the layout of the tables.

use std::collections::HashSet;

use common::DType;

use super::{
    attention::{self, CacheRing},
    elementwise,
    gemm::{self, GemmForm, channels::PlacedChannel, few_rows, shared_rhs},
    recording, structured,
};
use crate::{
    CodegenErr, TaskFamilyInfo, mojo,
    plan::{BufferId, EventRef, MegakernelPlan, TaskFamily, TaskKind},
    source::{SourceWriter, emit},
    target::nvidia::generation::Generation,
};

pub struct LoweredFamily<'a> {
    pub generation: &'a dyn Generation,
    pub plan: &'a MegakernelPlan,
    pub task: &'a TaskFamily,
    /// Names the family's code: `k<id>_tasks`, `K<id>_BM`. Families with the same code share it.
    pub id: usize,
    /// Number of parts of each Task. `1` means the Task is not split.
    ///
    /// An SM runs all its parts of a split family first, and then all its merges, as the order of
    /// the two `mkt.tasks` says. So an SM that waits in a merge never holds back a part.
    ///
    /// Merge `i` runs on SM `i`, like Task `i` of any family. It would gain nothing elsewhere: a
    /// Task that reads a tile needs its merge first, so an SM that merges is not late for a Task
    /// that the others could already run.
    pub split: i64,
    /// The channels of a GEMM, in the order of their TMA descriptors. Empty for other kinds.
    pub channels: Vec<PlacedChannel<'a>>,
    /// The pages through which attention streams the caches, or 0 if it loads them without TMA.
    pub cache_ring: CacheRing,
    /// The family's part of the address table: first buffers, then the counters of finished parts
    /// if the Tasks are split, then one Event per wait and signal.
    pub addresses: Vec<Address>,
    /// Whether the Tasks write records. See [`recording`](super::recording).
    pub profile: bool,
    /// Whether the loader of a GEMM fills the pages of the right operands before it waits.
    pub early_weight_loads: bool,
    /// The `task_waits` for what a GEMM's index reads need, by position. The others are only for its
    /// tiles.
    pub index_waits: Vec<usize>,
}

/// What the families of a megakernel have in common.
pub struct FamilyOptions {
    pub profile: bool,
    pub early_weight_loads: bool,
    /// The warps that run structured Tasks.
    pub structured_warps: usize,
    /// Every buffer that a Task writes.
    pub written: HashSet<BufferId>,
}

/// One 64-bit entry of the address table: an address in HBM.
pub enum Address {
    /// A buffer that the Task accesses without TMA.
    Buffer(BufferId),
    /// The first counter of the Event family with this index.
    Events(usize),
}

impl<'a> LoweredFamily<'a> {
    pub fn new(
        generation: &'a dyn Generation,
        plan: &'a MegakernelPlan,
        task: &'a TaskFamily,
        id: usize,
        options: &FamilyOptions,
    ) -> Self {
        let split = task.split.as_ref();
        let (channels, mut addresses) = match &task.kind {
            TaskKind::Gemm(g) => match GemmForm::of(generation, task, g) {
                GemmForm::FewRows(products) => (
                    few_rows::place_channels(products, g, id, &options.written),
                    few_rows::addresses(g),
                ),
                GemmForm::SharedRhs => (
                    shared_rhs::place_channels(g, id, &options.written),
                    shared_rhs::addresses(g),
                ),
                GemmForm::Whole | GemmForm::Split => (
                    gemm::channels::place_channels(g, id, &options.written),
                    gemm::split_k::addresses(g, split),
                ),
            },
            TaskKind::Attention(a) => (Vec::new(), attention::addresses(a, split)),
            TaskKind::Elementwise(e) => (Vec::new(), elementwise::addresses(e)),
            TaskKind::Gather(g) => (Vec::new(), structured::gather_addresses(g)),
            TaskKind::Argmax(a) => (Vec::new(), structured::argmax_addresses(a, split)),
            TaskKind::TopKSoftmax(t) => (Vec::new(), structured::top_k_softmax_addresses(t)),
        };
        let cache_ring = match &task.kind {
            TaskKind::Attention(a) => {
                CacheRing::of(generation, plan, a, split, options.structured_warps)
            }
            _ => CacheRing::NONE,
        };
        addresses.extend(split.map(|split| Address::Events(split.finished_parts)));
        let steps = task.as_gemm().map_or(&[][..], |g| &g.step_waits);
        let events = task.task_waits.iter().chain(steps).chain(&task.signals);
        addresses.extend(events.map(|event| Address::Events(event.family)));
        Self {
            generation,
            plan,
            task,
            id,
            split: split.map_or(1, |split| split.num_parts),
            channels,
            cache_ring,
            addresses,
            profile: options.profile,
            index_waits: index_waits(plan, task),
            // Tasks with two products load twice as much. Doing that early for the gate and up
            // projections at batch 16 on an H100 made a decode step of Llama 3.2 1B 40 us slower,
            // and one of Qwen3-1.7B 7 us, while single products made both faster.
            early_weight_loads: options.early_weight_loads
                && task.as_gemm().is_some_and(|g| {
                    let single_input =
                        matches!(&g.b[..], [b] if !options.written.contains(&b.load.buffer));
                    single_input && g.step_waits.is_empty()
                })
                && !task.task_waits.is_empty(),
        }
    }

    /// The buffers that TMA descriptors of the family describe, in their order.
    pub fn described_buffers(&self) -> Vec<BufferId> {
        match &self.task.kind {
            TaskKind::Attention(a) if self.cache_ring.depth > 0 => {
                attention::described_buffers(a).into()
            }
            _ => self.channels.iter().map(|c| c.transfer.buffer).collect(),
        }
    }

    /// Whether the Tasks are products, which take what the generation needs for tensor cores. That
    /// includes the few that then multiply in plain arithmetic.
    pub fn uses_tensor_cores(&self) -> bool {
        self.task.as_gemm().is_some()
    }

    /// The generation's own parameter of `k<id>_tasks`, if this family takes it.
    fn generation_parameter(&self) -> Option<(&'static str, &'static str)> {
        self.generation
            .gemm_parameter()
            .filter(|_| self.uses_tensor_cores())
    }

    fn step_waits(&self) -> &'a [EventRef] {
        self.task.as_gemm().map_or(&[], |g| &g.step_waits)
    }

    /// Mojo source of a pointer to `buffer`, which must be one of the family's
    /// [`addresses`](Self::addresses).
    pub fn pointer(&self, buffer: BufferId) -> String {
        let is_buffer = |address: &Address| matches!(address, Address::Buffer(id) if *id == buffer);
        let entry = self.addresses.iter().position(is_buffer);
        let entry = entry.expect("a family lists every buffer that it uses without TMA");
        address_pointer(self.plan.buffer(buffer).dtype, entry)
    }

    /// Mojo source of pointers to the [partial results](crate::plan::Split::partials) of a split
    /// family, in their order.
    pub fn partial_pointers(&self) -> Vec<String> {
        let partials = self.task.split.iter().flat_map(|split| &split.partials);
        partials.map(|&buffer| self.pointer(buffer)).collect()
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
        if let TaskKind::Elementwise(e) = &self.task.kind {
            elementwise::emit_math(&mut w, self.id, e)?;
        }
        self.emit_tasks_fn(&mut w);
        w.blank();
        if let TaskKind::Gemm(g) = &self.task.kind {
            gemm::descriptors::emit_describe_fn(&mut w, self, g);
        }
        if let TaskKind::Attention(a) = &self.task.kind
            && self.cache_ring.depth > 0
        {
            attention::emit_describe_fn(&mut w, self, a);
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
                tid: Int{own}{syms}{recorder},
            ):
            "#,
            id = self.id,
            own = self
                .generation_parameter()
                .map_or(String::new(), |(name, ty)| format!(", {name}: {ty}")),
            syms = mojo::sym_params(&self.plan.sym_dims),
            recorder = recording::parameter(self),
        );
        w.indented(|w| match &self.task.kind {
            TaskKind::Gemm(g) => gemm::emit_loops(w, self, g),
            TaskKind::Attention(a) if self.split > 1 => attention::emit_split_loops(w, self, a),
            TaskKind::Attention(a) => attention::emit_loop(w, self, a),
            TaskKind::Elementwise(e) => elementwise::emit_loop(w, self, e),
            TaskKind::Gather(g) => structured::emit_gather(w, self, g),
            TaskKind::Argmax(a) if self.split > 1 => structured::emit_argmax_split(w, self, a),
            TaskKind::Argmax(a) => structured::emit_argmax(w, self, a),
            TaskKind::TopKSoftmax(t) => structured::emit_top_k_softmax(w, self, t),
        });
    }

    /// What the emitted artifact says about the family.
    pub fn info(&self) -> TaskFamilyInfo {
        let kind = match &self.task.kind {
            TaskKind::Gemm(_) => "gemm",
            TaskKind::Attention(_) => "attention",
            TaskKind::Gather(_) => "gather",
            TaskKind::Argmax(_) => "argmax",
            TaskKind::Elementwise(_) => "elementwise",
            TaskKind::TopKSoftmax(_) => "top_k_softmax",
        };
        let rhs = self.task.as_gemm().map_or(&[][..], |g| &g.b);
        let bytes = rhs.iter().map(|b| {
            let buffer = self.plan.buffer(b.load.buffer);
            let [rows, cols] = mojo::static_matrix(buffer);
            let rows = match b.load.matrix {
                // Each row of the result reads a matrix of its own.
                Some(matrix) => {
                    let result = self.plan.buffer(self.task.outputs()[0]);
                    matrix.rows * mojo::static_matrix(result)[0]?
                }
                None => rows?,
            };
            Some((rows * cols?) as u64 * buffer.dtype.size_bytes() as u64)
        });
        TaskFamilyInfo {
            name: self.task.name.clone(),
            kind,
            code: self.id,
            weight_bytes: bytes.sum(),
        }
    }

    /// The statement that calls `k<id>_tasks`. The family reads its position in the grid anew, so
    /// that what it computes from it occupies no registers while other families run.
    pub fn call(&self, with_events: &str) -> String {
        format!(
            "k{}_tasks[{with_events}](descs, addresses, desc_at, address_at, pages, mbars, read_sm_id(), read_num_sms(), read_thread_id(){}{}{})",
            self.id,
            self.generation_parameter()
                .map_or(String::new(), |(name, _)| format!(", {name}")),
            mojo::sym_args(&self.plan.sym_dims),
            recording::argument(self)
        )
    }
}

/// The waits of `task` for the Tasks that write what its index reads read. They may include more
/// than are needed, if such a Task writes other tensors too.
fn index_waits(plan: &MegakernelPlan, task: &TaskFamily) -> Vec<usize> {
    let reads = task.as_gemm().map_or(&[][..], |g| &g.index_reads);
    let writes_index = |writer: &&TaskFamily| {
        writer
            .written()
            .any(|b| reads.iter().any(|r| r.buffer == b))
    };
    let writers = plan.tasks.iter().filter(writes_index);
    let signalled: HashSet<usize> = writers.flat_map(|t| &t.signals).map(|e| e.family).collect();
    let waits = task.task_waits.iter().enumerate();
    waits
        .filter(|(_, wait)| signalled.contains(&wait.family))
        .map(|(i, _)| i)
        .collect()
}

/// Address `i` of the running family, as a pointer to `dtype`.
pub fn address_pointer(dtype: DType, i: usize) -> String {
    format!(
        "pointer_at[{}](addresses, address_at + {i})",
        mojo::dtype(dtype)
    )
}
