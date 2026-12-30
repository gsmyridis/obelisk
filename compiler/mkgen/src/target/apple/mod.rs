//! Apple GPUs: Metal source for a list of dispatches, from fused kernels.
//!
//! # Where this target leaves the pipeline
//!
//! It takes the graph at [`Stage::MkfFused`](crate::pipeline::Stage::MkfFused), the last one that
//! only says what is computed. `mks` and `mkt` plan how data gets from HBM into the memory of an SM:
//! pages, channels, roles, and Events that Tasks spin on. An Apple GPU has no use for the first
//! three, because it shares one memory with the CPU and caches it by itself. In place of Events, all
//! cores wait for each other. So this target has a plan of its own, a list of dispatches with
//! barriers between them, and shares the math, the fusion and the elementwise functions with the
//! others. `obelisk/metal` launches the list as one megakernel, or one by one.
//!
//! ```text
//!  mkg.graph ──kernel──► KernelMath ──storage, schedule──► loops ──emit──► Metal source
//!  (fused kernels)       (sums and functions)                              + dispatches
//!                                                         ──barriers──► checked for races
//! ```
//!
//! | module | what it does |
//! |---|---|
//! | `plan` | what is emitted, as data |
//! | `kernel` | reads a fused kernel as sums and what is computed from them |
//! | `groups` | sorts the rows of a chunk by the expert that they multiply with |
//! | `storage` | the order in which weights are stored |
//! | `schedule` | the cost model, and the sizes of tasks that follow from it |
//! | `emit` | the loops of a fused kernel |
//! | `entry` | how a kernel is launched by itself, and called by the megakernel |
//! | `structured` | attention, recurrences, gather, argmax and top-k, whose code is in `obelisk/metal/runtime` |
//! | `barriers` | which dispatches wait, and the check that none race |
//! | `msl` | how sizes, indices and elementwise math are written in Metal |

mod barriers;

mod emit;

mod entry;
use entry::Kernel;

mod groups;
use groups::{Grouping, SortedPairs};

mod kernel;
use kernel::KernelMath;

mod msl;

mod plan;
pub use plan::{Arg, BufferId, Content, Dispatch, EmittedMetal, Layout, MetalBuffer, Work};

mod schedule;
use schedule::Lanes;

mod storage;
use storage::Layouts;

mod structured;
use structured::Launch;

use std::collections::{BTreeSet, HashMap, HashSet};

use common::{DType, Dim, TypeExt};
use dialect_mkf::ops::kernel::KernelOp;
use dialect_mkg::{
    interfaces::StructuredOpInterface,
    ops::{GatherOp, GraphOp, OutputOp, ReshapeOp},
    passes::{InitSplit, InputSource},
    types::TensorType,
};
use pliron::{
    builtin::op_interfaces::SymbolOpInterface,
    context::{Context, Ptr},
    op::op_cast,
    operation::Operation,
    value::Value,
};

use crate::{CodegenErr, source::SourceWriter};

/// Emits `graph`, lowered to fused kernels, and `init`, which computes its derived weights.
///
/// `is_weight` says for each input of `graph` whether it keeps its value from run to run.
pub fn emit_metal(
    ctx: &Context,
    graph: GraphOp,
    init: Option<&InitSplit>,
    is_weight: &[bool],
) -> Result<EmittedMetal, CodegenErr> {
    let mut emitter = Emitter {
        ctx,
        buffers: Vec::new(),
        buffer_of: HashMap::new(),
        is_weight: Vec::new(),
        layouts: Layouts::default(),
        kernels: Vec::new(),
        sorted_pairs: HashMap::new(),
    };
    emitter.add_main_buffers(graph, is_weight)?;
    if let Some(split) = init {
        emitter.add_init_buffers(split)?;
    }
    let main_kernels = emitter.read_kernels(graph)?;
    let init_kernels = match init {
        Some(split) => emitter.read_kernels(split.init)?,
        None => HashMap::new(),
    };
    emitter.choose_layouts(graph, &main_kernels, init, &init_kernels)?;

    let init = match init {
        Some(split) => emitter.emit_graph(split.init, &init_kernels)?,
        None => Vec::new(),
    };
    let main = emitter.emit_graph(graph, &main_kernels)?;
    let sym_dims: BTreeSet<String> = emitter
        .buffers
        .iter()
        .flat_map(|buffer| &buffer.shape)
        .filter_map(|dim| match dim {
            Dim::Symbolic(name) => Some(name.to_string()),
            Dim::Static(_) => None,
        })
        .collect();
    let mut source = SourceWriter::new();
    for (id, kernel) in emitter.kernels.iter().enumerate() {
        kernel.named(id).emit(&mut source, id);
    }
    let in_main: BTreeSet<usize> = main.iter().map(|dispatch| dispatch.kernel).collect();
    let named: Vec<_> = in_main
        .into_iter()
        .map(|id| (id, emitter.kernels[id].named(id)))
        .collect();
    entry::emit_run_kernel(&mut source, named.iter().map(|(id, kernel)| (*id, kernel)));
    Ok(EmittedMetal {
        source: source.finish(),
        graph_name: graph.get_symbol_name(ctx).to_string(),
        buffers: emitter.buffers,
        sym_dims: sym_dims.into_iter().collect(),
        init,
        main,
    })
}

/// The fused kernels of a graph.
type Kernels = HashMap<Ptr<Operation>, KernelMath>;

struct Emitter<'a> {
    ctx: &'a Context,
    buffers: Vec<MetalBuffer>,
    buffer_of: HashMap<Value, BufferId>,
    /// Whether each buffer keeps its value from run to run.
    is_weight: Vec<bool>,
    layouts: Layouts,
    /// The kernels so far.
    kernels: Vec<Kernel>,
    /// The sorted pairs for each buffer of chosen matrices, and for each size of groups.
    sorted_pairs: HashMap<(BufferId, i64), SortedPairs>,
}

impl Emitter<'_> {
    // -------------------------------------------------------------------
    // Buffers
    // -------------------------------------------------------------------

    fn add_buffer(
        &mut self,
        value: Option<Value>,
        content: Content,
        dtype: DType,
        shape: Vec<Dim>,
        is_weight: bool,
    ) -> BufferId {
        let id = self.buffers.len();
        self.buffers.push(MetalBuffer {
            content,
            dtype,
            layout: Layout::row_major(shape.len()),
            shape,
        });
        self.is_weight.push(is_weight);
        if let Some(value) = value {
            self.buffer_of.insert(value, id);
        }
        id
    }

    fn add_tensor(
        &mut self,
        value: Value,
        content: Content,
        is_weight: bool,
    ) -> Result<BufferId, CodegenErr> {
        let ty = TensorType::of_value(self.ctx, value)
            .map_err(|_| CodegenErr::unsupported("a graph value that is not a tensor"))?;
        let (dtype, shape) = (ty.dtype(), ty.shape().to_vec());
        drop(ty);
        Ok(self.add_buffer(Some(value), content, dtype, shape, is_weight))
    }

    /// Adds the inputs, the results and the values between the dispatches of the main graph.
    fn add_main_buffers(&mut self, graph: GraphOp, is_weight: &[bool]) -> Result<(), CodegenErr> {
        let ctx = self.ctx;
        let entry = graph.get_entry_block(ctx);
        let mut states = HashSet::new();
        for op in entry.iter(ctx) {
            let this = Operation::get_op_dyn(op, ctx);
            if let Some(this) = op_cast::<dyn StructuredOpInterface>(&*this) {
                let updated = this.updated_operands().into_iter();
                states.extend(updated.map(|i| op.deref(ctx).get_operand(i)));
            }
        }
        for (index, arg) in entry.deref(ctx).arguments().enumerate() {
            let is_state = states.contains(&arg);
            let is_weight = is_weight.get(index).copied().unwrap_or(false) && !is_state;
            self.add_tensor(arg, Content::Input { index, is_state }, is_weight)?;
        }
        for op in entry.iter(ctx) {
            if Operation::is_op::<OutputOp>(op, ctx) {
                for value in op.deref(ctx).operands() {
                    if self.buffer_of.contains_key(&value) {
                        return Err(CodegenErr::unsupported(
                            "a graph that returns an input, or the same value twice",
                        ));
                    }
                    self.add_tensor(value, Content::Output, false)?;
                }
            }
        }
        self.add_scratch(graph)
    }

    /// Adds the buffers of the init graph. Weights that the main graph reads too, and the results
    /// that it reads, are there already.
    fn add_init_buffers(&mut self, split: &InitSplit) -> Result<(), CodegenErr> {
        let ctx = self.ctx;
        let entry = split.init.get_entry_block(ctx);
        let main_input = |source: InputSource| split.main_inputs.iter().position(|&s| s == source);
        for (index, arg) in entry.deref(ctx).arguments().enumerate() {
            // The inputs of the main graph are the first buffers, in order.
            match main_input(InputSource::Original(split.init_inputs[index])) {
                Some(shared) => {
                    self.buffer_of.insert(arg, shared);
                }
                None => {
                    self.add_tensor(arg, Content::InitInput { index }, true)?;
                }
            }
        }
        for op in entry.iter(ctx) {
            if Operation::is_op::<OutputOp>(op, ctx) {
                for (result, value) in op.deref(ctx).operands().enumerate() {
                    let buffer = main_input(InputSource::Init(result)).ok_or_else(|| {
                        CodegenErr::unsupported("an init graph whose results are not all used")
                    })?;
                    if self.buffer_of.insert(value, buffer).is_some() {
                        return Err(CodegenErr::unsupported(
                            "an init graph that returns an input, or the same value twice",
                        ));
                    }
                }
            }
        }
        self.add_scratch(split.init)
    }

    /// Adds a buffer for every value of `graph` that has none yet. A reshaped tensor is in the buffer of
    /// the original one, whose elements are in the same order.
    fn add_scratch(&mut self, graph: GraphOp) -> Result<(), CodegenErr> {
        for op in graph.get_entry_block(self.ctx).iter(self.ctx) {
            if let Some(reshape) = Operation::get_op::<ReshapeOp>(op, self.ctx) {
                let from = self.buffer_of[&reshape.get_operand_input(self.ctx)];
                let to = reshape.get_result_res(self.ctx);
                // Weights may be stored in another order than that of the graph.
                if self.is_weight[from] || self.buffer_of.contains_key(&to) {
                    return Err(CodegenErr::unsupported(
                        "a reshape of a weight, or one that is a result of the graph",
                    ));
                }
                self.buffer_of.insert(to, from);
                continue;
            }
            for value in op.deref(self.ctx).results() {
                if !self.buffer_of.contains_key(&value) {
                    self.add_tensor(value, Content::Scratch, false)?;
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------
    // Kernels
    // -------------------------------------------------------------------

    fn read_kernels(&self, graph: GraphOp) -> Result<Kernels, CodegenErr> {
        let ctx = self.ctx;
        let mut kernels = HashMap::new();
        for op in graph.get_entry_block(ctx).iter(ctx) {
            if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
                let math = KernelMath::read(ctx, kernel, |value| self.buffer_of[&value])?;
                kernels.insert(op, math);
            }
        }
        Ok(kernels)
    }

    /// Chooses in which order each weight is stored: as the main graph reads it, and what only the
    /// init graph reads in the order of what is computed from it.
    fn choose_layouts(
        &mut self,
        graph: GraphOp,
        main: &Kernels,
        init: Option<&InitSplit>,
        init_kernels: &Kernels,
    ) -> Result<(), CodegenErr> {
        let ctx = self.ctx;
        let is_weight = |buffer: BufferId| self.is_weight[buffer];
        for op in graph.get_entry_block(ctx).iter(ctx) {
            if Operation::is_op::<GatherOp>(op, ctx) {
                let table = self.buffer_of[&op.deref(ctx).get_operand(0)];
                self.layouts.choose(table, Layout::row_major(2))?;
            } else if let Some(math) = main.get(&op) {
                self.layouts.choose_for_sums(math, is_weight)?;
            }
        }
        if let Some(split) = init {
            let ops: Vec<_> = split.init.get_entry_block(ctx).iter(ctx).collect();
            for math in ops.iter().rev().filter_map(|op| init_kernels.get(op)) {
                self.layouts.follow_result(math, is_weight);
            }
        }
        for (id, buffer) in self.buffers.iter_mut().enumerate() {
            buffer.layout = self.layouts.get(id, buffer.shape.len());
        }
        Ok(())
    }

    /// Emits the ops of `graph` in order, and places barriers.
    fn emit_graph(
        &mut self,
        graph: GraphOp,
        kernels: &Kernels,
    ) -> Result<Vec<Dispatch>, CodegenErr> {
        let ctx = self.ctx;
        let mut dispatches = Vec::new();
        for op in graph.get_entry_block(ctx).iter(ctx) {
            if Operation::is_op::<OutputOp>(op, ctx) || Operation::is_op::<ReshapeOp>(op, ctx) {
                continue;
            }
            let launches = if let Some(math) = kernels.get(&op) {
                self.emit_math(math)?
            } else {
                let mut scratch = Vec::new();
                let first = self.buffers.len();
                let launches = structured::emit_op(
                    ctx,
                    op,
                    |value| self.buffer_of[&value],
                    |dtype, shape| {
                        scratch.push((dtype, shape));
                        first + scratch.len() - 1
                    },
                )?;
                for (dtype, shape) in scratch {
                    self.add_buffer(None, Content::Scratch, dtype, shape, false);
                }
                launches.ok_or_else(|| {
                    let opid = Operation::get_opid(op, ctx);
                    CodegenErr::unsupported(format!("`{opid}` on an Apple GPU"))
                })?
            };
            for launch in launches {
                dispatches.push(self.name_kernel(launch));
            }
        }
        barriers::place(&mut dispatches, self.buffers.len());
        barriers::verify(&dispatches, self.buffers.len())?;
        Ok(dispatches)
    }

    fn emit_math(&mut self, math: &KernelMath) -> Result<Vec<Launch>, CodegenErr> {
        let [store, ..] = &math.stores[..] else {
            return Err(CodegenErr::unsupported("a kernel without a result"));
        };
        let is_contiguous = |i: usize| {
            let axis = math.sum_axis.expect("a streamed operand has a summed axis");
            self.layouts.is_contiguous_along(&math.operands[i], axis)
        };
        let mut streamed = (0..math.operands.len()).filter(|&i| math.is_streamed(i));
        let lanes = if math.sum_axis.is_some() && streamed.all(is_contiguous) {
            Lanes::Summed
        } else {
            Lanes::Free
        };
        if lanes == Lanes::Summed {
            let is_weight = |i: usize| self.is_weight[math.operands[i].buffer];
            if let Some(grouping) = Grouping::of(math, &self.buffers, is_weight) {
                return self.emit_grouped(math, &grouping);
            }
        }
        let mut free = self.layouts.stored_axes(&store.to);
        // Results are stored where the pairs say, so their maps do not have the axis.
        free.splice(0..0, math.grouped.map(|grouped| grouped.axis));
        let schedule = schedule::schedule_kernel(math, &free, lanes, |i| {
            self.is_weight[math.operands[i].buffer]
        });
        if let Lanes::Tile { column, .. } = schedule.lanes {
            let (first, rest) = math.split_factors(column, |dtype, shape| {
                self.add_buffer(None, Content::Scratch, dtype, shape, false)
            })?;
            if !first.is_empty() {
                let mut launches = Vec::new();
                for math in first.iter().chain([&rest]) {
                    launches.extend(self.emit_math(math)?);
                }
                return Ok(launches);
            }
        }
        let arg = |buffer, writes| Arg { buffer, writes };
        let reads = math.operands.iter().map(|o| arg(o.buffer, false));
        let writes = math.stores.iter().map(|s| arg(s.to.buffer, true));
        Ok(vec![Launch {
            kind: if math.sum_axis.is_some() {
                "contraction"
            } else {
                "elementwise"
            },
            kernel: emit::emit_kernel(math, &schedule, &self.buffers)?,
            args: reads.chain(writes).collect(),
            work: schedule.work(math),
        }])
    }

    /// Emits a kernel over pairs of rows and slots that are sorted by the matrix they multiply with.
    fn emit_grouped(
        &mut self,
        math: &KernelMath,
        grouping: &Grouping,
    ) -> Result<Vec<Launch>, CodegenErr> {
        let (first, rest) = math.split_factors(grouping.column, |dtype, shape| {
            self.add_buffer(None, Content::Scratch, dtype, shape, false)
        })?;
        let mut launches = Vec::new();
        for math in &first {
            launches.extend(self.emit_math(math)?);
        }
        // Without its factors, the kernel has other operands.
        let is_weight = |i: usize| self.is_weight[rest.operands[i].buffer];
        let grouping = Grouping::of(&rest, &self.buffers, is_weight)
            .ok_or_else(|| CodegenErr::unsupported("a mixture that cannot be grouped"))?;
        let chosen = rest.operands[grouping.index].buffer;
        let key = (chosen, grouping.size());
        let pairs = match self.sorted_pairs.get(&key) {
            Some(&pairs) => pairs,
            None => {
                let places = Dim::Static(grouping.max_groups() * grouping.size());
                let [rows, slots, matrices] = [(); 3].map(|()| {
                    let shape = vec![places.clone()];
                    self.add_buffer(None, Content::Scratch, DType::SI32, shape, false)
                });
                let pairs = SortedPairs {
                    rows,
                    slots,
                    matrices,
                };
                launches.push(structured::emit_sort_pairs(&grouping, chosen, pairs)?);
                self.sorted_pairs.insert(key, pairs);
                pairs
            }
        };
        launches.extend(self.emit_math(&grouping.apply(rest, pairs))?);
        Ok(launches)
    }

    /// Gives the kernel of `launch` a number, which is that of an equal one if there is one.
    fn name_kernel(&mut self, launch: Launch) -> Dispatch {
        // Kernels differ in few places, and a model has a dozen, so comparing them all is cheap.
        let known = self
            .kernels
            .iter()
            .position(|kernel| *kernel == launch.kernel);
        let kernel = known.unwrap_or_else(|| {
            self.kernels.push(launch.kernel);
            self.kernels.len() - 1
        });
        Dispatch {
            kernel,
            kind: launch.kind,
            args: launch.args,
            work: launch.work,
            waits: false,
        }
    }
}
