//! What is emitted for Apple GPUs, as plain data: buffers, and dispatches over them.

use common::{DType, Dim};

/// Index of a buffer in [`EmittedMetal::buffers`].
pub type BufferId = usize;

/// Metal source and the dispatches that run it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedMetal {
    /// Metal source, which needs the kernels of `obelisk/metal/runtime` and a constant for each of
    /// [`sym_dims`](Self::sym_dims) in front of it.
    pub source: String,
    pub graph_name: String,
    pub buffers: Vec<MetalBuffer>,
    /// The symbolic dimensions. The source calls the size of dimension `B` `DIM_B`.
    pub sym_dims: Vec<String>,
    /// Computes the derived weights, once.
    pub init: Vec<Dispatch>,
    /// One run of the graph.
    pub main: Vec<Dispatch>,
}

/// A buffer and what it holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalBuffer {
    pub content: Content,
    pub dtype: DType,
    /// The shape in the graph. Its elements are stored as `layout` says.
    pub shape: Vec<Dim>,
    pub layout: Layout,
}

/// Which value of the graph a buffer holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Content {
    /// Input `index` of the main graph.
    Input {
        index: usize,
        /// Whether the graph updates it in place, such as a KV cache.
        is_state: bool,
    },
    /// A result of the main graph.
    Output,
    /// Input `index` of the init graph, which the main graph does not read.
    InitInput { index: usize },
    /// A value between two dispatches.
    Scratch,
}

/// Where the elements of a buffer are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Layout {
    /// Dense. Entry `i` is the dimension of the graph's shape that is `i`-th in memory, the last
    /// one being contiguous. `[1, 0]` stores a matrix transposed.
    Strided(Vec<usize>),
    /// Rows of 4-bit weights along the second-to-last dimension. `obelisk/metal/runtime/packed.metal`
    /// describes a row.
    PackedRows,
}

impl Layout {
    /// The layout of a tensor that nothing asks to be stored in another way.
    pub fn row_major(rank: usize) -> Self {
        Self::Strided((0..rank).collect())
    }
}

/// One launch of a kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dispatch {
    /// The number of its kernel. Number 3 is called `k3` in the source. The layers of a model share
    /// theirs.
    pub kernel: usize,
    /// `"contraction"`, `"elementwise"`, or the name of what a kernel of the runtime does, such as `"attention"`.
    pub kind: &'static str,
    /// The arguments of the kernel, in order.
    pub args: Vec<Arg>,
    pub work: Work,
    /// Whether it has to wait until all dispatches before it are done.
    pub waits: bool,
}

/// A buffer that a kernel is launched with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arg {
    pub buffer: BufferId,
    /// Whether the kernel writes to it. It may read it too.
    pub writes: bool,
}

/// How the work of a dispatch is spread over the GPU.
///
/// Each core gets a threadgroup, unless there are fewer tasks than cores or each task gets one. The work is a number of
/// equal tasks, and each SIMD group, or each threadgroup of attention, takes every n-th one. A kernel only
/// learns how many groups there are from its launch, so the source does not depend on the number of
/// cores, which differs between Macs of one GPU family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Work {
    /// The number of tasks is the product of `ceil(size / tile)` over these.
    pub tasks: Vec<(Dim, i64)>,
    /// SIMD groups of a threadgroup.
    pub simdgroups: u32,
    /// Whether each task has a threadgroup of its own, whose SIMD groups compute it together. Such a
    /// kernel cannot be a stage of a megakernel, where a core has a single threadgroup.
    pub threadgroup_per_task: bool,
    /// Threadgroup memory that the kernel takes as its only such argument, or 0.
    pub threadgroup_bytes: usize,
}

impl Work {
    /// Work of which each core has one threadgroup.
    pub fn per_core(tasks: Vec<(Dim, i64)>, simdgroups: u32) -> Self {
        Self {
            tasks,
            simdgroups,
            threadgroup_per_task: false,
            threadgroup_bytes: 0,
        }
    }

    /// Work of which each task has a threadgroup.
    pub fn per_task(tasks: Vec<(Dim, i64)>, simdgroups: u32) -> Self {
        Self {
            threadgroup_per_task: true,
            ..Self::per_core(tasks, simdgroups)
        }
    }

    pub fn with_memory(self, threadgroup_bytes: usize) -> Self {
        Self {
            threadgroup_bytes,
            ..self
        }
    }
}
