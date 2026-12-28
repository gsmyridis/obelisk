//! What code generation returns: source text and what its caller must know to run it.

use common::{DType, Dim};

use crate::plan::Buffer;

/// Generated Mojo source with its calling convention and its static resource use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedMojo {
    /// Complete Mojo source file. Built as a shared library, it is a Python module.
    pub source: String,
    /// The graph's inputs, then its outputs, in the order the module takes them.
    pub buffers: Vec<BufferSpec>,
    /// The inputs of the init graph, or none if no weight is derived.
    pub init_buffers: Vec<BufferSpec>,
    /// Sizes of the symbolic dimensions are passed in this order.
    pub sym_dims: Vec<String>,
    /// Name of the graph. The names of the generated functions contain it.
    pub graph_name: String,
    /// Dynamic shared memory of one CTA in bytes: the most that any Task family needs.
    pub smem_bytes: usize,
    pub threads_per_cta: u32,
    /// Registers of one CTA, summed over its threads' budgets.
    pub register_budget_per_cta: u32,
    /// The Task families, in the order in which the megakernel runs them.
    pub task_families: Vec<TaskFamilyInfo>,
    /// Number of cross-SM Event families, including those between the parts of a Task that several
    /// SMs share and its merge.
    pub num_event_families: usize,
}

/// What a reader of a profile needs to know about one Task family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskFamilyInfo {
    pub name: String,
    /// `"gemm"`, `"attention"`, `"gather"` or `"argmax"`.
    pub kind: &'static str,
    /// Index of the first family with the same code. The layers of a model share theirs.
    pub code: usize,
    /// Size of the right operands of its matrix products, which its Tasks read from HBM. For a
    /// model these are the weights. `None` if a size is symbolic, and 0 for other kinds.
    pub weight_bytes: Option<u64>,
}

/// A buffer that the megakernel's caller provides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferSpec {
    pub dtype: DType,
    pub shape: Vec<Dim>,
    pub access: BufferAccess,
}

impl BufferSpec {
    pub(crate) fn new(buffer: &Buffer, access: BufferAccess) -> Self {
        Self {
            dtype: buffer.dtype,
            shape: buffer.shape.clone(),
            access,
        }
    }
}

/// How a megakernel uses one of its caller's buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferAccess {
    Read,
    /// It fills the buffer: a result.
    Write,
    /// It updates the buffer in place: state that lives from one run to the next.
    ReadWrite,
}
