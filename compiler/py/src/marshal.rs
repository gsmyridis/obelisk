//! Converts between compiler types and the plain tuples that cross to Python.
//!
//! `obelisk/_native.pyi` documents the same tuples from the Python side.

use common::{BinaryKind, Combiner, DType, Device, Dim, UnaryKind};
use dialect_mkg::passes::{InitSplit, InputSource, RewriteOptions};
use dialect_mkg::types::TensorType;
use mkgen::{
    BufferAccess, BufferSpec, EmittedMojo,
    target::{
        Platform,
        apple::{Content, Dispatch, EmittedMetal, Layout, MetalBuffer},
    },
};
use pliron::identifier::Identifier;
use pyo3::PyResult;

use crate::errors::{CompileError, GraphBuildError, VerificationError};

/// `(is_symbolic, size, name)`.
pub type RawDim = (bool, i64, Option<String>);

/// `(dims, dtype, device_kind, device_id)`.
pub type RawTensorType = (Vec<RawDim>, &'static str, &'static str, u32);

/// The fields of a [`BufferSpec`]: `(dims, dtype, access)`.
pub type RawBuffer = (Vec<RawDim>, &'static str, &'static str);

/// The fields of [`RewriteOptions`]: `(hoist_scales, fold_weight_scales, allow_f16_scale_hoist)`.
pub type RawRewrites = (bool, bool, bool);

/// Where one input of a compiled graph comes from: `(true, r)` is result `r` of the init graph,
/// and `(false, j)` is input `j` of the source graph.
pub type RawInputSource = (bool, usize);

/// The fields of an [`EmittedMojo`]: `(source, graph_name, buffers, init_buffers, sym_dims,
/// smem_bytes, threads_per_cta, register_budget_per_cta, task_families, num_event_families)`.
pub type RawEmittedMojo = (
    String,
    String,
    Vec<RawBuffer>,
    Vec<RawBuffer>,
    Vec<String>,
    usize,
    u32,
    u32,
    Vec<RawTaskFamily>,
    usize,
);

/// The fields of a [`TaskFamilyInfo`](mkgen::TaskFamilyInfo): `(name, kind, code, weight_bytes)`.
pub type RawTaskFamily = (String, &'static str, usize, Option<u64>);

/// The fields of an [`EmittedMetal`]: `(source, graph_name, buffers, sym_dims, init, main)`.
pub type RawEmittedMetal = (
    String,
    String,
    Vec<RawMetalBuffer>,
    Vec<String>,
    Vec<RawDispatch>,
    Vec<RawDispatch>,
);

/// `(content, index, is_state, dtype, dims, order)`. `index` counts the inputs of the graph that
/// `content` names, and `order` is `None` for rows of 4-bit weights.
pub type RawMetalBuffer = (
    &'static str,
    usize,
    bool,
    &'static str,
    Vec<RawDim>,
    Option<Vec<usize>>,
);

/// `(kernel, kind, args, tasks, simdgroups, threadgroup_per_task, threadgroup_bytes, waits)`, where an
/// argument is `(buffer, writes)` and `tasks` are pairs of a size and a tile.
pub type RawDispatch = (
    usize,
    &'static str,
    Vec<(usize, bool)>,
    Vec<(RawDim, i64)>,
    u32,
    bool,
    usize,
    bool,
);

// =======================================================================
// From Python
// =======================================================================

pub fn parse_dtype(keyword: &str) -> PyResult<DType> {
    DType::from_keyword(keyword)
        .ok_or_else(|| VerificationError::new_err(format!("unknown dtype `{keyword}`")))
}

pub fn parse_combiner(keyword: &str) -> PyResult<Combiner> {
    Combiner::from_keyword(keyword)
        .ok_or_else(|| VerificationError::new_err(format!("unknown combiner `{keyword}`")))
}

pub fn parse_unary_kind(name: &str) -> PyResult<UnaryKind> {
    UnaryKind::from_name(name)
        .ok_or_else(|| GraphBuildError::new_err(format!("unknown op `{name}`")))
}

pub fn parse_binary_kind(name: &str) -> PyResult<BinaryKind> {
    BinaryKind::from_name(name)
        .ok_or_else(|| GraphBuildError::new_err(format!("unknown op `{name}`")))
}

pub fn parse_device(kind: &str, id: u32) -> PyResult<Device> {
    match kind {
        "cpu" => Ok(Device::Cpu(id)),
        "gpu" => Ok(Device::Gpu(id)),
        _ => Err(VerificationError::new_err(format!(
            "unknown device kind `{kind}`"
        ))),
    }
}

/// Parses the value of an `obelisk.compiler.Target`.
pub fn parse_platform(name: &str) -> PyResult<Platform> {
    Platform::from_name(name)
        .ok_or_else(|| CompileError::new_err(format!("unknown target `{name}`")))
}

/// Parses a name that Python passed as `field`.
pub fn parse_identifier(raw: &str, field: &str) -> PyResult<Identifier> {
    Identifier::try_from(raw).map_err(|e| {
        GraphBuildError::new_err(format!("invalid identifier `{raw}` for `{field}`: {e}"))
    })
}

pub fn parse_shape(dims: Vec<RawDim>) -> PyResult<Vec<Dim>> {
    let parse = |(i, (is_symbolic, size, name)): (usize, RawDim)| {
        if !is_symbolic {
            return Ok(Dim::Static(size));
        }
        let name = name.ok_or_else(|| {
            VerificationError::new_err(format!("missing symbol name for dims[{i}]"))
        })?;
        parse_identifier(&name, &format!("dims[{i}]")).map(Dim::Symbolic)
    };
    dims.into_iter().enumerate().map(parse).collect()
}

pub fn parse_rewrites(raw: RawRewrites) -> RewriteOptions {
    let (hoist_scales, fold_weight_scales, allow_f16_scale_hoist) = raw;
    RewriteOptions {
        hoist_scales,
        fold_weight_scales,
        allow_f16_scale_hoist,
    }
}

// =======================================================================
// To Python
// =======================================================================

fn raw_dim(dim: &Dim) -> RawDim {
    match dim {
        Dim::Static(size) => (false, *size, None),
        Dim::Symbolic(name) => (true, 0, Some(name.to_string())),
    }
}

fn raw_dims(shape: &[Dim]) -> Vec<RawDim> {
    shape.iter().map(raw_dim).collect()
}

pub fn raw_tensor_type(ty: &TensorType) -> RawTensorType {
    let (kind, id) = match ty.device() {
        Device::Cpu(id) => ("cpu", id),
        Device::Gpu(id) => ("gpu", id),
    };
    (raw_dims(ty.shape()), ty.dtype().keyword(), kind, id)
}

/// Says where each input of a compiled graph comes from. Without an init graph, they are the
/// `num_inputs` inputs of the source graph.
pub fn raw_input_sources(init: Option<&InitSplit>, num_inputs: usize) -> Vec<RawInputSource> {
    let Some(split) = init else {
        return (0..num_inputs).map(|i| (false, i)).collect();
    };
    let raw = |source: &InputSource| match *source {
        InputSource::Init(result) => (true, result),
        InputSource::Original(input) => (false, input),
    };
    split.main_inputs.iter().map(raw).collect()
}

fn raw_buffer(buffer: &BufferSpec) -> RawBuffer {
    let access = match buffer.access {
        BufferAccess::Read => "read",
        BufferAccess::Write => "write",
        BufferAccess::ReadWrite => "read_write",
    };
    (raw_dims(&buffer.shape), buffer.dtype.keyword(), access)
}

pub fn raw_emitted_mojo(emitted: EmittedMojo) -> RawEmittedMojo {
    (
        emitted.source,
        emitted.graph_name,
        emitted.buffers.iter().map(raw_buffer).collect(),
        emitted.init_buffers.iter().map(raw_buffer).collect(),
        emitted.sym_dims,
        emitted.smem_bytes,
        emitted.threads_per_cta,
        emitted.register_budget_per_cta,
        emitted
            .task_families
            .into_iter()
            .map(|f| (f.name, f.kind, f.code, f.weight_bytes))
            .collect(),
        emitted.num_event_families,
    )
}

fn raw_metal_buffer(buffer: MetalBuffer) -> RawMetalBuffer {
    let (content, index, is_state) = match buffer.content {
        Content::Input { index, is_state } => ("input", index, is_state),
        Content::Output => ("output", 0, false),
        Content::InitInput { index } => ("init_input", index, false),
        Content::Scratch => ("scratch", 0, false),
    };
    let order = match buffer.layout {
        Layout::Strided(order) => Some(order),
        Layout::PackedRows => None,
    };
    let dtype = buffer.dtype.keyword();
    let dims = raw_dims(&buffer.shape);
    (content, index, is_state, dtype, dims, order)
}

fn raw_dispatch(dispatch: Dispatch) -> RawDispatch {
    let args = dispatch.args.iter().map(|arg| (arg.buffer, arg.writes));
    let tasks = dispatch.work.tasks.iter();
    (
        dispatch.kernel,
        dispatch.kind,
        args.collect(),
        tasks.map(|(size, tile)| (raw_dim(size), *tile)).collect(),
        dispatch.work.simdgroups,
        dispatch.work.threadgroup_per_task,
        dispatch.work.threadgroup_bytes,
        dispatch.waits,
    )
}

pub fn raw_emitted_metal(emitted: EmittedMetal) -> RawEmittedMetal {
    (
        emitted.source,
        emitted.graph_name,
        emitted.buffers.into_iter().map(raw_metal_buffer).collect(),
        emitted.sym_dims,
        emitted.init.into_iter().map(raw_dispatch).collect(),
        emitted.main.into_iter().map(raw_dispatch).collect(),
    )
}
