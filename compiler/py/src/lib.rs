//! PyO3 native extension module (`obelisk._obelisk`) bridging the Python
//! frontend directly to the Rust Pliron compiler (`mkg -> mkf -> mks -> mkt`).

use std::{collections::HashMap, fs, path::PathBuf};

use common::{
    AttnConfig, Combiner, DType, Device, Dim, TypeExt,
    viz::{BindingHook, DumpDot},
};
use dialect_mkf::{
    ops::kernel::KernelOp,
    passes::{FuseKernels, LowerMkgToMkf, LowerOptions, fuse_graph, lower_graph},
    viz::kernel_bindings,
};
use dialect_mkg::{
    ops::{
        AddOp, ArgmaxOp, AttentionOp, BroadcastOp, CastOp, ConstOp, GatherOp, GraphOp, MatmulOp,
        MulOp, ReduceOp, ReluOp, RsqrtOp, SiluOp, TransposeOp,
    },
    passes::{InitSplit, InputSource, RewriteOptions, rewrite_graph, split_init},
    types::TensorType,
};
use dialect_mks::{
    ScheduleConfig, ScheduleKernels, passes::schedule_graph, verify_scheduled_graph,
};
use dialect_mkt::{
    passes::{RoleBudget, WarpSpecConfig, WarpSpecialize, lower_mks_to_mkt, warp_specialize_graph},
    verify_mkt_graph,
};
use mkgen::{Access, BufferSpec, HOPPER_PAGE_POOL_BYTES, HopperConfig, HostInit, emit_hopper_mojo};
use pliron::{
    builtin::given_names::set_block_arg_name,
    common_traits::{Named, Verify},
    context::{Context, Ptr},
    identifier::Identifier,
    irbuild::{
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::IRRewriter,
    },
    location::Location,
    op::Op,
    operation::{Operation, verify_operation},
    parsable::parse_from_str,
    pass::{AnalysisManager, PMConfig, Pass, Passes},
    printable::Printable,
    r#type::TypeHandle,
    value::Value,
};
use pyo3::{create_exception, exceptions::PyException, prelude::*};

// =========================================================================
// Python exception hierarchy
// =========================================================================

create_exception!(_obelisk, ObeliskError, PyException);
create_exception!(_obelisk, GraphBuildError, ObeliskError);
create_exception!(_obelisk, VerificationError, ObeliskError);
create_exception!(_obelisk, CompileError, ObeliskError);

// =========================================================================
// Stage constants
// =========================================================================

const STAGE_MKG: u32 = 0;
const STAGE_MKG_REWRITTEN: u32 = 1;
const STAGE_MKF: u32 = 2;
const STAGE_MKF_FUSED: u32 = 3;
const STAGE_MKS: u32 = 4;
const STAGE_MKT_STAGE_A: u32 = 5;
const STAGE_MKT_STAGE_B: u32 = 6;

/// Marshaled dimension tuple across Python <-> Rust: `(is_symbolic, static_value, symbol_name)`.
type PyDimTuple = (bool, i64, Option<String>);
/// Marshaled tensor type tuple: `(dims, dtype_keyword, device_kind, device_id)`.
type PyTensorTypeTuple = (Vec<PyDimTuple>, String, String, u32);
/// Marshaled [`mkgen::BufferSpec`]: `(dims, dtype_keyword, access)`.
type PyBufferTuple = (Vec<PyDimTuple>, &'static str, &'static str);
/// Marshaled Hopper Mojo artifact tuple: `(source, graph_name, buffers, init_buffers, sym_dims, smem_bytes, threads_per_cta, regs_per_cta, num_tasks, num_events)`.
type PyEmittedMojoTuple = (
    String,
    String,
    Vec<PyBufferTuple>,
    Vec<PyBufferTuple>,
    Vec<String>,
    usize,
    u32,
    u32,
    usize,
    usize,
);

/// Marshaled result of a compilation: `(graph, init_graph, main_inputs)`. Entry `i` of
/// `main_inputs` says where input `i` of the graph comes from: `(true, r)` for result `r` of
/// the init graph, `(false, j)` for input `j` of the source graph.
type PyCompiledTuple = (u32, Option<u32>, Vec<(bool, usize)>);
/// Marshaled [`RewriteOptions`]: `(hoist_scales, fold_weight_scales, allow_f16_scale_hoist)`.
type PyRewriteOptions = (bool, bool, bool);

#[derive(Clone, Copy)]
enum GraphSlot {
    Mkg(GraphOp),
    Mkt(dialect_mkt::GraphOp),
}

impl GraphSlot {
    fn operation(self) -> Ptr<Operation> {
        match self {
            GraphSlot::Mkg(g) => g.get_operation(),
            GraphSlot::Mkt(g) => g.get_operation(),
        }
    }
}

// =========================================================================
// Internal helpers
// =========================================================================

fn dim_tuple(dim: &Dim) -> PyDimTuple {
    match dim {
        Dim::Static(n) => (false, *n, None),
        Dim::Symbolic(sym) => (true, 0, Some(sym.to_string())),
    }
}

fn buffer_tuple(buf: &BufferSpec) -> PyBufferTuple {
    let access = match buf.access {
        Access::Read => "read",
        Access::Write => "write",
        Access::ReadWrite => "read_write",
    };
    let dims = buf.shape.iter().map(dim_tuple).collect();
    (dims, buf.dtype.keyword(), access)
}

fn parse_dtype(keyword: &str) -> PyResult<DType> {
    DType::from_keyword(keyword)
        .ok_or_else(|| VerificationError::new_err(format!("unknown dtype `{keyword}`")))
}

fn parse_combiner(keyword: &str) -> PyResult<Combiner> {
    Combiner::from_keyword(keyword)
        .ok_or_else(|| VerificationError::new_err(format!("unknown combiner `{keyword}`")))
}

fn parse_device(kind: &str, id: u32) -> PyResult<Device> {
    match kind {
        "cpu" => Ok(Device::Cpu(id)),
        "gpu" => Ok(Device::Gpu(id)),
        _ => Err(VerificationError::new_err(format!(
            "unknown device kind `{kind}`"
        ))),
    }
}

fn parse_identifier(raw: &str, field: &str) -> PyResult<Identifier> {
    Identifier::try_from(raw).map_err(|e| {
        GraphBuildError::new_err(format!("invalid identifier `{raw}` for `{field}`: {e}"))
    })
}

fn format_pliron_err(ctx: &Context, err: pliron::result::Error) -> String {
    err.disp(ctx).to_string()
}

fn set_named_location(ctx: &Context, op: Ptr<Operation>, loc_name: Option<&str>) {
    if let Some(name) = loc_name.filter(|s| !s.is_empty()) {
        op.deref_mut(ctx).set_loc(Location::Named {
            name: name.to_string(),
            child_loc: Box::new(Location::Unknown),
        });
    }
}

fn clone_mkg_graph(ctx: &mut Context, graph: GraphOp) -> PyResult<GraphOp> {
    let mut rewriter = IRRewriter::<DummyListener>::default();
    let mut mapper = IrMapping::default();
    let cloned_op = clone_operation(graph.get_operation(), ctx, &mut rewriter, &mut mapper);
    Operation::get_op::<GraphOp>(cloned_op, ctx)
        .ok_or_else(|| CompileError::new_err("cloned operation is not an mkg.graph"))
}

fn verify_slot(ctx: &Context, slot: GraphSlot) -> Result<(), String> {
    match slot {
        // `verify_operation` also checks that values are defined before they are used,
        // which matters for IR parsed from text.
        GraphSlot::Mkg(g) => verify_operation(g.get_operation(), ctx),
        GraphSlot::Mkt(g) => verify_mkt_graph(ctx, g),
    }
    .map_err(|e| format_pliron_err(ctx, e))
}

// =========================================================================
// NativeContext pyclass
// =========================================================================

/// Owns a `pliron::Context` and its handle tables for graphs, types, and values.
///
/// Marked `unsendable` because `pliron::Context` is `!Send`.
#[pyclass(unsendable)]
pub struct NativeContext {
    ctx: Context,
    types: Vec<TypeHandle>,
    values: Vec<Value>,
    graphs: Vec<GraphSlot>,
    /// Init graphs of the compiled graphs that have one, by graph handle.
    inits: HashMap<u32, CompiledInit>,
}

struct CompiledInit {
    graph: GraphOp,
    main_inputs: Vec<InputSource>,
}

/// True when every fused `mkf.kernel` in `graph` has a static row extent `<= 64`
/// (small-batch decode).
fn is_small_m_decode(ctx: &Context, graph: GraphOp) -> bool {
    let mut saw_kernel = false;
    for op in graph.get_entry_block(ctx).iter(ctx) {
        if !Operation::is_op::<KernelOp>(op, ctx) {
            continue;
        }
        saw_kernel = true;
        let res = op.deref(ctx).get_result(0);
        let Ok(ty) = TensorType::of_value(ctx, res) else {
            return false;
        };
        let shape = ty.shape();
        let row_dim = if shape.len() >= 2 {
            &shape[shape.len() - 2]
        } else {
            &shape[0]
        };
        if !matches!(row_dim, Dim::Static(m) if *m <= 64) {
            return false;
        }
    }
    saw_kernel
}

/// Target-informed Hopper schedule and warp-specialization policy (`TileSelection.md` §1).
///
/// Small-batch decode (`M <= 64`) uses `64 × 64 × 128` tiles with 1 consumer warpgroup (4 warps),
/// 168 regs on the service warpgroup (so all 8 warps run attention/argmax without spilling),
/// 4-stage SMEM pipelines (16 KB weight loads), and `task`-level waits (since Split-K / Split-KV
/// already saturate the GPU without per-step K-loop fences). Larger or symbolic batches keep
/// `128 × 128 × 64` with 2 consumer warpgroups.
fn hopper_configs(ctx: &Context, graph: GraphOp) -> (ScheduleConfig, WarpSpecConfig) {
    if is_small_m_decode(ctx, graph) {
        (
            ScheduleConfig {
                tile_m: 64,
                tile_n: 64,
                tile_k: 128,
                enable_stream_step_wait: false,
                ..ScheduleConfig::default()
            },
            WarpSpecConfig {
                input_channel_depth: 4,
                output_channel_depth: 1,
                loader: RoleBudget::new(1, 168),
                consumer: RoleBudget::new(4, 232),
                storer: RoleBudget::new(1, 168),
                smem_budget: Some(HOPPER_PAGE_POOL_BYTES as u64),
            },
        )
    } else {
        (
            ScheduleConfig::default(),
            WarpSpecConfig {
                output_channel_depth: 1,
                smem_budget: Some(HOPPER_PAGE_POOL_BYTES as u64),
                ..WarpSpecConfig::default()
            },
        )
    }
}

impl NativeContext {
    fn compile_err(&self, err: pliron::result::Error) -> PyErr {
        CompileError::new_err(format_pliron_err(&self.ctx, err))
    }

    fn verify_compiled(&self, slot: GraphSlot) -> PyResult<()> {
        verify_slot(&self.ctx, slot).map_err(CompileError::new_err)
    }

    /// Runs the algebraic rewrites and moves parameter-only ops into an init graph.
    fn rewrite(
        &mut self,
        graph: GraphOp,
        params: &[bool],
        rewrites: PyRewriteOptions,
    ) -> PyResult<Option<InitSplit>> {
        let (hoist_scales, fold_weight_scales, allow_f16_scale_hoist) = rewrites;
        let opts = RewriteOptions {
            hoist_scales,
            fold_weight_scales,
            allow_f16_scale_hoist,
        };
        rewrite_graph(&mut self.ctx, graph, params, &opts).map_err(|e| self.compile_err(e))?;
        let split = split_init(&mut self.ctx, graph, params).map_err(|e| self.compile_err(e))?;
        self.verify_compiled(GraphSlot::Mkg(graph))?;
        if let Some(split) = &split {
            self.verify_compiled(GraphSlot::Mkg(split.init))?;
        }
        Ok(split)
    }

    /// Records a compiled graph with its init graph, if it has one.
    fn push_compiled(
        &mut self,
        slot: GraphSlot,
        num_inputs: usize,
        split: Option<InitSplit>,
    ) -> PyCompiledTuple {
        let handle = self.push_graph(slot);
        let Some(split) = split else {
            return (handle, None, (0..num_inputs).map(|i| (false, i)).collect());
        };
        let sources = split
            .main_inputs
            .iter()
            .map(|source| match *source {
                InputSource::Init(i) => (true, i),
                InputSource::Original(i) => (false, i),
            })
            .collect();
        let init = self.push_graph(GraphSlot::Mkg(split.init));
        self.inits.insert(
            handle,
            CompiledInit {
                graph: split.init,
                main_inputs: split.main_inputs,
            },
        );
        (handle, Some(init), sources)
    }

    /// Appends the op that `build` creates to `graph_handle` and returns its result.
    fn append<F>(&mut self, graph_handle: u32, loc_name: Option<&str>, build: F) -> PyResult<u32>
    where
        F: FnOnce(&mut Context) -> pliron::result::Result<Ptr<Operation>>,
    {
        let graph = self.get_mkg_graph(graph_handle)?;
        let op = build(&mut self.ctx)
            .map_err(|e| GraphBuildError::new_err(format_pliron_err(&self.ctx, e)))?;
        set_named_location(&self.ctx, op, loc_name);
        op.insert_at_back(graph.get_entry_block(&self.ctx), &self.ctx);
        let res = op.deref(&self.ctx).get_result(0);
        Ok(self.push_value(res))
    }

    fn push_type(&mut self, ty: TypeHandle) -> u32 {
        self.types.push(ty);
        self.types.len() as u32
    }

    fn get_type(&self, handle: u32) -> PyResult<TypeHandle> {
        let idx = handle
            .checked_sub(1)
            .ok_or_else(|| GraphBuildError::new_err("invalid null type handle (0)"))?
            as usize;
        self.types
            .get(idx)
            .copied()
            .ok_or_else(|| GraphBuildError::new_err(format!("unknown type handle {handle}")))
    }

    fn push_value(&mut self, val: Value) -> u32 {
        self.values.push(val);
        self.values.len() as u32
    }

    fn get_value(&self, handle: u32) -> PyResult<Value> {
        let idx = handle
            .checked_sub(1)
            .ok_or_else(|| GraphBuildError::new_err("invalid null value handle (0)"))?
            as usize;
        self.values
            .get(idx)
            .copied()
            .ok_or_else(|| GraphBuildError::new_err(format!("unknown value handle {handle}")))
    }

    fn push_graph(&mut self, slot: GraphSlot) -> u32 {
        self.graphs.push(slot);
        self.graphs.len() as u32
    }

    fn get_graph(&self, handle: u32) -> PyResult<GraphSlot> {
        let idx = handle
            .checked_sub(1)
            .ok_or_else(|| GraphBuildError::new_err("invalid null graph handle (0)"))?
            as usize;
        self.graphs
            .get(idx)
            .copied()
            .ok_or_else(|| GraphBuildError::new_err(format!("unknown graph handle {handle}")))
    }

    fn get_mkg_graph(&self, handle: u32) -> PyResult<GraphOp> {
        match self.get_graph(handle)? {
            GraphSlot::Mkg(g) => Ok(g),
            GraphSlot::Mkt(_) => Err(GraphBuildError::new_err(format!(
                "graph handle {handle} is an mkt.graph, expected mkg.graph"
            ))),
        }
    }
}

#[pymethods]
impl NativeContext {
    #[new]
    fn new() -> Self {
        Self {
            ctx: Context::new(),
            types: Vec::new(),
            values: Vec::new(),
            graphs: Vec::new(),
            inits: HashMap::new(),
        }
    }

    /// Constructs and verifies an `mkg.tensor` type, returning its handle.
    fn tensor_type(
        &mut self,
        dims: Vec<PyDimTuple>,
        dtype: &str,
        device_kind: &str,
        device_id: u32,
    ) -> PyResult<u32> {
        let dtype = parse_dtype(dtype)?;
        let device = parse_device(device_kind, device_id)?;
        let mut shape = Vec::with_capacity(dims.len());
        for (i, (is_sym, static_val, sym_opt)) in dims.into_iter().enumerate() {
            if is_sym {
                let sym = sym_opt.ok_or_else(|| {
                    VerificationError::new_err(format!("missing symbol name for dims[{i}]"))
                })?;
                let ident = parse_identifier(&sym, &format!("dims[{i}]"))?;
                shape.push(Dim::Symbolic(ident));
            } else {
                shape.push(Dim::Static(static_val));
            }
        }
        let ty = TensorType::get(&self.ctx, shape, dtype, device);
        ty.verify(&self.ctx)
            .map_err(|e| VerificationError::new_err(format_pliron_err(&self.ctx, e)))?;
        Ok(self.push_type(ty.into()))
    }

    /// Reads the Rust-inferred `mkg.tensor` type of `value_handle` in a single call.
    fn read_value_type(&self, value_handle: u32) -> PyResult<PyTensorTypeTuple> {
        let val = self.get_value(value_handle)?;
        let tensor = TensorType::of_value(&self.ctx, val)
            .map_err(|_| GraphBuildError::new_err("value type is not an mkg.tensor"))?;

        let dims = tensor.shape().iter().map(dim_tuple).collect();
        let dtype_kw = tensor.dtype().keyword().to_string();
        let (dev_kind, dev_id) = match tensor.device() {
            Device::Cpu(id) => ("cpu".to_string(), id),
            Device::Gpu(id) => ("gpu".to_string(), id),
        };
        Ok((dims, dtype_kw, dev_kind, dev_id))
    }

    /// Creates a new `mkg.graph` with the given name, input types, and optional arg names.
    #[pyo3(signature = (name, input_types, input_names=None))]
    fn create_graph(
        &mut self,
        name: &str,
        input_types: Vec<u32>,
        input_names: Option<Vec<Option<String>>>,
    ) -> PyResult<u32> {
        let graph_name = parse_identifier(name, "name")?;
        let mut types = Vec::with_capacity(input_types.len());
        for th in input_types {
            types.push(self.get_type(th)?);
        }

        let mut parsed_names = Vec::new();
        if let Some(raw_names) = input_names {
            if raw_names.len() != types.len() {
                return Err(GraphBuildError::new_err(format!(
                    "`input_names` length ({}) does not match `input_types` length ({})",
                    raw_names.len(),
                    types.len()
                )));
            }
            for (i, opt_name) in raw_names.into_iter().enumerate() {
                match opt_name.filter(|s| !s.is_empty()) {
                    Some(s) => {
                        parsed_names.push(Some(parse_identifier(&s, &format!("input_names[{i}]"))?))
                    }
                    None => parsed_names.push(None),
                }
            }
        }

        let graph = GraphOp::new(&mut self.ctx, graph_name, types)
            .map_err(|e| GraphBuildError::new_err(format_pliron_err(&self.ctx, e)))?;
        let entry = graph.get_entry_block(&self.ctx);
        for (i, opt_name) in parsed_names.into_iter().enumerate() {
            if let Some(ident) = opt_name {
                set_block_arg_name(&self.ctx, entry, i, Some(ident));
            }
        }
        Ok(self.push_graph(GraphSlot::Mkg(graph)))
    }

    /// Returns a value handle for the `index`-th entry argument of `graph_handle`.
    fn get_graph_input(&mut self, graph_handle: u32, index: usize) -> PyResult<u32> {
        let graph = self.get_mkg_graph(graph_handle)?;
        let entry = graph.get_entry_block(&self.ctx);
        let num_args = entry.deref(&self.ctx).get_num_arguments();
        if index >= num_args {
            return Err(GraphBuildError::new_err(format!(
                "input index {index} out of bounds for graph with {num_args} inputs"
            )));
        }
        let val = entry.deref(&self.ctx).get_argument(index);
        Ok(self.push_value(val))
    }

    /// Names of the entry arguments of `graph_handle`; unnamed ones are called `input_<i>`.
    fn graph_input_names(&self, graph_handle: u32) -> PyResult<Vec<String>> {
        let entry = self.get_mkg_graph(graph_handle)?.get_entry_block(&self.ctx);
        let names = entry
            .deref(&self.ctx)
            .arguments()
            .enumerate()
            .map(|(i, arg)| {
                arg.given_name(&self.ctx)
                    .map_or_else(|| format!("input_{i}"), |n| n.to_string())
            })
            .collect();
        Ok(names)
    }

    /// Appends `mkg.matmul(lhs, rhs)` to `graph_handle`.
    #[pyo3(signature = (graph_handle, lhs_handle, rhs_handle, result_dtype=None, loc_name=None))]
    fn add_matmul(
        &mut self,
        graph_handle: u32,
        lhs_handle: u32,
        rhs_handle: u32,
        result_dtype: Option<&str>,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let lhs = self.get_value(lhs_handle)?;
        let rhs = self.get_value(rhs_handle)?;
        let res_dtype = match result_dtype {
            Some(kw) => parse_dtype(kw)?,
            None => TensorType::of_value(&self.ctx, lhs)
                .map_err(|e| GraphBuildError::new_err(format_pliron_err(&self.ctx, e)))?
                .dtype(),
        };

        self.append(graph_handle, loc_name, |ctx| {
            Ok(MatmulOp::new(ctx, lhs, rhs, res_dtype)?.get_operation())
        })
    }

    /// Appends the elementwise op `mkg.<kind>(input)` to `graph_handle`.
    #[pyo3(signature = (graph_handle, kind, input_handle, loc_name=None))]
    fn add_unary(
        &mut self,
        graph_handle: u32,
        kind: &str,
        input_handle: u32,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let x = self.get_value(input_handle)?;
        let build = match kind {
            "relu" => |ctx: &mut Context, x| ReluOp::new(ctx, x).map(|o| o.get_operation()),
            "silu" => |ctx: &mut Context, x| SiluOp::new(ctx, x).map(|o| o.get_operation()),
            "rsqrt" => |ctx: &mut Context, x| RsqrtOp::new(ctx, x).map(|o| o.get_operation()),
            _ => return Err(GraphBuildError::new_err(format!("unknown op `{kind}`"))),
        };
        self.append(graph_handle, loc_name, |ctx| build(ctx, x))
    }

    /// Appends the elementwise op `mkg.<kind>(lhs, rhs)` to `graph_handle`.
    #[pyo3(signature = (graph_handle, kind, lhs_handle, rhs_handle, loc_name=None))]
    fn add_binary(
        &mut self,
        graph_handle: u32,
        kind: &str,
        lhs_handle: u32,
        rhs_handle: u32,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let (l, r) = (self.get_value(lhs_handle)?, self.get_value(rhs_handle)?);
        let build = match kind {
            "add" => |ctx: &mut Context, l, r| AddOp::new(ctx, l, r).map(|o| o.get_operation()),
            "mul" => |ctx: &mut Context, l, r| MulOp::new(ctx, l, r).map(|o| o.get_operation()),
            _ => return Err(GraphBuildError::new_err(format!("unknown op `{kind}`"))),
        };
        self.append(graph_handle, loc_name, |ctx| build(ctx, l, r))
    }

    /// Appends `mkg.cast(input)` to `graph_handle`.
    #[pyo3(signature = (graph_handle, input_handle, dtype, loc_name=None))]
    fn add_cast(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        dtype: &str,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let x = self.get_value(input_handle)?;
        let dtype = parse_dtype(dtype)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(CastOp::new(ctx, x, dtype)?.get_operation())
        })
    }

    /// Appends a rank-0 `mkg.const` to `graph_handle`.
    #[pyo3(signature = (graph_handle, value, dtype, device_kind, device_id, loc_name=None))]
    fn add_const(
        &mut self,
        graph_handle: u32,
        value: f64,
        dtype: &str,
        device_kind: &str,
        device_id: u32,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let dtype = parse_dtype(dtype)?;
        let device = parse_device(device_kind, device_id)?;
        self.append(graph_handle, loc_name, |ctx| {
            let op = ConstOp::new(ctx, value, dtype, device).get_operation();
            verify_operation(op, ctx)?;
            Ok(op)
        })
    }

    /// Appends `mkg.broadcast(input) dims` to `graph_handle`. The result has the shape of the
    /// tensor type `type_handle`.
    #[pyo3(signature = (graph_handle, input_handle, type_handle, dims, loc_name=None))]
    fn add_broadcast(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        type_handle: u32,
        dims: Vec<usize>,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let x = self.get_value(input_handle)?;
        let ty = self.get_type(type_handle)?;
        let shape = ty
            .deref(&self.ctx)
            .downcast_ref::<TensorType>()
            .ok_or_else(|| GraphBuildError::new_err("broadcast target is not an mkg.tensor"))?
            .shape()
            .to_vec();
        self.append(graph_handle, loc_name, |ctx| {
            Ok(BroadcastOp::new(ctx, x, shape, dims)?.get_operation())
        })
    }

    /// Appends `mkg.reduce<combiner>(input) dims` to `graph_handle`.
    #[pyo3(signature = (graph_handle, combiner, input_handle, dims, loc_name=None))]
    fn add_reduce(
        &mut self,
        graph_handle: u32,
        combiner: &str,
        input_handle: u32,
        dims: Vec<usize>,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let combiner = parse_combiner(combiner)?;
        let x = self.get_value(input_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(ReduceOp::new(ctx, combiner, x, dims)?.get_operation())
        })
    }

    /// Appends `mkg.transpose(input) perm` to `graph_handle`.
    #[pyo3(signature = (graph_handle, input_handle, perm, loc_name=None))]
    fn add_transpose(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        perm: Vec<usize>,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let x = self.get_value(input_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(TransposeOp::new(ctx, x, perm)?.get_operation())
        })
    }

    /// Appends `mkg.gather(table, indices)` to `graph_handle`.
    #[pyo3(signature = (graph_handle, table_handle, indices_handle, loc_name=None))]
    fn add_gather(
        &mut self,
        graph_handle: u32,
        table_handle: u32,
        indices_handle: u32,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let table = self.get_value(table_handle)?;
        let indices = self.get_value(indices_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(GatherOp::new(ctx, table, indices)?.get_operation())
        })
    }

    /// Appends `mkg.attention(...)` to `graph_handle`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        graph_handle,
        qkv_handle,
        k_cache_handle,
        v_cache_handle,
        cos_handle,
        sin_handle,
        pos_handle,
        num_heads,
        num_kv_heads,
        head_dim,
        scale,
        rms_norm_eps,
        q_norm_handle=None,
        k_norm_handle=None,
        loc_name=None
    ))]
    fn add_attention(
        &mut self,
        graph_handle: u32,
        qkv_handle: u32,
        k_cache_handle: u32,
        v_cache_handle: u32,
        cos_handle: u32,
        sin_handle: u32,
        pos_handle: u32,
        num_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
        scale: f64,
        rms_norm_eps: f64,
        q_norm_handle: Option<u32>,
        k_norm_handle: Option<u32>,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let qkv = self.get_value(qkv_handle)?;
        let k_cache = self.get_value(k_cache_handle)?;
        let v_cache = self.get_value(v_cache_handle)?;
        let cos = self.get_value(cos_handle)?;
        let sin = self.get_value(sin_handle)?;
        let pos = self.get_value(pos_handle)?;
        let qk_norm = match (q_norm_handle, k_norm_handle) {
            (Some(q), Some(k)) => Some((self.get_value(q)?, self.get_value(k)?)),
            (None, None) => None,
            _ => {
                return Err(GraphBuildError::new_err(
                    "attention requires both q_norm and k_norm, or neither",
                ));
            }
        };
        let config = AttnConfig::new(num_heads, num_kv_heads, head_dim, scale, rms_norm_eps);
        self.append(graph_handle, loc_name, |ctx| {
            Ok(
                AttentionOp::new(ctx, qkv, k_cache, v_cache, cos, sin, pos, qk_norm, config)?
                    .get_operation(),
            )
        })
    }

    /// Appends `mkg.argmax(input)` to `graph_handle`.
    #[pyo3(signature = (graph_handle, input_handle, loc_name=None))]
    fn add_argmax(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let x = self.get_value(input_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(ArgmaxOp::new(ctx, x)?.get_operation())
        })
    }

    /// Terminates `graph_handle` with `mkg.output(outputs...)`.
    fn set_output(&mut self, graph_handle: u32, outputs: Vec<u32>) -> PyResult<()> {
        let graph = self.get_mkg_graph(graph_handle)?;
        let mut vals = Vec::with_capacity(outputs.len());
        for vh in outputs {
            vals.push(self.get_value(vh)?);
        }
        graph
            .set_output(&mut self.ctx, vals)
            .map_err(|e| GraphBuildError::new_err(format_pliron_err(&self.ctx, e)))?;
        Ok(())
    }

    /// Runs the dialect verifier on an `mkg.graph` or `mkt.graph`.
    fn verify_graph(&self, graph_handle: u32) -> PyResult<()> {
        let slot = self.get_graph(graph_handle)?;
        verify_slot(&self.ctx, slot).map_err(VerificationError::new_err)
    }

    /// Prints canonical `.plir` text for `graph_handle`.
    fn print_ir(&self, graph_handle: u32) -> PyResult<String> {
        let slot = self.get_graph(graph_handle)?;
        Ok(slot.operation().disp(&self.ctx).to_string())
    }

    /// Parses and verifies a canonical `.plir` `mkg.graph` or `mkt.graph`.
    fn parse_ir(&mut self, ir_text: &str) -> PyResult<u32> {
        let op = parse_from_str(Operation::top_level_parser(), &mut self.ctx, ir_text)
            .map_err(|e| VerificationError::new_err(format_pliron_err(&self.ctx, e)))?;
        let slot = if let Some(g) = Operation::get_op::<GraphOp>(op, &self.ctx) {
            GraphSlot::Mkg(g)
        } else if let Some(g) = Operation::get_op::<dialect_mkt::GraphOp>(op, &self.ctx) {
            GraphSlot::Mkt(g)
        } else {
            return Err(VerificationError::new_err(format!(
                "parsed top-level op `{}` is neither mkg.graph nor mkt.graph",
                Operation::get_opid(op, &self.ctx)
            )));
        };
        verify_slot(&self.ctx, slot).map_err(VerificationError::new_err)?;
        Ok(self.push_graph(slot))
    }

    /// Non-destructively clones `graph_handle` and lowers it to `target_stage`.
    ///
    /// `params[i]` says whether graph input `i` is a parameter, fixed before the graph first
    /// runs. Whatever depends only on parameters moves into the init graph.
    fn compile_graph(
        &mut self,
        graph_handle: u32,
        target_stage: u32,
        params: Vec<bool>,
        rewrites: PyRewriteOptions,
    ) -> PyResult<PyCompiledTuple> {
        if target_stage > STAGE_MKT_STAGE_B {
            return Err(CompileError::new_err(format!(
                "unknown compilation stage `{target_stage}`"
            )));
        }
        let src = self.get_mkg_graph(graph_handle)?;
        self.verify_compiled(GraphSlot::Mkg(src))?;
        let num_inputs = params.len();

        let main = clone_mkg_graph(&mut self.ctx, src)?;
        self.verify_compiled(GraphSlot::Mkg(main))?;
        if target_stage == STAGE_MKG {
            return Ok(self.push_compiled(GraphSlot::Mkg(main), num_inputs, None));
        }

        // Stage 1: algebraic rewrites and init split
        let split = self.rewrite(main, &params, rewrites)?;
        if target_stage == STAGE_MKG_REWRITTEN {
            return Ok(self.push_compiled(GraphSlot::Mkg(main), num_inputs, split));
        }

        // Stage 2: mkg -> mkf. The init graph takes the same road up to fused kernels.
        let graphs: Vec<GraphOp> = std::iter::once(main)
            .chain(split.as_ref().map(|s| s.init))
            .collect();
        for &graph in &graphs {
            lower_graph(&mut self.ctx, graph, &LowerOptions::default())
                .map_err(|e| self.compile_err(e))?;
            self.verify_compiled(GraphSlot::Mkg(graph))?;
        }
        if target_stage == STAGE_MKF {
            return Ok(self.push_compiled(GraphSlot::Mkg(main), num_inputs, split));
        }

        // Stage 3: fuse mkf kernels
        for &graph in &graphs {
            fuse_graph(&mut self.ctx, graph).map_err(|e| self.compile_err(e))?;
            self.verify_compiled(GraphSlot::Mkg(graph))?;
        }
        if target_stage == STAGE_MKF_FUSED {
            return Ok(self.push_compiled(GraphSlot::Mkg(main), num_inputs, split));
        }

        // Stage 4: attach #mks.schedule
        let (sched_cfg, warp_cfg) = hopper_configs(&self.ctx, main);
        schedule_graph(&mut self.ctx, main, &sched_cfg).map_err(|e| self.compile_err(e))?;
        self.verify_compiled(GraphSlot::Mkg(main))?;
        verify_scheduled_graph(&self.ctx, main).map_err(|e| self.compile_err(e))?;
        if target_stage == STAGE_MKS {
            return Ok(self.push_compiled(GraphSlot::Mkg(main), num_inputs, split));
        }

        // Stage 5: mks -> mkt (Stage A: inter-SM tGraph)
        let mkt = lower_mks_to_mkt(&mut self.ctx, main).map_err(|e| self.compile_err(e))?;
        self.verify_compiled(GraphSlot::Mkt(mkt))?;
        if target_stage == STAGE_MKT_STAGE_A {
            return Ok(self.push_compiled(GraphSlot::Mkt(mkt), num_inputs, split));
        }

        // Stage 6: mkt Stage B (intra-SM warp specialization)
        warp_specialize_graph(&mut self.ctx, mkt, &warp_cfg).map_err(|e| self.compile_err(e))?;
        self.verify_compiled(GraphSlot::Mkt(mkt))?;
        Ok(self.push_compiled(GraphSlot::Mkt(mkt), num_inputs, split))
    }

    /// Runs the full `mkg -> mkt Stage B` pipeline on a clone of `graph_handle`,
    /// writing `<stage>.dot` and `<stage>.plir` snapshots to `out_dir`.
    fn trace_dir(
        &mut self,
        graph_handle: u32,
        out_dir: &str,
        params: Vec<bool>,
        rewrites: PyRewriteOptions,
    ) -> PyResult<()> {
        let src = self.get_mkg_graph(graph_handle)?;
        self.verify_compiled(GraphSlot::Mkg(src))?;

        let dir = PathBuf::from(out_dir);
        fs::create_dir_all(&dir).map_err(|e| {
            CompileError::new_err(format!(
                "failed to create trace directory `{}`: {e}",
                dir.display()
            ))
        })?;

        let cloned = clone_mkg_graph(&mut self.ctx, src)?;
        let hook: BindingHook = kernel_bindings;
        let snap = |tag: &str| DumpDot::new(&dir, tag).with_bindings(hook);

        let mut analyses = AnalysisManager::default();
        analyses.pm_data_mut().set_config(PMConfig {
            verify_after_all: true,
            ..Default::default()
        });

        snap("0-mkg")
            .run(cloned.get_operation(), &mut self.ctx, &mut analyses)
            .map_err(|e| self.compile_err(e))?;
        let split = self.rewrite(cloned, &params, rewrites)?;
        if let Some(split) = &split {
            snap("0-mkg-init")
                .run(split.init.get_operation(), &mut self.ctx, &mut analyses)
                .map_err(|e| self.compile_err(e))?;
        }

        let mut front = Passes::default();
        front.add_pass(snap("0-mkg-rewritten"));
        front.add_pass(LowerMkgToMkf::default());
        front.add_pass(snap("1-lowered"));
        front.add_pass(FuseKernels);
        front.add_pass(snap("2-fused"));
        front
            .run(cloned.get_operation(), &mut self.ctx, &mut analyses)
            .map_err(|e| self.compile_err(e))?;

        let (sched_cfg, warp_cfg) = hopper_configs(&self.ctx, cloned);
        let mut sched = Passes::default();
        sched.add_pass(ScheduleKernels::new(sched_cfg));
        sched.add_pass(snap("3-scheduled"));
        sched
            .run(cloned.get_operation(), &mut self.ctx, &mut analyses)
            .map_err(|e| self.compile_err(e))?;

        let mkt = lower_mks_to_mkt(&mut self.ctx, cloned)
            .map_err(|e| self.compile_err(e))?
            .get_operation();
        snap("4-mkt-stage-a")
            .run(mkt, &mut self.ctx, &mut analyses)
            .map_err(|e| self.compile_err(e))?;

        let mut back = Passes::default();
        back.add_pass(WarpSpecialize::new(warp_cfg));
        back.add_pass(snap("5-mkt-stage-b"));
        back.run(mkt, &mut self.ctx, &mut analyses)
            .map_err(|e| self.compile_err(e))?;

        Ok(())
    }

    /// Emits NVIDIA Hopper (`sm_90a`) Mojo source from a Stage-B `mkt.graph` handle.
    #[pyo3(signature = (
        graph_handle,
        num_sms=132,
        group_m=8,
        emit_baseline=true,
        emit_checks=false
    ))]
    fn emit_hopper_mojo(
        &self,
        graph_handle: u32,
        num_sms: u32,
        group_m: u32,
        emit_baseline: bool,
        emit_checks: bool,
    ) -> PyResult<PyEmittedMojoTuple> {
        let mkt = match self.get_graph(graph_handle)? {
            GraphSlot::Mkt(g) => g,
            GraphSlot::Mkg(_) => {
                return Err(CompileError::new_err(
                    "emit_hopper_mojo expects a Stage-B mkt.graph (call compile('mkt') first)",
                ));
            }
        };
        let cfg = HopperConfig {
            num_sms,
            group_m,
            emit_baseline,
            emit_checks,
            ..HopperConfig::default()
        };
        let init = self.inits.get(&graph_handle).map(|init| HostInit {
            graph: init.graph,
            main_inputs: &init.main_inputs,
        });
        let emitted = emit_hopper_mojo(&self.ctx, mkt, init, &cfg)
            .map_err(|e| CompileError::new_err(e.to_string()))?;
        Ok((
            emitted.source,
            emitted.graph_name,
            emitted.buffers.iter().map(buffer_tuple).collect(),
            emitted.init_buffers.iter().map(buffer_tuple).collect(),
            emitted.sym_dims,
            emitted.smem_bytes,
            emitted.threads_per_cta,
            emitted.register_budget_per_cta,
            emitted.num_task_families,
            emitted.num_event_families,
        ))
    }
}

// =========================================================================
// Module registration
// =========================================================================

#[pymodule]
fn _obelisk(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeContext>()?;
    m.add("ObeliskError", m.py().get_type::<ObeliskError>())?;
    m.add("GraphBuildError", m.py().get_type::<GraphBuildError>())?;
    m.add("VerificationError", m.py().get_type::<VerificationError>())?;
    m.add("CompileError", m.py().get_type::<CompileError>())?;
    Ok(())
}
