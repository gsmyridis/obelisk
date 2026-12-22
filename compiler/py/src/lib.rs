//! PyO3 native extension module (`obelisk._obelisk`) bridging the Python
//! frontend directly to the Rust Pliron compiler (`mkg -> mkf -> mks -> mkt`).

use std::{fs, path::PathBuf};

use common::{
    DType, Device, Dim, TypeExt,
    viz::{BindingHook, DumpDot},
};
use dialect_mkf::{
    passes::{FuseKernels, LowerMkgToMkf, LowerOptions, fuse_graph, lower_graph},
    viz::kernel_bindings,
};
use dialect_mkg::{
    ops::{GraphOp, MatmulOp, ReluOp},
    types::TensorType,
};
use dialect_mks::{
    ScheduleConfig, ScheduleKernels, passes::schedule_graph, verify_scheduled_graph,
};
use dialect_mkt::{
    ops::MktGraphOp,
    passes::{WarpSpecConfig, WarpSpecialize, lower_mks_to_mkt, warp_specialize_graph},
    verify_mkt_graph,
};
use mkgen::{HopperConfig, emit_hopper_mojo};
use pliron::{
    builtin::given_names::set_block_arg_name,
    common_traits::Verify,
    context::{Context, Ptr},
    identifier::Identifier,
    irbuild::{
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::IRRewriter,
    },
    location::Location,
    op::Op,
    operation::Operation,
    parsable::parse_from_str,
    pass::{AnalysisManager, PMConfig, Pass, Passes},
    printable::Printable,
    r#type::{TypeHandle, Typed},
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
const STAGE_MKF: u32 = 1;
const STAGE_MKF_FUSED: u32 = 2;
const STAGE_MKS: u32 = 3;
const STAGE_MKT_STAGE_A: u32 = 4;
const STAGE_MKT_STAGE_B: u32 = 5;

/// Marshaled dimension tuple across Python <-> Rust: `(is_symbolic, static_value, symbol_name)`.
type PyDimTuple = (bool, i64, Option<String>);
/// Marshaled tensor type tuple: `(dims, dtype_keyword, device_kind, device_id)`.
type PyTensorTypeTuple = (Vec<PyDimTuple>, String, String, u32);
/// Marshaled Hopper Mojo artifact tuple: `(source, graph_name, smem_bytes, threads_per_cta, regs_per_cta, num_tasks, num_events, runtime_file_name, runtime_source)`.
type PyEmittedMojoTuple = (
    String,
    String,
    usize,
    u32,
    u32,
    usize,
    usize,
    String,
    &'static str,
);

#[derive(Clone, Copy)]
enum GraphSlot {
    Mkg(GraphOp),
    Mkt(MktGraphOp),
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

fn parse_dtype(keyword: &str) -> PyResult<DType> {
    DType::from_keyword(keyword)
        .ok_or_else(|| VerificationError::new_err(format!("unknown dtype `{keyword}`")))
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
        GraphSlot::Mkg(g) => g
            .get_operation()
            .deref(ctx)
            .verify(ctx)
            .map_err(|e| format_pliron_err(ctx, e)),
        GraphSlot::Mkt(g) => {
            g.get_operation()
                .deref(ctx)
                .verify(ctx)
                .map_err(|e| format_pliron_err(ctx, e))?;
            verify_mkt_graph(ctx, g).map_err(|e| format_pliron_err(ctx, e))
        }
    }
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
}

impl NativeContext {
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
        let ty = val.get_type(&self.ctx);
        let ty_ref = ty.deref(&self.ctx);
        let tensor = ty_ref
            .downcast_ref::<TensorType>()
            .ok_or_else(|| GraphBuildError::new_err("value type is not an mkg.tensor"))?;

        let dims = tensor
            .shape()
            .iter()
            .map(|d| match d {
                Dim::Static(n) => (false, *n, None),
                Dim::Symbolic(sym) => (true, 0, Some(sym.to_string())),
            })
            .collect();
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
        let graph = self.get_mkg_graph(graph_handle)?;
        let lhs = self.get_value(lhs_handle)?;
        let rhs = self.get_value(rhs_handle)?;
        let res_dtype = match result_dtype {
            Some(kw) => parse_dtype(kw)?,
            None => TensorType::of_value(&self.ctx, lhs)
                .map_err(|e| GraphBuildError::new_err(format_pliron_err(&self.ctx, e)))?
                .dtype(),
        };

        let op = MatmulOp::new(&mut self.ctx, lhs, rhs, res_dtype)
            .map_err(|e| GraphBuildError::new_err(format_pliron_err(&self.ctx, e)))?;
        let op_ptr = op.get_operation();
        set_named_location(&self.ctx, op_ptr, loc_name);
        let entry = graph.get_entry_block(&self.ctx);
        op_ptr.insert_at_back(entry, &self.ctx);
        let res = op.get_result_res(&self.ctx);
        Ok(self.push_value(res))
    }

    /// Appends `mkg.relu(input)` to `graph_handle`.
    #[pyo3(signature = (graph_handle, input_handle, loc_name=None))]
    fn add_relu(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let graph = self.get_mkg_graph(graph_handle)?;
        let input = self.get_value(input_handle)?;

        let op = ReluOp::new(&mut self.ctx, input)
            .map_err(|e| GraphBuildError::new_err(format_pliron_err(&self.ctx, e)))?;
        let op_ptr = op.get_operation();
        set_named_location(&self.ctx, op_ptr, loc_name);
        let entry = graph.get_entry_block(&self.ctx);
        op_ptr.insert_at_back(entry, &self.ctx);
        let res = op.get_result_res(&self.ctx);
        Ok(self.push_value(res))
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
        } else if let Some(g) = Operation::get_op::<MktGraphOp>(op, &self.ctx) {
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
    fn compile_graph(&mut self, graph_handle: u32, target_stage: u32) -> PyResult<u32> {
        let src = self.get_mkg_graph(graph_handle)?;
        verify_slot(&self.ctx, GraphSlot::Mkg(src)).map_err(CompileError::new_err)?;

        let cloned = clone_mkg_graph(&mut self.ctx, src)?;
        verify_slot(&self.ctx, GraphSlot::Mkg(cloned)).map_err(CompileError::new_err)?;
        if target_stage == STAGE_MKG {
            return Ok(self.push_graph(GraphSlot::Mkg(cloned)));
        }
        if target_stage > STAGE_MKT_STAGE_B {
            return Err(CompileError::new_err(format!(
                "unknown compilation stage `{target_stage}`"
            )));
        }

        // Stage 1: mkg -> mkf
        lower_graph(&mut self.ctx, cloned, &LowerOptions::default())
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?;
        verify_slot(&self.ctx, GraphSlot::Mkg(cloned)).map_err(CompileError::new_err)?;
        if target_stage == STAGE_MKF {
            return Ok(self.push_graph(GraphSlot::Mkg(cloned)));
        }

        // Stage 2: fuse mkf kernels
        fuse_graph(&mut self.ctx, cloned)
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?;
        verify_slot(&self.ctx, GraphSlot::Mkg(cloned)).map_err(CompileError::new_err)?;
        if target_stage == STAGE_MKF_FUSED {
            return Ok(self.push_graph(GraphSlot::Mkg(cloned)));
        }

        // Stage 3: attach #mks.schedule
        schedule_graph(&mut self.ctx, cloned, &ScheduleConfig::default())
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?;
        verify_slot(&self.ctx, GraphSlot::Mkg(cloned)).map_err(CompileError::new_err)?;
        verify_scheduled_graph(&self.ctx, cloned)
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?;
        if target_stage == STAGE_MKS {
            return Ok(self.push_graph(GraphSlot::Mkg(cloned)));
        }

        // Stage 4: mks -> mkt (Stage A: inter-SM tGraph)
        let mkt = lower_mks_to_mkt(&mut self.ctx, cloned)
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?;
        verify_slot(&self.ctx, GraphSlot::Mkt(mkt)).map_err(CompileError::new_err)?;
        if target_stage == STAGE_MKT_STAGE_A {
            return Ok(self.push_graph(GraphSlot::Mkt(mkt)));
        }

        // Stage 5: mkt Stage B (intra-SM warp specialization)
        warp_specialize_graph(&mut self.ctx, mkt, &WarpSpecConfig::default())
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?;
        verify_slot(&self.ctx, GraphSlot::Mkt(mkt)).map_err(CompileError::new_err)?;
        Ok(self.push_graph(GraphSlot::Mkt(mkt)))
    }

    /// Runs the full `mkg -> mkt Stage B` pipeline on a clone of `graph_handle`,
    /// writing `<stage>.dot` and `<stage>.plir` snapshots to `out_dir`.
    fn trace_dir(&mut self, graph_handle: u32, out_dir: &str) -> PyResult<()> {
        let src = self.get_mkg_graph(graph_handle)?;
        verify_slot(&self.ctx, GraphSlot::Mkg(src)).map_err(CompileError::new_err)?;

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

        let mut front = Passes::default();
        front.add_pass(snap("0-mkg"));
        front.add_pass(LowerMkgToMkf::default());
        front.add_pass(snap("1-lowered"));
        front.add_pass(FuseKernels);
        front.add_pass(snap("2-fused"));
        front.add_pass(ScheduleKernels::default());
        front.add_pass(snap("3-scheduled"));
        front
            .run(cloned.get_operation(), &mut self.ctx, &mut analyses)
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?;

        let mkt = lower_mks_to_mkt(&mut self.ctx, cloned)
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?
            .get_operation();
        snap("4-mkt-stage-a")
            .run(mkt, &mut self.ctx, &mut analyses)
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?;

        let mut back = Passes::default();
        back.add_pass(WarpSpecialize::default());
        back.add_pass(snap("5-mkt-stage-b"));
        back.run(mkt, &mut self.ctx, &mut analyses)
            .map_err(|e| CompileError::new_err(format_pliron_err(&self.ctx, e)))?;

        Ok(())
    }

    /// Emits NVIDIA Hopper (`sm_90a`) Mojo source from a Stage-B `mkt.graph` handle.
    #[pyo3(signature = (
        graph_handle,
        num_sms=132,
        group_m=8,
        emit_baseline=true,
        emit_harness=true,
        harness_sym_size=1024
    ))]
    fn emit_hopper_mojo(
        &self,
        graph_handle: u32,
        num_sms: u32,
        group_m: u32,
        emit_baseline: bool,
        emit_harness: bool,
        harness_sym_size: i64,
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
            emit_harness,
            harness_sym_size,
        };
        let emitted = emit_hopper_mojo(&self.ctx, mkt, &cfg)
            .map_err(|e| CompileError::new_err(e.to_string()))?;
        Ok((
            emitted.source,
            emitted.graph_name,
            emitted.smem_bytes,
            emitted.threads_per_cta,
            emitted.register_budget_per_cta,
            emitted.num_task_families,
            emitted.num_event_families,
            emitted.runtime.file_name(),
            emitted.runtime.source,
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
