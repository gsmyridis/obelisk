//! [`NativeContext`]: everything that Python can ask of the compiler.
//!
//! All methods are in one block, because PyO3 needs an extra dependency to spread them over
//! several.

use std::{collections::HashMap, path::Path};

use common::{DType, Dim, ElementwiseKind, TypeExt};
use dialect_mkg::{
    attributes::SliceAttr,
    ops::{
        ArgmaxOp, AttentionOp, BroadcastOp, CacheAppendOp, CastOp, ConstOp, GatedDeltaOp, GatherOp,
        GraphOp, MatmulOp, ReduceOp, ReshapeOp, RmsNormOp, RopeOp, SliceOp, TakeOp, TopKSoftmaxOp,
        TransposeOp, VecmatOp, build_elementwise,
    },
    passes::InitSplit,
    types::TensorType,
};
use mkgen::{
    pipeline::{CompileOptions, Stage, StageGraph, compile, compile_and_dump},
    target::{MegakernelConfig, Platform, emit_metal},
};
use pliron::{
    builtin::given_names::set_block_arg_name,
    common_traits::{Named, Verify},
    context::{Context, Ptr},
    identifier::Identifier,
    location::Location,
    op::Op,
    operation::{Operation, verify_operation},
    parsable::parse_from_str,
    printable::Printable,
    r#type::TypeHandle,
    value::Value,
};
use pyo3::prelude::*;

use crate::{
    errors::{
        CompileError, GraphBuildError, VerificationError, build_error, compile_error,
        verification_error,
    },
    handles::Handles,
    marshal::{
        RawDim, RawEmittedMetal, RawEmittedMojo, RawInputSource, RawRewrites, RawTensorType,
        parse_binary_kind, parse_combiner, parse_device, parse_dtype, parse_identifier,
        parse_platform, parse_rewrites, parse_shape, parse_unary_kind, raw_emitted_metal,
        raw_emitted_mojo, raw_input_sources, raw_tensor_type,
    },
};

/// Owns the IR of a graph and everything compiled from it.
///
/// Marked `unsendable` because `pliron::Context` is `!Send`.
#[pyclass(unsendable)]
pub struct NativeContext {
    ctx: Context,
    types: Handles<TypeHandle>,
    values: Handles<Value>,
    graphs: Handles<StageGraph>,
    /// How the compiled graphs that have an init graph were split, by graph handle.
    inits: HashMap<u32, InitSplit>,
}

impl NativeContext {
    fn mkg_graph(&self, handle: u32) -> PyResult<GraphOp> {
        match self.graphs.get(handle)? {
            StageGraph::Mkg(graph) => Ok(graph),
            StageGraph::Mkt(_) => Err(GraphBuildError::new_err(format!(
                "graph handle {handle} is an mkt.graph, expected mkg.graph"
            ))),
        }
    }

    /// The shape of the tensor type `handle`.
    fn shape_of_type(&self, handle: u32) -> PyResult<Vec<Dim>> {
        let ty = self.types.get(handle)?.deref(&self.ctx);
        let tensor = ty.downcast_ref::<TensorType>();
        tensor
            .map(|tensor| tensor.shape().to_vec())
            .ok_or_else(|| GraphBuildError::new_err("type is not an mkg.tensor"))
    }

    /// The dtype called `name`, or that of `value` if there is no name.
    fn dtype_or_that_of(&self, name: Option<&str>, value: Value) -> PyResult<DType> {
        match name {
            Some(name) => parse_dtype(name),
            None => Ok(TensorType::of_value(&self.ctx, value)
                .map_err(|e| build_error(&self.ctx, e))?
                .dtype()),
        }
    }

    /// Appends the op that `build` creates to `graph_handle` and returns its first result.
    fn append<F>(&mut self, graph_handle: u32, loc_name: Option<&str>, build: F) -> PyResult<u32>
    where
        F: FnOnce(&mut Context) -> pliron::result::Result<Ptr<Operation>>,
    {
        let graph = self.mkg_graph(graph_handle)?;
        let op = build(&mut self.ctx).map_err(|e| build_error(&self.ctx, e))?;
        if let Some(name) = loc_name.filter(|name| !name.is_empty()) {
            op.deref_mut(&self.ctx).set_loc(Location::Named {
                name: name.to_string(),
                child_loc: Box::new(Location::Unknown),
            });
        }
        op.insert_at_back(graph.get_entry_block(&self.ctx), &self.ctx);
        let result = op.deref(&self.ctx).get_result(0);
        Ok(self.values.add(result))
    }
}

fn compile_options(
    params: &[bool],
    rewrites: RawRewrites,
    platform: Platform,
) -> CompileOptions<'_> {
    CompileOptions {
        params,
        rewrites: parse_rewrites(rewrites),
        choose_configs: platform.choose_configs(),
    }
}

#[pymethods]
impl NativeContext {
    #[new]
    fn new() -> Self {
        Self {
            ctx: Context::new(),
            types: Handles::new("type"),
            values: Handles::new("value"),
            graphs: Handles::new("graph"),
            inits: HashMap::new(),
        }
    }

    /// Constructs and verifies an `mkg.tensor` type, returning its handle.
    fn tensor_type(
        &mut self,
        dims: Vec<RawDim>,
        dtype: &str,
        device_kind: &str,
        device_id: u32,
    ) -> PyResult<u32> {
        let dtype = parse_dtype(dtype)?;
        let device = parse_device(device_kind, device_id)?;
        let shape = parse_shape(dims)?;
        let ty = TensorType::get(&self.ctx, shape, dtype, device);
        ty.verify(&self.ctx)
            .map_err(|e| verification_error(&self.ctx, e))?;
        Ok(self.types.add(ty.into()))
    }

    /// Reads the Rust-inferred `mkg.tensor` type of `value_handle` in a single call.
    fn read_value_type(&self, value_handle: u32) -> PyResult<RawTensorType> {
        let val = self.values.get(value_handle)?;
        let tensor = TensorType::of_value(&self.ctx, val)
            .map_err(|_| GraphBuildError::new_err("value type is not an mkg.tensor"))?;
        Ok(raw_tensor_type(&tensor))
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
        let types: Vec<TypeHandle> = input_types
            .into_iter()
            .map(|handle| self.types.get(handle))
            .collect::<PyResult<_>>()?;
        let names = input_names.unwrap_or_else(|| vec![None; types.len()]);
        if names.len() != types.len() {
            return Err(GraphBuildError::new_err(format!(
                "`input_names` length ({}) does not match `input_types` length ({})",
                names.len(),
                types.len()
            )));
        }
        // Checks every name before it creates anything.
        let names: Vec<Option<Identifier>> = names
            .into_iter()
            .enumerate()
            .map(|(i, name)| {
                let name = name.filter(|name| !name.is_empty());
                name.map(|name| parse_identifier(&name, &format!("input_names[{i}]")))
                    .transpose()
            })
            .collect::<PyResult<_>>()?;

        let graph = GraphOp::new(&mut self.ctx, graph_name, types)
            .map_err(|e| build_error(&self.ctx, e))?;
        let entry = graph.get_entry_block(&self.ctx);
        for (i, name) in names.into_iter().enumerate() {
            if name.is_some() {
                set_block_arg_name(&self.ctx, entry, i, name);
            }
        }
        Ok(self.graphs.add(StageGraph::Mkg(graph)))
    }

    /// Returns a value handle for the `index`-th entry argument of `graph_handle`.
    fn get_graph_input(&mut self, graph_handle: u32, index: usize) -> PyResult<u32> {
        let graph = self.mkg_graph(graph_handle)?;
        let entry = graph.get_entry_block(&self.ctx);
        let num_args = entry.deref(&self.ctx).get_num_arguments();
        if index >= num_args {
            return Err(GraphBuildError::new_err(format!(
                "input index {index} out of bounds for graph with {num_args} inputs"
            )));
        }
        let val = entry.deref(&self.ctx).get_argument(index);
        Ok(self.values.add(val))
    }

    /// Names of the entry arguments of `graph_handle`; unnamed ones are called `input_<i>`.
    fn graph_input_names(&self, graph_handle: u32) -> PyResult<Vec<String>> {
        let entry = self.mkg_graph(graph_handle)?.get_entry_block(&self.ctx);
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
        let lhs = self.values.get(lhs_handle)?;
        let rhs = self.values.get(rhs_handle)?;
        let res_dtype = self.dtype_or_that_of(result_dtype, lhs)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(MatmulOp::new(ctx, lhs, rhs, res_dtype)?.get_operation())
        })
    }

    /// Appends `mkg.vecmat(lhs, rhs)` to `graph_handle`. The result has the dtype of `lhs` unless
    /// `result_dtype` names another.
    #[pyo3(signature = (graph_handle, lhs_handle, rhs_handle, result_dtype=None, loc_name=None))]
    fn add_vecmat(
        &mut self,
        graph_handle: u32,
        lhs_handle: u32,
        rhs_handle: u32,
        result_dtype: Option<&str>,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let lhs = self.values.get(lhs_handle)?;
        let rhs = self.values.get(rhs_handle)?;
        let res_dtype = self.dtype_or_that_of(result_dtype, lhs)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(VecmatOp::new(ctx, lhs, rhs, res_dtype)?.get_operation())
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
        let x = self.values.get(input_handle)?;
        let kind = ElementwiseKind::Unary(parse_unary_kind(kind)?);
        self.append(graph_handle, loc_name, |ctx| {
            build_elementwise(ctx, kind, &[x])
        })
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
        let args = [self.values.get(lhs_handle)?, self.values.get(rhs_handle)?];
        let kind = ElementwiseKind::Binary(parse_binary_kind(kind)?);
        self.append(graph_handle, loc_name, |ctx| {
            build_elementwise(ctx, kind, &args)
        })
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
        let x = self.values.get(input_handle)?;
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
        let x = self.values.get(input_handle)?;
        let shape = self.shape_of_type(type_handle)?;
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
        let x = self.values.get(input_handle)?;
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
        let x = self.values.get(input_handle)?;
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
        let table = self.values.get(table_handle)?;
        let indices = self.values.get(indices_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(GatherOp::new(ctx, table, indices)?.get_operation())
        })
    }

    /// Appends `mkg.take(input, indices)` to `graph_handle`.
    #[pyo3(signature = (graph_handle, input_handle, indices_handle, loc_name=None))]
    fn add_take(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        indices_handle: u32,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let input = self.values.get(input_handle)?;
        let indices = self.values.get(indices_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(TakeOp::new(ctx, input, indices)?.get_operation())
        })
    }

    /// Appends `mkg.slice(input) <dim, start, size>` to `graph_handle`.
    #[pyo3(signature = (graph_handle, input_handle, dim, start, size, loc_name=None))]
    fn add_slice(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        dim: usize,
        start: i64,
        size: i64,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let x = self.values.get(input_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(SliceOp::new(ctx, x, SliceAttr { dim, start, size })?.get_operation())
        })
    }

    /// Appends `mkg.reshape(input)` to `graph_handle`. The result has the shape of the tensor type
    /// `type_handle`.
    #[pyo3(signature = (graph_handle, input_handle, type_handle, loc_name=None))]
    fn add_reshape(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        type_handle: u32,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let x = self.values.get(input_handle)?;
        let shape = self.shape_of_type(type_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(ReshapeOp::new(ctx, x, shape)?.get_operation())
        })
    }

    /// Appends `mkg.rms_norm(input, gain) <eps> -> dtype` to `graph_handle`.
    #[pyo3(signature = (graph_handle, input_handle, gain_handle, eps, dtype, loc_name=None))]
    fn add_rms_norm(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        gain_handle: u32,
        eps: f64,
        dtype: &str,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let x = self.values.get(input_handle)?;
        let gain = self.values.get(gain_handle)?;
        let dtype = parse_dtype(dtype)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(RmsNormOp::new(ctx, x, gain, eps, dtype)?.get_operation())
        })
    }

    /// Appends `mkg.rope(input, cos, sin, pos) -> dtype` to `graph_handle`.
    #[pyo3(signature = (graph_handle, input_handle, cos_handle, sin_handle, pos_handle, dtype, loc_name=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_rope(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        cos_handle: u32,
        sin_handle: u32,
        pos_handle: u32,
        dtype: &str,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let x = self.values.get(input_handle)?;
        let cos = self.values.get(cos_handle)?;
        let sin = self.values.get(sin_handle)?;
        let pos = self.values.get(pos_handle)?;
        let dtype = parse_dtype(dtype)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(RopeOp::new(ctx, x, cos, sin, pos, dtype)?.get_operation())
        })
    }

    /// Appends `mkg.cache_append(cache, row, pos)` to `graph_handle`.
    #[pyo3(signature = (graph_handle, cache_handle, row_handle, pos_handle, loc_name=None))]
    fn add_cache_append(
        &mut self,
        graph_handle: u32,
        cache_handle: u32,
        row_handle: u32,
        pos_handle: u32,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let cache = self.values.get(cache_handle)?;
        let row = self.values.get(row_handle)?;
        let pos = self.values.get(pos_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(CacheAppendOp::new(ctx, cache, row, pos)?.get_operation())
        })
    }

    /// Appends `mkg.attention(q, k, v, pos[, sinks]) <scale> [sliding_window]` to `graph_handle`.
    #[pyo3(signature = (graph_handle, q_handle, k_handle, v_handle, pos_handle, sinks_handle, scale, sliding_window, loc_name=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_attention(
        &mut self,
        graph_handle: u32,
        q_handle: u32,
        k_handle: u32,
        v_handle: u32,
        pos_handle: u32,
        sinks_handle: Option<u32>,
        scale: f64,
        sliding_window: Option<i64>,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let q = self.values.get(q_handle)?;
        let k = self.values.get(k_handle)?;
        let v = self.values.get(v_handle)?;
        let pos = self.values.get(pos_handle)?;
        let sinks = sinks_handle.map(|sinks| self.values.get(sinks));
        let sinks = sinks.transpose()?;
        self.append(graph_handle, loc_name, |ctx| {
            let op = AttentionOp::new(ctx, q, k, v, pos, sinks, scale, sliding_window)?;
            Ok(op.get_operation())
        })
    }

    /// Appends `mkg.gated_delta(..) <eps>` to `graph_handle`, with the operands in the order of the op.
    #[pyo3(signature = (graph_handle, projections_handle, conv_handle, history_handle, state_handle, decay_log_handle, decay_bias_handle, gain_handle, pos_handle, eps, loc_name=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_gated_delta(
        &mut self,
        graph_handle: u32,
        projections_handle: u32,
        conv_handle: u32,
        history_handle: u32,
        state_handle: u32,
        decay_log_handle: u32,
        decay_bias_handle: u32,
        gain_handle: u32,
        pos_handle: u32,
        eps: f64,
        loc_name: Option<&str>,
    ) -> PyResult<u32> {
        let operands = [
            self.values.get(projections_handle)?,
            self.values.get(conv_handle)?,
            self.values.get(history_handle)?,
            self.values.get(state_handle)?,
            self.values.get(decay_log_handle)?,
            self.values.get(decay_bias_handle)?,
            self.values.get(gain_handle)?,
            self.values.get(pos_handle)?,
        ];
        self.append(graph_handle, loc_name, |ctx| {
            Ok(GatedDeltaOp::new(ctx, operands, eps)?.get_operation())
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
        let x = self.values.get(input_handle)?;
        self.append(graph_handle, loc_name, |ctx| {
            Ok(ArgmaxOp::new(ctx, x)?.get_operation())
        })
    }

    /// Appends `mkg.top_k_softmax(input)` to `graph_handle`. Returns the handles of the
    /// probabilities and of the indices.
    #[pyo3(signature = (graph_handle, input_handle, k, loc_name=None))]
    fn add_top_k_softmax(
        &mut self,
        graph_handle: u32,
        input_handle: u32,
        k: i64,
        loc_name: Option<&str>,
    ) -> PyResult<(u32, u32)> {
        let input = self.values.get(input_handle)?;
        let probs = self.append(graph_handle, loc_name, |ctx| {
            Ok(TopKSoftmaxOp::new(ctx, input, k)?.get_operation())
        })?;
        let op = self.values.get(probs)?.defining_op();
        let op = op.expect("`append` returns the first result of the op");
        let indices = op.deref(&self.ctx).get_result(1);
        Ok((probs, self.values.add(indices)))
    }

    /// Terminates `graph_handle` with `mkg.output(outputs...)`.
    fn set_output(&mut self, graph_handle: u32, outputs: Vec<u32>) -> PyResult<()> {
        let graph = self.mkg_graph(graph_handle)?;
        let outputs: Vec<Value> = outputs
            .into_iter()
            .map(|handle| self.values.get(handle))
            .collect::<PyResult<_>>()?;
        graph
            .set_output(&mut self.ctx, outputs)
            .map_err(|e| build_error(&self.ctx, e))?;
        Ok(())
    }

    /// Runs the dialect verifier on an `mkg.graph` or `mkt.graph`.
    fn verify_graph(&self, graph_handle: u32) -> PyResult<()> {
        let graph = self.graphs.get(graph_handle)?;
        graph
            .verify(&self.ctx)
            .map_err(|e| verification_error(&self.ctx, e))
    }

    /// Prints canonical `.plir` text for `graph_handle`.
    fn print_ir(&self, graph_handle: u32) -> PyResult<String> {
        let graph = self.graphs.get(graph_handle)?;
        Ok(graph.operation().disp(&self.ctx).to_string())
    }

    /// Parses and verifies a canonical `.plir` `mkg.graph` or `mkt.graph`.
    fn parse_ir(&mut self, ir_text: &str) -> PyResult<u32> {
        let op = parse_from_str(Operation::top_level_parser(), &mut self.ctx, ir_text)
            .map_err(|e| verification_error(&self.ctx, e))?;
        let graph = StageGraph::from_operation(&self.ctx, op).ok_or_else(|| {
            VerificationError::new_err(format!(
                "parsed top-level op `{}` is neither mkg.graph nor mkt.graph",
                Operation::get_opid(op, &self.ctx)
            ))
        })?;
        graph
            .verify(&self.ctx)
            .map_err(|e| verification_error(&self.ctx, e))?;
        Ok(self.graphs.add(graph))
    }

    /// Lowers a copy of `graph_handle` to the stage with number `target_stage`. Returns
    /// `(graph, init_graph, main_inputs)`.
    ///
    /// `params[i]` says whether graph input `i` is a parameter, fixed before the graph first
    /// runs. Whatever depends only on parameters moves into the init graph. `target` names the GPU
    /// that the schedule is for.
    fn compile_graph(
        &mut self,
        graph_handle: u32,
        target_stage: u32,
        params: Vec<bool>,
        rewrites: RawRewrites,
        target: &str,
    ) -> PyResult<(u32, Option<u32>, Vec<RawInputSource>)> {
        let last = Stage::from_number(target_stage).ok_or_else(|| {
            CompileError::new_err(format!("unknown compilation stage `{target_stage}`"))
        })?;
        let source = self.mkg_graph(graph_handle)?;
        let options = compile_options(&params, rewrites, parse_platform(target)?);
        let compiled = compile(&mut self.ctx, source, &options, last)
            .map_err(|e| compile_error(&self.ctx, e))?;

        let sources = raw_input_sources(compiled.init.as_ref(), params.len());
        let graph = self.graphs.add(compiled.graph);
        let init = compiled.init.map(|split| {
            let init = self.graphs.add(StageGraph::Mkg(split.init));
            self.inits.insert(graph, split);
            init
        });
        Ok((graph, init, sources))
    }

    /// Runs every stage on a copy of `graph_handle` and writes the result of each to `out_dir`,
    /// as `<stage>.plir` and `<stage>.dot`.
    fn trace_dir(
        &mut self,
        graph_handle: u32,
        out_dir: &str,
        params: Vec<bool>,
        rewrites: RawRewrites,
        target: &str,
    ) -> PyResult<()> {
        let source = self.mkg_graph(graph_handle)?;
        let options = compile_options(&params, rewrites, parse_platform(target)?);
        compile_and_dump(&mut self.ctx, source, &options, Path::new(out_dir))
            .map_err(|e| compile_error(&self.ctx, e))
    }

    #[allow(clippy::too_many_arguments)]
    /// Emits Mojo source for `target` from a Stage-B `mkt.graph` handle. `num_sms` defaults to what
    /// the target's largest GPU has.
    #[pyo3(signature = (
        graph_handle,
        target,
        num_sms=None,
        group_m=8,
        emit_baseline=true,
        emit_checks=false,
        profile=false
    ))]
    fn emit_mojo(
        &mut self,
        graph_handle: u32,
        target: &str,
        num_sms: Option<u32>,
        group_m: u32,
        emit_baseline: bool,
        emit_checks: bool,
        profile: bool,
    ) -> PyResult<RawEmittedMojo> {
        let StageGraph::Mkt(graph) = self.graphs.get(graph_handle)? else {
            return Err(CompileError::new_err(
                "emit_mojo expects a Stage-B mkt.graph (call compile('mkt') first)",
            ));
        };
        let Platform::Nvidia(target) = parse_platform(target)? else {
            return Err(CompileError::new_err(format!(
                "`{target}` runs no Mojo: use emit_metal"
            )));
        };
        let config = MegakernelConfig {
            group_m,
            emit_baseline,
            emit_checks,
            profile,
            num_sms: num_sms.unwrap_or(target.num_sms()),
            ..MegakernelConfig::new(target)
        };
        let init = self.inits.get(&graph_handle);
        target
            .emit_mojo(&mut self.ctx, graph, init, &config)
            .map(raw_emitted_mojo)
            .map_err(|e| CompileError::new_err(e.to_string()))
    }
    /// Emits Metal source and the dispatches that run it from a graph lowered to fused kernels.
    /// `is_weight[i]` says whether input `i` of that graph keeps its value from run to run.
    fn emit_metal(&self, graph_handle: u32, is_weight: Vec<bool>) -> PyResult<RawEmittedMetal> {
        let graph = self.mkg_graph(graph_handle)?;
        let init = self.inits.get(&graph_handle);
        emit_metal(&self.ctx, graph, init, &is_weight)
            .map(raw_emitted_metal)
            .map_err(|e| CompileError::new_err(e.to_string()))
    }
}
