//! Emits the init graph as Mojo host code.
//!
//! `split_init` moves everything that depends only on parameters into a graph of its own, such
//! as folding a norm's gain into the next weight matrix. It runs once after the weights load,
//! so it stays on the host: plain loops, no kernels. For the kernel `y[d0, d1] = g[d0] * w[d0, d1]`
//! that is
//!
//! ```text
//! var value_0 = List[Float32](length=2048 * 6144, fill=0.0)
//! for d0 in range(2048):
//!     for d1 in range(6144):
//!         value_0[d0 * 6144 + d1] = swiglu_init_value_0[1](param_0[d0], param_1[d0 * 6144 + d1])
//! ```

use std::collections::{BTreeSet, HashMap};

use common::{Dim, TypeExt};
use dialect_mkf::{
    access::{AccessEntry, AccessMap},
    ops::{
        constant::ConstOp,
        elementwise::{AddOp, CastOp, MulOp, ReluOp, RsqrtOp, SiluOp},
        kernel::{KernelOp, YieldOp},
    },
    types::FieldType,
};
use dialect_mkg::{
    ops::OutputOp,
    passes::{InitSplit, InputSource},
    types::TensorType,
};
use pliron::{
    builtin::op_interfaces::SymbolOpInterface,
    common_traits::Named,
    context::{Context, Ptr},
    op::Op,
    operation::Operation,
    value::Value,
};

use crate::{
    CodegenErr,
    elementwise::{ElementwiseOp, ElementwiseScope},
    mojo,
    plan::{Buffer, MegakernelPlan},
    source::{SourceWriter, emit},
};

/// The emitted init function and what a caller needs to know to call it.
pub struct InitFn {
    /// Defines `<name>_host` on lists and `run_<name>` on device buffers.
    pub source: String,
    pub name: String,
    pub params: Vec<Buffer>,
    pub sym_dims: Vec<String>,
    /// `(result, external buffer)` pairs, in buffer order: which megakernel input each result of
    /// the function fills.
    pub fills: Vec<(usize, usize)>,
}

fn unsupported(detail: impl std::fmt::Display) -> CodegenErr {
    CodegenErr::unsupported(format!("init graph: {detail}"))
}

/// Emits `split.init`, already lowered to fused `mkf.kernel`s, for the megakernel of `plan`.
/// Only elementwise kernels have a host form.
pub fn emit_init(
    ctx: &Context,
    split: &InitSplit,
    plan: &MegakernelPlan,
) -> Result<InitFn, CodegenErr> {
    let name = split.init.get_symbol_name(ctx).to_string();
    let entry = split.init.get_entry_block(ctx);

    let mut kernels = HostKernels::new(&name);
    let mut params = Vec::new();
    let mut legend = SourceWriter::new();
    for (i, arg) in entry.deref(ctx).arguments().enumerate() {
        let buffer = tensor_buffer(ctx, arg, format!("param_{i}"))?;
        let source_name = arg
            .given_name(ctx)
            .map_or_else(|| buffer.name.clone(), |n| n.to_string());
        emit!(legend, "{}: `{source_name}`", buffer.name);
        kernels.buffers.insert(arg, buffer.clone());
        params.push(buffer);
    }
    let mut results: Vec<Buffer> = Vec::new();
    for op in entry.iter(ctx) {
        if Operation::is_op::<OutputOp>(op, ctx) {
            let output = op.deref(ctx);
            results = output
                .operands()
                .map(|v| kernels.buffers[&v].clone())
                .collect();
        } else if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
            kernels.emit(ctx, kernel)?;
        } else {
            let opid = Operation::get_opid(op, ctx);
            return Err(unsupported(format!("`{opid}` is not a kernel")));
        }
    }
    let fills = match_results(split, &results, plan)?;

    let sym_dims: BTreeSet<String> = kernels
        .buffers
        .values()
        .flat_map(|b| &b.shape)
        .filter_map(|dim| match dim {
            Dim::Symbolic(s) => Some(s.to_string()),
            Dim::Static(_) => None,
        })
        .collect();
    let sym_dims: Vec<String> = sym_dims.into_iter().collect();

    let mut w = kernels.functions;
    let list_params: Vec<String> = params
        .iter()
        .map(|p| format!("{}: List[Float32]", p.name))
        .collect();
    let header = format!(
        "def {name}_host({}{}) -> List[List[Float32]]:",
        list_params.join(", "),
        mojo::sym_params(&sym_dims)
    );
    w.block(&header, |w| {
        emit!(
            w,
            r#""""Computes the megakernel's derived weights from the model's own."#
        );
        w.blank();
        w.append(&legend.finish());
        emit!(w, r#"""""#);
        w.append(&kernels.loops.finish());
        emit!(w, "var results = List[List[Float32]]()");
        for r in &results {
            emit!(w, "results.append({}.copy())", r.name);
        }
        emit!(w, "return results^");
    });
    w.blank();
    w.blank();
    emit_run_fn(&mut w, &name, &sym_dims, &params, &results, &fills);
    Ok(InitFn {
        source: w.finish(),
        name,
        params,
        sym_dims,
        fills,
    })
}

/// Emits `run_<name>`, which reads the parameters from device buffers, calls `<name>_host` and
/// writes its results into the megakernel's buffers.
fn emit_run_fn(
    w: &mut SourceWriter,
    name: &str,
    sym_dims: &[String],
    params: &[Buffer],
    results: &[Buffer],
    fills: &[(usize, usize)],
) {
    // The megakernel buffer of each result, in result order.
    let mut fills = fills.to_vec();
    fills.sort_unstable();
    let header = format!(
        "def run_{name}(params: Buffers, bufs: Buffers{}) raises:",
        mojo::sym_params(sym_dims)
    );
    w.block(&header, |w| {
        emit!(
            w,
            r#"
            """Fills the derived weights among `bufs`. Call once, after loading the weights."""
            var errors = DeferredError()
            errors.check_count("parameters", len(params), {})
            errors.raise_if_any()
            "#,
            params.len()
        );
        let check = |w: &mut SourceWriter, name: String, tensor: &Buffer, place: String| {
            emit!(
                w,
                r#"errors.check_length("{name}", len({place}), {}, {})"#,
                mojo::num_elems(tensor),
                tensor.dtype.size_bytes()
            );
        };
        for (i, p) in params.iter().enumerate() {
            check(w, p.name.clone(), p, format!("params[{i}]"));
        }
        for &(result, buffer) in &fills {
            let place = format!("bufs[{buffer}]");
            check(w, format!("out_{result}"), &results[result], place);
        }
        let reads: Vec<String> = params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let dtype = mojo::dtype(p.dtype);
                format!("try_read_as_f32(errors, buffer_as[{dtype}](params, {i}))")
            })
            .collect();
        emit!(
            w,
            r#"
            errors.raise_if_any()
            var results = {name}_host({}{})
            errors.raise_if_any()
            "#,
            reads.join(", "),
            mojo::sym_args(sym_dims)
        );
        for &(result, buffer) in &fills {
            emit!(
                w,
                "try_write_from_f32(errors, results[{result}], buffer_as[{}](bufs, {buffer}))",
                mojo::dtype(results[result].dtype)
            );
        }
        emit!(w, "errors.raise_if_any()");
    });
    w.blank();
}

/// Pairs each result of the init graph with the megakernel input it fills. Graph inputs are the
/// first external buffers of the plan, in order.
fn match_results(
    split: &InitSplit,
    results: &[Buffer],
    plan: &MegakernelPlan,
) -> Result<Vec<(usize, usize)>, CodegenErr> {
    let fills: Vec<(usize, usize)> = split
        .main_inputs
        .iter()
        .enumerate()
        .filter_map(|(buffer, source)| match *source {
            InputSource::Init(result) => Some((result, buffer)),
            InputSource::Original(_) => None,
        })
        .collect();
    let is_same_tensor = |&(result, buffer): &(usize, usize)| {
        let pair = (results.get(result), plan.external_buffers.get(buffer));
        matches!(pair, (Some(r), Some(b)) if r.shape == b.shape && r.dtype == b.dtype)
    };
    if fills.len() != results.len() || !fills.iter().all(is_same_tensor) {
        return Err(unsupported("its results are not inputs of the megakernel"));
    }
    Ok(fills)
}

// =======================================================================
// Kernels as Loops
// =======================================================================

/// The kernels of the init graph, emitted so far.
struct HostKernels<'a> {
    init_name: &'a str,
    /// The list that holds each tensor of the graph.
    buffers: HashMap<Value, Buffer>,
    num_values: usize,
    /// One elementwise function per kernel result.
    functions: SourceWriter,
    /// The loop nests that call them.
    loops: SourceWriter,
}

impl<'a> HostKernels<'a> {
    fn new(init_name: &'a str) -> Self {
        Self {
            init_name,
            buffers: HashMap::new(),
            num_values: 0,
            functions: SourceWriter::new(),
            loops: SourceWriter::new(),
        }
    }

    fn emit(&mut self, ctx: &Context, kernel: KernelOp) -> Result<(), CodegenErr> {
        let malformed = || unsupported("malformed kernel");
        let scope = read_body(ctx, kernel)?;
        let in_maps = kernel.get_attr_in_accesses(ctx).ok_or_else(malformed)?;
        let out_maps = kernel.get_attr_out_accesses(ctx).ok_or_else(malformed)?;
        let yield_op = kernel.yield_op(ctx).ok_or_else(malformed)?.get_operation();
        let op_ptr = kernel.get_operation();
        let op = op_ptr.deref(ctx);
        let args: Vec<String> = op
            .operands()
            .zip(in_maps.accesses())
            .map(|(v, map)| element(&self.buffers[&v], map))
            .collect();
        let args = args.join(", ");
        let params: Vec<String> = (0..op.get_num_operands())
            .map(|i| format!("x{i}"))
            .collect();

        let mut stores = Vec::new();
        let yielded = yield_op.deref(ctx);
        for ((res, map), value) in op
            .results()
            .zip(out_maps.accesses())
            .zip(yielded.operands())
        {
            let buffer = tensor_buffer(ctx, res, format!("value_{}", self.num_values))?;
            self.num_values += 1;
            let function = format!("{}_{}", self.init_name, buffer.name);
            let f = scope.function(value).ok_or_else(malformed)?;
            mojo::emit_elementwise_fn(&mut self.functions, &function, &params, &f)?;
            self.functions.blank();
            self.functions.blank();
            emit!(
                self.loops,
                "var {} = List[Float32](length={}, fill=0.0)",
                buffer.name,
                mojo::num_elems(&buffer)
            );
            stores.push(format!("{} = {function}[1]({args})", element(&buffer, map)));
            self.buffers.insert(res, buffer);
        }
        let axes = kernel.axis_dims(ctx).ok_or_else(malformed)?;
        emit_loop_nest(&mut self.loops, 0, &axes, &stores);
        Ok(())
    }
}

/// Emits `body` inside loops over axes `d<first>, d<first + 1>, ...` of the given `sizes`.
fn emit_loop_nest(w: &mut SourceWriter, first: usize, sizes: &[Dim], body: &[String]) {
    if let [size, inner @ ..] = sizes {
        let header = format!("for d{first} in range({}):", mojo::dim(size));
        w.block(&header, |w| emit_loop_nest(w, first + 1, inner, body));
    } else {
        for line in body {
            w.append(line);
        }
    }
}

/// Reads the ops of a kernel. Block argument `i` is input `i`.
fn read_body(ctx: &Context, kernel: KernelOp) -> Result<ElementwiseScope, CodegenErr> {
    let block = kernel.get_body_block(ctx);
    let mut scope = ElementwiseScope::default();
    for (i, field) in block.deref(ctx).arguments().enumerate() {
        let dtype = FieldType::of_value(ctx, field)
            .map_err(|_| unsupported("malformed kernel"))?
            .dtype();
        scope.define(field, ElementwiseOp::Input(i), dtype);
    }
    for op in block.iter(ctx) {
        if Operation::is_op::<YieldOp>(op, ctx) {
            continue;
        }
        define_field_math(ctx, &mut scope, op).ok_or_else(|| {
            let opid = Operation::get_opid(op, ctx);
            unsupported(format!(
                "`{opid}` has no host form; only elementwise ops do"
            ))
        })?;
    }
    Ok(scope)
}

/// Adds an elementwise `mkf` op to `scope`. Returns `None` for any other op.
fn define_field_math(
    ctx: &Context,
    scope: &mut ElementwiseScope,
    op: Ptr<Operation>,
) -> Option<()> {
    let arg = |i| scope.get(op.deref(ctx).get_operand(i));
    let math = if let Some(c) = Operation::get_op::<ConstOp>(op, ctx) {
        ElementwiseOp::Const(c.value(ctx))
    } else if Operation::is_op::<CastOp>(op, ctx) {
        ElementwiseOp::Cast(arg(0)?)
    } else if Operation::is_op::<ReluOp>(op, ctx) {
        ElementwiseOp::Relu(arg(0)?)
    } else if Operation::is_op::<SiluOp>(op, ctx) {
        ElementwiseOp::Silu(arg(0)?)
    } else if Operation::is_op::<RsqrtOp>(op, ctx) {
        ElementwiseOp::Rsqrt(arg(0)?)
    } else if Operation::is_op::<AddOp>(op, ctx) {
        ElementwiseOp::Add(arg(0)?, arg(1)?)
    } else if Operation::is_op::<MulOp>(op, ctx) {
        ElementwiseOp::Mul(arg(0)?, arg(1)?)
    } else {
        return None;
    };
    let res = op.deref(ctx).get_result(0);
    let dtype = FieldType::of_value(ctx, res).ok()?.dtype();
    scope.define(res, math, dtype);
    Some(())
}

fn tensor_buffer(ctx: &Context, value: Value, name: String) -> Result<Buffer, CodegenErr> {
    let ty = TensorType::of_value(ctx, value).map_err(|_| unsupported("not a tensor"))?;
    Ok(Buffer {
        name,
        shape: ty.shape().to_vec(),
        dtype: ty.dtype(),
        device: ty.device(),
    })
}

/// The element of `buffer` that `map` reads at the loop variables `d0, d1, ...`, by its
/// row-major index.
fn element(buffer: &Buffer, map: &AccessMap) -> String {
    let mut index = String::new();
    for (entry, dim) in map.entries().iter().zip(&buffer.shape) {
        let at = match entry {
            AccessEntry::Axis(axis) => axis.to_string(),
            AccessEntry::PinnedZero => "0".to_string(),
        };
        index = if index.is_empty() {
            at
        } else if index.contains(' ') {
            format!("({index}) * {} + {at}", mojo::dim(dim))
        } else {
            format!("{index} * {} + {at}", mojo::dim(dim))
        };
    }
    if index.is_empty() {
        index.push('0');
    }
    format!("{}[{index}]", buffer.name)
}
