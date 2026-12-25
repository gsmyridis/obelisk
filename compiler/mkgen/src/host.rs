//! Emits the init graph as Mojo host code.
//!
//! `split_init` moves everything that depends only on parameters into a graph of its own, such
//! as folding a norm's gain into the next weight matrix. It runs once after the weights load,
//! so it stays on the host: plain loops, no kernels.

use std::{
    collections::{BTreeSet, HashMap},
    fmt::Write,
};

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
    ops::{GraphOp, OutputOp},
    passes::InputSource,
    types::TensorType,
};
use pliron::{
    builtin::op_interfaces::SymbolOpInterface, common_traits::Named, context::Context, op::Op,
    operation::Operation, value::Value,
};

use crate::{
    MkgenError, mojo,
    plan::{BufSpec, ScalarKind},
    scalar::ScalarBuilder,
};

/// The init graph of a megakernel, lowered to fused `mkf.kernel`s.
pub struct HostInit<'a> {
    pub graph: GraphOp,
    /// Where each input of the megakernel's graph comes from.
    pub main_inputs: &'a [InputSource],
}

/// The emitted init function and what a caller needs to know to call it.
pub(crate) struct EmittedInit {
    /// Defines `<name>_host` on lists and `run_<name>` on device buffers.
    pub source: String,
    pub name: String,
    pub params: Vec<BufSpec>,
    pub results: Vec<BufSpec>,
    pub sym_dims: Vec<String>,
}

fn unsupported(detail: impl Into<String>) -> MkgenError {
    MkgenError::Unsupported {
        detail: format!("init graph: {}", detail.into()),
    }
}

fn buf_spec(ctx: &Context, value: Value, id: usize, prefix: &str) -> Result<BufSpec, MkgenError> {
    let ty = TensorType::of_value(ctx, value).map_err(|_| unsupported("not a tensor"))?;
    Ok(BufSpec {
        id,
        name: format!("{prefix}_{id}"),
        is_external: true,
        shape: ty.shape().to_vec(),
        dtype: ty.dtype(),
        device: ty.device(),
    })
}

/// Row-major index of the element that `map` reads at the loop variables `d0, d1, ...`.
fn element_index(map: &AccessMap, shape: &[Dim]) -> String {
    let mut index = String::new();
    for (entry, dim) in map.entries().iter().zip(shape) {
        let at = match entry {
            AccessEntry::Axis(axis) => axis.to_string(),
            AccessEntry::PinnedZero => "0".to_string(),
        };
        index = if index.is_empty() {
            at
        } else {
            let index = if index.contains(' ') {
                format!("({index})")
            } else {
                index
            };
            format!("{index} * {} + {at}", mojo::dim(dim))
        };
    }
    if index.is_empty() {
        "0".to_string()
    } else {
        index
    }
}

fn define(ctx: &Context, scope: &mut ScalarBuilder, op: &dyn Op) -> Option<()> {
    let ptr = op.get_operation();
    let res = ptr.deref(ctx).get_result(0);
    let arg = |i| scope.get(ptr.deref(ctx).get_operand(i));
    let kind = if let Some(c) = Operation::get_op::<ConstOp>(ptr, ctx) {
        ScalarKind::Const(c.value(ctx))
    } else if Operation::is_op::<CastOp>(ptr, ctx) {
        ScalarKind::Cast(arg(0)?)
    } else if Operation::is_op::<ReluOp>(ptr, ctx) {
        ScalarKind::Relu(arg(0)?)
    } else if Operation::is_op::<SiluOp>(ptr, ctx) {
        ScalarKind::Silu(arg(0)?)
    } else if Operation::is_op::<RsqrtOp>(ptr, ctx) {
        ScalarKind::Rsqrt(arg(0)?)
    } else if Operation::is_op::<AddOp>(ptr, ctx) {
        ScalarKind::Add(arg(0)?, arg(1)?)
    } else if Operation::is_op::<MulOp>(ptr, ctx) {
        ScalarKind::Mul(arg(0)?, arg(1)?)
    } else {
        return None;
    };
    let dtype = FieldType::of_value(ctx, res).ok()?.dtype();
    scope.define(res, kind, dtype);
    Some(())
}

/// Emits `init`, whose result `i` goes to buffer `targets[i]` of the megakernel. Only
/// elementwise kernels have a host form.
pub(crate) fn emit_init(
    ctx: &Context,
    graph: GraphOp,
    targets: &[usize],
) -> Result<EmittedInit, MkgenError> {
    let name = graph.get_symbol_name(ctx).to_string();
    let entry = graph.get_entry_block(ctx);
    let mut bufs: HashMap<Value, BufSpec> = HashMap::new();
    let mut params = Vec::new();
    let mut param_names = Vec::new();
    for (i, arg) in entry.deref(ctx).arguments().enumerate() {
        let spec = buf_spec(ctx, arg, i, "param")?;
        param_names.push(
            arg.given_name(ctx)
                .map_or_else(|| format!("param_{i}"), |n| n.to_string()),
        );
        bufs.insert(arg, spec.clone());
        params.push(spec);
    }

    let mut functions = String::new();
    let mut body = String::new();
    let mut outputs: Vec<Value> = Vec::new();
    let mut syms = BTreeSet::new();
    let mut num_values = 0;
    for op in entry.iter(ctx) {
        if Operation::is_op::<OutputOp>(op, ctx) {
            outputs = op.deref(ctx).operands().collect();
            continue;
        }
        let kernel = Operation::get_op::<KernelOp>(op, ctx).ok_or_else(|| {
            unsupported(format!(
                "`{}` is not a kernel",
                Operation::get_opid(op, ctx)
            ))
        })?;
        let malformed = || unsupported("malformed kernel");
        let axes = kernel.axis_dims(ctx).ok_or_else(malformed)?;
        let block = kernel.get_body_block(ctx);
        let mut scope = ScalarBuilder::default();
        for (i, field) in block.deref(ctx).arguments().enumerate() {
            let dtype = FieldType::of_value(ctx, field)
                .map_err(|_| malformed())?
                .dtype();
            scope.define(field, ScalarKind::Input(i), dtype);
        }
        for inner in block.iter(ctx) {
            if Operation::is_op::<YieldOp>(inner, ctx) {
                continue;
            }
            define(ctx, &mut scope, &*Operation::get_op_dyn(inner, ctx)).ok_or_else(|| {
                unsupported(format!(
                    "`{}` has no host form; only elementwise ops do",
                    Operation::get_opid(inner, ctx)
                ))
            })?;
        }

        let in_maps = kernel.get_attr_in_accesses(ctx).ok_or_else(malformed)?;
        let out_maps = kernel.get_attr_out_accesses(ctx).ok_or_else(malformed)?;
        let op_ref = op.deref(ctx);
        let args = op_ref
            .operands()
            .zip(in_maps.accesses())
            .map(|(v, map)| {
                let buf = &bufs[&v];
                format!("{}[{}]", buf.name, element_index(map, &buf.shape))
            })
            .collect::<Vec<_>>()
            .join(", ");
        let yielded: Vec<Value> = kernel
            .yield_op(ctx)
            .ok_or_else(malformed)?
            .get_operation()
            .deref(ctx)
            .operands()
            .collect();
        let mut stores = Vec::new();
        for ((res, map), value) in op_ref.results().zip(out_maps.accesses()).zip(yielded) {
            let spec = buf_spec(ctx, res, num_values, "value")?;
            num_values += 1;
            let program = scope.program(value).ok_or_else(malformed)?;
            let function = format!("{name}_{}", spec.name);
            let fn_params: Vec<String> = (0..op_ref.get_num_operands())
                .map(|i| format!("x{i}"))
                .collect();
            functions.push_str(&mojo::scalar_fn(&function, &fn_params, &program)?);
            functions.push_str("\n\n");
            let _ = writeln!(
                body,
                "    var {} = List[Float32](length={}, fill=0.0)",
                spec.name,
                mojo::num_elems(&spec)
            );
            stores.push(format!(
                "{}[{}] = {function}[1]({args})",
                spec.name,
                element_index(map, &spec.shape)
            ));
            bufs.insert(res, spec);
        }
        let mut indent = "    ".to_string();
        for (d, dim) in axes.iter().enumerate() {
            let _ = writeln!(body, "{indent}for d{d} in range({}):", mojo::dim(dim));
            indent.push_str("    ");
        }
        for store in stores {
            let _ = writeln!(body, "{indent}{store}");
        }
    }

    let results = outputs
        .iter()
        .enumerate()
        .map(|(i, v)| buf_spec(ctx, *v, i, "out"))
        .collect::<Result<Vec<_>, _>>()?;
    for spec in bufs.values() {
        for dim in &spec.shape {
            if let Dim::Symbolic(s) = dim {
                syms.insert(s.to_string());
            }
        }
    }
    let sym_dims: Vec<String> = syms.into_iter().collect();
    let sym_args: String = sym_dims
        .iter()
        .map(|s| format!(", {}: Int", mojo::sym(s)))
        .collect();
    let sym_pass: String = sym_dims
        .iter()
        .map(|s| format!(", {}", mojo::sym(s)))
        .collect();

    let mut source = functions;
    let list = |bufs: &[BufSpec], f: &dyn Fn(&BufSpec) -> String| {
        bufs.iter().map(f).collect::<Vec<_>>().join(", ")
    };
    let legend: String = params
        .iter()
        .zip(&param_names)
        .map(|(p, n)| format!("    {}: `{n}`\n", p.name))
        .collect();
    let _ = write!(
        source,
        "def {name}_host({}{sym_args}) -> List[List[Float32]]:\n\
         \x20   \"\"\"Computes the megakernel's derived weights from the model's own.\n\n\
         {legend}\
         \x20   \"\"\"\n\
         {body}",
        list(&params, &|p| format!("{}: List[Float32]", p.name)),
    );
    source.push_str("    var results = List[List[Float32]]()\n");
    for v in &outputs {
        let _ = writeln!(source, "    results.append({}.copy())", bufs[v].name);
    }
    source.push_str("    return results^\n\n\n");

    if results.len() != targets.len() {
        return Err(unsupported(
            "its results do not match the megakernel's inputs",
        ));
    }
    let _ = writeln!(
        source,
        "def run_{name}(params: Buffers, bufs: Buffers{sym_args}) raises:\n\
         \x20   \"\"\"Fills the derived weights among `bufs`. Call once, after loading the weights.\"\"\"\n\
         \x20   var errors = FirstError()\n\
         \x20   errors.check_count(\"parameters\", len(params), {})\n\
         \x20   errors.check()",
        params.len(),
    );
    let places = (params.iter().enumerate().map(|(i, p)| (p, "params", i)))
        .chain(results.iter().zip(targets).map(|(r, &at)| (r, "bufs", at)));
    for (buf, list, at) in places {
        let _ = writeln!(
            source,
            "    errors.check_length(\"{}\", len({list}[{at}]), {}, {})",
            buf.name,
            mojo::num_elems(buf),
            buf.dtype.size_bytes()
        );
    }
    let _ = writeln!(
        source,
        "    errors.check()\n    var results = {name}_host({}{sym_pass})\n    errors.check()",
        params
            .iter()
            .enumerate()
            .map(|(i, p)| format!(
                "try_read_as_f32(errors, buffer_as[{}](params, {i}))",
                mojo::dtype(p.dtype)
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for (i, (r, at)) in results.iter().zip(targets).enumerate() {
        let _ = writeln!(
            source,
            "    try_write_from_f32(errors, results[{i}], buffer_as[{}](bufs, {at}))",
            mojo::dtype(r.dtype)
        );
    }
    source.push_str("    errors.check()\n\n");

    Ok(EmittedInit {
        source,
        name,
        params,
        results,
        sym_dims,
    })
}
