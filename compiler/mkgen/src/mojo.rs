use common::{DType, Dim};
use dialect_mkt::{BoundExpr, DimTriggerCount};

use crate::{
    MkgenError,
    plan::{BufSpec, CoordSource, EventSpec, EventSyncSpec, ScalarKind, ScalarProgram},
};

pub fn dtype(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "DType.bool",
        DType::SI8 => "DType.int8",
        DType::SI16 => "DType.int16",
        DType::SI32 => "DType.int32",
        DType::SI64 => "DType.int64",
        DType::UI8 => "DType.uint8",
        DType::UI16 => "DType.uint16",
        DType::UI32 => "DType.uint32",
        DType::UI64 => "DType.uint64",
        DType::F16 => "DType.float16",
        DType::BF16 => "DType.bfloat16",
        DType::F32 => "DType.float32",
        DType::F64 => "DType.float64",
        DType::F8E4M3FN => "DType.float8_e4m3fn",
        DType::F8E5M2 => "DType.float8_e5m2",
    }
}

/// Mojo identifier of a user-named symbolic dimension.
///
/// Prefixed because the name is arbitrary: a bare `k` would be shadowed by the stream loop
/// variable and silently change every index computed from it.
pub fn sym(name: impl std::fmt::Display) -> String {
    format!("sym_{name}")
}

pub fn dim(dim: &Dim) -> String {
    match dim {
        Dim::Static(n) => n.to_string(),
        Dim::Symbolic(name) => sym(name),
    }
}

pub fn bound(bound: &BoundExpr) -> String {
    match bound {
        BoundExpr::Static(n) => n.to_string(),
        BoundExpr::CdivSym { sym: name, tile } => format!("ceildiv({}, {tile})", sym(name)),
    }
}

/// Loop variable holding a Task coordinate: `ti` / `tj` for the grid, `k` for the stream step.
pub fn coord_src(src: CoordSource) -> &'static str {
    match src {
        CoordSource::Grid(0) => "ti",
        CoordSource::Grid(1) => "tj",
        CoordSource::Grid(_) => "ti",
        CoordSource::StreamStep => "k",
    }
}

/// Row-major index of the Event counter that `sync` addresses within the family `ev`.
pub fn event_linear_idx(ev: &EventSpec, sync: &EventSyncSpec) -> String {
    let mut terms: Vec<String> = Vec::new();
    for (dim, entry) in sync.coord_map.iter().enumerate() {
        let coord_expr = match *entry {
            Some((src, 1)) => coord_src(src).to_string(),
            Some((src, div)) => format!("({} // {div})", coord_src(src)),
            None => "0".to_string(),
        };
        if dim == 0 && ev.bounds.len() == 2 {
            let stride = bound(&ev.bounds[1]);
            terms.push(format!("{coord_expr} * {stride}"));
        } else if dim + 1 < ev.bounds.len() {
            let mut prod = Vec::new();
            for b in &ev.bounds[(dim + 1)..] {
                prod.push(bound(b));
            }
            terms.push(format!("{coord_expr} * ({})", prod.join(" * ")));
        } else {
            terms.push(coord_expr);
        }
    }
    if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join(" + ")
    }
}

/// Trigger count of the Event that `sync` addresses: a constant when every dimension is uniform,
/// otherwise a product with a `dim_trigger_with_tail` factor per dimension with a partial last tile.
pub fn event_trigger(ev: &EventSpec, sync: &EventSyncSpec) -> String {
    // Fast path: all dimensions have Uniform trigger counts -> compile-time constant!
    let mut uniform_prod: Option<u64> = Some(1);
    for t in &ev.triggers {
        match *t {
            DimTriggerCount::Uniform(n) => {
                uniform_prod = uniform_prod.and_then(|p| p.checked_mul(n));
            }
            DimTriggerCount::WithTail { .. } => {
                uniform_prod = None;
                break;
            }
        }
    }
    if let Some(total) = uniform_prod {
        return format!("UInt32({total})");
    }

    let mut factors = Vec::with_capacity(ev.triggers.len());
    for (dim, (&trig, entry)) in ev.triggers.iter().zip(&sync.coord_map).enumerate() {
        match trig {
            DimTriggerCount::Uniform(1) => {}
            DimTriggerCount::Uniform(n) => factors.push(format!("UInt32({n})")),
            DimTriggerCount::WithTail { interior, tail } => {
                let coord_expr = match *entry {
                    Some((src, 1)) => coord_src(src).to_string(),
                    Some((src, div)) => format!("({} // {div})", coord_src(src)),
                    None => "0".to_string(),
                };
                let bound_expr = bound(&ev.bounds[dim]);
                factors.push(format!(
                    "dim_trigger_with_tail[UInt32({interior}), UInt32({tail})]({coord_expr}, {bound_expr})"
                ));
            }
        }
    }
    if factors.is_empty() {
        "UInt32(1)".to_string()
    } else {
        factors.join(" * ")
    }
}

/// Number of elements in `buf`.
pub fn num_elems(buf: &BufSpec) -> String {
    if buf.shape.is_empty() {
        return "1".to_string();
    }
    let dims: Vec<String> = buf.shape.iter().map(dim).collect();
    dims.join(" * ")
}

/// Row-major layout of `buf`: fully static when its shape is, otherwise built from runtime coords.
pub fn buf_layout(buf: &BufSpec) -> String {
    let all_static = buf.shape.iter().all(|d| matches!(d, Dim::Static(_)));
    if all_static {
        let dims = buf.shape.iter().map(dim).collect::<Vec<_>>().join(", ");
        format!("row_major[{dims}]()")
    } else {
        let coords = buf
            .shape
            .iter()
            .map(|d| match d {
                Dim::Static(n) => format!("Idx[{n}]"),
                Dim::Symbolic(name) => sym(name),
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!("row_major(Coord({coords}))")
    }
}

/// Emits `program` as a Mojo function of `params`, each a vector of `W` values.
///
/// It computes in f32 and rounds every result to the dtype the IR gives it. One rounding to
/// `f16` or `bf16` after an f32 add or multiply equals doing the op in that dtype, because f32
/// has more than twice their precision.
///
/// The body only calls `round_to`, `relu`, `silu` and `rsqrt`, which each target's runtime
/// provides, so it runs in kernels and on the host alike.
pub fn scalar_fn(
    name: &str,
    params: &[String],
    program: &ScalarProgram,
) -> Result<String, MkgenError> {
    let vec_ty = "SIMD[DType.float32, W]";
    let args = params
        .iter()
        .map(|p| format!("{p}: {vec_ty}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mut out = format!("@always_inline\ndef {name}[W: Int]({args}) -> {vec_ty}:\n");
    for (id, expr) in program.exprs.iter().enumerate() {
        if !matches!(expr.dtype, DType::F16 | DType::BF16 | DType::F32) {
            return Err(MkgenError::Unsupported {
                detail: format!("elementwise math in `{}`", expr.dtype),
            });
        }
        let value = match expr.kind {
            // Already a value of its dtype.
            ScalarKind::Input(i) => {
                out.push_str(&format!("    var v{id} = {}\n", params[i]));
                continue;
            }
            ScalarKind::Const(c) if !c.is_finite() => {
                return Err(MkgenError::Unsupported {
                    detail: format!("the constant {c}"),
                });
            }
            ScalarKind::Const(c) => format!("{vec_ty}({c:e})"),
            ScalarKind::Cast(x) => format!("v{x}"),
            ScalarKind::Relu(x) => format!("relu(v{x})"),
            ScalarKind::Silu(x) => format!("silu(v{x})"),
            ScalarKind::Rsqrt(x) => format!("rsqrt(v{x})"),
            ScalarKind::Add(x, y) => format!("v{x} + v{y}"),
            ScalarKind::Mul(x, y) => format!("v{x} * v{y}"),
        };
        let line = match expr.dtype {
            DType::F32 => format!("    var v{id} = {value}\n"),
            narrow => format!("    var v{id} = round_to[{}]({value})\n", dtype(narrow)),
        };
        out.push_str(&line);
    }
    out.push_str(&format!("    return v{}\n", program.result));
    Ok(out)
}
