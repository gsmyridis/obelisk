use common::{DType, Dim};
use dialect_mkt::{BoundExpr, DimTrigger};

use crate::plan::{BufSpec, CoordSource, EventSpec, EventSyncSpec};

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
            DimTrigger::Uniform(n) => {
                uniform_prod = uniform_prod.and_then(|p| p.checked_mul(n));
            }
            DimTrigger::WithTail { .. } => {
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
            DimTrigger::Uniform(1) => {}
            DimTrigger::Uniform(n) => factors.push(format!("UInt32({n})")),
            DimTrigger::WithTail { interior, tail } => {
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
