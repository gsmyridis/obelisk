//! How plan values are spelled in Mojo. Knows the language, but no hardware.

use common::{BinaryKind, DType, Dim, UnaryKind};
use dialect_mkt::{BoundExpr, DimTriggerCount};

use crate::{
    CodegenErr,
    elementwise::{ElementwiseFn, ElementwiseOp},
    plan::{
        Buffer, ElementAxis, ElementInput, EventFamily, EventRef, IndexRead, TaskCoord,
        TileTransfer,
    },
    source::{SourceWriter, emit},
};

/// Spelling of a dtype, such as `DType.float16`.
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
        DType::MXFP4 | DType::AFFINE4 => {
            unreachable!("a plan stores 4-bit elements as 32-bit words")
        }
    }
}

/// Mojo identifier of a user-named symbolic dimension.
///
/// Prefixed because the name is arbitrary: a bare `k` would be shadowed by the stream loop
/// variable and silently change every index computed from it.
pub fn sym(name: impl std::fmt::Display) -> String {
    format!("sym_{name}")
}

/// Size of a dimension: a number, or the variable that holds it.
pub fn dim(dim: &Dim) -> String {
    match dim {
        Dim::Static(n) => n.to_string(),
        Dim::Symbolic(name) => sym(name),
    }
}

/// Number of tiles along an axis.
pub fn bound(bound: &BoundExpr) -> String {
    match bound {
        BoundExpr::Static(n) => n.to_string(),
        BoundExpr::CeilDiv { sym: name, tile } => format!("ceildiv({}, {tile})", sym(name)),
    }
}

/// The number of Tasks in `grid`.
pub fn num_tasks(grid: &[BoundExpr; 2]) -> String {
    match grid {
        [m, BoundExpr::Static(1)] => bound(m),
        grid => grid.each_ref().map(bound).join(" * "),
    }
}

/// A Task coordinate, in terms of the loop variables that hold them.
fn coord(coord: TaskCoord) -> String {
    match coord {
        TaskCoord::GridRow => "ti".to_string(),
        TaskCoord::GridColumn => "tj".to_string(),
        TaskCoord::StreamStep => "k".to_string(),
        TaskCoord::RowQuotient(n) => format!("(ti // {n})"),
        TaskCoord::RowRemainder(n) => format!("(ti % {n})"),
    }
}

/// `c * s` for `Some((c, s))`.
fn scaled(offset: Option<(TaskCoord, i64)>) -> String {
    match offset {
        Some((c, stride)) => format!("{} * {stride}", coord(c)),
        None => "0".to_string(),
    }
}

/// First row and first column of the tile that `transfer` moves. The variable `index<i>` must hold
/// what index read `i` gave.
pub fn tile_origin(transfer: &TileTransfer) -> [String; 2] {
    let [row, col] = transfer.offsets.map(scaled);
    let row = match (transfer.matrix, transfer.offsets[0]) {
        (None, _) => row,
        (Some(matrix), None) => format!("index{} * {}", matrix.index_read, matrix.rows),
        (Some(matrix), Some(_)) => format!("index{} * {} + {row}", matrix.index_read, matrix.rows),
    };
    [row, col]
}

/// The element that `read` reads.
pub fn index_element(read: &IndexRead) -> String {
    scaled(read.element)
}

/// The element of `buffer` that `input` reads for row `gr` and column `gc` of the result, at
/// position `gs` of the summed axis.
pub fn element(buffer: &Buffer, input: &ElementInput) -> String {
    let mut at = String::new();
    for (axis, size) in input.axes.iter().zip(&buffer.shape) {
        let position = match axis {
            ElementAxis::Row => "gr",
            ElementAxis::Column => "gc",
            ElementAxis::Summed => "gs",
        };
        at = if at.is_empty() {
            position.to_string()
        } else {
            format!("({at}) * {} + {position}", dim(size))
        };
    }
    at
}

/// Coordinate of an Event along one dimension of its grid.
fn event_coord(entry: Option<(TaskCoord, i64)>) -> String {
    match entry {
        Some((c, 1)) => coord(c),
        Some((c, divisor)) => format!("({} // {divisor})", coord(c)),
        None => "0".to_string(),
    }
}

/// Row-major index of the Event `event` within its family.
pub fn event_index(family: &EventFamily, event: &EventRef) -> String {
    let terms: Vec<String> = event
        .coords
        .iter()
        .enumerate()
        .map(|(dim, &entry)| {
            let at = event_coord(entry);
            match &family.bounds[dim + 1..] {
                [] => at,
                [inner] => format!("{at} * {}", bound(inner)),
                inner => {
                    let sizes: Vec<String> = inner.iter().map(bound).collect();
                    format!("{at} * ({})", sizes.join(" * "))
                }
            }
        })
        .collect();
    if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join(" + ")
    }
}

/// Trigger count of the Event `event`: a constant when every dimension is uniform, otherwise a
/// product with a `dim_trigger_count` factor for each dimension with a partial last tile.
pub fn event_trigger(family: &EventFamily, event: &EventRef) -> String {
    let uniform = family
        .triggers
        .iter()
        .try_fold(1u64, |product, t| match *t {
            DimTriggerCount::Uniform(n) => product.checked_mul(n),
            DimTriggerCount::WithTail { .. } => None,
        });
    if let Some(total) = uniform {
        return format!("UInt32({total})");
    }
    let factors: Vec<String> = family
        .triggers
        .iter()
        .zip(&event.coords)
        .zip(&family.bounds)
        .filter_map(|((&trigger, &entry), size)| match trigger {
            DimTriggerCount::Uniform(1) => None,
            DimTriggerCount::Uniform(n) => Some(format!("UInt32({n})")),
            DimTriggerCount::WithTail { interior, tail } => Some(format!(
                "dim_trigger_count[UInt32({interior}), UInt32({tail})]({}, {})",
                event_coord(entry),
                bound(size)
            )),
        })
        .collect();
    factors.join(" * ")
}

/// Number of counters in an Event family.
pub fn num_events(family: &EventFamily) -> String {
    let bounds: Vec<String> = family.bounds.iter().map(bound).collect();
    bounds.join(" * ")
}

/// Number of elements in `buffer`.
pub fn num_elems(buffer: &Buffer) -> String {
    if buffer.shape.is_empty() {
        return "1".to_string();
    }
    let dims: Vec<String> = buffer.shape.iter().map(dim).collect();
    dims.join(" * ")
}

/// Rows and columns of `buffer` as the matrix that [`TileTransfer`] describes, with `None` for a
/// number of rows that is not known at compile time.
pub fn static_matrix(buffer: &Buffer) -> [Option<i64>; 2] {
    let (cols, leading) = buffer
        .shape
        .split_last()
        .expect("no buffer of a plan has rank 0");
    let size = |dim: &Dim| match dim {
        Dim::Static(n) => Some(*n),
        Dim::Symbolic(_) => None,
    };
    [leading.iter().map(size).product(), size(cols)]
}

/// As [`static_matrix`], as expressions.
pub fn matrix_dims(buffer: &Buffer) -> [String; 2] {
    let (cols, leading) = buffer
        .shape
        .split_last()
        .expect("no buffer of a plan has rank 0");
    let rows = static_matrix(buffer)[0].map(|rows| rows.to_string());
    let rows = rows.unwrap_or_else(|| leading.iter().map(dim).collect::<Vec<_>>().join(" * "));
    [rows, dim(cols)]
}

/// Row-major layout of `buffer` as a matrix: fully static when its shape is, otherwise built from
/// runtime coordinates.
pub fn matrix_layout(buffer: &Buffer) -> String {
    let sizes = static_matrix(buffer);
    let is_static = sizes.iter().all(Option::is_some);
    let dims: Vec<String> = sizes
        .into_iter()
        .zip(matrix_dims(buffer))
        .map(|(size, text)| match size {
            Some(n) if !is_static => format!("Idx[{n}]"),
            _ => text,
        })
        .collect();
    let dims = dims.join(", ");
    if is_static {
        format!("row_major[{dims}]()")
    } else {
        format!("row_major(Coord({dims}))")
    }
}

/// Emits `f` as a Mojo function of `params`, each a vector of `W` values.
///
/// It computes in f32 and rounds every result to the dtype the IR gives it. One rounding to
/// `f16` or `bf16` after an f32 add or multiply equals doing the op in that dtype, because f32
/// has more than twice their precision.
///
/// The body only calls `round_to`, `relu`, `silu` and `rsqrt`, which each target's runtime
/// provides, and `min` and `max` of Mojo, so it runs in kernels and on the host alike.
pub fn emit_elementwise_fn(
    w: &mut SourceWriter,
    name: &str,
    params: &[String],
    f: &ElementwiseFn,
) -> Result<(), CodegenErr> {
    const VECTOR: &str = "SIMD[DType.float32, W]";
    let args: Vec<String> = params.iter().map(|p| format!("{p}: {VECTOR}")).collect();
    emit!(
        w,
        r#"
        @always_inline
        def {name}[W: Int]({args}) -> {VECTOR}:
        "#,
        args = args.join(", ")
    );
    let mut body = Vec::with_capacity(f.ops.len());
    for typed in &f.ops {
        if !matches!(typed.dtype, DType::F16 | DType::BF16 | DType::F32) {
            return Err(CodegenErr::unsupported(format!(
                "elementwise math in `{}`",
                typed.dtype
            )));
        }
        let value = match typed.op {
            ElementwiseOp::Input(i) => params[i].clone(),
            ElementwiseOp::Const(c) if !c.is_finite() => {
                return Err(CodegenErr::unsupported(format!("the constant {c}")));
            }
            ElementwiseOp::Const(c) => format!("{VECTOR}({c:e})"),
            ElementwiseOp::Cast(x) => format!("v{x}"),
            // No model for these targets needs it yet.
            ElementwiseOp::Unary(UnaryKind::Sigmoid, _) => {
                return Err(CodegenErr::unsupported("`sigmoid` in Mojo"));
            }
            // `runtime` has a function with the name of each other one.
            ElementwiseOp::Unary(kind, x) => format!("{}(v{x})", kind.name()),
            ElementwiseOp::Binary(BinaryKind::Add, x, y) => format!("v{x} + v{y}"),
            ElementwiseOp::Binary(BinaryKind::Mul, x, y) => format!("v{x} * v{y}"),
            ElementwiseOp::Binary(kind @ (BinaryKind::Min | BinaryKind::Max), x, y) => {
                format!("{}(v{x}, v{y})", kind.name())
            }
        };
        // An input already is a value of its dtype.
        let is_rounded = typed.dtype == DType::F32 || matches!(typed.op, ElementwiseOp::Input(_));
        body.push(if is_rounded {
            value
        } else {
            format!("round_to[{}]({value})", dtype(typed.dtype))
        });
    }
    w.indented(|w| {
        for (id, value) in body.iter().enumerate() {
            emit!(w, "var v{id} = {value}");
        }
        emit!(w, "return v{}", f.result);
    });
    Ok(())
}

/// Joins `items` as trailing parameters or arguments: `, a, b`, or nothing.
pub fn trailing(items: impl IntoIterator<Item = String>) -> String {
    items.into_iter().map(|item| format!(", {item}")).collect()
}

/// The trailing parameters that declare symbolic sizes.
pub fn sym_params(syms: &[String]) -> String {
    trailing(syms.iter().map(|s| format!("{}: Int", sym(s))))
}

/// The trailing arguments that pass symbolic sizes on.
pub fn sym_args(syms: &[String]) -> String {
    trailing(syms.iter().map(sym))
}
