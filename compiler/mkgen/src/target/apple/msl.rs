//! Spells sizes, places in buffers and elementwise math in the Metal Shading Language.

use common::{BinaryKind, DType, Dim, UnaryKind};
use dialect_mkf::access::AccessEntry;

use super::{
    kernel::Operand,
    plan::{Layout, MetalBuffer},
};
use crate::{
    CodegenErr,
    elementwise::{ElementwiseFn, ElementwiseOp},
    source::{SourceWriter, emit},
};

/// The name of `dtype`.
pub fn dtype(dtype: DType) -> Result<&'static str, CodegenErr> {
    Ok(match dtype {
        DType::BF16 => "bfloat",
        DType::F16 => "half",
        DType::F32 => "float",
        DType::SI32 => "int",
        DType::UI32 | DType::MXFP4 | DType::AFFINE4 => "uint",
        _ => {
            return Err(CodegenErr::unsupported(format!(
                "elements of type `{dtype}` on an Apple GPU"
            )));
        }
    })
}

/// The size of a dimension: a number, or the constant that the engine defines for a symbol.
pub fn dim(dim: &Dim) -> String {
    match dim {
        Dim::Static(size) => format!("{size}u"),
        Dim::Symbolic(name) => format!("DIM_{name}"),
    }
}

/// `ceil(size / tile)`.
pub fn num_tiles(size: &Dim, tile: i64) -> String {
    match size {
        Dim::Static(size) => format!("{}u", (*size as u64).div_ceil(tile as u64)),
        size if tile == 1 => dim(size),
        size => format!("(({} + {}u) / {tile}u)", dim(size), tile - 1),
    }
}

/// The product of `factors`, without those that are 1.
pub fn product(factors: impl IntoIterator<Item = String>) -> String {
    let factors: Vec<String> = factors.into_iter().filter(|f| f != "1u").collect();
    if factors.is_empty() {
        "1u".to_string()
    } else {
        factors.join(" * ")
    }
}

/// Writes `header {`, the body one level deeper, and `}`.
pub fn braces(w: &mut SourceWriter, header: &str, body: impl FnOnce(&mut SourceWriter)) {
    w.block(&format!("{header} {{"), body);
    w.append("}");
}

/// The index of the element of operand `at` that its map reads at `d0, d1, ...`. The dimension that
/// `skipped` indexes counts as 0, for an operand whose elements along that axis are read together.
pub fn index(
    operands: &[Operand],
    at: &Operand,
    buffers: &[MetalBuffer],
    skipped: Option<AccessEntry>,
) -> Result<String, CodegenErr> {
    let order = match &buffers[at.buffer].layout {
        Layout::Strided(order) if order.len() == at.shape.len() => order.clone(),
        // Only what is stored in the order of the graph is reshaped.
        Layout::Strided(_) => (0..at.shape.len()).collect(),
        Layout::PackedRows => {
            return Err(CodegenErr::unsupported(
                "single elements of a 4-bit weight, which only sums can read",
            ));
        }
    };
    let mut index = String::new();
    for dimension in order {
        let entry = at.map.entries()[dimension];
        let position = match entry {
            _ if skipped == Some(entry) => "0u".to_string(),
            AccessEntry::Axis(axis) => axis.to_string(),
            AccessEntry::PinnedZero => "0u".to_string(),
            AccessEntry::Gathered { operand } => gathered_position(operands, operand, buffers)?,
        };
        let size = dim(&at.shape[dimension]);
        index = match (&index[..], &position[..]) {
            ("", _) => position,
            ("0u", _) => position,
            (outer, "0u") => format!("({outer}) * {size}"),
            (outer, _) => format!("({outer}) * {size} + {position}"),
        };
    }
    Ok(if index.is_empty() {
        "0u".to_string()
    } else {
        index
    })
}

/// The position that a gathered entry reads from operand `operand`.
pub fn gathered_position(
    operands: &[Operand],
    operand: usize,
    buffers: &[MetalBuffer],
) -> Result<String, CodegenErr> {
    let place = index(operands, &operands[operand], buffers, None)?;
    Ok(format!("uint(in{operand}[{place}])"))
}

/// Whether `f` returns its only input unchanged.
pub fn is_identity(f: &ElementwiseFn) -> bool {
    f.ops.iter().enumerate().all(|(id, op)| match op.op {
        ElementwiseOp::Input(_) => id == 0,
        // Every other type loses something.
        ElementwiseOp::Cast(_) => op.dtype == DType::F32,
        _ => false,
    })
}

/// The inputs that `f` reads, in ascending order.
pub fn inputs(f: &ElementwiseFn) -> Vec<usize> {
    let mut inputs: Vec<usize> = f
        .ops
        .iter()
        .filter_map(|op| match op.op {
            ElementwiseOp::Input(i) => Some(i),
            _ => None,
        })
        .collect();
    inputs.sort_unstable();
    inputs.dedup();
    inputs
}

/// Writes `f` as a function `name` of a value or vector for each of its [`inputs`].
///
/// All math is done in `f32`, and what has another type is rounded to it after each op. That is the
/// same as computing in `bf16` or `f16`, since the exact result of one op on such numbers rounds
/// the same way through `f32`, which has more than twice their precision.
pub fn emit_function(
    w: &mut SourceWriter,
    name: &str,
    f: &ElementwiseFn,
) -> Result<(), CodegenErr> {
    let params: Vec<String> = inputs(f).iter().map(|i| format!("V x{i}")).collect();
    let mut lines = Vec::with_capacity(f.ops.len());
    for typed in &f.ops {
        let value = match typed.op {
            ElementwiseOp::Input(i) => format!("x{i}"),
            ElementwiseOp::Const(c) if !c.is_finite() => {
                return Err(CodegenErr::unsupported(format!("the constant {c}")));
            }
            ElementwiseOp::Const(c) => format!("V({:e}f)", c as f32),
            ElementwiseOp::Cast(x) => format!("v{x}"),
            ElementwiseOp::Unary(UnaryKind::Relu, x) => format!("relu(v{x})"),
            ElementwiseOp::Unary(UnaryKind::Silu, x) => format!("silu(v{x})"),
            ElementwiseOp::Unary(UnaryKind::Sigmoid, x) => format!("sigmoid(v{x})"),
            ElementwiseOp::Unary(UnaryKind::Rsqrt, x) => format!("rsqrt(v{x})"),
            ElementwiseOp::Binary(BinaryKind::Add, x, y) => format!("v{x} + v{y}"),
            ElementwiseOp::Binary(BinaryKind::Mul, x, y) => format!("v{x} * v{y}"),
            ElementwiseOp::Binary(BinaryKind::Min, x, y) => format!("min(v{x}, v{y})"),
            ElementwiseOp::Binary(BinaryKind::Max, x, y) => format!("max(v{x}, v{y})"),
        };
        let is_exact = typed.dtype == DType::F32 || matches!(typed.op, ElementwiseOp::Input(_));
        lines.push(if is_exact {
            value
        } else {
            format!("round_to<{}>({value})", dtype(typed.dtype)?)
        });
    }
    emit!(w, "template <typename V>");
    let header = format!("static inline V {name}({})", params.join(", "));
    braces(w, &header, |w| {
        for (id, line) in lines.iter().enumerate() {
            emit!(w, "const V v{id} = {line};");
        }
        emit!(w, "return v{};", f.result);
    });
    w.blank();
    Ok(())
}
