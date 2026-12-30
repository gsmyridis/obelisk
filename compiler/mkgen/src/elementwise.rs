//! Elementwise math as a function of one element.
//!
//! A tile op such as `mkt.tile_mul` works on a whole tile, but emitted code computes one element
//! at a time. [`ElementwiseFn`] is that per-element function, and [`ElementwiseScope`] builds it
//! while a reader walks the SSA ops of a role or a kernel:
//!
//! ```text
//! sum    = mkt.for ...              op 0: Input(0)  f32
//! narrow = mkt.tile_cast (sum)      op 1: Cast(0)   f16
//! act    = mkt.tile_relu (narrow)   op 2: Relu of 1 f16   <- result
//! ```

use std::collections::HashMap;

use common::{BinaryKind, DType, ElementwiseKind, UnaryKind, elementwise_kind};
use pliron::{
    context::{Context, Ptr},
    operation::Operation,
    value::Value,
};

/// Index of an op within its [`ElementwiseFn`].
pub type OpId = usize;

/// One elementwise op, applied to a single element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ElementwiseOp {
    /// Parameter `i` of the function.
    Input(usize),
    Const(f64),
    /// Rounds to the result's own dtype.
    Cast(OpId),
    Unary(UnaryKind, OpId),
    Binary(BinaryKind, OpId, OpId),
}

impl ElementwiseOp {
    /// The same op with every operand `x` replaced by `f(x)`.
    fn map_operands(self, mut f: impl FnMut(OpId) -> OpId) -> Self {
        match self {
            Self::Input(_) | Self::Const(_) => self,
            Self::Cast(x) => Self::Cast(f(x)),
            Self::Unary(kind, x) => Self::Unary(kind, f(x)),
            Self::Binary(kind, x, y) => Self::Binary(kind, f(x), f(y)),
        }
    }
}

/// An [`ElementwiseOp`] and the dtype its result is rounded to, so a chain of `bf16` ops rounds
/// after each one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TypedOp {
    pub op: ElementwiseOp,
    pub dtype: DType,
}

/// Elementwise tile math as a function of one element: `result = f(input_0, input_1, ...)`.
///
/// Broadcasts disappear here: a value per row is an input that does not change along the row, and a
/// value per column one that does not change along the column.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementwiseFn {
    /// Topologically ordered: an op only refers to earlier ones.
    pub ops: Vec<TypedOp>,
    pub result: OpId,
}

impl ElementwiseFn {
    /// The same function with input `position(i)` for each input `i`.
    pub fn with_inputs(&self, position: impl Fn(usize) -> usize) -> Self {
        let mut f = self.clone();
        for op in &mut f.ops {
            if let ElementwiseOp::Input(i) = &mut op.op {
                *i = position(*i);
            }
        }
        f
    }

    pub fn result_dtype(&self) -> DType {
        self.ops[self.result].dtype
    }

    /// One more than the largest input that it reads, or 0 if it reads none.
    pub fn num_inputs(&self) -> usize {
        let inputs = self.ops.iter().filter_map(|op| match op.op {
            ElementwiseOp::Input(i) => Some(i + 1),
            _ => None,
        });
        inputs.max().unwrap_or(0)
    }
}

/// The elementwise ops of one scope, keyed by the SSA value each one defines.
#[derive(Default)]
pub struct ElementwiseScope {
    ops: Vec<TypedOp>,
    ids: HashMap<Value, OpId>,
}

impl ElementwiseScope {
    pub fn define(&mut self, value: Value, op: ElementwiseOp, dtype: DType) {
        self.ids.insert(value, self.ops.len());
        self.ops.push(TypedOp { op, dtype });
    }

    /// Makes `value` another name for `of`. Returns `None` if `of` is unknown.
    pub fn alias(&mut self, value: Value, of: Value) -> Option<()> {
        let id = self.get(of)?;
        self.ids.insert(value, id);
        Some(())
    }

    pub fn get(&self, value: Value) -> Option<OpId> {
        self.ids.get(&value).copied()
    }

    /// The [`ElementwiseKind`] of `op`, applied to what its operands stand for here. Returns `None`
    /// if `op` has no kind or an operand is unknown.
    pub fn apply(&self, ctx: &Context, op: Ptr<Operation>) -> Option<ElementwiseOp> {
        let arg = |i| self.get(op.deref(ctx).get_operand(i));
        Some(match elementwise_kind(ctx, op)? {
            ElementwiseKind::Unary(kind) => ElementwiseOp::Unary(kind, arg(0)?),
            ElementwiseKind::Binary(kind) => ElementwiseOp::Binary(kind, arg(0)?, arg(1)?),
        })
    }

    /// The function computing `value`, without the ops it does not depend on.
    pub fn function(&self, value: Value) -> Option<ElementwiseFn> {
        let root = self.get(value)?;
        let mut live = vec![false; root + 1];
        live[root] = true;
        // Operands come before their users, so one backwards sweep finds every live op.
        for id in (0..=root).rev() {
            if live[id] {
                self.ops[id].op.map_operands(|x| {
                    live[x] = true;
                    x
                });
            }
        }
        let mut new_ids = vec![OpId::MAX; root + 1];
        let mut ops = Vec::new();
        for id in (0..=root).filter(|&id| live[id]) {
            let TypedOp { op, dtype } = self.ops[id];
            new_ids[id] = ops.len();
            ops.push(TypedOp {
                op: op.map_operands(|x| new_ids[x]),
                dtype,
            });
        }
        Some(ElementwiseFn {
            result: ops.len() - 1,
            ops,
        })
    }
}
