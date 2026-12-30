//! Reads a fused `mkf.kernel` as sums over one axis and the math around them.
//!
//! The kernel of a SwiGLU's first half,
//!
//! ```text
//! mkf.kernel (x, up, gate) [[d0, d2], [d2, d1], [d2, d1]] -> [[d0, d1]] {
//!     inv_rms = rsqrt(reduce<add>(x * x) reduce {d2} / K + eps)
//!     yield silu(contract(x, gate) reduce {d2} * inv_rms) * (contract(x, up) reduce {d2} * inv_rms)
//! }
//! ```
//!
//! becomes three [`Sum`]s over `d2`, one of which does not depend on `d1`, and a function of their
//! results: the [`Store`] of its only output. Which loops compute that is up to
//! [`schedule`](super::schedule).

use std::collections::HashSet;

use common::{Combiner, DType, Dim, TypeExt};
use dialect_mkf::{
    access::{AccessEntry, AccessMap, field_axes},
    axis::{AxisId, AxisSet},
    interfaces::ReduceOpInterface,
    ops::{
        constant::ConstOp,
        contract::ContractOp,
        elementwise::CastOp,
        kernel::{KernelOp, YieldOp},
        reduce::ReduceOp,
    },
    types::FieldType,
};
use dialect_mkg::types::TensorType;
use pliron::{
    context::{Context, Ptr},
    op::Op,
    operation::Operation,
    value::Value,
};

use super::{groups::GroupedAxis, msl, plan::BufferId};
use crate::{
    CodegenErr,
    elementwise::{ElementwiseFn, ElementwiseOp, ElementwiseScope, TypedOp},
};

/// The math of a kernel.
#[derive(Clone)]
pub struct KernelMath {
    /// The size of each axis.
    pub axes: Vec<Dim>,
    /// The operands. Input `i` of every function here is operand `i`.
    pub operands: Vec<Operand>,
    /// The axis that all sums run over, if there are any.
    pub sum_axis: Option<AxisId>,
    pub sums: Vec<Sum>,
    pub stores: Vec<Store>,
    /// The axis of sorted pairs, if `groups` rewrote the kernel to one over these.
    pub grouped: Option<GroupedAxis>,
}

/// A tensor and how the kernel reads or writes it.
#[derive(Clone)]
pub struct Operand {
    pub buffer: BufferId,
    pub dtype: DType,
    /// The shape that the kernel sees, which a reshape makes another one than that of the buffer.
    pub shape: Vec<Dim>,
    pub map: AccessMap,
    /// What an element of it depends on: the axes of `map`, and of the operands that positions are
    /// read from.
    pub axes: AxisSet,
}

/// A reduction over [`KernelMath::sum_axis`]. It accumulates in `f32`.
#[derive(Clone)]
pub struct Sum {
    pub term: Term,
    /// What the result depends on.
    pub axes: AxisSet,
}

/// What a [`Sum`] adds up.
#[derive(Clone)]
pub enum Term {
    /// The elements that the function computes.
    Of(ElementwiseFn),
    /// The products of what the two compute.
    Product(ElementwiseFn, ElementwiseFn),
}

impl Term {
    pub fn functions(&self) -> impl Iterator<Item = &ElementwiseFn> {
        let (first, second) = match self {
            Self::Of(f) => (f, None),
            Self::Product(lhs, rhs) => (lhs, Some(rhs)),
        };
        std::iter::once(first).chain(second)
    }
}

/// A result of the kernel.
#[derive(Clone)]
pub struct Store {
    pub to: Operand,
    /// Its value. Input `i` is operand `i`, and input `operands.len() + s` is the result of sum
    /// `s`.
    pub value: ElementwiseFn,
}

impl KernelMath {
    /// Reads `kernel`. `buffer` says where a tensor is.
    pub fn read(
        ctx: &Context,
        kernel: KernelOp,
        buffer: impl Fn(Value) -> BufferId,
    ) -> Result<Self, CodegenErr> {
        let malformed = || CodegenErr::unsupported("malformed mkf.kernel");
        let axes = kernel.axis_dims(ctx).ok_or_else(malformed)?;
        let block = kernel.get_body_block(ctx);
        let op = kernel.get_operation();
        let operands = {
            let maps = kernel.in_maps(ctx);
            let fields = block.deref(ctx);
            op.deref(ctx)
                .operands()
                .zip(fields.arguments())
                .enumerate()
                .map(|(i, (tensor, field))| {
                    let field = FieldType::of_value(ctx, field).map_err(|_| malformed())?;
                    Ok(Operand {
                        buffer: buffer(tensor),
                        dtype: field.dtype(),
                        shape: shape_of(ctx, tensor)?,
                        map: maps[i].clone(),
                        axes: field_axes(&maps, i),
                    })
                })
                .collect::<Result<Vec<_>, CodegenErr>>()?
        };

        let mut reader = Reader {
            ctx,
            sum_axis: None,
            sums: Vec::new(),
            streamed: ElementwiseScope::default(),
            results: ElementwiseScope::default(),
        };
        reader.sum_axis = reader.find_sum_axis(kernel)?;
        for (i, field) in block.deref(ctx).arguments().enumerate() {
            let input = ElementwiseOp::Input(i);
            reader.streamed.define(field, input, operands[i].dtype);
            let is_summed = reader
                .sum_axis
                .is_some_and(|k| operands[i].axes.contains(k));
            if !is_summed {
                reader.results.define(field, input, operands[i].dtype);
            }
        }
        for op in kernel.body_ops(ctx) {
            reader.read_op(op, operands.len())?;
        }

        let yielded = kernel.yield_op(ctx).ok_or_else(malformed)?.get_operation();
        let maps = kernel.out_maps(ctx);
        let stores = op
            .deref(ctx)
            .results()
            .zip(yielded.deref(ctx).operands())
            .zip(maps.iter())
            .map(|((tensor, value), map)| {
                let function = reader.results.function(value).ok_or_else(|| {
                    CodegenErr::unsupported("a kernel result that is not a function of its sums")
                })?;
                Ok(Store {
                    to: Operand {
                        buffer: buffer(tensor),
                        dtype: function.result_dtype(),
                        shape: shape_of(ctx, tensor)?,
                        map: map.clone(),
                        axes: map.axis_set(),
                    },
                    value: function,
                })
            })
            .collect::<Result<Vec<_>, CodegenErr>>()?;
        Ok(Self {
            axes,
            operands,
            sum_axis: reader.sum_axis,
            sums: reader.sums,
            stores,
            grouped: None,
        })
    }

    /// The size of `axis`.
    pub fn size(&self, axis: AxisId) -> &Dim {
        &self.axes[axis.index()]
    }

    /// Whether the elements of operand `i` are summed over.
    pub fn is_streamed(&self, i: usize) -> bool {
        self.sum_axis
            .is_some_and(|axis| self.operands[i].axes.contains(axis))
    }
}

// =======================================================================
// Splitting
// =======================================================================

impl KernelMath {
    /// Splits off what the sums compute without the weights, whose outputs lie along `column`: factors of
    /// products such as `x * gain`, and sums such as the one of an RMS. The kernels that come first write
    /// them to buffers that `scratch` makes, and the last one, which is returned separately, reads them.
    ///
    /// Every task of a kernel would compute these again. That is free while the task waits for its
    /// weights, and not if arithmetic is the limit.
    pub fn split_factors(
        &self,
        column: AxisId,
        mut scratch: impl FnMut(DType, Vec<Dim>) -> BufferId,
    ) -> Result<(Vec<Self>, Self), CodegenErr> {
        let mut rest = self.clone();
        let mut first = Vec::new();
        let mut target = |dtype, axes: AxisSet| -> Result<Operand, CodegenErr> {
            // The summed axis goes last, so that sums read contiguous elements.
            let is_summed = |axis: &AxisId| Some(*axis) == self.sum_axis;
            let mut order: Vec<AxisId> = axes.iter().collect();
            order.sort_by_key(is_summed);
            let shape: Vec<Dim> = order.iter().map(|&axis| self.size(axis).clone()).collect();
            let entries = order.into_iter().map(AccessEntry::Axis).collect();
            Ok(Operand {
                buffer: scratch(dtype, shape.clone()),
                dtype,
                shape,
                map: AccessMap::new(entries)
                    .map_err(|_| CodegenErr::unsupported("a repeated axis"))?,
                axes,
            })
        };
        let kernel = |sum_axis, sums, to, value| {
            let (axes, operands) = (self.axes.clone(), self.operands.clone());
            let stores = vec![Store { to, value }];
            Self {
                axes,
                operands,
                sum_axis,
                sums,
                stores,
                grouped: None,
            }
            .without_unused()
        };

        let mut factors: Vec<(ElementwiseFn, usize)> = Vec::new();
        for sum in &mut rest.sums {
            let Term::Product(factor, _) = &mut sum.term else {
                continue;
            };
            if msl::is_identity(factor) {
                continue;
            }
            let known = factors.iter().find(|(f, _)| f == factor).map(|&(_, i)| i);
            let i = match known {
                Some(i) => i,
                None => {
                    let inputs = msl::inputs(factor);
                    let axes = inputs
                        .iter()
                        .fold(AxisSet::EMPTY, |axes, &i| axes.union(self.operands[i].axes));
                    let to = target(factor.result_dtype(), axes)?;
                    first.push(kernel(None, Vec::new(), to.clone(), factor.clone()));
                    // Numbers of sums come after those of operands, so this one is only final below.
                    let i = self.operands.len() + self.sums.len() + factors.len();
                    factors.push((factor.clone(), i));
                    rest.operands.push(to);
                    i
                }
            };
            *factor = identity(i, factor.result_dtype());
        }
        for (s, sum) in self.sums.iter().enumerate() {
            if sum.axes.contains(column) {
                continue;
            }
            let to = target(DType::F32, sum.axes)?;
            let result = identity(self.operands.len(), DType::F32);
            first.push(kernel(self.sum_axis, vec![sum.clone()], to.clone(), result));
            let i = rest.operands.len() + self.sums.len();
            rest.operands.push(to);
            for store in &mut rest.stores {
                store.value = store.value.with_inputs(|input| {
                    if input == self.operands.len() + s {
                        i
                    } else {
                        input
                    }
                });
            }
        }
        // So far, inputs have the numbers operands, sums, new operands.
        let (operands, sums) = (self.operands.len(), self.sums.len());
        let new = rest.operands.len() - operands;
        let position = |input: usize| {
            if input < operands {
                input
            } else if input < operands + sums {
                input + new
            } else {
                input - sums
            }
        };
        rest.renumber(position);
        Ok((first, rest.without_unused()))
    }

    /// Adds operands that nothing uses yet.
    pub fn add_operands(&mut self, added: impl IntoIterator<Item = Operand>) {
        let first = self.operands.len();
        self.operands.extend(added);
        let count = self.operands.len() - first;
        self.renumber(|input| if input < first { input } else { input + count });
    }

    /// Replaces the number of each input of all functions.
    fn renumber(&mut self, position: impl Fn(usize) -> usize) {
        for sum in &mut self.sums {
            match &mut sum.term {
                Term::Of(f) => *f = f.with_inputs(&position),
                Term::Product(lhs, rhs) => {
                    *lhs = lhs.with_inputs(&position);
                    *rhs = rhs.with_inputs(&position);
                }
            }
        }
        for store in &mut self.stores {
            store.value = store.value.with_inputs(&position);
        }
    }

    /// The same kernel without sums and operands that no result depends on.
    pub fn without_unused(mut self) -> Self {
        let num_operands = self.operands.len();
        let used_by = |fs: &mut dyn Iterator<Item = &ElementwiseFn>| -> HashSet<usize> {
            fs.flat_map(msl::inputs).collect()
        };
        let mut used = used_by(&mut self.stores.iter().map(|store| &store.value));
        let sums: Vec<usize> = (0..self.sums.len())
            .filter(|s| used.contains(&(num_operands + s)))
            .collect();
        used.extend(used_by(
            &mut sums.iter().flat_map(|&s| self.sums[s].term.functions()),
        ));
        for (i, operand) in self.operands.iter().enumerate() {
            if used.contains(&i) {
                used.extend(operand.map.index_operands());
            }
        }
        for store in &self.stores {
            used.extend(store.to.map.index_operands());
        }
        let operands: Vec<usize> = (0..num_operands).filter(|i| used.contains(i)).collect();
        let kept = |list: &[usize], i| list.iter().position(|&j| j == i);
        self.sums = sums.iter().map(|&s| self.sums[s].clone()).collect();
        self.renumber(|input| match input.checked_sub(num_operands) {
            None => kept(&operands, input).unwrap_or(0),
            Some(s) => operands.len() + kept(&sums, s).unwrap_or(0),
        });
        let with_map = |operand: &Operand| Operand {
            map: operand
                .map
                .with_index_operands(|i| kept(&operands, i).expect("the operand is used")),
            ..operand.clone()
        };
        self.operands = operands
            .iter()
            .map(|&i| with_map(&self.operands[i]))
            .collect();
        for store in &mut self.stores {
            store.to = with_map(&store.to);
        }
        if let Some(grouped) = &mut self.grouped {
            grouped.matrices = kept(&operands, grouped.matrices).expect("weights are used");
        }
        self
    }
}

fn shape_of(ctx: &Context, tensor: Value) -> Result<Vec<Dim>, CodegenErr> {
    let ty = TensorType::of_value(ctx, tensor)
        .map_err(|_| CodegenErr::unsupported("a kernel operand that is not a tensor"))?;
    Ok(ty.shape().to_vec())
}

/// The function that returns input `i`.
fn identity(i: usize, dtype: DType) -> ElementwiseFn {
    let input = TypedOp {
        op: ElementwiseOp::Input(i),
        dtype,
    };
    ElementwiseFn {
        ops: vec![input],
        result: 0,
    }
}

/// The state while the ops of a kernel are read in order.
///
/// An op may belong to the terms of a sum, to what is computed from the sums, or to both, such as a
/// constant. So it is added to every scope that knows its operands, and only what a sum or a result
/// uses is emitted.
struct Reader<'a> {
    ctx: &'a Context,
    sum_axis: Option<AxisId>,
    sums: Vec<Sum>,
    /// Values before the sums.
    streamed: ElementwiseScope,
    /// Values that do not vary along the summed axis.
    results: ElementwiseScope,
}

impl Reader<'_> {
    /// The only axis that the kernel reduces over.
    fn find_sum_axis(&self, kernel: KernelOp) -> Result<Option<AxisId>, CodegenErr> {
        let mut reduced = AxisSet::EMPTY;
        for op in kernel.body_ops(self.ctx) {
            let axes = if let Some(op) = Operation::get_op::<ContractOp>(op, self.ctx) {
                op.reduced_axes(self.ctx)
            } else if let Some(op) = Operation::get_op::<ReduceOp>(op, self.ctx) {
                op.reduced_axes(self.ctx)
            } else {
                None
            };
            reduced = reduced.union(axes.unwrap_or(AxisSet::EMPTY));
        }
        if reduced.len() > 1 {
            return Err(CodegenErr::unsupported(format!(
                "a kernel that sums over several axes, {reduced}"
            )));
        }
        Ok(reduced.iter().next())
    }

    fn read_op(&mut self, op: Ptr<Operation>, num_operands: usize) -> Result<(), CodegenErr> {
        let ctx = self.ctx;
        if Operation::is_op::<YieldOp>(op, ctx) {
            return Ok(());
        }
        let opid = Operation::get_opid(op, ctx);
        let cannot_read = || CodegenErr::unsupported(format!("`{opid}` in this place of a kernel"));
        let result = op.deref(ctx).get_result(0);
        let field = *FieldType::of_value(ctx, result).map_err(|_| cannot_read())?;

        let term = if let Some(contract) = Operation::get_op::<ContractOp>(op, ctx) {
            let factor = |value| self.streamed.function(value).ok_or_else(cannot_read);
            Some(Term::Product(
                factor(contract.get_operand_lhs(ctx))?,
                factor(contract.get_operand_rhs(ctx))?,
            ))
        } else if let Some(reduce) = Operation::get_op::<ReduceOp>(op, ctx) {
            match reduce.combiner(ctx) {
                Combiner::Add => {}
            }
            let input = self.streamed.function(reduce.get_operand_input(ctx));
            Some(Term::Of(input.ok_or_else(cannot_read)?))
        } else {
            None
        };
        if let Some(term) = term {
            let input = ElementwiseOp::Input(num_operands + self.sums.len());
            self.results.define(result, input, field.dtype());
            self.sums.push(Sum {
                term,
                axes: field.axes(),
            });
            return Ok(());
        }

        let mut is_known = false;
        for scope in [&mut self.streamed, &mut self.results] {
            let math = if let Some(constant) = Operation::get_op::<ConstOp>(op, ctx) {
                Some(ElementwiseOp::Const(constant.value(ctx)))
            } else if Operation::is_op::<CastOp>(op, ctx) {
                scope
                    .get(op.deref(ctx).get_operand(0))
                    .map(ElementwiseOp::Cast)
            } else {
                scope.apply(ctx, op)
            };
            if let Some(math) = math {
                scope.define(result, math, field.dtype());
                is_known = true;
            }
        }
        if is_known { Ok(()) } else { Err(cannot_read()) }
    }
}
