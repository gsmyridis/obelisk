//! `mkf.kernel`, the container that fusion fills, and its terminator `mkf.yield`.

use std::{cell::Ref, fmt};

use common::{Device, Dim, TypeExt, impl_no_side_effects};
use dialect_mkg::{interfaces::SingleDeviceInterface, types::TensorType};
use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::{
        IsTerminatorInterface, IsolatedFromAboveInterface, NResultsInterface, OneRegionInterface,
        SingleBlockRegionInterface,
    },
    common_traits::Verify,
    context::{Context, Ptr},
    derive::pliron_op,
    ident, input_err_noloc, input_error_noloc,
    op::{Op, op_impls},
    operation::Operation,
    result::Result,
    r#type::TypeHandle,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    access::{AccessMap, field_axes},
    attributes::AccessesAttr,
    axis::AxisId,
    interfaces::ElementwiseOpInterface,
    types::FieldType,
};

mod verify;

#[cfg(test)]
mod tests;

// =======================================================================
// Errors
// =======================================================================

/// The two sides of a kernel's boundary, where tensors turn into fields and back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// Tensors the kernel reads, through `in_accesses`.
    Operand,
    /// Tensors the kernel writes, through `out_accesses`.
    Result,
}

impl fmt::Display for Boundary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Operand => "operand",
            Self::Result => "result",
        })
    }
}

/// Errors from building or verifying an `mkf.kernel` or `mkf.yield`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum KernelErr {
    #[error("mkf.kernel is missing the access maps of its {side}s")]
    MissingAccesses { side: Boundary },
    #[error("mkf.kernel {side} {index} is not an mkg.tensor")]
    NotATensor { side: Boundary, index: usize },
    #[error("mkf.kernel has {accesses} access maps for {tensors} {side}s")]
    AccessCountMismatch {
        side: Boundary,
        accesses: usize,
        tensors: usize,
    },
    #[error(
        "access map of mkf.kernel {side} {index} has {access_rank} entries for a tensor of rank {tensor_rank}"
    )]
    AccessRankMismatch {
        side: Boundary,
        index: usize,
        access_rank: usize,
        tensor_rank: usize,
    },
    #[error(
        "mkf.kernel {side} {index} has size {got} along {axis}, but {axis} has size {expected}"
    )]
    AxisSizeMismatch {
        side: Boundary,
        index: usize,
        axis: AxisId,
        expected: Dim,
        got: Dim,
    },
    #[error(
        "dimension {dim_index} of mkf.kernel {side} {index} is pinned to 0, so its size must be 1 (got {got})"
    )]
    PinnedZeroNotUnit {
        side: Boundary,
        index: usize,
        dim_index: usize,
        got: Dim,
    },
    #[error(
        "dimension {dim_index} of mkf.kernel {side} {index} is indexed by `in{operand}`, {reason}"
    )]
    IllegalIndexOperand {
        side: Boundary,
        index: usize,
        dim_index: usize,
        operand: usize,
        reason: &'static str,
    },
    #[error("mkf.kernel skips axis {axis} (its axes must be d0..dN without gaps)")]
    AxisGap { axis: AxisId },
    #[error("mkf.kernel body arguments do not match `in_accesses` and the operand dtypes")]
    BodyArgsMismatch,
    #[error("mkf.kernel body must end in mkf.yield")]
    MissingYield,
    #[error("mkf.kernel body already ends in an mkf.yield")]
    YieldAlreadySet,
    #[error("mkf.yield operand types do not match `out_accesses` and the kernel's result dtypes")]
    YieldTypesMismatch,
    #[error("mkf.kernel body uses `{value}`, which is defined outside the kernel")]
    UsesOuterValue { value: String },
    #[error("mkf.kernel body op result must have type mkf.field")]
    NonFieldBodyResult,
    #[error("axis {axis} out of bounds for mkf.kernel with {num_axes} axes")]
    AxisOutOfBounds { axis: AxisId, num_axes: usize },
    #[error("mkf.yield must be directly inside an mkf.kernel")]
    YieldOutsideKernel,
}

// =======================================================================
// KernelOp (`mkf.kernel`)
// =======================================================================

/// A set of ops that share one iteration space: the unit that fusion builds and that a schedule
/// is attached to.
///
/// ```text
/// y = mkf.kernel (x, w) [in_accesses: mkf.accesses [[d0, d2], [d2, d1]],
///                        out_accesses: mkf.accesses [[d0, d1]]]
///     : (mkg.tensor <[B, 256], bf16, gpu:0>, mkg.tensor <[256, 512], bf16, gpu:0>)
///    -> (mkg.tensor <[B, 512], bf16, gpu:0>) {
///   ^body(a: mkf.field <{d0, d2}, bf16>, b: mkf.field <{d1, d2}, bf16>):
///     s = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>;
///     t = mkf.cast (s) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, bf16>);
///     mkf.yield (t)
/// }
/// ```
///
/// Outside there are tensors, whose dimensions are ordered. Inside there are fields, whose axes
/// are not. The access maps in the header connect the two. They also determine the size of each
/// axis (see [`axis_dims`](KernelOp::axis_dims)), so the header does not repeat the sizes.
///
/// The body is a flat list of ops on fields: no loops, no tiles, no memory. The op prints its
/// whole attribute dictionary, so another dialect can attach attributes that `mkf` knows nothing
/// about, as `mks` does with its schedule.
///
/// The verifier checks that:
/// - all operands and results are `mkg.tensor`s on one device;
/// - each has an access map of its rank, a pinned `0` stands only at a size-1 dimension, and
///   every axis has the same size wherever it appears;
/// - a position is read only for an operand, and only from an integer operand whose own positions
///   are not read from another one;
/// - the axes are `d0..dN` without gaps, counting those that the access maps use;
/// - the body's arguments are the fields that the operands' maps and dtypes imply, and the body
///   ends in an [`YieldOp`] of the fields that the results imply;
/// - the body uses no value from outside, and each of its ops produces fields over the kernel's
///   axes.
#[pliron_op(
    name = "mkf.kernel",
    format = "`(` operands(CharSpace(`,`)) `) ` attr_dict ` : ` typesig ` ` region($0)",
    attributes = (in_accesses: AccessesAttr, out_accesses: AccessesAttr),
    interfaces = [
        OneRegionInterface,
        SingleBlockRegionInterface,
        IsolatedFromAboveInterface,
        SingleDeviceInterface,
    ],
)]
#[derive(Debug)]
pub struct KernelOp;

impl_no_side_effects!(KernelOp);

impl KernelOp {
    /// Creates a kernel whose body block has one argument per operand and no ops yet.
    ///
    /// Build the ops in [`get_body_block`](Self::get_body_block), then close the body with
    /// [`set_yield`](Self::set_yield). The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an operand or result type is not an `mkg.tensor`, or if the number of
    /// access maps differs from the number of tensors. The other rules are left to the verifier.
    pub fn new(
        ctx: &mut Context,
        operands: Vec<Value>,
        result_types: Vec<TypeHandle>,
        in_accesses: AccessesAttr,
        out_accesses: AccessesAttr,
    ) -> Result<Self> {
        for (side, accesses, tensors) in [
            (Boundary::Operand, &in_accesses, operands.len()),
            (Boundary::Result, &out_accesses, result_types.len()),
        ] {
            let accesses = accesses.accesses().len();
            if accesses != tensors {
                return input_err_noloc!(KernelErr::AccessCountMismatch {
                    side,
                    accesses,
                    tensors,
                });
            }
        }

        let mut arg_types = Vec::with_capacity(operands.len());
        for (index, &operand) in operands.iter().enumerate() {
            let side = Boundary::Operand;
            let dtype = TensorType::of_value(ctx, operand)
                .map_err(|_| input_error_noloc!(KernelErr::NotATensor { side, index }))?
                .dtype();
            let axes = field_axes(in_accesses.accesses(), index);
            arg_types.push(FieldType::get(ctx, axes, dtype).into());
        }
        if let Some(index) = result_types
            .iter()
            .position(|ty| !ty.deref(ctx).is::<TensorType>())
        {
            let side = Boundary::Result;
            return input_err_noloc!(KernelErr::NotATensor { side, index });
        }

        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, result_types, operands, vec![], 1);
        let region = op.deref(ctx).get_region(0);
        let body = BasicBlock::new(ctx, Some(ident!("body")), arg_types);
        body.insert_at_front(region, ctx);

        let kernel = Self { op };
        kernel.set_attr_in_accesses(ctx, in_accesses);
        kernel.set_attr_out_accesses(ctx, out_accesses);
        Ok(kernel)
    }

    /// Ends the body with `mkf.yield (values)`.
    ///
    /// # Errors
    ///
    /// Returns [`KernelErr::YieldAlreadySet`] if the body already has a terminator.
    pub fn set_yield(&self, ctx: &mut Context, values: Vec<Value>) -> Result<YieldOp> {
        let body = self.get_body_block(ctx);
        if body.deref(ctx).get_terminator(ctx).is_some() {
            return input_err_noloc!(KernelErr::YieldAlreadySet);
        }
        let yield_op = YieldOp::new(ctx, values);
        yield_op.get_operation().insert_at_back(body, ctx);
        Ok(yield_op)
    }

    /// The access maps of the operands, in order.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn in_maps<'a>(&self, ctx: &'a Context) -> Ref<'a, [AccessMap]> {
        let attr = self
            .get_attr_in_accesses(ctx)
            .expect("mkf.kernel has in_accesses");
        Ref::map(attr, AccessesAttr::accesses)
    }

    /// The access maps of the results, in order.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn out_maps<'a>(&self, ctx: &'a Context) -> Ref<'a, [AccessMap]> {
        let attr = self
            .get_attr_out_accesses(ctx)
            .expect("mkf.kernel has out_accesses");
        Ref::map(attr, AccessesAttr::accesses)
    }

    /// The size of each axis, `d0` first, read off the tensors through the access maps.
    ///
    /// Returns `None` if the verifier would reject the header.
    pub fn axis_dims(&self, ctx: &Context) -> Option<Vec<Dim>> {
        Some(self.check_header(ctx).ok()?.axis_dims)
    }

    /// The only block of the body.
    ///
    /// # Panics
    ///
    /// Panics if the region is empty (the verifier rejects that).
    pub fn get_body_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }

    /// The op that ends the body, or `None` if the body is not finished.
    pub fn yield_op(&self, ctx: &Context) -> Option<YieldOp> {
        let terminator = self.get_body_block(ctx).deref(ctx).get_terminator(ctx)?;
        Operation::get_op::<YieldOp>(terminator, ctx)
    }

    /// The ops of the body, without the final `mkf.yield`.
    pub fn body_ops(&self, ctx: &Context) -> Vec<Ptr<Operation>> {
        self.get_body_block(ctx)
            .iter(ctx)
            .filter(|&op| !Operation::is_op::<YieldOp>(op, ctx))
            .collect()
    }

    /// The device that all operands and results live on, or `None` if there are none.
    pub fn device(&self, ctx: &Context) -> Option<Device> {
        let op = self.op.deref(ctx);
        let ty = op.operand_types(ctx).chain(op.result_types()).next()?;
        let ty = ty.deref(ctx);
        ty.downcast_ref::<TensorType>().map(TensorType::device)
    }

    /// Whether every op of the body is elementwise. True for a body that only yields its
    /// arguments, as a transpose does.
    pub fn is_elementwise(&self, ctx: &Context) -> bool {
        self.body_ops(ctx)
            .into_iter()
            .all(|op| op_impls::<dyn ElementwiseOpInterface>(&*Operation::get_op_dyn(op, ctx)))
    }
}

// =======================================================================
// YieldOp (`mkf.yield`)
// =======================================================================

/// Ends the body of a [`KernelOp`] and names the fields that become the kernel's results.
///
/// ```text
/// mkf.yield (v2)
/// ```
///
/// Whether they fit the results is checked by the kernel's verifier, which has the access maps.
/// This op only checks that it is directly inside a kernel.
#[pliron_op(
    name = "mkf.yield",
    format = "`(` operands(CharSpace(`,`)) `)`",
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct YieldOp;

impl YieldOp {
    /// Creates `mkf.yield (values)`. The new op is not inserted into any block.
    pub fn new(ctx: &mut Context, values: Vec<Value>) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], values, vec![], 0);
        Self { op }
    }
}

impl Verify for YieldOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let parent = self.get_operation().deref(ctx).get_parent_op(ctx);
        if !parent.is_some_and(|p| Operation::is_op::<KernelOp>(p, ctx)) {
            return verify_err!(self.loc(ctx), KernelErr::YieldOutsideKernel);
        }
        Ok(())
    }
}
