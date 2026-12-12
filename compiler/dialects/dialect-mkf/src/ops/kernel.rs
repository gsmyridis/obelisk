//! Kernel container (`mkf.kernel`) and its terminator (`mkf.yield`).

use common::{DType, Device, Dim, TypeExt};
use dialect_mkg::{interfaces::SingleDeviceInterface, types::TensorType};
use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::{
        IsTerminatorInterface, IsolatedFromAboveInterface, NResultsInterface, OneRegionInterface,
        SingleBlockRegionInterface,
    },
    common_traits::{Named, Verify},
    context::{Context, Ptr},
    derive::{op_interface_impl, pliron_op},
    graph::walkers::{
        IRNode, WALKCONFIG_PREORDER_FORWARD,
        interruptible::{WalkResult, immutable::walk_op, walk_advance, walk_break},
    },
    ident, input_err_noloc,
    linked_list::ContainsLinkedList,
    location::Location,
    op::{Op, op_impls},
    operation::Operation,
    opts::dce::SideEffects,
    result::{Error, Result},
    r#type::TypeHandle,
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{
    access::{AccessEntry, AccessMap},
    attributes::AccessesAttr,
    axis::{AxisId, AxisSet},
    interfaces::ElementwiseOpInterface,
    types::FieldType,
};

/// Errors from the `mkf.kernel` and `mkf.yield` verifiers and builders.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum KernelVerifyErr {
    #[error("mkf.kernel is missing required `{name}` attribute")]
    MissingAttr { name: &'static str },
    #[error("mkf.kernel operand {index} is not an mkg.tensor")]
    NonTensorOperand { index: usize },
    #[error("mkf.kernel result {index} is not an mkg.tensor")]
    NonTensorResult { index: usize },
    #[error("mkf.kernel `{kind}` count ({accesses}) does not match tensor count ({tensors})")]
    AccessCountMismatch {
        kind: &'static str,
        accesses: usize,
        tensors: usize,
    },
    #[error(
        "mkf.kernel `{kind}`[{index}] rank ({access_rank}) does not match tensor rank ({tensor_rank})"
    )]
    AccessRankMismatch {
        kind: &'static str,
        index: usize,
        access_rank: usize,
        tensor_rank: usize,
    },
    #[error("axis {axis} out of bounds for mkf.kernel with {num_axes} axes")]
    AxisOutOfBounds { axis: AxisId, num_axes: usize },
    #[error("mkf.kernel iteration space has a gap at {axis} (axes must be dense d0..dN)")]
    AxisGap { axis: AxisId },
    #[error(
        "mkf.kernel `{kind}`[{index}] dimension {dim_index} has extent {got}, expected {expected}"
    )]
    DimMismatch {
        kind: &'static str,
        index: usize,
        dim_index: usize,
        expected: Dim,
        got: Dim,
    },
    #[error(
        "mkf.kernel `{kind}`[{index}] dimension {dim_index} is pinned to 0, so tensor extent must be 1 (got {got})"
    )]
    PinnedZeroNotUnit {
        kind: &'static str,
        index: usize,
        dim_index: usize,
        got: Dim,
    },
    #[error("mkf.kernel body block arguments do not match `in_accesses` and operand dtypes")]
    BodyArgsMismatch,
    #[error("mkf.kernel body must end in mkf.yield")]
    MissingYield,
    #[error("mkf.kernel body already has an mkf.yield terminator")]
    YieldAlreadySet,
    #[error("mkf.yield operand types do not match `out_accesses` and kernel result dtypes")]
    YieldTypesMismatch,
    #[error("mkf.kernel body uses `{value}`, which is defined outside the kernel")]
    UsesOuterValue { value: String },
    #[error("mkf.kernel body op result must have type mkf.field")]
    NonFieldBodyResult,
    #[error("mkf.yield must be directly inside an mkf.kernel")]
    YieldOutsideKernel,
}

/// Schedule-free fusion container holding a flat SSA DAG of [`FieldType`] ops
/// over one shared iteration space.
///
/// `mkf.kernel` lives directly inside an `mkg.graph`, taking and returning
/// `mkg.tensor` values on one device. Header attributes define the
/// projected-permutation boundary maps (`in_accesses`, `out_accesses`) bridging
/// positional `mkg.tensor` shapes to unordered body [`FieldType`]s. Axis
/// extents are derived on demand via [`KernelOp::axis_dims`] from the outer
/// `mkg.tensor` shapes and access maps (not duplicated in a separate header
/// attribute).
///
/// The declarative format keeps `attr_dict` so downstream dialects (such as
/// `dialect-mks` attaching `schedule: mks.schedule <...>`) can compose
/// attributes onto `mkf.kernel` without `dialect-mkf` knowing about them.
///
/// The verifier checks that:
/// - `in_accesses` and `out_accesses` are present;
/// - every operand and result is an `mkg.tensor` on the same device
///   (`SingleDeviceInterface`);
/// - `in_accesses` / `out_accesses` match operand/result counts and tensor
///   ranks, all occurrences of each `AxisId` agree on the same `Dim`, and every
///   pinned `0` maps to `Dim::Static(1)`;
/// - referenced axes form a dense prefix `d0..d{N-1}` with no gaps;
/// - the body block's arguments match `in_accesses` (as `AxisSet`s, minus
///   pinned `0`s) + operand dtypes, and the body ends in [`YieldOp`] matching
///   `out_accesses` (as `AxisSet`s, minus pinned `0`s) + result dtypes;
/// - the body uses no value defined outside the kernel (manual
///   `IsolatedFromAbove` walk), and every body op result is a [`FieldType`]
///   whose axes are within `0..num_axes`.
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

impl KernelOp {
    /// Creates an `mkf.kernel` with an empty `^body` block whose arguments are
    /// pre-populated with the [`FieldType`]s derived from `operands` and
    /// `in_accesses`.
    ///
    /// Build body ops in [`get_body_block`](Self::get_body_block), then close
    /// the body with [`set_yield`](Self::set_yield). The new op is not inserted
    /// into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if any operand or result type is not an `mkg.tensor`,
    /// or if `in_accesses` / `out_accesses` counts do not match `operands` /
    /// `result_types`.
    pub fn new(
        ctx: &mut Context,
        operands: Vec<Value>,
        result_types: Vec<TypeHandle>,
        in_accesses: AccessesAttr,
        out_accesses: AccessesAttr,
    ) -> Result<Self> {
        if in_accesses.accesses().len() != operands.len() {
            return input_err_noloc!(KernelVerifyErr::AccessCountMismatch {
                kind: "in_accesses",
                accesses: in_accesses.accesses().len(),
                tensors: operands.len(),
            });
        }
        if out_accesses.accesses().len() != result_types.len() {
            return input_err_noloc!(KernelVerifyErr::AccessCountMismatch {
                kind: "out_accesses",
                accesses: out_accesses.accesses().len(),
                tensors: result_types.len(),
            });
        }

        let mut body_arg_types = Vec::with_capacity(operands.len());
        for (index, (&operand, access)) in operands.iter().zip(in_accesses.accesses()).enumerate() {
            let tensor = TensorType::of_value(ctx, operand).map_err(|_| {
                pliron::input_error_noloc!(KernelVerifyErr::NonTensorOperand { index })
            })?;

            let field = FieldType::get(ctx, access.axis_set(), tensor.dtype()).into();
            body_arg_types.push(field);
        }

        for (index, &res_ty) in result_types.iter().enumerate() {
            if !res_ty.deref(ctx).is::<TensorType>() {
                return input_err_noloc!(KernelVerifyErr::NonTensorResult { index });
            }
        }

        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            result_types,
            operands,
            vec![],
            1,
        );
        let region = op.deref(ctx).get_region(0);
        let body = BasicBlock::new(ctx, Some(ident!("body")), body_arg_types);
        body.insert_at_front(region, ctx);

        let kernel = Self { op };
        kernel.set_attr_in_accesses(ctx, in_accesses);
        kernel.set_attr_out_accesses(ctx, out_accesses);
        Ok(kernel)
    }

    /// Derives the dense axis extent table `d0..d{N-1}` from `in_accesses`,
    /// `out_accesses`, and the outer `mkg.tensor` operand/result shapes.
    ///
    /// Returns `None` if the kernel header is malformed (missing attributes,
    /// non-tensor boundary types, count/rank mismatches, conflicting extents,
    /// or a gap in axis numbering). For any verified `KernelOp`, this always
    /// returns `Some`.
    pub fn axis_dims(&self, ctx: &Context) -> Option<Vec<Dim>> {
        let in_accesses = self.get_attr_in_accesses(ctx)?;
        let out_accesses = self.get_attr_out_accesses(ctx)?;
        let operation = self.op.deref(ctx);

        let operand_types: Vec<TypeHandle> = operation.operand_types(ctx).collect();
        let result_types: Vec<TypeHandle> = operation.result_types().collect();
        let loc = operation.loc();

        let mut dims: [Option<Dim>; AxisId::MAX as usize] = std::array::from_fn(|_| None);
        check_accesses(
            ctx,
            loc,
            "in_accesses",
            &operand_types,
            in_accesses.accesses(),
            &mut dims,
            |index| KernelVerifyErr::NonTensorOperand { index },
        )
        .ok()?;
        check_accesses(
            ctx,
            loc,
            "out_accesses",
            &result_types,
            out_accesses.accesses(),
            &mut dims,
            |index| KernelVerifyErr::NonTensorResult { index },
        )
        .ok()?;

        collect_dense_dims(loc, dims).ok()
    }

    /// Returns the kernel's single body block.
    pub fn get_body_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.op
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .expect("mkf.kernel must have a body block")
    }

    /// Terminates the body block with `mkf.yield (values)`.
    ///
    /// # Errors
    ///
    /// Returns [`KernelVerifyErr::YieldAlreadySet`] if the body block already
    /// has a terminator.
    pub fn set_yield(&self, ctx: &mut Context, values: Vec<Value>) -> Result<YieldOp> {
        let body = self.get_body_block(ctx);
        if body.deref(ctx).get_terminator(ctx).is_some() {
            return input_err_noloc!(KernelVerifyErr::YieldAlreadySet);
        }
        let yield_op = YieldOp::new(ctx, values);
        yield_op.get_operation().insert_at_back(body, ctx);
        Ok(yield_op)
    }

    /// Returns the body block's terminating [`YieldOp`], if present.
    pub fn yield_op(&self, ctx: &Context) -> Option<YieldOp> {
        let terminator = self.get_body_block(ctx).deref(ctx).get_terminator(ctx)?;
        Operation::get_op::<YieldOp>(terminator, ctx)
    }

    /// Returns the single `Device` shared by all boundary `mkg.tensor` types of
    /// `kernel`, or `None` if boundary types are missing or span multiple devices.
    pub fn unique_device(&self, ctx: &Context) -> Option<Device> {
        let op_ref = self.get_operation().deref(ctx);
        let mut device: Option<Device> = None;
        for ty in op_ref.operand_types(ctx).chain(op_ref.result_types()) {
            let ty_ref = ty.deref(ctx);
            let tensor = ty_ref.downcast_ref::<TensorType>()?;
            match device {
                None => device = Some(tensor.device()),
                Some(d) if d != tensor.device() => return None,
                _ => {}
            }
        }
        device
    }

    /// Returns `true` if every non-`mkf.yield` op in `kernel`'s body is a flat op
    /// implementing [`ElementwiseOpInterface`].
    pub fn is_elementwise(&self, ctx: &Context) -> bool {
        for op in self.get_body_block(ctx).iter(ctx) {
            if Operation::get_op::<YieldOp>(op, ctx).is_some() {
                continue;
            }
            if op.deref(ctx).num_regions() != 0 {
                return false;
            }
            let op_dyn = Operation::get_op_dyn(op, ctx);
            if !op_impls::<dyn ElementwiseOpInterface>(&*op_dyn) {
                return false;
            }
        }
        true
    }
}

#[op_interface_impl]
impl SideEffects for KernelOp {
    fn has_side_effects(&self, _: &Context) -> bool {
        false
    }
}

impl Verify for KernelOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);

        let Some(in_accesses_attr) = self.get_attr_in_accesses(ctx) else {
            return verify_err!(
                loc,
                KernelVerifyErr::MissingAttr {
                    name: "in_accesses"
                }
            );
        };
        let Some(out_accesses_attr) = self.get_attr_out_accesses(ctx) else {
            return verify_err!(
                loc,
                KernelVerifyErr::MissingAttr {
                    name: "out_accesses"
                }
            );
        };

        let operation = self.op.deref(ctx);

        let operand_types: Vec<TypeHandle> = operation.operand_types(ctx).collect();
        let result_types: Vec<TypeHandle> = operation.result_types().collect();

        let mut dims: [Option<Dim>; AxisId::MAX as usize] = std::array::from_fn(|_| None);

        let expected_in_fields = check_accesses(
            ctx,
            &loc,
            "in_accesses",
            &operand_types,
            in_accesses_attr.accesses(),
            &mut dims,
            |index| KernelVerifyErr::NonTensorOperand { index },
        )?;

        let expected_out_fields = check_accesses(
            ctx,
            &loc,
            "out_accesses",
            &result_types,
            out_accesses_attr.accesses(),
            &mut dims,
            |index| KernelVerifyErr::NonTensorResult { index },
        )?;

        let dense_dims = collect_dense_dims(&loc, dims)?;
        let num_axes = dense_dims.len();

        // Check body block arguments match `in_accesses` + operand dtypes.
        let body = self.get_body_block(ctx);
        let body_args: Vec<Value> = body.deref(ctx).arguments().collect();
        if !values_match_fields(ctx, &body_args, &expected_in_fields) {
            return verify_err!(loc, KernelVerifyErr::BodyArgsMismatch);
        }

        // Check terminator is `mkf.yield` matching `out_accesses` + result dtypes.
        let Some(yield_op) = self.yield_op(ctx) else {
            return verify_err!(loc, KernelVerifyErr::MissingYield);
        };
        let yielded: Vec<Value> = yield_op.get_operation().deref(ctx).operands().collect();
        if !values_match_fields(ctx, &yielded, &expected_out_fields) {
            return verify_err!(yield_op.loc(ctx), KernelVerifyErr::YieldTypesMismatch);
        }

        // Drop borrows of `self.op` before walking the body.
        drop(operation);
        drop(in_accesses_attr);
        drop(out_accesses_attr);

        let mut state = BodyCheck {
            kernel: self.op,
            num_axes,
        };
        match walk_op(
            ctx,
            &mut state,
            &WALKCONFIG_PREORDER_FORWARD,
            self.op,
            check_body_op,
        ) {
            WalkResult::Break(err) => Err(err),
            WalkResult::Continue(_) => Ok(()),
        }
    }
}

/// Uninterned `(axes, dtype)` pair describing an expected [`FieldType`] without
/// mutating `Context`.
struct FieldSpec {
    axes: AxisSet,
    dtype: DType,
}

/// Validates a list of tensor types against `accesses`, unifying axis extents
/// into `dims` and returning the expected [`FieldSpec`] per tensor.
fn check_accesses(
    ctx: &Context,
    loc: &Location,
    kind: &'static str,
    tensor_types: &[TypeHandle],
    accesses: &[AccessMap],
    dims: &mut [Option<Dim>; AxisId::MAX as usize],
    non_tensor_err: impl Fn(usize) -> KernelVerifyErr,
) -> Result<Vec<FieldSpec>> {
    if accesses.len() != tensor_types.len() {
        return verify_err!(
            loc.clone(),
            KernelVerifyErr::AccessCountMismatch {
                kind,
                accesses: accesses.len(),
                tensors: tensor_types.len(),
            }
        );
    }

    let mut expected_fields = Vec::with_capacity(tensor_types.len());

    for (index, (&ty, access)) in tensor_types.iter().zip(accesses).enumerate() {
        let ty_ref = ty.deref(ctx);
        let Some(tensor) = ty_ref.downcast_ref::<TensorType>() else {
            return verify_err!(loc.clone(), non_tensor_err(index));
        };

        if access.rank() != tensor.rank() {
            return verify_err!(
                loc.clone(),
                KernelVerifyErr::AccessRankMismatch {
                    kind,
                    index,
                    access_rank: access.rank(),
                    tensor_rank: tensor.rank(),
                }
            );
        }

        for (dim_index, (&entry, dim)) in access.entries().iter().zip(tensor.shape()).enumerate() {
            match entry {
                AccessEntry::Axis(axis) => {
                    let slot = &mut dims[axis.index()];
                    if let Some(expected_dim) = slot {
                        if dim != expected_dim {
                            return verify_err!(
                                loc.clone(),
                                KernelVerifyErr::DimMismatch {
                                    kind,
                                    index,
                                    dim_index,
                                    expected: expected_dim.clone(),
                                    got: dim.clone(),
                                }
                            );
                        }
                    } else {
                        *slot = Some(dim.clone());
                    }
                }
                AccessEntry::PinnedZero => {
                    if *dim != Dim::Static(1) {
                        return verify_err!(
                            loc.clone(),
                            KernelVerifyErr::PinnedZeroNotUnit {
                                kind,
                                index,
                                dim_index,
                                got: dim.clone(),
                            }
                        );
                    }
                }
            }
        }

        expected_fields.push(FieldSpec {
            axes: access.axis_set(),
            dtype: tensor.dtype(),
        });
    }

    Ok(expected_fields)
}

/// Checks that occupied slots in `dims` form a dense prefix `0..N` and returns
/// their extents in ascending axis order.
fn collect_dense_dims(
    loc: &Location,
    dims: [Option<Dim>; AxisId::MAX as usize],
) -> Result<Vec<Dim>> {
    let highest = dims.iter().rposition(Option::is_some);
    let Some(last) = highest else {
        return Ok(Vec::new());
    };

    let mut out = Vec::with_capacity(last + 1);
    for (i, dim) in dims.into_iter().take(last + 1).enumerate() {
        let Some(dim) = dim else {
            let axis = AxisId::new(i as u8).expect("i < AxisId::MAX");
            return verify_err!(loc.clone(), KernelVerifyErr::AxisGap { axis });
        };
        out.push(dim);
    }
    Ok(out)
}

/// Checks 1-to-1 that `values` are `FieldType`s matching `expected` without
/// interning new types in `ctx`.
fn values_match_fields(ctx: &Context, values: &[Value], expected: &[FieldSpec]) -> bool {
    if values.len() != expected.len() {
        return false;
    }
    values.iter().zip(expected).all(|(&val, spec)| {
        FieldType::of_value(ctx, val)
            .is_ok_and(|field| field.axes() == spec.axes && field.dtype() == spec.dtype)
    })
}

/// State for walking a kernel body in [`KernelOp::verify`].
struct BodyCheck {
    kernel: Ptr<Operation>,
    num_axes: usize,
}

/// Checks one op nested in an `mkf.kernel`:
/// - every operand is defined inside the kernel (manual `IsolatedFromAbove`);
/// - every result is a [`FieldType`] whose axes are all `< num_axes`.
fn check_body_op(ctx: &Context, state: &mut BodyCheck, node: IRNode) -> WalkResult<Error> {
    let IRNode::Operation(op) = node else {
        return walk_advance();
    };
    if op == state.kernel {
        return walk_advance();
    }
    let op_ref = op.deref(ctx);

    for value in op_ref.operands() {
        if !defined_under(ctx, value, state.kernel) {
            let value = value.unique_name(ctx).to_string();
            return walk_break(verify_error!(
                op_ref.loc(),
                KernelVerifyErr::UsesOuterValue { value }
            ));
        }
    }

    for ty in op_ref.result_types() {
        let ty_ref = ty.deref(ctx);
        let Some(field) = ty_ref.downcast_ref::<FieldType>() else {
            return walk_break(verify_error!(
                op_ref.loc(),
                KernelVerifyErr::NonFieldBodyResult
            ));
        };
        for axis in field.axes() {
            if axis.index() >= state.num_axes {
                return walk_break(verify_error!(
                    op_ref.loc(),
                    KernelVerifyErr::AxisOutOfBounds {
                        axis,
                        num_axes: state.num_axes,
                    }
                ));
            }
        }
    }

    walk_advance()
}

/// Whether `value` is defined in a region nested, at any depth, in `ancestor`.
fn defined_under(ctx: &Context, value: Value, ancestor: Ptr<Operation>) -> bool {
    let mut region = value.get_parent_region(ctx);
    while let Some(r) = region {
        let parent = r.deref(ctx).get_parent_op();
        if parent == ancestor {
            return true;
        }
        region = parent.deref(ctx).get_parent_region(ctx);
    }
    false
}

/// Terminates a [`KernelOp`] body and yields the output [`FieldType`] values
/// that become the kernel's `mkg.tensor` results.
///
/// ```text
/// mkf.yield (v2)
/// ```
///
/// Checking that the yielded operand count, axes, and dtypes match `out_accesses`
/// and the kernel's result tensors lives in [`KernelOp::verify`], which owns those
/// attributes; `YieldOp::verify` only checks that it sits directly inside an
/// `mkf.kernel`.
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
        if !parent.is_some_and(|p| Operation::get_op::<KernelOp>(p, ctx).is_some()) {
            return verify_err!(self.loc(ctx), KernelVerifyErr::YieldOutsideKernel);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{
        contract::ContractOp,
        elementwise::{cast::CastOp, relu::ReluOp},
    };
    use common::test::{parse_type, parse_values};
    use dialect_mkg::ops::{GraphOp, ReluOp as MkgReluOp};
    use pliron::{
        builtin::{ops::FuncOp, types::FunctionType},
        identifier::Identifier,
        parsable::parse_from_str,
        printable::Printable,
        result::ExpectOk,
        r#type::Typed,
    };
    use rstest::rstest;

    fn ax(i: u8) -> AxisId {
        AxisId::new(i).unwrap()
    }

    fn ae(i: u8) -> AccessEntry {
        AccessEntry::axis(i).unwrap()
    }

    fn am(entries: Vec<AccessEntry>) -> AccessMap {
        AccessMap::new(entries).unwrap()
    }

    fn kernel_err(ctx: &Context, kernel: KernelOp) -> KernelVerifyErr {
        let err = kernel
            .verify(ctx)
            .expect_err("kernel verifier should reject");
        err.err
            .downcast_ref::<KernelVerifyErr>()
            .unwrap_or_else(|| panic!("expected KernelVerifyErr, got: {}", err.err))
            .clone()
    }

    /// Builds a valid single-input, single-output identity relu kernel inside
    /// a detached setup, returning `(kernel, operand)` for mutation in negative tests.
    fn simple_relu_kernel(ctx: &mut Context) -> (KernelOp, Value) {
        let t_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let x = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"])[0];
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        let kernel = KernelOp::new(ctx, vec![x], vec![t_ty], access.clone(), access).expect_ok(ctx);
        let body = kernel.get_body_block(ctx);
        let a = body.deref(ctx).get_argument(0);
        let r = ReluOp::new(ctx, a).expect_ok(ctx);
        r.get_operation().insert_at_back(body, ctx);
        kernel
            .set_yield(ctx, vec![r.get_result_res(ctx)])
            .expect_ok(ctx);
        (kernel, x)
    }

    /// Builds Hero 1 (`MatMul1 + ReLU -> MatMul2`) as two `mkf.kernel` ops
    /// inside an `mkg.graph`, prints it, parses it back, and verifies the full IR.
    #[test]
    fn hero1_graph_with_kernels_roundtrips_and_verifies() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("mlp"), vec![x_ty, w_ty, w_ty]).expect_ok(ctx);
        let gbody = graph.get_entry_block(ctx);
        let [x, w1, w2] = [0, 1, 2].map(|i| gbody.deref(ctx).get_argument(i));

        let matmul_in = || AccessesAttr::new(vec![am(vec![ae(0), ae(2)]), am(vec![ae(2), ae(1)])]);
        let matmul_out = || AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);

        // Kernel 1: MatMul1 + ReLU
        let k1 =
            KernelOp::new(ctx, vec![x, w1], vec![x_ty], matmul_in(), matmul_out()).expect_ok(ctx);
        k1.get_operation().insert_at_back(gbody, ctx);
        let b1 = k1.get_body_block(ctx);
        let [a1, w1_f] = [0, 1].map(|i| b1.deref(ctx).get_argument(i));
        let acc1 =
            ContractOp::new(ctx, a1, w1_f, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
        acc1.get_operation().insert_at_back(b1, ctx);
        let f16_1 = CastOp::new(ctx, acc1.get_result_res(ctx), DType::F16).expect_ok(ctx);
        f16_1.get_operation().insert_at_back(b1, ctx);
        let rel1 = ReluOp::new(ctx, f16_1.get_result_res(ctx)).expect_ok(ctx);
        rel1.get_operation().insert_at_back(b1, ctx);
        k1.set_yield(ctx, vec![rel1.get_result_res(ctx)])
            .expect_ok(ctx);

        // Kernel 2: MatMul2
        let r_val = k1.get_operation().deref(ctx).get_result(0);
        let k2 = KernelOp::new(ctx, vec![r_val, w2], vec![x_ty], matmul_in(), matmul_out())
            .expect_ok(ctx);
        k2.get_operation().insert_at_back(gbody, ctx);
        let b2 = k2.get_body_block(ctx);
        let [a2, w2_f] = [0, 1].map(|i| b2.deref(ctx).get_argument(i));
        let acc2 =
            ContractOp::new(ctx, a2, w2_f, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
        acc2.get_operation().insert_at_back(b2, ctx);
        let f16_2 = CastOp::new(ctx, acc2.get_result_res(ctx), DType::F16).expect_ok(ctx);
        f16_2.get_operation().insert_at_back(b2, ctx);
        k2.set_yield(ctx, vec![f16_2.get_result_res(ctx)])
            .expect_ok(ctx);

        let y_val = k2.get_operation().deref(ctx).get_result(0);
        graph.set_output(ctx, vec![y_val]).expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        // Print -> parse -> verify the entire graph.
        let printed = graph.get_operation().disp(ctx).to_string();
        let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
        parsed.deref(ctx).verify(ctx).expect_ok(ctx);

        let parsed_graph = Operation::get_op::<GraphOp>(parsed, ctx).expect("mkg.graph");
        let gops: Vec<_> = parsed_graph.get_entry_block(ctx).iter(ctx).collect();
        assert_eq!(gops.len(), 3);
        let pk1 = Operation::get_op::<KernelOp>(gops[0], ctx).expect("first mkf.kernel");
        let pk2 = Operation::get_op::<KernelOp>(gops[1], ctx).expect("second mkf.kernel");
        assert_eq!(pk1.get_body_block(ctx).iter(ctx).count(), 4);
        assert_eq!(pk2.get_body_block(ctx).iter(ctx).count(), 3);
        assert_eq!(
            pk1.axis_dims(ctx),
            Some(vec![Dim::sym("B"), Dim::Static(4096), Dim::Static(4096)])
        );
    }

    /// Transposing a tensor at the boundary (`in_accesses = [[d0, d1]]`,
    /// `out_accesses = [[d1, d0]]`) shares the same unordered `mkf.field`
    /// `{d0, d1}` inside the body.
    #[test]
    fn transposed_boundary_accesses_verify_with_unordered_field() {
        let ctx = &mut Context::new();
        let in_vals = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"]);
        let out_ty = parse_type(ctx, "mkg.tensor <[4096, B], f16, gpu:0>");

        let kernel = KernelOp::new(
            ctx,
            in_vals,
            vec![out_ty],
            AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]),
            AccessesAttr::new(vec![am(vec![ae(1), ae(0)])]),
        )
        .expect_ok(ctx);
        let a = kernel.get_body_block(ctx).deref(ctx).get_argument(0);
        kernel.set_yield(ctx, vec![a]).expect_ok(ctx);

        kernel.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
        assert_eq!(
            kernel.axis_dims(ctx),
            Some(vec![Dim::sym("B"), Dim::Static(4096)])
        );
    }

    #[test]
    fn pinned_zero_strips_at_boundary_and_verifies() {
        let ctx = &mut Context::new();
        let in_vals = parse_values(ctx, &["mkg.tensor <[1, 4096], f16, gpu:0>"]);
        let out_ty = parse_type(ctx, "mkg.tensor <[4096, 1], f16, gpu:0>");

        let kernel = KernelOp::new(
            ctx,
            in_vals,
            vec![out_ty],
            AccessesAttr::new(vec![am(vec![AccessEntry::PinnedZero, ae(0)])]),
            AccessesAttr::new(vec![am(vec![ae(0), AccessEntry::PinnedZero])]),
        )
        .expect_ok(ctx);
        let body = kernel.get_body_block(ctx);
        let arg = body.deref(ctx).get_argument(0);
        assert_eq!(arg.get_type(ctx), parse_type(ctx, "mkf.field <{d0}, f16>"));
        let r = ReluOp::new(ctx, arg).expect_ok(ctx);
        r.get_operation().insert_at_back(body, ctx);
        kernel
            .set_yield(ctx, vec![r.get_result_res(ctx)])
            .expect_ok(ctx);

        kernel.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
        assert_eq!(kernel.axis_dims(ctx), Some(vec![Dim::Static(4096)]));
    }

    #[test]
    fn set_yield_rejects_duplicate_terminator() {
        let ctx = &mut Context::new();
        let (kernel, _) = simple_relu_kernel(ctx);
        let arg = kernel.get_body_block(ctx).deref(ctx).get_argument(0);
        let err = kernel.set_yield(ctx, vec![arg]).unwrap_err();
        assert_eq!(
            err.err.downcast_ref::<KernelVerifyErr>(),
            Some(&KernelVerifyErr::YieldAlreadySet)
        );
    }

    #[test]
    fn verify_rejects_missing_header_attribute() {
        let ctx = &mut Context::new();
        let t_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let x = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"])[0];
        let op = Operation::new(
            ctx,
            KernelOp::get_concrete_op_info(),
            vec![t_ty],
            vec![x],
            vec![],
            1,
        );
        let region = op.deref(ctx).get_region(0);
        let body = BasicBlock::new(ctx, None, vec![]);
        body.insert_at_front(region, ctx);

        let kernel = Operation::get_op::<KernelOp>(op, ctx).unwrap();
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        kernel.set_attr_out_accesses(ctx, access);

        assert_eq!(
            kernel_err(ctx, kernel),
            KernelVerifyErr::MissingAttr {
                name: "in_accesses"
            }
        );
    }

    #[rstest]
    #[case::non_tensor_operand(
        "builtin.integer si64",
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        vec![am(vec![ae(0), ae(1)])],
        vec![am(vec![ae(0), ae(1)])],
        KernelVerifyErr::NonTensorOperand { index: 0 },
    )]
    #[case::non_tensor_result(
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        "builtin.integer si64",
        vec![am(vec![ae(0), ae(1)])],
        vec![am(vec![ae(0), ae(1)])],
        KernelVerifyErr::NonTensorResult { index: 0 },
    )]
    #[case::access_count_mismatch(
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        vec![],
        vec![am(vec![ae(0), ae(1)])],
        KernelVerifyErr::AccessCountMismatch { kind: "in_accesses", accesses: 0, tensors: 1 },
    )]
    #[case::access_rank_mismatch(
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        vec![am(vec![ae(0)])],
        vec![am(vec![ae(0), ae(1)])],
        KernelVerifyErr::AccessRankMismatch { kind: "in_accesses", index: 0, access_rank: 1, tensor_rank: 2 },
    )]
    #[case::dim_mismatch_across_in_and_out(
        "mkg.tensor <[B, 2048], f16, gpu:0>",
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        vec![am(vec![ae(0), ae(1)])],
        vec![am(vec![ae(0), ae(1)])],
        KernelVerifyErr::DimMismatch {
            kind: "out_accesses",
            index: 0,
            dim_index: 1,
            expected: Dim::Static(2048),
            got: Dim::Static(4096),
        },
    )]
    #[case::pinned_zero_not_unit(
        "mkg.tensor <[2, 4096], f16, gpu:0>",
        "mkg.tensor <[4096], f16, gpu:0>",
        vec![am(vec![AccessEntry::PinnedZero, ae(0)])],
        vec![am(vec![ae(0)])],
        KernelVerifyErr::PinnedZeroNotUnit {
            kind: "in_accesses",
            index: 0,
            dim_index: 0,
            got: Dim::Static(2),
        },
    )]
    #[case::axis_gap(
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        vec![am(vec![ae(0), ae(2)])],
        vec![am(vec![ae(0), ae(2)])],
        KernelVerifyErr::AxisGap { axis: ax(1) },
    )]
    fn verify_rejects_invalid_header(
        #[case] operand_ty: &str,
        #[case] result_ty: &str,
        #[case] in_acc: Vec<AccessMap>,
        #[case] out_acc: Vec<AccessMap>,
        #[case] expected: KernelVerifyErr,
    ) {
        let ctx = &mut Context::new();
        let operands = parse_values(ctx, &[operand_ty]);
        let res_ty = parse_type(ctx, result_ty);
        let op = Operation::new(
            ctx,
            KernelOp::get_concrete_op_info(),
            vec![res_ty],
            operands,
            vec![],
            1,
        );
        let region = op.deref(ctx).get_region(0);
        let body = BasicBlock::new(ctx, None, vec![]);
        body.insert_at_front(region, ctx);

        let kernel = Operation::get_op::<KernelOp>(op, ctx).unwrap();
        kernel.set_attr_in_accesses(ctx, AccessesAttr::new(in_acc));
        kernel.set_attr_out_accesses(ctx, AccessesAttr::new(out_acc));

        assert_eq!(kernel_err(ctx, kernel), expected);
    }

    #[test]
    fn verify_rejects_body_args_mismatch() {
        let ctx = &mut Context::new();
        let t_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let x = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"])[0];
        let wrong_arg_ty = parse_type(ctx, "mkf.field <{d0, d1}, f32>");

        let op = Operation::new(
            ctx,
            KernelOp::get_concrete_op_info(),
            vec![t_ty],
            vec![x],
            vec![],
            1,
        );
        let region = op.deref(ctx).get_region(0);
        let body = BasicBlock::new(ctx, Some(ident!("body")), vec![wrong_arg_ty]);
        body.insert_at_front(region, ctx);

        let kernel = Operation::get_op::<KernelOp>(op, ctx).unwrap();
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        kernel.set_attr_in_accesses(ctx, access.clone());
        kernel.set_attr_out_accesses(ctx, access);

        assert_eq!(kernel_err(ctx, kernel), KernelVerifyErr::BodyArgsMismatch);
    }

    #[test]
    fn verify_rejects_missing_yield() {
        let ctx = &mut Context::new();
        let t_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let x = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"])[0];
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        let kernel = KernelOp::new(ctx, vec![x], vec![t_ty], access.clone(), access).expect_ok(ctx);
        assert_eq!(kernel_err(ctx, kernel), KernelVerifyErr::MissingYield);
    }

    #[test]
    fn verify_rejects_yield_types_mismatch() {
        let ctx = &mut Context::new();
        let t_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let x = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"])[0];
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        let kernel = KernelOp::new(ctx, vec![x], vec![t_ty], access.clone(), access).expect_ok(ctx);
        let body = kernel.get_body_block(ctx);
        let a = body.deref(ctx).get_argument(0);
        let widened = CastOp::new(ctx, a, DType::F32).expect_ok(ctx);
        widened.get_operation().insert_at_back(body, ctx);
        kernel
            .set_yield(ctx, vec![widened.get_result_res(ctx)])
            .expect_ok(ctx);

        assert_eq!(kernel_err(ctx, kernel), KernelVerifyErr::YieldTypesMismatch);
    }

    #[test]
    fn verify_rejects_value_defined_outside_kernel() {
        let ctx = &mut Context::new();
        let outer = parse_values(ctx, &["mkf.field <{d0, d1}, f16>"])[0];
        let t_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let x = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"])[0];
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        let kernel = KernelOp::new(ctx, vec![x], vec![t_ty], access.clone(), access).expect_ok(ctx);
        let body = kernel.get_body_block(ctx);
        let r = ReluOp::new(ctx, outer).expect_ok(ctx);
        r.get_operation().insert_at_back(body, ctx);
        kernel
            .set_yield(ctx, vec![r.get_result_res(ctx)])
            .expect_ok(ctx);

        assert!(matches!(
            kernel_err(ctx, kernel),
            KernelVerifyErr::UsesOuterValue { .. }
        ));
    }

    #[test]
    fn verify_rejects_non_field_body_op_result() {
        let ctx = &mut Context::new();
        let t_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let x = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"])[0];
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        let kernel = KernelOp::new(ctx, vec![x], vec![t_ty], access.clone(), access).expect_ok(ctx);
        let body = kernel.get_body_block(ctx);
        let a = body.deref(ctx).get_argument(0);
        // Raw `mkg.relu` returning an `mkg.tensor` inside the kernel body.
        let bad_op = Operation::new(
            ctx,
            MkgReluOp::get_concrete_op_info(),
            vec![t_ty],
            vec![a],
            vec![],
            0,
        );
        bad_op.insert_at_back(body, ctx);
        kernel.set_yield(ctx, vec![a]).expect_ok(ctx);

        assert_eq!(kernel_err(ctx, kernel), KernelVerifyErr::NonFieldBodyResult);
    }

    #[test]
    fn verify_rejects_body_op_axis_out_of_bounds() {
        let ctx = &mut Context::new();
        let t_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let x = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"])[0];
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        let kernel = KernelOp::new(ctx, vec![x], vec![t_ty], access.clone(), access).expect_ok(ctx);
        let body = kernel.get_body_block(ctx);
        let a = body.deref(ctx).get_argument(0);
        let oob_ty = parse_type(ctx, "mkf.field <{d0, d2}, f16>");
        let bad_op = Operation::new(
            ctx,
            ReluOp::get_concrete_op_info(),
            vec![oob_ty],
            vec![a],
            vec![],
            0,
        );
        bad_op.insert_at_back(body, ctx);
        kernel.set_yield(ctx, vec![a]).expect_ok(ctx);

        assert_eq!(
            kernel_err(ctx, kernel),
            KernelVerifyErr::AxisOutOfBounds {
                axis: ax(2),
                num_axes: 2,
            }
        );
    }

    #[test]
    fn verify_rejects_cross_device_kernel() {
        let ctx = &mut Context::new();
        let x = parse_values(ctx, &["mkg.tensor <[B, 4096], f16, gpu:0>"])[0];
        let out_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:1>");
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        let kernel =
            KernelOp::new(ctx, vec![x], vec![out_ty], access.clone(), access).expect_ok(ctx);
        let a = kernel.get_body_block(ctx).deref(ctx).get_argument(0);
        kernel.set_yield(ctx, vec![a]).expect_ok(ctx);

        assert!(kernel.get_operation().deref(ctx).verify(ctx).is_err());
    }

    #[test]
    fn verify_rejects_yield_outside_kernel() {
        let ctx = &mut Context::new();
        let field_ty = parse_type(ctx, "mkf.field <{d0, d1}, f16>");

        let func_ty = FunctionType::get(ctx, vec![field_ty], vec![]);
        let func = FuncOp::new(ctx, Identifier::try_from("f").unwrap(), func_ty);
        let block = func.get_entry_block(ctx);
        let arg = block.deref(ctx).get_argument(0);
        let in_func = YieldOp::new(ctx, vec![arg]);
        in_func.get_operation().insert_at_back(block, ctx);

        let err = in_func.verify(ctx).unwrap_err();
        assert_eq!(
            err.err.downcast_ref::<KernelVerifyErr>(),
            Some(&KernelVerifyErr::YieldOutsideKernel)
        );

        let detached = YieldOp::new(ctx, vec![arg]);
        let err = detached.verify(ctx).unwrap_err();
        assert_eq!(
            err.err.downcast_ref::<KernelVerifyErr>(),
            Some(&KernelVerifyErr::YieldOutsideKernel)
        );
    }

    #[test]
    fn unique_device_returns_shared_device_or_none() {
        let ctx = &mut Context::new();

        // All boundary tensors on one device -> Some(gpu:0).
        let (same_dev, x) = simple_relu_kernel(ctx);
        assert_eq!(same_dev.unique_device(ctx), Some(Device::Gpu(0)));

        // Mixed devices across boundary -> None.
        let gpu1_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:1>");
        let access = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);
        let mixed =
            KernelOp::new(ctx, vec![x], vec![gpu1_ty], access.clone(), access).expect_ok(ctx);
        assert_eq!(mixed.unique_device(ctx), None);

        // Empty boundary (no operands, no results) -> None.
        let empty = KernelOp::new(
            ctx,
            vec![],
            vec![],
            AccessesAttr::new(vec![]),
            AccessesAttr::new(vec![]),
        )
        .expect_ok(ctx);
        assert_eq!(empty.unique_device(ctx), None);

        // Non-tensor boundary operand -> None.
        let non_tensor = parse_values(ctx, &["builtin.integer si64"]);
        let raw = Operation::new(
            ctx,
            KernelOp::get_concrete_op_info(),
            vec![],
            non_tensor,
            vec![],
            1,
        );
        let raw_kernel = Operation::get_op::<KernelOp>(raw, ctx).unwrap();
        assert_eq!(raw_kernel.unique_device(ctx), None);
    }

    #[test]
    fn is_elementwise_classifies_kernel_bodies() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let x_f32_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f32, gpu:0>");
        let vals = parse_values(
            ctx,
            &[
                "mkg.tensor <[B, 4096], f16, gpu:0>",
                "mkg.tensor <[4096, 4096], f16, gpu:0>",
            ],
        );
        let [x, w] = [vals[0], vals[1]];
        let id_acc = AccessesAttr::new(vec![am(vec![ae(0), ae(1)])]);

        // Flat elementwise chain (cast + relu + yield) -> true.
        let elem = KernelOp::new(ctx, vec![x], vec![x_f32_ty], id_acc.clone(), id_acc.clone())
            .expect_ok(ctx);
        let eb = elem.get_body_block(ctx);
        let ea = eb.deref(ctx).get_argument(0);
        let cast = CastOp::new(ctx, ea, DType::F32).expect_ok(ctx);
        cast.get_operation().insert_at_back(eb, ctx);
        let relu = ReluOp::new(ctx, cast.get_result_res(ctx)).expect_ok(ctx);
        relu.get_operation().insert_at_back(eb, ctx);
        elem.set_yield(ctx, vec![relu.get_result_res(ctx)])
            .expect_ok(ctx);
        assert!(elem.is_elementwise(ctx));

        // Yield-only pass-through (e.g. transpose/copy) -> vacuously true.
        let passthrough =
            KernelOp::new(ctx, vec![x], vec![x_ty], id_acc.clone(), id_acc.clone()).expect_ok(ctx);
        let pa = passthrough.get_body_block(ctx).deref(ctx).get_argument(0);
        passthrough.set_yield(ctx, vec![pa]).expect_ok(ctx);
        assert!(passthrough.is_elementwise(ctx));

        // Mixed body containing a non-elementwise op (`mkf.contract`) -> false.
        let matmul = KernelOp::new(
            ctx,
            vec![x, w],
            vec![x_f32_ty],
            AccessesAttr::new(vec![am(vec![ae(0), ae(2)]), am(vec![ae(2), ae(1)])]),
            id_acc.clone(),
        )
        .expect_ok(ctx);
        let mb = matmul.get_body_block(ctx);
        let [ma, mw] = [0, 1].map(|i| mb.deref(ctx).get_argument(i));
        let c = ContractOp::new(ctx, ma, mw, AxisSet::singleton(ax(2)), DType::F32).expect_ok(ctx);
        c.get_operation().insert_at_back(mb, ctx);
        let mr = ReluOp::new(ctx, c.get_result_res(ctx)).expect_ok(ctx);
        mr.get_operation().insert_at_back(mb, ctx);
        matmul
            .set_yield(ctx, vec![mr.get_result_res(ctx)])
            .expect_ok(ctx);
        assert!(!matmul.is_elementwise(ctx));

        // Body op carrying a nested region (`num_regions() != 0`) -> false.
        let with_region =
            KernelOp::new(ctx, vec![x], vec![x_ty], id_acc.clone(), id_acc.clone()).expect_ok(ctx);
        let rb = with_region.get_body_block(ctx);
        let ra = rb.deref(ctx).get_argument(0);
        let inner = KernelOp::new(ctx, vec![x], vec![x_ty], id_acc.clone(), id_acc).expect_ok(ctx);
        inner.get_operation().insert_at_back(rb, ctx);
        with_region.set_yield(ctx, vec![ra]).expect_ok(ctx);
        assert!(!with_region.is_elementwise(ctx));
    }
}
