//! Structured stream-loop control flow (`mkt.for`, `mkt.yield`).

use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::{
        IsTerminatorInterface, NResultsInterface, OneRegionInterface, SingleBlockRegionInterface,
    },
    common_traits::Verify,
    context::{Context, Ptr},
    derive::pliron_op,
    ident,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::{TypeHandle, Typed},
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    attributes::{BoundAttr, BoundExpr},
    types::{CoordType, is_linear_type},
};

// =======================================================================
// Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ControlOpErr {
    #[error("mkt.for is missing `bound` attribute")]
    MissingBound,
    #[error("mkt.for operand count ({operands}) does not match result count ({results})")]
    IterArgResultCountMismatch { operands: usize, results: usize },
    #[error("mkt.for iter_arg {index} type does not match result type")]
    IterArgResultTypeMismatch { index: usize },
    #[error("mkt.for iter_arg {index} cannot have linear type (mkt.page / mkt.token)")]
    LinearIterArg { index: usize },
    #[error("mkt.for body block args must be [mkt.coord, ...iter_args]")]
    ForBodyArgsMismatch,
    #[error("mkt.for body must end in mkt.yield matching its result types")]
    ForMissingOrMismatchedYield,
}

// =======================================================================
// ForOp (`mkt.for`)
// =======================================================================

/// Structured sequential stream loop (`0..bound`) with loop-carried
/// value-semantic `iter_args` (e.g. accumulator `mkt.tile`).
///
/// Linear types (`mkt.page`, `mkt.token`) cannot be carried across loop
/// iterations via `iter_args` (enforced by T2).
#[pliron_op(
    name = "mkt.for",
    format = "`(` operands(CharSpace(`,`)) `) <bound = ` attr($bound, $BoundAttr) `> : ` typesig ` ` region($0)",
    attributes = (bound: BoundAttr),
    interfaces = [OneRegionInterface, SingleBlockRegionInterface],
)]
#[derive(Debug)]
pub struct ForOp;

impl ForOp {
    /// Creates an `mkt.for` loop over `0..bound` carrying `iter_args`.
    ///
    /// The `^loop` body block has arguments `[step: mkt.coord, ...iter_args]`.
    pub fn new(ctx: &mut Context, bound: BoundExpr, iter_args: Vec<Value>) -> Result<Self> {
        let iter_tys: Vec<TypeHandle> = iter_args.iter().map(|v| v.get_type(ctx)).collect();
        for (index, &ty) in iter_tys.iter().enumerate() {
            if is_linear_type(ctx, ty) {
                return verify_err!(
                    pliron::location::Location::Unknown,
                    ControlOpErr::LinearIterArg { index }
                );
            }
        }

        let mut body_arg_tys = Vec::with_capacity(1 + iter_tys.len());
        body_arg_tys.push(CoordType::get(ctx).into());
        body_arg_tys.extend(iter_tys.iter().copied());

        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            iter_tys,
            iter_args,
            vec![],
            1,
        );
        let for_op = Self { op };
        for_op.set_attr_bound(ctx, BoundAttr::new(bound));

        let body = BasicBlock::new(ctx, Some(ident!("loop")), body_arg_tys);
        body.insert_at_front(for_op.get_region(ctx), ctx);
        Ok(for_op)
    }

    pub fn get_body_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }

    pub fn step_coord(&self, ctx: &Context) -> Value {
        self.get_body_block(ctx).deref(ctx).get_argument(0)
    }
}

impl Verify for ForOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(bound) = self.get_attr_bound(ctx) else {
            return verify_err!(loc, ControlOpErr::MissingBound);
        };
        bound.verify(ctx)?;
        drop(bound);

        let op_ref = self.get_operation().deref(ctx);
        let opd_tys: Vec<TypeHandle> = op_ref.operands().map(|v| v.get_type(ctx)).collect();
        let res_tys: Vec<TypeHandle> = op_ref.results().map(|v| v.get_type(ctx)).collect();
        drop(op_ref);

        if opd_tys.len() != res_tys.len() {
            return verify_err!(
                loc,
                ControlOpErr::IterArgResultCountMismatch {
                    operands: opd_tys.len(),
                    results: res_tys.len(),
                }
            );
        }
        for (index, (&o, &r)) in opd_tys.iter().zip(&res_tys).enumerate() {
            if o != r {
                return verify_err!(loc, ControlOpErr::IterArgResultTypeMismatch { index });
            }
            if is_linear_type(ctx, o) {
                return verify_err!(loc, ControlOpErr::LinearIterArg { index });
            }
        }

        let body = self.get_body_block(ctx);
        let arg_tys: Vec<TypeHandle> = body
            .deref(ctx)
            .arguments()
            .map(|a| a.get_type(ctx))
            .collect();
        let coord_ty: TypeHandle = CoordType::get(ctx).into();
        if arg_tys.len() != 1 + opd_tys.len()
            || arg_tys[0] != coord_ty
            || arg_tys[1..] != opd_tys[..]
        {
            return verify_err!(loc, ControlOpErr::ForBodyArgsMismatch);
        }

        let Some(tail) = body.deref(ctx).get_tail() else {
            return verify_err!(loc, ControlOpErr::ForMissingOrMismatchedYield);
        };
        if !Operation::is_op::<YieldOp>(tail, ctx) {
            return verify_err!(loc, ControlOpErr::ForMissingOrMismatchedYield);
        }
        let yield_tys: Vec<TypeHandle> = tail
            .deref(ctx)
            .operands()
            .map(|v| v.get_type(ctx))
            .collect();
        if yield_tys != res_tys {
            return verify_err!(loc, ControlOpErr::ForMissingOrMismatchedYield);
        }
        Ok(())
    }
}

// =======================================================================
// YieldOp (`mkt.yield`)
// =======================================================================

/// Region terminator for `mkt.for` and `mkt.tasks`.
#[pliron_op(
    name = "mkt.yield",
    format = "`(` operands(CharSpace(`,`)) `)`",
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct YieldOp;

impl YieldOp {
    pub fn new(ctx: &mut Context, operands: Vec<Value>) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            operands,
            vec![],
            0,
        );
        Self { op }
    }
}
