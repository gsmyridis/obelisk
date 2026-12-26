//! The stream loop: `mkt.for`, and `mkt.yield`, which also ends the body of an `mkt.tasks`.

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
    verify_err, verify_err_noloc,
};
use thiserror::Error;

use crate::{
    attributes::{BoundExpr, TripCountAttr},
    ops::graph::arg_types,
    types::{CoordType, is_linear_type},
};

// =======================================================================
// Errors
// =======================================================================

/// Structural errors of `mkt.for`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ForErr {
    #[error("mkt.for is missing `bound` attribute")]
    MissingBound,
    #[error("mkt.for result types must match its iter_arg types 1-to-1")]
    ResultMismatch,
    #[error("mkt.for iter_arg {index} cannot have linear type (mkt.page / mkt.token)")]
    LinearIterArg { index: usize },
    #[error("mkt.for body block args must be [mkt.coord, ...iter_args]")]
    BodyArgsMismatch,
    #[error("mkt.for body must end in mkt.yield matching its result types")]
    MissingOrMismatchedYield,
}

// =======================================================================
// ForOp (`mkt.for`)
// =======================================================================

/// Runs its body once per stream step, in order.
///
/// The operands (`iter_args`) are the values that the first step starts from. Each step gets the
/// current step and those values as block arguments, and yields the values for the next step. The
/// results are what the last step yields. A page or token cannot be carried from one step to the
/// next.
///
/// ```text
/// total = mkt.for (zero) <bound = 64> : (mkt.tile <[128, 128], f32>) -> (mkt.tile <[128, 128], f32>) {
///   ^loop(k: mkt.coord , acc: mkt.tile <[128, 128], f32>):
///     ...;
///     mkt.yield (next)
/// }
/// ```
#[pliron_op(
    name = "mkt.for",
    format = "`(` operands(CharSpace(`,`)) `) <bound = ` attr($bound, $TripCountAttr) `> : ` typesig ` ` region($0)",
    attributes = (bound: TripCountAttr),
    interfaces = [OneRegionInterface, SingleBlockRegionInterface],
)]
#[derive(Debug)]
pub struct ForOp;

impl ForOp {
    /// Creates a loop of `bound` steps with an empty body.
    ///
    /// # Errors
    ///
    /// Returns an error if one of `iter_args` is linear.
    pub fn new(ctx: &mut Context, bound: BoundExpr, iter_args: Vec<Value>) -> Result<Self> {
        let iter_tys: Vec<TypeHandle> = iter_args.iter().map(|v| v.get_type(ctx)).collect();
        if let Some(index) = iter_tys.iter().position(|&ty| is_linear_type(ctx, ty)) {
            return verify_err_noloc!(ForErr::LinearIterArg { index });
        }

        let body_tys = body_arg_types(ctx, &iter_tys);
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, iter_tys, iter_args, vec![], 1);
        let for_op = Self { op };
        for_op.set_attr_bound(ctx, TripCountAttr::new(bound));

        let body = BasicBlock::new(ctx, Some(ident!("loop")), body_tys);
        body.insert_at_front(for_op.get_region(ctx), ctx);
        Ok(for_op)
    }

    /// The block that each step runs.
    pub fn get_body_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }

    /// The current step, as the body sees it.
    pub fn step_coord(&self, ctx: &Context) -> Value {
        self.get_body_block(ctx).deref(ctx).get_argument(0)
    }
}

/// The current step, followed by the carried values.
fn body_arg_types(ctx: &Context, iter_tys: &[TypeHandle]) -> Vec<TypeHandle> {
    let step = CoordType::get(ctx).into();
    [step].into_iter().chain(iter_tys.iter().copied()).collect()
}

impl Verify for ForOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(bound) = self.get_attr_bound(ctx) else {
            return verify_err!(loc, ForErr::MissingBound);
        };
        bound.verify(ctx)?;

        let op = self.get_operation().deref(ctx);
        let iter_tys: Vec<TypeHandle> = op.operands().map(|v| v.get_type(ctx)).collect();
        if !op
            .results()
            .map(|v| v.get_type(ctx))
            .eq(iter_tys.iter().copied())
        {
            return verify_err!(loc, ForErr::ResultMismatch);
        }
        if let Some(index) = iter_tys.iter().position(|&ty| is_linear_type(ctx, ty)) {
            return verify_err!(loc, ForErr::LinearIterArg { index });
        }

        let body = self.get_body_block(ctx);
        if arg_types(ctx, body) != body_arg_types(ctx, &iter_tys) {
            return verify_err!(loc, ForErr::BodyArgsMismatch);
        }
        let yields_iter_tys = body.deref(ctx).get_tail().is_some_and(|tail| {
            let yielded = tail.deref(ctx);
            Operation::is_op::<YieldOp>(tail, ctx)
                && yielded.operands().map(|v| v.get_type(ctx)).eq(iter_tys)
        });
        if !yields_iter_tys {
            return verify_err!(loc, ForErr::MissingOrMismatchedYield);
        }
        Ok(())
    }
}

// =======================================================================
// YieldOp (`mkt.yield`)
// =======================================================================

/// Ends the body of an `mkt.for`, with the values for the next step, or the body of an
/// `mkt.tasks`, without values.
#[pliron_op(
    name = "mkt.yield",
    format = "`(` operands(CharSpace(`,`)) `)`",
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct YieldOp;

impl YieldOp {
    /// Creates the op.
    pub fn new(ctx: &mut Context, operands: Vec<Value>) -> Self {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], operands, vec![], 0);
        Self { op }
    }
}
