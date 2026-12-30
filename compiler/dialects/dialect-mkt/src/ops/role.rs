//! `mkt.role`: one of the sequential programs that share a Stage B Task.

use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attributes::IdentifierAttr,
        op_interfaces::{
            IsTerminatorInterface, IsolatedFromAboveInterface, NOpdsInterface, NResultsInterface,
            OneRegionInterface, SingleBlockRegionInterface, SymbolOpInterface,
        },
    },
    common_traits::Verify,
    context::{Context, Ptr},
    derive::pliron_op,
    ident,
    identifier::Identifier,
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
    attributes::RoleConfigAttr,
    ops::{graph::arg_types, isolation::verify_isolated},
    types::is_linear_type,
};

// =======================================================================
// Errors
// =======================================================================

/// Structural errors of `mkt.role`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RoleErr {
    #[error("mkt.role is missing `cfg` attribute")]
    MissingConfig,
    #[error("mkt.role body arguments must match operand types 1-to-1")]
    BodyArgsMismatch,
    #[error("mkt.role operand {index} cannot be a linear type (mkt.page / mkt.token)")]
    LinearOperand { index: usize },
    #[error("mkt.role body must end in mkt.role_end")]
    MissingRoleEnd,
}

// =======================================================================
// RoleOp (`mkt.role`) and RoleEndOp (`mkt.role_end`)
// =======================================================================

/// A sequential program that runs on its own warps, at the same time as the other roles of the
/// Task.
///
/// A role sees only its operands, which are buffers, Events, coordinates and channel ends. A page
/// or token cannot be an operand: the only way from one role to another is through a channel.
///
/// ```text
/// mkt.role @loader (x, w, i, j, a_tx, b_tx) <kind = loader, warps = 1, regs = 40> { ... }
/// ```
#[pliron_op(
    name = "mkt.role",
    format = "`@` attr($builtin_sym_name, $IdentifierAttr) ` (` operands(CharSpace(`,`)) `) ` attr($cfg, $RoleConfigAttr) ` ` region($0)",
    attributes = (cfg: RoleConfigAttr),
    interfaces = [
        OneRegionInterface,
        SingleBlockRegionInterface,
        SymbolOpInterface,
        IsolatedFromAboveInterface,
        NResultsInterface<0>,
    ],
)]
#[derive(Debug)]
pub struct RoleOp;

impl RoleOp {
    /// Creates a role with an empty body, whose block arguments stand for `operands` in order.
    ///
    /// # Errors
    ///
    /// Returns an error if the budget has a zero or an operand is linear.
    pub fn new(
        ctx: &mut Context,
        name: Identifier,
        cfg: RoleConfigAttr,
        operands: Vec<Value>,
    ) -> Result<Self> {
        cfg.verify(ctx)?;
        let arg_tys: Vec<TypeHandle> = operands.iter().map(|v| v.get_type(ctx)).collect();
        if let Some(index) = arg_tys.iter().position(|&ty| is_linear_type(ctx, ty)) {
            return verify_err_noloc!(RoleErr::LinearOperand { index });
        }

        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], operands, vec![], 1);
        let role = Self { op };
        role.set_symbol_name(ctx, name);
        role.set_attr_cfg(ctx, cfg);

        let entry = BasicBlock::new(ctx, Some(ident!("entry")), arg_tys);
        entry.insert_at_front(role.get_region(ctx), ctx);
        Ok(role)
    }

    /// The kind of the role and its budget.
    ///
    /// # Panics
    ///
    /// Panics if the op has no `cfg`, which its verifier rejects.
    pub fn config(&self, ctx: &Context) -> RoleConfigAttr {
        *self.get_attr_cfg(ctx).expect("a verified RoleOp has a cfg")
    }

    /// The block that the role runs.
    pub fn get_entry_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }
}

impl Verify for RoleOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(cfg) = self.get_attr_cfg(ctx) else {
            return verify_err!(loc, RoleErr::MissingConfig);
        };
        cfg.verify(ctx)?;

        let op = self.get_operation().deref(ctx);
        let operand_tys: Vec<TypeHandle> = op.operands().map(|v| v.get_type(ctx)).collect();
        if let Some(index) = operand_tys.iter().position(|&ty| is_linear_type(ctx, ty)) {
            return verify_err!(loc, RoleErr::LinearOperand { index });
        }

        let entry = self.get_entry_block(ctx);
        if arg_types(ctx, entry) != operand_tys {
            return verify_err!(loc, RoleErr::BodyArgsMismatch);
        }
        let tail = entry.deref(ctx).get_tail();
        if !tail.is_some_and(|tail| Operation::is_op::<RoleEndOp>(tail, ctx)) {
            return verify_err!(loc, RoleErr::MissingRoleEnd);
        }

        verify_isolated(ctx, self.get_operation())
    }
}

/// Ends the body of an `mkt.role`.
#[pliron_op(
    name = "mkt.role_end",
    format = "",
    interfaces = [IsTerminatorInterface, NOpdsInterface<0>, NResultsInterface<0>],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct RoleEndOp;

impl RoleEndOp {
    /// Creates the op.
    pub fn new(ctx: &mut Context) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![], vec![], 0);
        Self { op }
    }
}
