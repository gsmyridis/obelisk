//! What an `mkt.role` does, and how many warps and registers it may use.

use common::keyword_enum;
use pliron::{
    common_traits::Verify, context::Context, derive::pliron_attr, result::Result, verify_err_noloc,
};

use super::AttrErr;

keyword_enum! {
    /// The part of a Task that a role takes over.
    pub enum RoleKind {
        /// Waits for Events and starts transfers from HBM to SMEM.
        Loader = "loader",
        /// Computes.
        Consumer = "consumer",
        /// Writes results to HBM and signals Events.
        Storer = "storer",
    }
    /// The word for this kind in the textual IR.
    keyword;
    from_keyword;
    parse as "`loader`, `consumer` or `storer`";
}

/// The resources a role may use.
///
/// The compiler cannot guarantee the register count, because the assembler of the GPU decides it.
/// It has to be checked in the assembled kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RoleBudget {
    pub warps: u32,
    /// Registers per thread.
    pub regs: u32,
}

impl RoleBudget {
    /// Creates a budget of `warps` warps with `regs` registers per thread.
    pub const fn new(warps: u32, regs: u32) -> Self {
        Self { warps, regs }
    }
}

/// The kind and budget of an `mkt.role`:
/// `mkt.role_cfg <kind = loader, warps = 1, regs = 40>`.
#[pliron_attr(
    name = "mkt.role_cfg",
    format = "`<kind = ` $kind `, warps = ` $warps `, regs = ` $regs `>`"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RoleConfigAttr {
    kind: RoleKind,
    warps: u32,
    regs: u32,
}

impl RoleConfigAttr {
    /// Creates the attribute.
    pub const fn new(kind: RoleKind, budget: RoleBudget) -> Self {
        let RoleBudget { warps, regs } = budget;
        Self { kind, warps, regs }
    }

    /// What the role does.
    pub const fn kind(self) -> RoleKind {
        self.kind
    }

    /// How many warps run the role.
    pub const fn warps(self) -> u32 {
        self.warps
    }

    /// How many registers each thread of the role may use.
    pub const fn regs(self) -> u32 {
        self.regs
    }
}

impl Verify for RoleConfigAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        if self.warps == 0 {
            return verify_err_noloc!(AttrErr::ZeroWarps { kind: self.kind });
        }
        if self.regs == 0 {
            return verify_err_noloc!(AttrErr::ZeroRegs { kind: self.kind });
        }
        Ok(())
    }
}
