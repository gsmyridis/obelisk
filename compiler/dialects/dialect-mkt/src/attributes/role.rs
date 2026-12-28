//! What an `mkt.role` does, and how many warps and registers it may use.

use std::fmt;

use dialect_mks::attributes::keyword_parser;
use pliron::{
    combine::Parser,
    common_traits::Verify,
    context::Context,
    derive::pliron_attr,
    impl_printable_for_display,
    parsable::{Parsable, ParseResult, StateStream},
    result::Result,
    verify_err_noloc,
};

use super::AttrErr;

/// The part of a Task that a role takes over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoleKind {
    /// Waits for Events and starts transfers from HBM to SMEM.
    Loader,
    /// Computes.
    Consumer,
    /// Writes results to HBM and signals Events.
    Storer,
}

impl RoleKind {
    const ALL: [Self; 3] = [Self::Loader, Self::Consumer, Self::Storer];

    /// The word for this kind in the textual IR.
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Loader => "loader",
            Self::Consumer => "consumer",
            Self::Storer => "storer",
        }
    }
}

impl fmt::Display for RoleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.keyword())
    }
}

impl_printable_for_display!(RoleKind);

impl Parsable for RoleKind {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        keyword_parser("`loader`, `consumer` or `storer`", |word| {
            Self::ALL.into_iter().find(|kind| kind.keyword() == word)
        })
        .parse_stream(state_stream)
        .into()
    }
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
