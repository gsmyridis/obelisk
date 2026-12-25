//! Stage B (warp-specialized) operations: `mkt.channel`, `mkt.role`,
//! `mkt.role_end`, channel endpoints (`mkt.ch_acquire`, `mkt.ch_push`,
//! `mkt.ch_push_async`, `mkt.ch_pop`, `mkt.ch_release`), and explicit async
//! ops (`mkt.load_async`, `mkt.store_async`, `mkt.mma_async`, `mkt.write_page`,
//! `mkt.wait`).

use common::TypeExt;
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attributes::IdentifierAttr,
        op_interfaces::{
            IsTerminatorInterface, IsolatedFromAboveInterface, NOpdsInterface, NResultsInterface,
            OneRegionInterface, OneResultInterface, SingleBlockRegionInterface, SymbolOpInterface,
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
    r#type::{TypeHandle, Typed, TypedHandle},
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{
    attributes::{PadFill, PadFillAttr, RoleConfigAttr, TileOffsetAttr},
    ops::{
        ATTR_KEY_OFFSET, ATTR_KEY_PAD,
        graph::verify_isolated_from_above,
        tile::{verify_gbuf_slice, verify_mma_shapes_and_dtypes},
    },
    types::{ChannelRxType, ChannelTxType, PageType, TileType, TokenType},
};

// =======================================================================
// Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RoleOpErr {
    #[error("mkt.channel tx and rx types must match (depth, shape, dtype)")]
    ChannelEndpointMismatch,
    #[error("mkt.role is missing `cfg` attribute")]
    MissingRoleConfig,
    #[error("mkt.role body arguments must match operand types 1-to-1")]
    RoleBodyArgsMismatch,
    #[error("mkt.role operand {index} cannot be a linear type (mkt.page / mkt.token)")]
    LinearRoleOperand { index: usize },
    #[error("mkt.role body must end in mkt.role_end")]
    MissingRoleEnd,
    #[error("mkt.role body uses `{value}` defined outside the role (T1)")]
    RoleUsesOuterValue { value: String },
    #[error("{op_name} page type does not match channel page type")]
    ChannelPageTypeMismatch { op_name: &'static str },
    #[error("{op_name} expected mkt.page operand")]
    ExpectedPage { op_name: &'static str },
    #[error("{op_name} output page type must equal input page type")]
    PagePassThroughMismatch { op_name: &'static str },
    #[error("mkt.write_page tile shape/dtype must match page shape/dtype")]
    WritePageMismatch,
    #[error("mkt.read_page tile shape/dtype must match page shape/dtype")]
    ReadPageMismatch,
    #[error("mkt.mma_async result types must match (lhs, rhs, accum, mkt.token)")]
    MmaAsyncResultMismatch,
    #[error("mkt.wait operand 0 must have type mkt.token")]
    WaitMissingToken,
    #[error("mkt.wait carried operand {index} cannot be an mkt.token")]
    WaitCarriedToken { index: usize },
    #[error("mkt.wait result types must match carried operand types 1-to-1")]
    WaitResultMismatch,
}

// =======================================================================
// ChannelOp (`mkt.channel`)
// =======================================================================

/// Declares a bounded FIFO SMEM channel connecting one producer role (`tx`)
/// and one consumer role (`rx`).
#[pliron_op(
    name = "mkt.channel",
    format = "`: ` `(` type($0) `, ` type($1) `)`",
    results = (tx: ChannelTxType, rx: ChannelRxType),
    interfaces = [NOpdsInterface<0>, NResultsInterface<2>],
)]
#[derive(Debug)]
pub struct ChannelOp;

impl ChannelOp {
    pub fn new(ctx: &mut Context, depth: u32, page_ty: TypedHandle<PageType>) -> Result<Self> {
        let (shape, dtype) = {
            let p = page_ty.deref(ctx);
            (p.shape().to_vec(), p.dtype())
        };
        let tx = ChannelTxType::get(ctx, depth, shape.clone(), dtype);
        let rx = ChannelRxType::get(ctx, depth, shape, dtype);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![tx.into(), rx.into()],
            vec![],
            vec![],
            0,
        );
        let ch = Self { op };
        ch.verify(ctx)?;
        Ok(ch)
    }
}

impl Verify for ChannelOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let tx = ChannelTxType::of_value(ctx, self.get_result_tx(ctx))?;
        let rx = ChannelRxType::of_value(ctx, self.get_result_rx(ctx))?;
        if tx.depth() != rx.depth() || tx.shape() != rx.shape() || tx.dtype() != rx.dtype() {
            return verify_err!(self.loc(ctx), RoleOpErr::ChannelEndpointMismatch);
        }
        Ok(())
    }
}

// =======================================================================
// RoleOp (`mkt.role`) & RoleEndOp (`mkt.role_end`)
// =======================================================================

/// Isolated warp-specialized role block (`loader`, `consumer`, or `storer`)
/// with an explicit warp count and register budget (Criteria 4 & 8).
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
    /// Creates an `mkt.role` with an empty `^entry` block whose arguments match
    /// `operands` 1-to-1.
    pub fn new(
        ctx: &mut Context,
        name: Identifier,
        cfg: RoleConfigAttr,
        operands: Vec<Value>,
    ) -> Result<Self> {
        cfg.verify(ctx)?;
        let mut arg_tys = Vec::with_capacity(operands.len());
        for (index, &v) in operands.iter().enumerate() {
            let ty = v.get_type(ctx);
            if crate::types::is_linear_type(ctx, ty) {
                return verify_err!(
                    pliron::location::Location::Unknown,
                    RoleOpErr::LinearRoleOperand { index }
                );
            }
            arg_tys.push(ty);
        }

        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            operands,
            vec![],
            1,
        );
        let role = Self { op };
        role.set_symbol_name(ctx, name);
        role.set_attr_cfg(ctx, cfg);

        let entry = BasicBlock::new(ctx, Some(ident!("entry")), arg_tys);
        entry.insert_at_front(role.get_region(ctx), ctx);
        Ok(role)
    }

    pub fn get_entry_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }
}

impl Verify for RoleOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(cfg) = self.get_attr_cfg(ctx) else {
            return verify_err!(loc, RoleOpErr::MissingRoleConfig);
        };
        cfg.verify(ctx)?;
        drop(cfg);

        let opd_tys: Vec<TypeHandle> = self
            .get_operation()
            .deref(ctx)
            .operands()
            .map(|v| v.get_type(ctx))
            .collect();

        for (index, &ty) in opd_tys.iter().enumerate() {
            if crate::types::is_linear_type(ctx, ty) {
                return verify_err!(loc, RoleOpErr::LinearRoleOperand { index });
            }
        }

        let entry = self.get_entry_block(ctx);
        let arg_tys: Vec<TypeHandle> = entry
            .deref(ctx)
            .arguments()
            .map(|a| a.get_type(ctx))
            .collect();
        if arg_tys != opd_tys {
            return verify_err!(loc, RoleOpErr::RoleBodyArgsMismatch);
        }

        let Some(tail) = entry.deref(ctx).get_tail() else {
            return verify_err!(loc, RoleOpErr::MissingRoleEnd);
        };
        if !Operation::is_op::<RoleEndOp>(tail, ctx) {
            return verify_err!(loc, RoleOpErr::MissingRoleEnd);
        }

        verify_isolated_from_above(ctx, self.get_operation(), |loc, value| {
            verify_error!(loc, RoleOpErr::RoleUsesOuterValue { value })
        })
    }
}

/// Terminator of an `mkt.role` region.
#[pliron_op(
    name = "mkt.role_end",
    format = "",
    interfaces = [IsTerminatorInterface, NOpdsInterface<0>, NResultsInterface<0>],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct RoleEndOp;

impl RoleEndOp {
    pub fn new(ctx: &mut Context) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![], vec![], 0);
        Self { op }
    }
}

// =======================================================================
// Channel Operations (`acquire`, `push`, `push_async`, `pop`, `release`)
// =======================================================================

/// Acquires an empty linear SMEM page from channel producer endpoint `tx`.
#[pliron_op(
    name = "mkt.ch_acquire",
    format = "`(` $0 `) : ` type($0)",
    operands = (tx: ChannelTxType),
    results = (page: PageType),
    interfaces = [NOpdsInterface<1>, OneResultInterface],
)]
#[derive(Debug)]
pub struct ChAcquireOp;

impl ChAcquireOp {
    pub fn new(ctx: &mut Context, tx: Value) -> Result<Self> {
        let page_ty = ChannelTxType::of_value(ctx, tx)?.page_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![page_ty.into()],
            vec![tx],
            vec![],
            0,
        );
        let acq = Self { op };
        acq.verify(ctx)?;
        Ok(acq)
    }
}

impl Verify for ChAcquireOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let expected: TypeHandle = ChannelTxType::of_value(ctx, self.get_operand_tx(ctx))?
            .page_type(ctx)
            .into();
        if self.get_result_page(ctx).get_type(ctx) != expected {
            return verify_err!(
                self.loc(ctx),
                RoleOpErr::ChannelPageTypeMismatch {
                    op_name: "mkt.ch_acquire",
                }
            );
        }
        Ok(())
    }
}

/// Pushes a ready SMEM page onto channel producer endpoint `tx`.
#[pliron_op(
    name = "mkt.ch_push",
    format = "`(` $0 `, ` $1 `)`",
    operands = (tx: ChannelTxType, page: PageType),
    interfaces = [NOpdsInterface<2>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ChPushOp;

impl ChPushOp {
    pub fn new(ctx: &mut Context, tx: Value, page: Value) -> Result<Self> {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![tx, page],
            vec![],
            0,
        );
        let push = Self { op };
        push.verify(ctx)?;
        Ok(push)
    }
}

impl Verify for ChPushOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let expected: TypeHandle = ChannelTxType::of_value(ctx, self.get_operand_tx(ctx))?
            .page_type(ctx)
            .into();
        if self.get_operand_page(ctx).get_type(ctx) != expected {
            return verify_err!(
                self.loc(ctx),
                RoleOpErr::ChannelPageTypeMismatch {
                    op_name: "mkt.ch_push",
                }
            );
        }
        Ok(())
    }
}

/// Pushes an in-flight SMEM page together with its async completion token onto
/// `tx` (zero-stall TMA loader → consumer handoff).
#[pliron_op(
    name = "mkt.ch_push_async",
    format = "`(` $0 `, ` $1 `, ` $2 `)`",
    operands = (tx: ChannelTxType, page: PageType, token: TokenType),
    interfaces = [NOpdsInterface<3>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ChPushAsyncOp;

impl ChPushAsyncOp {
    pub fn new(ctx: &mut Context, tx: Value, page: Value, token: Value) -> Result<Self> {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![tx, page, token],
            vec![],
            0,
        );
        let push = Self { op };
        push.verify(ctx)?;
        Ok(push)
    }
}

impl Verify for ChPushAsyncOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let expected: TypeHandle = ChannelTxType::of_value(ctx, self.get_operand_tx(ctx))?
            .page_type(ctx)
            .into();
        if self.get_operand_page(ctx).get_type(ctx) != expected {
            return verify_err!(
                self.loc(ctx),
                RoleOpErr::ChannelPageTypeMismatch {
                    op_name: "mkt.ch_push_async",
                }
            );
        }
        Ok(())
    }
}

/// Pops a ready SMEM page from channel consumer endpoint `rx` (blocking until
/// any attached async token completes).
#[pliron_op(
    name = "mkt.ch_pop",
    format = "`(` $0 `) : ` type($0)",
    operands = (rx: ChannelRxType),
    results = (page: PageType),
    interfaces = [NOpdsInterface<1>, OneResultInterface],
)]
#[derive(Debug)]
pub struct ChPopOp;

impl ChPopOp {
    pub fn new(ctx: &mut Context, rx: Value) -> Result<Self> {
        let page_ty = ChannelRxType::of_value(ctx, rx)?.page_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![page_ty.into()],
            vec![rx],
            vec![],
            0,
        );
        let pop = Self { op };
        pop.verify(ctx)?;
        Ok(pop)
    }
}

impl Verify for ChPopOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let expected: TypeHandle = ChannelRxType::of_value(ctx, self.get_operand_rx(ctx))?
            .page_type(ctx)
            .into();
        if self.get_result_page(ctx).get_type(ctx) != expected {
            return verify_err!(
                self.loc(ctx),
                RoleOpErr::ChannelPageTypeMismatch {
                    op_name: "mkt.ch_pop",
                }
            );
        }
        Ok(())
    }
}

/// Releases a consumed SMEM page back to channel consumer endpoint `rx`.
#[pliron_op(
    name = "mkt.ch_release",
    format = "`(` $0 `, ` $1 `)`",
    operands = (rx: ChannelRxType, page: PageType),
    interfaces = [NOpdsInterface<2>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ChReleaseOp;

impl ChReleaseOp {
    pub fn new(ctx: &mut Context, rx: Value, page: Value) -> Result<Self> {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![rx, page],
            vec![],
            0,
        );
        let rel = Self { op };
        rel.verify(ctx)?;
        Ok(rel)
    }
}

impl Verify for ChReleaseOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let expected: TypeHandle = ChannelRxType::of_value(ctx, self.get_operand_rx(ctx))?
            .page_type(ctx)
            .into();
        if self.get_operand_page(ctx).get_type(ctx) != expected {
            return verify_err!(
                self.loc(ctx),
                RoleOpErr::ChannelPageTypeMismatch {
                    op_name: "mkt.ch_release",
                }
            );
        }
        Ok(())
    }
}

// =======================================================================
// Async Transfers (`mkt.load_async`, `mkt.store_async`)
// =======================================================================

/// Asynchronous HBM→SMEM page load (`mkt.load_async`).
///
/// Consumes `page` and returns `(in_flight_page, token)`.
#[pliron_op(
    name = "mkt.load_async",
    format = "`(` operands(CharSpace(`,`)) `) <offset = ` attr($offset, $TileOffsetAttr) `, pad = ` attr($pad, $PadFillAttr) `> : (` type($0) `, ` type($1) `)`",
    results = (page: PageType, token: TokenType),
    interfaces = [NResultsInterface<2>],
)]
#[derive(Debug)]
pub struct LoadAsyncOp;

impl LoadAsyncOp {
    pub fn new(
        ctx: &mut Context,
        gbuf: Value,
        page: Value,
        coords: Vec<Value>,
        offset: TileOffsetAttr,
        pad: PadFill,
    ) -> Result<Self> {
        let page_ty = page.get_type(ctx);
        let tok_ty: TypeHandle = TokenType::get(ctx).into();
        let mut operands = Vec::with_capacity(2 + coords.len());
        operands.push(gbuf);
        operands.push(page);
        operands.extend(coords);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![page_ty, tok_ty],
            operands,
            vec![],
            0,
        );
        let load = Self { op };
        load.set_attr_offset(ctx, offset);
        load.set_attr_pad(ctx, PadFillAttr::new(pad));
        load.verify(ctx)?;
        Ok(load)
    }

    pub fn get_attr_offset(&self, ctx: &Context) -> Option<TileOffsetAttr> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<TileOffsetAttr>(&ATTR_KEY_OFFSET)
            .cloned()
    }

    pub fn set_attr_offset(&self, ctx: &mut Context, offset: TileOffsetAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_OFFSET.clone(), offset);
    }

    pub fn get_attr_pad(&self, ctx: &Context) -> Option<PadFillAttr> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<PadFillAttr>(&ATTR_KEY_PAD)
            .cloned()
    }

    pub fn set_attr_pad(&self, ctx: &mut Context, pad: PadFillAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_PAD.clone(), pad);
    }

    pub fn gbuf(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    pub fn page(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    pub fn coord_operands(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(2).collect()
    }
}

impl Verify for LoadAsyncOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        if op_ref.get_num_operands() < 2 {
            return verify_err!(
                loc,
                RoleOpErr::ExpectedPage {
                    op_name: "mkt.load_async"
                }
            );
        }
        let gbuf = op_ref.get_operand(0);
        let in_page = op_ref.get_operand(1);
        let coords: Vec<Value> = op_ref.operands().skip(2).collect();
        drop(op_ref);

        let Ok(p) = PageType::of_value(ctx, in_page) else {
            return verify_err!(
                loc,
                RoleOpErr::ExpectedPage {
                    op_name: "mkt.load_async"
                }
            );
        };
        let (page_shape, page_dtype) = (p.shape().to_vec(), p.dtype());
        drop(p);

        if self.get_result_page(ctx).get_type(ctx) != in_page.get_type(ctx) {
            return verify_err!(
                loc,
                RoleOpErr::PagePassThroughMismatch {
                    op_name: "mkt.load_async"
                }
            );
        }

        let offset = self.get_attr_offset(ctx);
        verify_gbuf_slice(
            ctx,
            loc,
            "mkt.load_async",
            gbuf,
            &page_shape,
            page_dtype,
            &coords,
            offset.as_ref(),
        )
    }
}

/// Asynchronous SMEM→HBM page store (`mkt.store_async`).
///
/// Consumes `page` and returns `(in_flight_page, token)`.
#[pliron_op(
    name = "mkt.store_async",
    format = "`(` operands(CharSpace(`,`)) `) <offset = ` attr($offset, $TileOffsetAttr) `> : (` type($0) `, ` type($1) `)`",
    results = (page: PageType, token: TokenType),
    interfaces = [NResultsInterface<2>],
)]
#[derive(Debug)]
pub struct StoreAsyncOp;

impl StoreAsyncOp {
    pub fn new(
        ctx: &mut Context,
        page: Value,
        gbuf: Value,
        coords: Vec<Value>,
        offset: TileOffsetAttr,
    ) -> Result<Self> {
        let page_ty = page.get_type(ctx);
        let tok_ty: TypeHandle = TokenType::get(ctx).into();
        let mut operands = Vec::with_capacity(2 + coords.len());
        operands.push(page);
        operands.push(gbuf);
        operands.extend(coords);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![page_ty, tok_ty],
            operands,
            vec![],
            0,
        );
        let store = Self { op };
        store.set_attr_offset(ctx, offset);
        store.verify(ctx)?;
        Ok(store)
    }

    pub fn get_attr_offset(&self, ctx: &Context) -> Option<TileOffsetAttr> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<TileOffsetAttr>(&ATTR_KEY_OFFSET)
            .cloned()
    }

    pub fn set_attr_offset(&self, ctx: &mut Context, offset: TileOffsetAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_OFFSET.clone(), offset);
    }

    pub fn page(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    pub fn gbuf(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    pub fn coord_operands(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(2).collect()
    }
}

impl Verify for StoreAsyncOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        if op_ref.get_num_operands() < 2 {
            return verify_err!(
                loc,
                RoleOpErr::ExpectedPage {
                    op_name: "mkt.store_async"
                }
            );
        }
        let in_page = op_ref.get_operand(0);
        let gbuf = op_ref.get_operand(1);
        let coords: Vec<Value> = op_ref.operands().skip(2).collect();
        drop(op_ref);

        let Ok(p) = PageType::of_value(ctx, in_page) else {
            return verify_err!(
                loc,
                RoleOpErr::ExpectedPage {
                    op_name: "mkt.store_async"
                }
            );
        };
        let (page_shape, page_dtype) = (p.shape().to_vec(), p.dtype());
        drop(p);

        if self.get_result_page(ctx).get_type(ctx) != in_page.get_type(ctx) {
            return verify_err!(
                loc,
                RoleOpErr::PagePassThroughMismatch {
                    op_name: "mkt.store_async"
                }
            );
        }

        let offset = self.get_attr_offset(ctx);
        verify_gbuf_slice(
            ctx,
            loc,
            "mkt.store_async",
            gbuf,
            &page_shape,
            page_dtype,
            &coords,
            offset.as_ref(),
        )
    }
}

// =======================================================================
// MmaAsyncOp (`mkt.mma_async`)
// =======================================================================

/// Asynchronous SMEM-operand matrix multiply-accumulate (`mkt.mma_async`).
///
/// Consumes linear SMEM pages `(lhs, rhs)` and `accum` and returns
/// `(out_lhs, out_rhs, out_accum, token)`. Threading `lhs` and `rhs` through
/// `mkt.wait` prevents releasing an SMEM page while WGMMA/`tcgen05` is still
/// reading it (Criterion 3 + Criterion 5).
#[pliron_op(
    name = "mkt.mma_async",
    format = "`(` $0 `, ` $1 `, ` $2 `) : (` type($0) `, ` type($1) `, ` type($2) `, ` type($3) `)`",
    operands = (lhs: PageType, rhs: PageType, accum: TileType),
    results = (out_lhs: PageType, out_rhs: PageType, out_accum: TileType, token: TokenType),
    interfaces = [NOpdsInterface<3>, NResultsInterface<4>],
)]
#[derive(Debug)]
pub struct MmaAsyncOp;

impl MmaAsyncOp {
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, accum: Value) -> Result<Self> {
        let lhs_ty = lhs.get_type(ctx);
        let rhs_ty = rhs.get_type(ctx);
        let acc_ty = accum.get_type(ctx);
        let tok_ty: TypeHandle = TokenType::get(ctx).into();
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![lhs_ty, rhs_ty, acc_ty, tok_ty],
            vec![lhs, rhs, accum],
            vec![],
            0,
        );
        let mma = Self { op };
        mma.verify(ctx)?;
        Ok(mma)
    }
}

impl Verify for MmaAsyncOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let lhs = self.get_operand_lhs(ctx);
        let rhs = self.get_operand_rhs(ctx);
        let acc = self.get_operand_accum(ctx);

        if self.get_result_out_lhs(ctx).get_type(ctx) != lhs.get_type(ctx)
            || self.get_result_out_rhs(ctx).get_type(ctx) != rhs.get_type(ctx)
            || self.get_result_out_accum(ctx).get_type(ctx) != acc.get_type(ctx)
        {
            return verify_err!(loc, RoleOpErr::MmaAsyncResultMismatch);
        }

        let (ls, ld) = {
            let p = PageType::of_value(ctx, lhs)?;
            (p.shape().to_vec(), p.dtype())
        };
        let (rs, rd) = {
            let p = PageType::of_value(ctx, rhs)?;
            (p.shape().to_vec(), p.dtype())
        };
        let as_ = TileType::of_value(ctx, acc)?.shape().to_vec();
        verify_mma_shapes_and_dtypes(loc, &ls, ld, &rs, rd, &as_)
    }
}

// =======================================================================
// ReadPageOp (`mkt.read_page`) & WritePageOp (`mkt.write_page`)
// =======================================================================

/// Reads a page as a tile value (`mkt.read_page`), for math other than the MMA.
///
/// Returns the page unchanged and the tile it holds. Other readers do not
/// matter: a page an MMA is still reading may be read here too. The
/// tile is a value, so it stays valid after the page is released; a target that
/// reads the page lazily must keep it until the last use.
///
/// ```text
/// pa1, xa = mkt.read_page (pa) : (mkt.page <[128, 64], bf16>, mkt.tile <[128, 64], bf16>)
/// ```
#[pliron_op(
    name = "mkt.read_page",
    format = "`(` $0 `) : (` type($0) `, ` type($1) `)`",
    operands = (page: PageType),
    results = (out_page: PageType, tile: TileType),
    interfaces = [NOpdsInterface<1>, NResultsInterface<2>],
)]
#[derive(Debug)]
pub struct ReadPageOp;

impl ReadPageOp {
    pub fn new(ctx: &mut Context, page: Value) -> Result<Self> {
        let tile_ty = {
            let p = PageType::of_value(ctx, page)?;
            TileType::get(ctx, p.shape().to_vec(), p.dtype())
        };
        let page_ty = page.get_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![page_ty, tile_ty.into()],
            vec![page],
            vec![],
            0,
        );
        Ok(Self { op })
    }
}

impl Verify for ReadPageOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let op_name = "mkt.read_page";
        let page = self.get_operand_page(ctx);
        if self.get_result_out_page(ctx).get_type(ctx) != page.get_type(ctx) {
            return verify_err!(
                self.loc(ctx),
                RoleOpErr::PagePassThroughMismatch { op_name }
            );
        }
        let p = PageType::of_value(ctx, page)?;
        let t = TileType::of_value(ctx, self.get_result_tile(ctx))?;
        if p.shape() != t.shape() || p.dtype() != t.dtype() {
            return verify_err!(self.loc(ctx), RoleOpErr::ReadPageMismatch);
        }
        Ok(())
    }
}

/// Stages an on-chip tile into an owned linear SMEM page (`mkt.write_page`).
#[pliron_op(
    name = "mkt.write_page",
    format = "`(` $0 `, ` $1 `) : ` type($0)",
    operands = (tile: TileType, page: PageType),
    results = (out_page: PageType),
    interfaces = [NOpdsInterface<2>, OneResultInterface],
)]
#[derive(Debug)]
pub struct WritePageOp;

impl WritePageOp {
    pub fn new(ctx: &mut Context, tile: Value, page: Value) -> Result<Self> {
        let page_ty = page.get_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![page_ty],
            vec![tile, page],
            vec![],
            0,
        );
        let wp = Self { op };
        wp.verify(ctx)?;
        Ok(wp)
    }
}

impl Verify for WritePageOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let tile = self.get_operand_tile(ctx);
        let page = self.get_operand_page(ctx);
        if self.get_result_out_page(ctx).get_type(ctx) != page.get_type(ctx) {
            return verify_err!(
                loc,
                RoleOpErr::PagePassThroughMismatch {
                    op_name: "mkt.write_page"
                }
            );
        }
        let (ts, td) = {
            let t = TileType::of_value(ctx, tile)?;
            (t.shape().to_vec(), t.dtype())
        };
        let (ps, pd) = {
            let p = PageType::of_value(ctx, page)?;
            (p.shape().to_vec(), p.dtype())
        };
        if ts != ps || td != pd {
            return verify_err!(loc, RoleOpErr::WritePageMismatch);
        }
        Ok(())
    }
}

// =======================================================================
// WaitOp (`mkt.wait`)
// =======================================================================

/// Consumes an async [`TokenType`] and returns all carried values ready for use
/// or release (`mkt.wait`).
#[pliron_op(
    name = "mkt.wait",
    format = "`(` operands(CharSpace(`,`)) `) : ` typesig"
)]
#[derive(Debug)]
pub struct WaitOp;

impl WaitOp {
    pub fn new(ctx: &mut Context, token: Value, carried: Vec<Value>) -> Result<Self> {
        let res_tys: Vec<TypeHandle> = carried.iter().map(|v| v.get_type(ctx)).collect();
        let mut operands = Vec::with_capacity(1 + carried.len());
        operands.push(token);
        operands.extend(carried);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            res_tys,
            operands,
            vec![],
            0,
        );
        let wait = Self { op };
        wait.verify(ctx)?;
        Ok(wait)
    }

    pub fn token(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }
}

impl Verify for WaitOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        if op_ref.get_num_operands() == 0 {
            return verify_err!(loc, RoleOpErr::WaitMissingToken);
        }
        let tok_ty: TypeHandle = TokenType::get(ctx).into();
        if op_ref.get_operand(0).get_type(ctx) != tok_ty {
            return verify_err!(loc, RoleOpErr::WaitMissingToken);
        }
        let carried_tys: Vec<TypeHandle> =
            op_ref.operands().skip(1).map(|v| v.get_type(ctx)).collect();
        let res_tys: Vec<TypeHandle> = op_ref.results().map(|v| v.get_type(ctx)).collect();
        drop(op_ref);

        for (index, &ty) in carried_tys.iter().enumerate() {
            if ty == tok_ty {
                return verify_err!(loc, RoleOpErr::WaitCarriedToken { index });
            }
        }
        if carried_tys != res_tys {
            return verify_err!(loc, RoleOpErr::WaitResultMismatch);
        }
        Ok(())
    }
}
