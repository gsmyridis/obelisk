//! Channels: how the roles of a Task pass SMEM pages to each other.
//!
//! A channel is a ring of pages with one producer role and one consumer role. A page goes around
//! like this:
//!
//! ```text
//! producer (mkt.tx):  ch_acquire ─► fill ─► ch_push or ch_push_async ─┐
//!     ▲                                                               ▼
//!     └───────────── ch_release ◄─ use ◄─ ch_pop :(mkt.rx) consumer ──┘
//! ```
//!
//! `ch_acquire` blocks while no page is free and `ch_pop` while no page is filled. The others never
//! block.

use common::TypeExt;
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, NResultsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::{Typed, TypedHandle},
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::types::{ChannelRxType, ChannelTxType, PageType, TokenType};

// =======================================================================
// Errors
// =======================================================================

/// Type errors of the channel ops.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ChannelErr {
    #[error("mkt.channel tx and rx types must match (depth, shape, dtype)")]
    EndpointMismatch,
    #[error("{op_name} page type does not match channel page type")]
    PageTypeMismatch { op_name: String },
}

/// Implements `Verify`: the page that the op takes from or gives to a channel is of the channel's
/// page type.
macro_rules! verify_page_type {
    ($op:ident, $endpoint_ty:ident, $endpoint:ident, $page:ident) => {
        impl Verify for $op {
            fn verify(&self, ctx: &Context) -> Result<()> {
                let endpoint = $endpoint_ty::of_value(ctx, self.$endpoint(ctx))?;
                let page_ty = endpoint.page_type(ctx).into();
                if self.$page(ctx).get_type(ctx) != page_ty {
                    let op_name = Operation::get_opid(self.get_operation(), ctx).to_string();
                    return verify_err!(self.loc(ctx), ChannelErr::PageTypeMismatch { op_name });
                }
                Ok(())
            }
        }
    };
}

// =======================================================================
// ChannelOp (`mkt.channel`)
// =======================================================================

/// Creates a channel and returns its two ends. Each one goes to exactly one role.
///
/// ```text
/// a_tx, a_rx = mkt.channel : (mkt.tx <4, [128, 64], f16>, mkt.rx <4, [128, 64], f16>)
/// ```
#[pliron_op(
    name = "mkt.channel",
    format = "`: ` `(` type($0) `, ` type($1) `)`",
    results = (tx: ChannelTxType, rx: ChannelRxType),
    interfaces = [NOpdsInterface<0>, NResultsInterface<2>],
)]
#[derive(Debug)]
pub struct ChannelOp;

impl ChannelOp {
    /// Creates a channel with `depth` pages of type `page_ty`.
    pub fn new(ctx: &mut Context, depth: u32, page_ty: TypedHandle<PageType>) -> Self {
        let (shape, dtype) = {
            let page = page_ty.deref(ctx);
            (page.shape().to_vec(), page.dtype())
        };
        let tx = ChannelTxType::get(ctx, depth, shape.clone(), dtype);
        let rx = ChannelRxType::get(ctx, depth, shape, dtype);
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![tx.into(), rx.into()], vec![], vec![], 0);
        Self { op }
    }
}

impl Verify for ChannelOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let tx = ChannelTxType::of_value(ctx, self.get_result_tx(ctx))?;
        let rx = ChannelRxType::of_value(ctx, self.get_result_rx(ctx))?;
        if tx.depth() != rx.depth() || tx.page_type(ctx) != rx.page_type(ctx) {
            return verify_err!(self.loc(ctx), ChannelErr::EndpointMismatch);
        }
        Ok(())
    }
}

// =======================================================================
// Producer Side: ChannelAcquireOp, ChannelPushOp and ChannelPushAsyncOp
// =======================================================================

/// Takes an empty page from a channel (`mkt.ch_acquire`). Blocks until one is free.
#[pliron_op(
    name = "mkt.ch_acquire",
    format = "`(` $0 `) : ` type($0)",
    operands = (tx: ChannelTxType),
    results = (page: PageType),
    interfaces = [NOpdsInterface<1>, OneResultInterface],
)]
#[derive(Debug)]
pub struct ChannelAcquireOp;

impl ChannelAcquireOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `tx` is not the producer end of a channel.
    pub fn new(ctx: &mut Context, tx: Value) -> Result<Self> {
        let page_ty = ChannelTxType::of_value(ctx, tx)?.page_type(ctx);
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![page_ty.into()], vec![tx], vec![], 0);
        Ok(Self { op })
    }
}

verify_page_type!(
    ChannelAcquireOp,
    ChannelTxType,
    get_operand_tx,
    get_result_page
);

/// Hands a filled page to the consumer (`mkt.ch_push`).
#[pliron_op(
    name = "mkt.ch_push",
    format = "`(` $0 `, ` $1 `)`",
    operands = (tx: ChannelTxType, page: PageType),
    interfaces = [NOpdsInterface<2>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ChannelPushOp;

impl ChannelPushOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `page` is not of the channel's page type.
    pub fn new(ctx: &mut Context, tx: Value, page: Value) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], vec![tx, page], vec![], 0);
        let push = Self { op };
        push.verify(ctx)?;
        Ok(push)
    }
}

verify_page_type!(
    ChannelPushOp,
    ChannelTxType,
    get_operand_tx,
    get_operand_page
);

/// Hands a page to the consumer while a load still fills it (`mkt.ch_push_async`).
///
/// The token goes with the page. The producer continues at once, and the consumer's `mkt.ch_pop`
/// waits for the load.
#[pliron_op(
    name = "mkt.ch_push_async",
    format = "`(` $0 `, ` $1 `, ` $2 `)`",
    operands = (tx: ChannelTxType, page: PageType, token: TokenType),
    interfaces = [NOpdsInterface<3>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ChannelPushAsyncOp;

impl ChannelPushAsyncOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `page` is not of the channel's page type.
    pub fn new(ctx: &mut Context, tx: Value, page: Value, token: Value) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], vec![tx, page, token], vec![], 0);
        let push = Self { op };
        push.verify(ctx)?;
        Ok(push)
    }
}

verify_page_type!(
    ChannelPushAsyncOp,
    ChannelTxType,
    get_operand_tx,
    get_operand_page
);

// =======================================================================
// Consumer Side: ChannelPopOp and ChannelReleaseOp
// =======================================================================

/// Takes the oldest page that was pushed (`mkt.ch_pop`). Blocks until there is one and the load
/// that fills it has finished.
#[pliron_op(
    name = "mkt.ch_pop",
    format = "`(` $0 `) : ` type($0)",
    operands = (rx: ChannelRxType),
    results = (page: PageType),
    interfaces = [NOpdsInterface<1>, OneResultInterface],
)]
#[derive(Debug)]
pub struct ChannelPopOp;

impl ChannelPopOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `rx` is not the consumer end of a channel.
    pub fn new(ctx: &mut Context, rx: Value) -> Result<Self> {
        let page_ty = ChannelRxType::of_value(ctx, rx)?.page_type(ctx);
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![page_ty.into()], vec![rx], vec![], 0);
        Ok(Self { op })
    }
}

verify_page_type!(ChannelPopOp, ChannelRxType, get_operand_rx, get_result_page);

/// Gives a page back to the producer, which may overwrite it (`mkt.ch_release`).
#[pliron_op(
    name = "mkt.ch_release",
    format = "`(` $0 `, ` $1 `)`",
    operands = (rx: ChannelRxType, page: PageType),
    interfaces = [NOpdsInterface<2>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ChannelReleaseOp;

impl ChannelReleaseOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `page` is not of the channel's page type.
    pub fn new(ctx: &mut Context, rx: Value, page: Value) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], vec![rx, page], vec![], 0);
        let release = Self { op };
        release.verify(ctx)?;
        Ok(release)
    }
}

verify_page_type!(
    ChannelReleaseOp,
    ChannelRxType,
    get_operand_rx,
    get_operand_page
);
