//! **T2:** every SMEM page and token is used exactly once, in order, and never touched while a
//! transfer or an MMA still uses it.
//!
//! A page moves through four states:
//!
//! ```text
//! ch_acquire ─► Empty ──write_page──► Ready ──ch_push───────► (gone)
//!                 └────load_async───► Filling(tok) ──ch_push_async(tok)► (gone)
//! ch_pop ─────► Ready ──store_async / mma_async──► Reading{tok}
//!                 ▲                                    │
//!                 └──────────── wait(tok, ..) ◄────────┘
//! Ready ──ch_release──► (gone)
//! ```
//!
//! Readers do not disturb each other. So a page in `Reading` may go into another `mma_async` or
//! `store_async`, which adds its token to the set, and `read_page` may read it. The page is `Ready`
//! again once every token has been waited for.
//!
//! Tiles are ordinary SSA values. But the accumulator that `mma_async` returns is still being
//! written, so only the `wait` for that MMA may use it.

use std::collections::{HashMap, HashSet, VecDeque};

use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
    verify_err,
};

use super::{GraphVerifyErr, op_id_string};
use crate::{
    ops::{
        ChannelAcquireOp, ChannelPopOp, ChannelPushAsyncOp, ChannelPushOp, ChannelReleaseOp, ForOp,
        LoadAsyncOp, MmaAsyncOp, ReadPageOp, StoreAsyncOp, WaitOp, WritePageOp,
    },
    types::{PageType, is_linear_type},
};

/// The end of a channel that a page was taken from, and has to go back to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Tx(Value),
    Rx(Value),
}

impl Endpoint {
    fn channel(self) -> Value {
        match self {
            Self::Tx(v) | Self::Rx(v) => v,
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
enum PageState {
    Empty,
    /// The transfer with this token is writing the page.
    Filling(Value),
    Ready,
    /// The transfers and MMAs with these tokens are reading the page.
    Reading(Vec<Value>),
}

#[derive(Clone)]
struct Page {
    from: Endpoint,
    /// The result of the `ch_acquire` or `ch_pop` that took the page. It stands for the slot.
    slot: Value,
    state: PageState,
}

/// What a nested block shares with the block around it.
#[derive(Default)]
struct RoleState {
    /// The slots that the role holds from each end of a channel, oldest first. The ring takes
    /// slots back in the order in which it hands them out, so only the oldest may leave.
    held: HashMap<Value, VecDeque<Value>>,
    /// The accumulators that an MMA returned, each with the token of the MMA. Such a value always
    /// stands for the unfinished sum. The finished one is a result of the wait.
    tiles_in_flight: HashMap<Value, Value>,
}

/// The pages and tokens of the block that is being walked. A nested block starts without any,
/// because a page from outside of a loop would be used once per step.
#[derive(Default)]
struct BlockScope {
    pages: HashMap<Value, Page>,
    tokens: HashSet<Value>,
}

/// Checks T2 for one `mkt.role` body.
pub(super) fn verify_role_linearity(ctx: &Context, entry: Ptr<BasicBlock>) -> Result<()> {
    walk(ctx, entry, &mut RoleState::default())
}

fn walk(ctx: &Context, block: Ptr<BasicBlock>, role: &mut RoleState) -> Result<()> {
    let mut scope = BlockScope::default();
    let ops: Vec<Ptr<Operation>> = block.deref(ctx).iter(ctx).collect();
    for op in ops {
        check_single_use(ctx, op)?;
        visit(ctx, op, &mut scope, role)?;
    }
    Ok(())
}

fn check_single_use(ctx: &Context, op: Ptr<Operation>) -> Result<()> {
    let op_ref = op.deref(ctx);
    for res in op_ref.results() {
        let ty = res.get_type(ctx);
        if !is_linear_type(ctx, ty) {
            continue;
        }
        let kind = if ty.deref(ctx).is::<PageType>() {
            "mkt.page"
        } else {
            "mkt.token"
        };
        let op_name = op_id_string(ctx, op);
        match res.num_uses(ctx) {
            1 => {}
            0 => {
                return verify_err!(
                    op_ref.loc().clone(),
                    GraphVerifyErr::LeakedLinearValue { op_name, kind }
                );
            }
            uses => {
                return verify_err!(
                    op_ref.loc().clone(),
                    GraphVerifyErr::DoubleUsedLinearValue {
                        op_name,
                        kind,
                        uses
                    }
                );
            }
        }
    }
    Ok(())
}

fn visit(
    ctx: &Context,
    op: Ptr<Operation>,
    scope: &mut BlockScope,
    role: &mut RoleState,
) -> Result<()> {
    let bad = |detail| lifecycle_err(ctx, op, detail);

    if let Some(wait) = Operation::get_op::<WaitOp>(op, ctx) {
        return visit_wait(ctx, wait, scope, role);
    }

    // Only `mkt.wait` may touch a tile that an MMA is still writing.
    let operands: Vec<Value> = op.deref(ctx).operands().collect();
    if operands
        .iter()
        .any(|v| role.tiles_in_flight.contains_key(v))
    {
        return bad("tile is still being written by mkt.mma_async; wait on its token first");
    }

    if let Some(acq) = Operation::get_op::<ChannelAcquireOp>(op, ctx) {
        take_slot(
            scope,
            role,
            Endpoint::Tx(acq.get_operand_tx(ctx)),
            acq.get_result_page(ctx),
            PageState::Empty,
        );
    } else if let Some(pop) = Operation::get_op::<ChannelPopOp>(op, ctx) {
        take_slot(
            scope,
            role,
            Endpoint::Rx(pop.get_operand_rx(ctx)),
            pop.get_result_page(ctx),
            PageState::Ready,
        );
    } else if let Some(push) = Operation::get_op::<ChannelPushOp>(op, ctx) {
        let to = Endpoint::Tx(push.get_operand_tx(ctx));
        let page = take_page(ctx, op, scope, push.get_operand_page(ctx))?;
        if page.state != PageState::Ready {
            return bad("page is empty or still in flight");
        }
        give_back(ctx, op, role, page, to)?;
    } else if let Some(push) = Operation::get_op::<ChannelPushAsyncOp>(op, ctx) {
        let to = Endpoint::Tx(push.get_operand_tx(ctx));
        let page_val = push.get_operand_page(ctx);
        let token = push.get_operand_token(ctx);
        let page = take_page(ctx, op, scope, page_val)?;
        if page.state != PageState::Filling(token) || !scope.tokens.remove(&token) {
            return bad("token does not belong to the load filling this page");
        }
        give_back(ctx, op, role, page, to)?;
    } else if let Some(rel) = Operation::get_op::<ChannelReleaseOp>(op, ctx) {
        let to = Endpoint::Rx(rel.get_operand_rx(ctx));
        let page = take_page(ctx, op, scope, rel.get_operand_page(ctx))?;
        if page.state != PageState::Ready {
            return bad("page is still in flight; wait on its token first");
        }
        give_back(ctx, op, role, page, to)?;
    } else if let Some(load) = Operation::get_op::<LoadAsyncOp>(op, ctx) {
        let page = take_page(ctx, op, scope, load.page(ctx))?;
        if page.state != PageState::Empty {
            return bad("load needs a freshly acquired page");
        }
        let token = load.get_result_token(ctx);
        let state = PageState::Filling(token);
        scope.tokens.insert(token);
        scope
            .pages
            .insert(load.get_result_page(ctx), Page { state, ..page });
    } else if let Some(wp) = Operation::get_op::<WritePageOp>(op, ctx) {
        let page = take_page(ctx, op, scope, wp.get_operand_page(ctx))?;
        if page.state != PageState::Empty {
            return bad("write needs a freshly acquired page");
        }
        let state = PageState::Ready;
        scope
            .pages
            .insert(wp.get_result_out_page(ctx), Page { state, ..page });
    } else if let Some(store) = Operation::get_op::<StoreAsyncOp>(op, ctx) {
        let page = take_page(ctx, op, scope, store.page(ctx))?;
        if !is_readable(&page) {
            return bad("store needs a popped page");
        }
        start_read(
            scope,
            store.get_result_token(ctx),
            store.get_result_page(ctx),
            page,
        );
    } else if let Some(read) = Operation::get_op::<ReadPageOp>(op, ctx) {
        let page = take_page(ctx, op, scope, read.get_operand_page(ctx))?;
        if !is_readable(&page) {
            return bad("read needs a popped page");
        }
        scope.pages.insert(read.get_result_out_page(ctx), page);
    } else if let Some(mma) = Operation::get_op::<MmaAsyncOp>(op, ctx) {
        let lhs = take_page(ctx, op, scope, mma.get_operand_lhs(ctx))?;
        let rhs = take_page(ctx, op, scope, mma.get_operand_rhs(ctx))?;
        if !is_readable(&lhs) || !is_readable(&rhs) {
            return bad("operands must be popped pages");
        }
        let token = mma.get_result_token(ctx);
        start_read(scope, token, mma.get_result_out_lhs(ctx), lhs);
        start_read(scope, token, mma.get_result_out_rhs(ctx), rhs);
        role.tiles_in_flight
            .insert(mma.get_result_out_accum(ctx), token);
    } else {
        // Every other op must leave pages and tokens alone.
        if operands
            .iter()
            .any(|v| is_linear_type(ctx, v.get_type(ctx)))
        {
            let op_name = op_id_string(ctx, op);
            return verify_err!(
                op.deref(ctx).loc().clone(),
                GraphVerifyErr::InvalidLinearConsumer { op_name }
            );
        }
        if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            walk(ctx, for_op.get_body_block(ctx), role)?;
        }
    }
    Ok(())
}

/// Checks that `wait` carries exactly the values that become free with its token: the accumulator
/// that the MMA wrote, and every page that nothing else uses any more. A value that is left out
/// would stay in flight forever, and one too many would count as ready too early.
fn visit_wait(ctx: &Context, wait: WaitOp, scope: &mut BlockScope, role: &RoleState) -> Result<()> {
    let token = wait.token(ctx);
    let wait_op = wait.get_operation();
    let carried: Vec<Value> = wait_op.deref(ctx).operands().skip(1).collect();

    let known = scope.tokens.remove(&token);
    let mut freed: HashSet<Value> = HashSet::new();
    for (&value, page) in &mut scope.pages {
        match &mut page.state {
            PageState::Filling(t) if *t == token => {
                page.state = PageState::Ready;
                freed.insert(value);
            }
            PageState::Reading(tokens) if tokens.contains(&token) => {
                tokens.retain(|&t| t != token);
                if tokens.is_empty() {
                    page.state = PageState::Ready;
                    freed.insert(value);
                }
            }
            _ => {}
        }
    }
    freed.extend(
        role.tiles_in_flight
            .iter()
            .filter(|&(_, &t)| t == token)
            .map(|(&tile, _)| tile),
    );

    if !known || carried.len() != freed.len() || !carried.iter().all(|v| freed.contains(v)) {
        let detail = "wait must carry exactly the values its token frees, in the same block";
        return lifecycle_err(ctx, wait_op, detail);
    }
    for (before, after) in carried.iter().zip(wait_op.deref(ctx).results()) {
        if let Some(page) = scope.pages.remove(before) {
            scope.pages.insert(after, page);
        }
    }
    Ok(())
}

fn is_readable(page: &Page) -> bool {
    matches!(page.from, Endpoint::Rx(_))
        && matches!(page.state, PageState::Ready | PageState::Reading(_))
}

fn take_slot(
    scope: &mut BlockScope,
    role: &mut RoleState,
    from: Endpoint,
    slot: Value,
    state: PageState,
) {
    role.held.entry(from.channel()).or_default().push_back(slot);
    scope.pages.insert(slot, Page { from, slot, state });
}

/// Gives `page` back through `op`, and checks that it came from there and is the oldest one held.
fn give_back(
    ctx: &Context,
    op: Ptr<Operation>,
    role: &mut RoleState,
    page: Page,
    to: Endpoint,
) -> Result<()> {
    if page.from != to {
        let op_name = op_id_string(ctx, op);
        return verify_err!(
            op.deref(ctx).loc().clone(),
            GraphVerifyErr::PageChannelMismatch { op_name }
        );
    }
    let held = role.held.entry(to.channel()).or_default();
    if held.front() != Some(&page.slot) {
        let detail = "pages must leave a channel endpoint in the order they were taken";
        return lifecycle_err(ctx, op, detail);
    }
    held.pop_front();
    Ok(())
}

/// Adds the reader with this token to `page`, which is called `out` from here on.
fn start_read(scope: &mut BlockScope, token: Value, out: Value, mut page: Page) {
    match &mut page.state {
        PageState::Reading(tokens) => tokens.push(token),
        state => *state = PageState::Reading(vec![token]),
    }
    scope.pages.insert(out, page);
    scope.tokens.insert(token);
}

/// Takes `page`, an operand of `op`, out of the scope. If `op` returns the page, it has to be put
/// back under the name of that result.
fn take_page(
    ctx: &Context,
    op: Ptr<Operation>,
    scope: &mut BlockScope,
    page: Value,
) -> Result<Page> {
    match scope.pages.remove(&page) {
        Some(page) => Ok(page),
        None => lifecycle_err(ctx, op, "page is not defined earlier in the same block"),
    }
}

fn lifecycle_err<T>(ctx: &Context, op: Ptr<Operation>, detail: &'static str) -> Result<T> {
    let op_name = op_id_string(ctx, op);
    verify_err!(
        op.deref(ctx).loc().clone(),
        GraphVerifyErr::InvalidPageLifecycle { op_name, detail }
    )
}
