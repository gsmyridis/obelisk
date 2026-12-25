//! **T2:** every SMEM page and async token is used exactly once, in order, and
//! never touched while a transfer or an MMA still owns it.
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
//! Readers do not disturb each other, so a page in `Reading` may start another
//! `mma_async` / `store_async`, which adds its token to the set, and may be read
//! with `read_page`. It is `Ready` again once every token has been waited for.
//!
//! Tiles are ordinary SSA values, but `mma_async` returns an accumulator that is
//! still being written, so an in-flight tile may only be used by its `wait`.

use std::collections::{HashMap, HashSet, VecDeque};

use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    location::Location,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
    verify_err,
};

use super::{MktVerifyErr, op_id_string};
use crate::{
    ops::{
        ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ForOp, LoadAsyncOp, MmaAsyncOp,
        ReadPageOp, StoreAsyncOp, WaitOp, WritePageOp,
    },
    types::{PageType, is_linear_type},
};

/// Which channel endpoint a page was taken from, and so where it must go back.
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
    /// The `ch_acquire` / `ch_pop` result this page started as (its ring slot).
    slot: Value,
    state: PageState,
}

/// State that nested blocks share with their parent.
#[derive(Default)]
struct RoleState {
    /// Slots held per channel endpoint, oldest first. The ring hands slots out
    /// and takes them back in order, so only the oldest may leave.
    held: HashMap<Value, VecDeque<Value>>,
    /// Accumulator tiles returned by an MMA, with its token. Such a value names
    /// the unfinished sum forever; the finished one is the result of the wait.
    tiles_in_flight: HashMap<Value, Value>,
}

/// Pages and tokens defined in the block being walked. A nested block starts
/// with an empty scope: using an outer page inside a loop would use it once per
/// iteration.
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
    for i in 0..op_ref.get_num_results() {
        let res = op_ref.get_result(i);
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
                    MktVerifyErr::LeakedLinearValue { op_name, kind }
                );
            }
            uses => {
                return verify_err!(
                    op_ref.loc().clone(),
                    MktVerifyErr::DoubleUsedLinearValue {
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
    let loc = op.deref(ctx).loc().clone();
    let name = op_id_string(ctx, op);
    let bad = |detail: &'static str| -> Result<()> {
        verify_err!(
            loc.clone(),
            MktVerifyErr::InvalidPageLifecycle {
                op_name: name.clone(),
                detail,
            }
        )
    };

    if let Some(wait) = Operation::get_op::<WaitOp>(op, ctx) {
        return visit_wait(ctx, wait, scope, role, loc, &name);
    }

    // Only `mkt.wait` may touch a tile that an MMA is still writing.
    let operands: Vec<Value> = op.deref(ctx).operands().collect();
    if operands
        .iter()
        .any(|v| role.tiles_in_flight.contains_key(v))
    {
        return bad("tile is still being written by mkt.mma_async; wait on its token first");
    }

    if let Some(acq) = Operation::get_op::<ChAcquireOp>(op, ctx) {
        take_slot(
            scope,
            role,
            Endpoint::Tx(acq.get_operand_tx(ctx)),
            acq.get_result_page(ctx),
            PageState::Empty,
        );
    } else if let Some(pop) = Operation::get_op::<ChPopOp>(op, ctx) {
        take_slot(
            scope,
            role,
            Endpoint::Rx(pop.get_operand_rx(ctx)),
            pop.get_result_page(ctx),
            PageState::Ready,
        );
    } else if let Some(push) = Operation::get_op::<ChPushOp>(op, ctx) {
        let to = Endpoint::Tx(push.get_operand_tx(ctx));
        let page = page_of(scope, push.get_operand_page(ctx), &loc, &name)?;
        if page.state != PageState::Ready {
            return bad("page is empty or still in flight");
        }
        give_back(role, page, to, &loc, &name)?;
    } else if let Some(push) = Operation::get_op::<ChPushAsyncOp>(op, ctx) {
        let to = Endpoint::Tx(push.get_operand_tx(ctx));
        let page_val = push.get_operand_page(ctx);
        let token = push.get_operand_token(ctx);
        let page = page_of(scope, page_val, &loc, &name)?;
        if page.state != PageState::Filling(token) || !scope.tokens.remove(&token) {
            return bad("token does not belong to the load filling this page");
        }
        give_back(role, page, to, &loc, &name)?;
    } else if let Some(rel) = Operation::get_op::<ChReleaseOp>(op, ctx) {
        let to = Endpoint::Rx(rel.get_operand_rx(ctx));
        let page = page_of(scope, rel.get_operand_page(ctx), &loc, &name)?;
        if page.state != PageState::Ready {
            return bad("page is still in flight; wait on its token first");
        }
        give_back(role, page, to, &loc, &name)?;
    } else if let Some(load) = Operation::get_op::<LoadAsyncOp>(op, ctx) {
        let page = page_of(scope, load.page(ctx), &loc, &name)?;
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
        let page = page_of(scope, wp.get_operand_page(ctx), &loc, &name)?;
        if page.state != PageState::Empty {
            return bad("write needs a freshly acquired page");
        }
        let state = PageState::Ready;
        scope
            .pages
            .insert(wp.get_result_out_page(ctx), Page { state, ..page });
    } else if let Some(store) = Operation::get_op::<StoreAsyncOp>(op, ctx) {
        let page = page_of(scope, store.page(ctx), &loc, &name)?;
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
        let page = page_of(scope, read.get_operand_page(ctx), &loc, &name)?;
        if !is_readable(&page) {
            return bad("read needs a popped page");
        }
        scope.pages.insert(read.get_result_out_page(ctx), page);
    } else if let Some(mma) = Operation::get_op::<MmaAsyncOp>(op, ctx) {
        let lhs = page_of(scope, mma.get_operand_lhs(ctx), &loc, &name)?;
        let rhs = page_of(scope, mma.get_operand_rhs(ctx), &loc, &name)?;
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
            return verify_err!(loc, MktVerifyErr::InvalidLinearConsumer { op_name: name });
        }
        if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            walk(ctx, for_op.get_body_block(ctx), role)?;
        }
    }
    Ok(())
}

/// `mkt.wait` must carry exactly the values that become free with its token: the
/// accumulator the MMA wrote and every page that nothing else is still using. A
/// value left out would stay in flight forever, an extra one would be called
/// ready too early.
fn visit_wait(
    ctx: &Context,
    wait: WaitOp,
    scope: &mut BlockScope,
    role: &RoleState,
    loc: Location,
    name: &str,
) -> Result<()> {
    let token = wait.token(ctx);
    let (carried, results): (Vec<Value>, Vec<Value>) = {
        let op_ref = wait.get_operation().deref(ctx);
        (0..op_ref.get_num_results())
            .map(|i| (op_ref.get_operand(1 + i), op_ref.get_result(i)))
            .unzip()
    };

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
        return verify_err!(
            loc,
            MktVerifyErr::InvalidPageLifecycle {
                op_name: name.to_string(),
                detail: "wait must carry exactly the values its token frees, in the same block",
            }
        );
    }
    for (before, &after) in carried.iter().zip(&results) {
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

/// Returns a page to its channel, checking it is the right one and the oldest held.
fn give_back(
    role: &mut RoleState,
    page: Page,
    to: Endpoint,
    loc: &Location,
    name: &str,
) -> Result<()> {
    if page.from != to {
        return verify_err!(
            loc.clone(),
            MktVerifyErr::PageChannelMismatch {
                op_name: name.to_string()
            }
        );
    }
    let held = role.held.entry(to.channel()).or_default();
    if held.front() != Some(&page.slot) {
        return verify_err!(
            loc.clone(),
            MktVerifyErr::InvalidPageLifecycle {
                op_name: name.to_string(),
                detail: "pages must leave a channel endpoint in the order they were taken",
            }
        );
    }
    held.pop_front();
    Ok(())
}

/// `out` names `page` from here on, with one more reader.
fn start_read(scope: &mut BlockScope, token: Value, out: Value, mut page: Page) {
    match &mut page.state {
        PageState::Reading(tokens) => tokens.push(token),
        state => *state = PageState::Reading(vec![token]),
    }
    scope.pages.insert(out, page);
    scope.tokens.insert(token);
}

/// Takes the page named `page` out of the scope. The op that consumes it puts
/// it back under the name of its result.
fn page_of(scope: &mut BlockScope, page: Value, loc: &Location, name: &str) -> Result<Page> {
    match scope.pages.remove(&page) {
        Some(p) => Ok(p),
        None => verify_err!(
            loc.clone(),
            MktVerifyErr::InvalidPageLifecycle {
                op_name: name.to_string(),
                detail: "page is not defined earlier in the same block",
            }
        ),
    }
}
