//! Takes a Stage A Task body apart, and rejects the shapes that have no specialization yet.

use std::collections::HashMap;

use pliron::{
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    operation::Operation,
    result::Result,
    value::Value,
};

use super::unsupported;
use crate::{
    attributes::BoundExpr,
    ops::{
        EventSignalOp, EventWaitOp, ForOp, LoadTileOp, MmaOp, ReadIndexOp, StoreTileOp, TasksOp,
        TileReduceOp, TileZeroOp, YieldOp, is_tile_math,
    },
};

/// The ops of a Stage A Task body, by what happens to them.
///
/// ```text
/// event_wait*, read_index*                 -> loader
/// load_tile* (once per Task)               -> loader, and the consumer pops them after the loop
/// tile math*, tile_zero*                   -> consumer
/// for { event_wait*, load_tile*            -> loader
///       (mma | tile_reduce | math)* }      -> consumer
/// tile math*                               -> consumer
/// store_tile*, event_signal*               -> storer
/// ```
pub(super) struct StageATask {
    pub(super) waits: Vec<EventWaitOp>,
    /// The positions that loads take from HBM. They are read after all `waits`.
    pub(super) reads: Vec<ReadIndexOp>,
    pub(super) loads: Vec<LoadTileOp>,
    pub(super) zeros: Vec<TileZeroOp>,
    /// Tile math outside the loop, in program order.
    pub(super) math: Vec<Ptr<Operation>>,
    pub(super) stream: StreamLoop,
    pub(super) stores: Vec<StoreTileOp>,
    pub(super) signals: Vec<EventSignalOp>,
    /// The terminator. Roles and channels go before it.
    pub(super) end: Ptr<Operation>,
}

/// The ops of the stream loop.
pub(super) struct StreamLoop {
    pub(super) op: ForOp,
    pub(super) waits: Vec<EventWaitOp>,
    pub(super) loads: Vec<LoadTileOp>,
    pub(super) mmas: Vec<MmaOp>,
    /// Everything else, including `tile_reduce`, in program order.
    pub(super) math: Vec<Ptr<Operation>>,
}

impl StageATask {
    /// Sorts the ops in the body of `task`.
    ///
    /// # Errors
    ///
    /// Returns an error if there is not exactly one stream loop, or an op that no role can take.
    pub(super) fn parse(ctx: &Context, task: TasksOp) -> Result<Self> {
        let mut waits = Vec::new();
        let mut reads = Vec::new();
        let mut loads = Vec::new();
        let mut zeros = Vec::new();
        let mut math = Vec::new();
        let mut stream = None;
        let mut stores = Vec::new();
        let mut signals = Vec::new();
        let mut end = None;
        for op in task.get_body_block(ctx).iter(ctx) {
            if let Some(o) = Operation::get_op::<EventWaitOp>(op, ctx) {
                waits.push(o);
            } else if let Some(o) = Operation::get_op::<ReadIndexOp>(op, ctx) {
                reads.push(o);
            } else if let Some(o) = Operation::get_op::<LoadTileOp>(op, ctx) {
                loads.push(o);
            } else if let Some(o) = Operation::get_op::<TileZeroOp>(op, ctx) {
                zeros.push(o);
            } else if is_tile_math(ctx, op) {
                math.push(op);
            } else if let Some(o) = Operation::get_op::<ForOp>(op, ctx) {
                if stream.replace(StreamLoop::parse(ctx, o)?).is_some() {
                    return unsupported("multiple stream loops in one task are not supported");
                }
            } else if let Some(o) = Operation::get_op::<StoreTileOp>(op, ctx) {
                stores.push(o);
            } else if let Some(o) = Operation::get_op::<EventSignalOp>(op, ctx) {
                signals.push(o);
            } else if Operation::is_op::<YieldOp>(op, ctx) {
                end = Some(op);
            } else {
                return unsupported("unexpected Stage-A op at task top level");
            }
        }
        let Some(stream) = stream else {
            return unsupported("Stage-A task missing mkt.for stream loop");
        };
        Ok(Self {
            waits,
            reads,
            loads,
            zeros,
            math,
            stream,
            stores,
            signals,
            end: end.expect("verified TasksOp has a terminator"),
        })
    }
}

impl StreamLoop {
    fn parse(ctx: &Context, op: ForOp) -> Result<Self> {
        let body = op.get_body_block(ctx);
        let mut this = Self {
            op,
            waits: Vec::new(),
            loads: Vec::new(),
            mmas: Vec::new(),
            math: Vec::new(),
        };
        for inner in body.iter(ctx) {
            if let Some(o) = Operation::get_op::<EventWaitOp>(inner, ctx) {
                this.waits.push(o);
            } else if let Some(o) = Operation::get_op::<LoadTileOp>(inner, ctx) {
                this.loads.push(o);
            } else if let Some(o) = Operation::get_op::<MmaOp>(inner, ctx) {
                this.mmas.push(o);
            } else if is_tile_math(ctx, inner) {
                this.math.push(inner);
            } else if !Operation::is_op::<YieldOp>(inner, ctx) {
                return unsupported("unexpected op inside Stage-A mkt.for");
            }
        }
        if this.mmas.is_empty() {
            return unsupported("Stage-A mkt.for missing mkt.mma");
        }
        this.check_accumulators(ctx)?;
        Ok(this)
    }

    /// Checks that every tile the loop carries is the running sum of one reduction: only that
    /// reduction reads it, and its result is what the loop carries on. Then the reductions of one
    /// step do not depend on each other and may overlap.
    fn check_accumulators(&self, ctx: &Context) -> Result<()> {
        let body = self.op.get_body_block(ctx);
        let next: Vec<Value> = {
            let tail = body
                .deref(ctx)
                .get_tail()
                .expect("verified ForOp has yield");
            tail.deref(ctx).operands().collect()
        };
        let mut sums: HashMap<Value, Value> = self
            .mmas
            .iter()
            .map(|m| (m.get_operand_accum(ctx), m.get_result_res(ctx)))
            .collect();
        for &op in &self.math {
            if let Some(o) = Operation::get_op::<TileReduceOp>(op, ctx) {
                sums.insert(o.get_operand_accum(ctx), o.get_result_res(ctx));
            }
        }
        for (acc, next) in body.deref(ctx).arguments().skip(1).zip(next) {
            if sums.get(&acc) != Some(&next) || acc.num_uses(ctx) != 1 {
                return unsupported(
                    "every value carried by the stream loop must be the running sum of one reduction",
                );
            }
        }
        Ok(())
    }

    /// The index of the load that produces `tile`, if one does.
    pub(super) fn load_index(&self, ctx: &Context, tile: Value) -> Option<usize> {
        self.loads
            .iter()
            .position(|ld| ld.get_result_tile(ctx) == tile)
    }

    /// The number of steps.
    pub(super) fn bound(&self, ctx: &Context) -> BoundExpr {
        let bound = self.op.get_attr_bound(ctx);
        bound.expect("verified ForOp has bound").bound().clone()
    }
}
