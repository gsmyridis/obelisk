//! MKT (`mktgraph`): the program that the SMs run, as Tasks and Events on an abstract machine.
//!
//! `mks` decides how each kernel is cut into Tasks. This crate writes those Tasks down: what each
//! one loads, computes and stores, and which Events it waits for and signals. Tensors have
//! become HBM buffers, and nothing here names an instruction of a particular GPU. A
//! verifier proves the program free of races and deadlocks before `mkgen` emits code for it.
//!
//! # Two stages
//!
//! The same dialect holds a graph in two forms:
//!
//! - **Stage A:** the body of a Task is sequential: wait, load, compute, store, signal.
//! - **Stage B:** the body is split into **roles** that run at the same time on different warps. The
//!   loader fills SMEM pages, the consumer computes and the storer writes results back. They
//!   exchange pages through channels.
//!
//! ```text
//! mkt.graph @g <inputs = 3> {
//!   ^graph(x: mkt.gbuffer <[B, 512], f16, gpu:0>, ...):
//!     h  = mkt.alloca : mkt.gbuffer <[B, 512], f16, gpu:0>;
//!     ev = mkt.events <trigger = [uniform(1), uniform(1)]> : mkt.events <[cdiv(B, 128), 4]>;
//!     mkt.tasks @first (x, w1, h, ev) <grid = [cdiv(B, 128), 4]> { ... };
//!     mkt.tasks @second (h, ev, w2, y) <grid = [cdiv(B, 128), 4]> {
//!       ^second(i: mkt.coord, j: mkt.coord, h_: ..., ev_: ..., w2_: ..., y_: ...):
//!         zero = mkt.tile_zero : mkt.tile <[128, 128], f32>;
//!         sum = mkt.for (zero) <bound = 8> : ... {
//!           ^loop(k: mkt.coord, acc: mkt.tile <[128, 128], f32>):
//!             mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;
//!             a = mkt.load_tile (h_, i, k) <offset = [c0 * 128, c1 * 64]> : ...;
//!             b = mkt.load_tile (w2_, k, j) <offset = [c0 * 64, c1 * 128]> : ...;
//!             next = mkt.mma (a, b, acc) : mkt.tile <[128, 128], f32>;
//!             mkt.yield (next)
//!         };
//!         out = mkt.tile_cast (sum) : mkt.tile <[128, 128], f16>;
//!         mkt.store_tile (out, y_, i, j) <offset = [c0 * 128, c1 * 128]>;
//!         mkt.yield ()
//!     }
//! }
//! ```
//!
//! `@second` is a grid of Tasks in Stage A. `i` and `j` are the coordinates of a Task, and `c0`,
//! `c1` in an offset or Event coordinate are the coordinate operands of the op. `cdiv(B, 128)` is
//! `B / 128`, rounded up. `src/verify/testdata/two_layer.mkt` has the whole graph with `@first`
//! in Stage B.
//!
//! # Ops
//!
//! | Ops | Stage | Meaning |
//! | --- | --- | --- |
//! | `mkt.graph`, `mkt.alloca`, `mkt.events`, `mkt.tasks` | both | The graph, its HBM buffers, grids of Events, and grids of Tasks |
//! | `mkt.for`, `mkt.yield` | both | A loop over stream steps that carries tiles |
//! | `mkt.part_step` | both | Which step of a whole Task a step of one of its parts is |
//! | `mkt.event_wait`, `mkt.event_signal` | both | Wait for an Event, or advance it |
//! | `mkt.read_index` | both | Read one integer from HBM, as the position of a load |
//! | `mkt.tile_*` | both | Math on tiles ([`TileMathOpInterface`]), and `mkt.tile_zero` |
//! | `mkt.load_tile`, `mkt.mma` | A | Load and multiply, one after the other |
//! | `mkt.store_tile` | both | Store a tile. In Stage B only partial results, which need no SMEM page |
//! | `mkt.gather_rows`, `mkt.decode_attn`, `mkt.argmax_rows`, `mkt.top_k_softmax_rows` | A | A whole Task in one op ([`StructuredTaskOpInterface`]). They are not specialized |
//! | `mkt.decode_attn_part`, `mkt.decode_attn_merge`, `mkt.argmax_part`, `mkt.argmax_merge` | A | The same for an `mkt.decode_attn` or `mkt.argmax_rows` that several SMs share |
//! | `mkt.channel`, `mkt.role`, `mkt.role_end` | B | A FIFO of pages, and the roles it connects |
//! | `mkt.ch_acquire`, `ch_push`, `ch_push_async`, `ch_pop`, `ch_release` | B | Take a page from an end of a channel, and give it back |
//! | `mkt.load_async`, `mkt.mma_async`, `mkt.store_async`, `mkt.wait` | B | Start a transfer or MMA, and wait for its token |
//! | `mkt.read_page`, `mkt.write_page` | B | Copy between a page and a tile |
//!
//! # Types and attributes
//!
//! | Type | A value is |
//! | --- | --- |
//! | `mkt.gbuffer` ([`HbmBufferType`]) | A logical HBM buffer. Its shape may have symbols |
//! | `mkt.events` ([`EventsType`]) | A grid of Events. Its shape may have symbols |
//! | `mkt.coord` ([`CoordType`]) | A coordinate of a Task in its grid, a stream step, or a position read from HBM |
//! | `mkt.tile` ([`TileType`]) | A tile in registers, or wherever the target keeps accumulators |
//! | `mkt.page` ([`PageType`]) | The right to use one SMEM page. Linear: used exactly once |
//! | `mkt.token` ([`TokenType`]) | The receipt of an asynchronous op. Linear |
//! | `mkt.tx`, `mkt.rx` ([`ChannelTxType`], [`ChannelRxType`]) | An end of a channel, with depth and page shape |
//!
//! Offsets, Event coordinates, bounds and trigger counts are [`attributes`], not arithmetic ops, so
//! the verifier and `mkgen` read them directly.
//!
//! # Passes, in order
//!
//! 1. [`lower_mks_to_mkt`] turns a scheduled `mkg.graph` into Stage A.
//! 2. [`warp_specialize_graph`] turns Stage A into Stage B.
//! 3. [`split_reductions`](mod@passes::split_reductions) lets several SMs share a Task, if there are
//!    fewer Tasks than SMs. A target runs it, because it needs the number of SMs.
//!
//! All finish with [`verify_mkt_graph`]. It guarantees, for every value of the symbolic sizes:
//!
//! | Rule | Guarantee |
//! | --- | --- |
//! | T1 | Roles share values only through channels, and each end of a channel has one owner |
//! | T2 | Pages and tokens are used once, in order, and never while something else uses them |
//! | T3 | The roles of a Task finish and leave their channels empty |
//! | T4 | Every load from HBM sees finished data, and every Event fires |
//! | T5 | Sizes, counts, strides and budgets are positive |
//!
//! # Where things are
//!
//! | Module | Holds |
//! | --- | --- |
//! | [`types`], [`attributes`] | The tables above |
//! | [`ops`] | One file per group of ops |
//! | [`passes::lower_mks`] | Buffers, Events, and one file each for the Tasks of kernels and of structured ops |
//! | [`passes::warp_specialize`] | Taking a Stage A body apart, choosing channels, writing roles |
//! | [`mod@passes::split_reductions`] | One file each for matrix products (Split-K), attention (Split-KV), and argmax |
//! | [`verify`] | T1 to T4, with one file for each of T2, T3 and T4. T5 is checked by types, attributes and ops |
//!
//! `docs/Design.md` is the specification, with the contract that `mkgen` lowers each op by.

pub mod attributes;
pub use attributes::{
    AttentionConfigAttr, AttrErr, BoundExpr, CombinerAttr, DimEventCoord, DimTileOffset,
    DimTriggerCount, DimsAttr, EventCoordAttr, GridBoundsAttr, NumInputsAttr, RoleBudget,
    RoleConfigAttr, RoleKind, TileOffsetAttr, TileSizeAttr, TriggerCountsAttr, TripCountAttr,
};

pub mod ops;
pub use ops::{
    AllocBufferOp, ArgmaxMergeOp, ArgmaxPartOp, ArgmaxRowsOp, AttentionMergeOp, AttentionPartOp,
    ChannelAcquireOp, ChannelOp, ChannelPopOp, ChannelPushAsyncOp, ChannelPushOp, ChannelReleaseOp,
    DecodeAttentionOp, DimFootprint, EventAccessOp, EventSignalOp, EventWaitOp, EventsOp, ForOp,
    GatherRowsOp, GraphOp, HbmAccess, HbmAccessKind, LoadAsyncOp, LoadTileOp, MmaAsyncOp, MmaOp,
    PartStepOp, ReadIndexOp, ReadPageOp, RoleEndOp, RoleOp, StoreAsyncOp, StoreTileOp,
    StructuredTaskOpInterface, TasksOp, TileAddOp, TileBroadcastOp, TileCastOp, TileConstOp,
    TileMathOpInterface, TileMaxOp, TileMinOp, TileMulOp, TileReduceOp, TileReluOp, TileRsqrtOp,
    TileSigmoidOp, TileSiluOp, TileZeroOp, TopKSoftmaxRowsOp, TransferOp, WaitOp, WritePageOp,
    YieldOp, is_tile_math,
};

pub mod passes;
pub use passes::{
    LowerMksErr, SplitConfig, SplitReductionsErr, WarpSpecializeConfig, WarpSpecializeErr,
    lower_mks_to_mkt, split_reductions, warp_specialize_graph,
};

#[cfg(test)]
mod test_util;

pub mod types;
pub use types::{
    ChannelRxType, ChannelTxType, CoordType, EventsType, HbmBufferType, PageType, TileType,
    TokenType, TypeErr, is_linear_type,
};

pub mod verify;
pub use verify::{
    GraphVerifyErr, is_task_product, is_task_structured, is_task_warp_specialized, verify_mkt_graph,
};
