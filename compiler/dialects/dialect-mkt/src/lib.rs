//! MKT (`mktgraph`) dialect: target-neutral megakernel execution IR.
//!
//! Combines two progressive levels inside one dialect:
//! - **Stage A (Inter-SM tGraph):** logical HBM buffers (`mkt.gbuffer`),
//!   parametric Event grids (`mkt.events`), and parametric Task
//!   grids (`mkt.tasks`) with sequential tiled bodies.
//! - **Stage B (Intra-SM Warp Specialization):** isolated `mkt.role` blocks
//!   (`loader`, `consumer`, `storer`) communicating through bounded FIFO
//!   `mkt.channel`s of linear SMEM `mkt.page`s and explicit async `mkt.token`s.

pub mod attributes;
pub mod ops;
pub mod passes;
pub mod types;
pub mod verify;

pub use attributes::{
    BoundAttr, BoundExpr, BoundsAttr, CombinerAttr, DimTriggerCount, DimsAttr, EventCoordAttr,
    EventCoordEntry, EventTriggerAttr, MktAttrVerifyErr, PadFill, PadFillAttr, RoleConfigAttr,
    RoleKind, TileOffsetAttr, TileOffsetEntry,
};
pub use ops::{
    AllocaOp, ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ChannelOp, EventSignalOp,
    EventWaitOp, EventsOp, ForOp, GraphOp, LoadAsyncOp, LoadTileOp, MmaAsyncOp, MmaOp, ReadPageOp,
    RoleEndOp, RoleOp, StoreAsyncOp, StoreTileOp, TasksOp, TileAddOp, TileBroadcastOp, TileCastOp,
    TileConstOp, TileMathOpInterface, TileMulOp, TileReduceOp, TileReluOp, TileRsqrtOp, TileSiluOp,
    TileZeroOp, WaitOp, WritePageOp, YieldOp, is_tile_math,
};
pub use passes::{
    LowerMksErr, RoleBudget, WarpSpecConfig, WarpSpecErr, WarpSpecialize, lower_mks_to_mkt,
    warp_specialize_graph,
};
pub use types::{
    ChannelRxType, ChannelTxType, CoordType, EventsType, GBufferType, MktTypeVerifyErr, PageType,
    TileType, TokenType, is_linear_type,
};
pub use verify::{MktVerifyErr, is_task_warp_specialized, verify_mkt_graph};
