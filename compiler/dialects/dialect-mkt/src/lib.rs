//! MKT (`mktgraph`) dialect: target-neutral megakernel execution IR.
//!
//! Combines two progressive levels inside one dialect:
//! - **Stage A (Inter-SM tGraph):** logical HBM buffers (`mkt.gbuffer`),
//!   parametric Event families (`mkt.event_family`), and parametric Task
//!   families (`mkt.task_family`) with sequential tiled bodies.
//! - **Stage B (Intra-SM Warp Specialization):** isolated `mkt.role` blocks
//!   (`loader`, `consumer`, `storer`) communicating through bounded FIFO
//!   `mkt.channel`s of linear SMEM `mkt.page`s and explicit async `mkt.token`s.

pub mod attributes;
pub mod ops;
pub mod passes;
pub mod types;
pub mod verify;

pub use attributes::{
    BoundAttr, BoundExpr, BoundsAttr, DimTrigger, EventCoordAttr, EventCoordEntry,
    EventTriggerAttr, MktAttrVerifyErr, OobFill, OobFillAttr, RoleConfigAttr, RoleKind,
    TileOffsetAttr, TileOffsetEntry,
};
pub use ops::{
    AllocaOp, ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ChannelOp, EventFamilyOp,
    EventSignalOp, EventWaitOp, ForOp, LoadAsyncOp, LoadTileOp, MktGraphOp, MmaAsyncOp, MmaOp,
    RoleEndOp, RoleOp, StoreAsyncOp, StoreTileOp, TaskFamilyOp, TileCastOp, TileReluOp, TileZeroOp,
    WaitOp, WritePageOp, YieldOp,
};
pub use passes::{
    LowerMksErr, RoleBudget, WarpSpecConfig, WarpSpecErr, WarpSpecialize, lower_mks_to_mkt,
    warp_specialize_graph,
};
pub use types::{
    ChannelRxType, ChannelTxType, CoordType, EventType, GBufferType, MktTypeVerifyErr, PageType,
    TileType, TokenType, is_linear_type,
};
pub use verify::{MktVerifyErr, is_task_warp_specialized, verify_mkt_graph};
