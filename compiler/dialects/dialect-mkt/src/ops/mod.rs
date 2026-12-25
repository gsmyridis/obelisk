//! MKT (`mktgraph`) dialect operations for Stage A (inter-SM tGraph) and
//! Stage B (intra-SM warp-specialized roles, channels, and async transfers).

pub mod control;
pub mod graph;
pub mod math;
pub mod role;
pub mod structured;
pub mod tile;

pliron::dict_key!(ATTR_KEY_COORD, "coord");
pliron::dict_key!(ATTR_KEY_OFFSET, "offset");
pliron::dict_key!(ATTR_KEY_PAD, "pad");

pub use control::{ForOp, YieldOp};
pub use graph::{AllocaOp, EventSignalOp, EventWaitOp, EventsOp, GraphOp, TasksOp};
pub use math::{
    TileAddOp, TileBroadcastOp, TileConstOp, TileMathOpInterface, TileMulOp, TileReduceOp,
    TileRsqrtOp, TileSiluOp, is_tile_math,
};
pub use role::{
    ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ChannelOp, LoadAsyncOp, MmaAsyncOp,
    ReadPageOp, RoleEndOp, RoleOp, StoreAsyncOp, WaitOp, WritePageOp,
};
pub use structured::{
    ArgmaxRowsOp, DecodeAttnOp, GatherRowsOp, HbmAccess, HbmAccessKind, StructuredTaskOpInterface,
    TaskDim,
};
pub use tile::{LoadTileOp, MmaOp, StoreTileOp, TileCastOp, TileReluOp, TileZeroOp};
