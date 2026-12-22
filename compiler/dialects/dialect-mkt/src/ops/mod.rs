//! MKT (`mktgraph`) dialect operations for Stage A (inter-SM tGraph) and
//! Stage B (intra-SM warp-specialized roles, channels, and async transfers).

pub mod control;
pub mod graph;
pub mod role;
pub mod tile;

pliron::dict_key!(ATTR_KEY_COORD, "coord");
pliron::dict_key!(ATTR_KEY_OFFSET, "offset");
pliron::dict_key!(ATTR_KEY_OOB, "oob");

pub use control::{ForOp, YieldOp};
pub use graph::{AllocaOp, EventFamilyOp, EventSignalOp, EventWaitOp, MktGraphOp, TaskFamilyOp};
pub use role::{
    ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ChannelOp, LoadAsyncOp, MmaAsyncOp,
    RoleEndOp, RoleOp, StoreAsyncOp, WaitOp, WritePageOp,
};
pub use tile::{LoadTileOp, MmaOp, StoreTileOp, TileCastOp, TileReluOp, TileZeroOp};
