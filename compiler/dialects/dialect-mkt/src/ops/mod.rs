//! The `mkt` ops, one file per concern.
//!
//! Constructors leave the new op outside of any block. Each op's own verifier checks types and
//! structure. What needs more than one op to see (rules T1 to T4) is in [`crate::verify`].

mod attention;
pub(crate) use attention::partials_shape;
pub use attention::{AttentionMergeOp, AttentionOpErr, AttentionPartOp, DecodeAttentionOp};

mod channel;
pub use channel::{
    ChannelAcquireOp, ChannelErr, ChannelOp, ChannelPopOp, ChannelPushAsyncOp, ChannelPushOp,
    ChannelReleaseOp,
};

mod control;
pub use control::{ForErr, ForOp, PartStepErr, PartStepOp, YieldOp};

mod coords;
pub use coords::CoordErr;

mod events;
pub use events::{EventAccessOp, EventOpErr, EventSignalOp, EventWaitOp, EventsOp};

mod graph;
pub use graph::{AllocBufferOp, GraphOp, GraphOpErr, TasksOp};

mod isolation;
pub use isolation::IsolationErr;

mod math;
pub use math::{
    TileAddOp, TileBroadcastOp, TileCastOp, TileConstOp, TileMathErr, TileMathOpInterface,
    TileMaxOp, TileMinOp, TileMulOp, TileReduceOp, TileReluOp, TileRsqrtOp, TileSigmoidOp,
    TileSiluOp, TileZeroOp, build_elementwise, is_tile_math,
};

mod mma;
pub use mma::{MmaAsyncOp, MmaErr, MmaOp};

mod page;
pub use page::{PageOpErr, ReadPageOp, WaitOp, WritePageOp};

mod role;
pub use role::{RoleEndOp, RoleErr, RoleOp};

mod structured;
pub use structured::{
    ArgmaxMergeOp, ArgmaxPartOp, ArgmaxRowsOp, DimFootprint, GatherRowsErr, GatherRowsOp,
    HbmAccess, HbmAccessKind, StructuredTaskOpInterface, TopKSoftmaxRowsOp,
};

mod transfer;
pub use transfer::{
    LoadAsyncOp, LoadTileOp, ReadIndexOp, StoreAsyncOp, StoreTileOp, TransferErr, TransferOp,
};
