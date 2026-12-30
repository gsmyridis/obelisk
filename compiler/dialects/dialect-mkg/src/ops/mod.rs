//! The ops of `mkg`, one file for each.
//!
//! All follow one pattern. `new` infers the result type from the operands and returns an error if
//! there is none; the verifier infers it again and compares. Both use the same function, so what
//! `new` builds always verifies. An op's error enum is next to it. No op inserts itself into a
//! block: the caller decides where it goes.

pub mod graph;
pub use graph::{GraphErr, GraphOp, OutputOp};

pub mod matmul;
pub use matmul::MatmulOp;

pub mod vecmat;
pub use vecmat::VecmatOp;

pub mod elementwise;
pub use elementwise::{
    AddOp, CastOp, MaxOp, MinOp, MulOp, ReluOp, RsqrtOp, SigmoidOp, SiluOp, build_elementwise,
};

pub mod constant;
pub use constant::ConstOp;

pub mod broadcast;
pub use broadcast::BroadcastOp;

pub mod take;
pub use take::TakeOp;

pub mod reduce;
pub use reduce::ReduceOp;

pub mod transpose;
pub use transpose::TransposeOp;

pub mod slice;
pub use slice::SliceOp;

pub mod reshape;
pub use reshape::ReshapeOp;

pub mod gather;
pub use gather::GatherOp;

pub mod rms_norm;
pub use rms_norm::RmsNormOp;

pub mod rope;
pub use rope::RopeOp;

pub mod cache_append;
pub use cache_append::CacheAppendOp;

pub mod attention;
pub use attention::AttentionOp;

pub mod decode_attention;
pub use decode_attention::DecodeAttentionOp;

pub mod gated_delta;
pub use gated_delta::{GatedDeltaOp, GatedDeltaSizes};

pub mod argmax;
pub use argmax::ArgmaxOp;

pub mod top_k_softmax;
pub use top_k_softmax::TopKSoftmaxOp;
