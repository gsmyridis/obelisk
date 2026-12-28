//! The passes of this crate, in the order in which they run:
//!
//! 1. [`lower_mks`]: a scheduled `mkg.graph` becomes an `mkt.graph` in Stage A.
//! 2. [`warp_specialize`]: Stage A becomes Stage B.
//! 3. [`mod@split_reductions`]: several SMs share a Task, if there are fewer Tasks than SMs.

use pliron::value::Value;

pub mod lower_mks;
pub use lower_mks::{LowerMksErr, lower_mks_to_mkt};

pub mod split_reductions;
pub use split_reductions::{SplitConfig, SplitReductionsErr, split_reductions};

pub mod warp_specialize;
pub use warp_specialize::{
    WarpSpecialize, WarpSpecializeConfig, WarpSpecializeErr, warp_specialize_graph,
};

/// The operands of an op whose body uses `values`: each value once, in order of first use.
fn without_repeats(values: Vec<Value>) -> Vec<Value> {
    let mut unique = Vec::with_capacity(values.len());
    for value in values {
        if !unique.contains(&value) {
            unique.push(value);
        }
    }
    unique
}
