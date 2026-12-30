//! The `mkf` dialect: the same math as `mkg`, arranged into kernels.
//!
//! This is the second level of the compiler. Its purpose is fusion: putting ops that can run
//! together into one kernel, so that the values between them are never written to HBM. It still
//! says nothing about tiles, schedules or a GPU; the crate does not depend on anything that
//! could.
//!
//! The program stays an `mkg.graph`, and the values between kernels stay `mkg.tensor`s. New is
//! the inside of a kernel. There, a value is a *field*: it has a dtype and a set of axes, and
//! the axes `d0`, `d1`, ... are shared by all ops of the kernel. The *access maps* in the header
//! say which axis indexes which dimension of each tensor. A matmul with a relu behind it:
//!
//! ```text
//! y = mkf.kernel (x, w) [in_accesses: mkf.accesses [[d0, d2], [d2, d1]],
//!                        out_accesses: mkf.accesses [[d0, d1]]]
//!     : (mkg.tensor <[B, 256], bf16, gpu:0>, mkg.tensor <[256, 512], bf16, gpu:0>)
//!    -> (mkg.tensor <[B, 512], bf16, gpu:0>) {
//!   ^body(a: mkf.field <{d0, d2}, bf16>, b: mkf.field <{d1, d2}, bf16>):
//!     s = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>;
//!     t = mkf.cast (s) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, bf16>);
//!     r = mkf.relu (t) : mkf.field <{d0, d1}, bf16>;
//!     mkf.yield (r)
//! }
//! ```
//!
//! # Types and ops
//!
//! The only type is [`FieldType`], `mkf.field <{d0, d2}, bf16>`.
//!
//! | Op                                  | Meaning                                                  |
//! | ----------------------------------- | -------------------------------------------------------- |
//! | `mkf.kernel`, `mkf.yield`           | the container, and the fields it returns                 |
//! | `mkf.contract`                      | multiplies two fields and sums over some axes            |
//! | `mkf.reduce`                        | sums one field over some axes                            |
//! | `mkf.relu`, `mkf.silu`, `mkf.sigmoid`, `mkf.rsqrt` | a function of each element                               |
//! | `mkf.add`, `mkf.mul`, `mkf.min`, `mkf.max` | two fields, matched by axis, so broadcasting is implied |
//! | `mkf.cast`                          | the same elements in another dtype                       |
//! | `mkf.const`                         | a constant, which has no axes                            |
//!
//! Passes do not ask which op they look at, but whether it is an [`ElementwiseOpInterface`] or a
//! [`ReduceOpInterface`]. `contract` and
//! `reduce` are the reductions; the rows below them are elementwise.
//!
//! # Passes, in order
//!
//! 1. [`lower_graph`](passes::lower_graph) turns each `mkg` op into a kernel of its own.
//!    Broadcasts, transposes and constants disappear into the kernels that read them.
//! 2. [`fuse_graph`](passes::fuse_graph) fuses kernels by three rules, SF1 to SF3, which
//!    `docs/FusionRules.md` derives.
//!
//! The `mks` crate then attaches a schedule to each kernel, as one more attribute.
//!
//! # What the verifier guarantees
//!
//! - An access map uses an axis at most once, and an axis has one size wherever it appears.
//! - The fields at the edge of a kernel are the ones that its access maps and tensors imply.
//! - An elementwise op has the axes of all its operands; a reduction has those minus the ones it
//!   reduces, which its operands must have.
//! - A kernel uses no value from outside and has all its tensors on one device.
//!
//! # Files
//!
//! | File               | Holds                                                               |
//! | ------------------ | ------------------------------------------------------------------- |
//! | `axis.rs`          | an axis, and a set of axes                                          |
//! | `access.rs`        | an access map                                                       |
//! | `types.rs`         | `mkf.field`                                                         |
//! | `attributes.rs`    | the attributes that ops carry                                       |
//! | `interfaces.rs`    | elementwise ops and reductions, with the axis rules they verify     |
//! | `ops/kernel/`      | `mkf.kernel` and `mkf.yield`: builder and verifier                  |
//! | `ops/*.rs`         | the ops of a kernel's body                                          |
//! | `passes/lower/`    | from `mkg` to `mkf`, one file per family of ops                     |
//! | `passes/fuse/`     | the rules, the rewrite they share, and the translation of axes      |
//! | `viz.rs`           | how a kernel looks in a drawing of the graph                        |
//!
//! `docs/Design.md` records why the level looks like this.

pub mod axis;
pub use axis::{AxisId, AxisSet};

pub mod access;
pub use access::{AccessEntry, AccessMap};

pub mod types;
pub use types::FieldType;

pub mod attributes;
pub use attributes::{AccessesAttr, AxisSetAttr, CombinerAttr};

pub mod interfaces;
pub use interfaces::{ElementwiseOpInterface, ReduceOpInterface};

pub mod ops;
pub mod passes;
pub mod viz;

#[cfg(test)]
mod test_util;
