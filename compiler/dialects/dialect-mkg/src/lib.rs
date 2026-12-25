//! The mkg dialect: whole-tensor math.
//!
//! Ops and types register themselves: `Context::new()` registers every one
//! that is linked into the binary. A binary that never names an item from
//! this crate (e.g. a driver that only parses text IR) must add
//! `use dialect_mkg as _;`, or the crate is not linked and parsing fails with
//! `Unregistered dialect mkg`.

pub mod attributes;
pub mod interfaces;
pub mod ops;
pub mod passes;
pub mod types;
