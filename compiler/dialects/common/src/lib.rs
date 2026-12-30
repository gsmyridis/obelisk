//! What every Obelisk dialect shares: the vocabulary of tensors, helpers for walking IR, and
//! test and tracing support.
//!
//! The crate knows nothing about any dialect. A type belongs here when at least two dialects
//! mean the same thing by it, for example the [`DType`] of an `mkg.tensor`, of an `mkf.field`
//! and of an `mkt.tile`.
//!
//! | Module        | Holds                                                                       |
//! | ------------- | --------------------------------------------------------------------------- |
//! | [`shape`]     | [`Dim`] and [`Shape`]: tensor sizes, fixed or symbolic                      |
//! | [`dtype`]     | [`DType`]: element types                                                    |
//! | [`device`]    | [`Device`]: where a tensor lives                                            |
//! | [`combiner`]  | [`Combiner`]: how a reduction combines elements                             |
//! | [`elementwise`] | [`ElementwiseKind`]: the elementwise functions, and which op computes which |
//! | [`attention`] | [`AttentionConfig`]: the hyperparameters of decode attention                |
//! | [`type`](mod@type) | [`TypeExt`]: reading an SSA value's type as a concrete IR type         |
//! | [`math`]      | [`lcm`] and [`ceil_div`]                                                    |
//! | [`ir`]        | def-use questions, building and copying ops, and macros for simple ops      |
//! | [`parse`]     | parsing a whole string, and enums whose variants are keywords               |
//! | [`viz`]       | Graphviz export of any IR, and the pass that snapshots a pipeline           |
//! | [`test`](mod@test) | building types, shapes and values in tests                             |
//!
//! `Dim`, `DType`, `Device`, `Combiner` and `AttentionConfig` print and parse themselves, so
//! their text is part of the IR syntax of every type and attribute that contains them.

pub mod shape;
pub use shape::{Dim, Shape, fmt_shape};

pub mod dtype;
pub use dtype::DType;

pub mod combiner;
pub use combiner::Combiner;

pub mod elementwise;
pub use elementwise::{BinaryKind, ElementwiseKind, UnaryKind, elementwise_kind};

pub mod attention;
pub use attention::{AttentionConfig, AttentionInputErr, OptionalInputs, rows_per_sequence};

pub mod device;
pub use device::Device;

pub mod r#type;
pub use r#type::TypeExt;

pub mod math;
pub use math::{ceil_div, lcm};

pub mod ir;
pub mod parse;
pub mod test;
pub mod viz;
