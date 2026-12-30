//! The `mkg` dialect: a tensor program as whole-tensor math.
//!
//! This is the first level of the compiler. The front end builds one [`GraphOp`](ops::GraphOp)
//! per program. Its values are whole tensors and its ops say what is computed, not how: there
//! are no tiles, no memory and nothing about a GPU. Changes to the math itself, such as moving a
//! scale past a matmul, happen here and nowhere below.
//!
//! ```text
//! mkg.graph @layer: builtin.function <(mkg.tensor <[B, 256], bf16, gpu:0>, mkg.tensor <[256, 512], bf16, gpu:0>)
//!                                  -> (mkg.tensor <[B, 512], bf16, gpu:0>)> {
//!   ^entry(x: mkg.tensor <[B, 256], bf16, gpu:0>, w: mkg.tensor <[256, 512], bf16, gpu:0>):
//!     h = mkg.matmul (x, w) : (mkg.tensor <[B, 256], bf16, gpu:0>, mkg.tensor <[256, 512], bf16, gpu:0>)
//!                          -> (mkg.tensor <[B, 512], bf16, gpu:0>);
//!     y = mkg.relu (h) : mkg.tensor <[B, 512], bf16, gpu:0>;
//!     mkg.output (y)
//! }
//! ```
//!
//! # Types and ops
//!
//! The only type is [`TensorType`](types::TensorType), `mkg.tensor <[B, 256], bf16, gpu:0>`: a
//! shape of integers and named symbols, a dtype and a device.
//!
//! | Op                                    | Computes                                             |
//! | ------------------------------------- | ---------------------------------------------------- |
//! | `mkg.graph`, `mkg.output`             | the program, and the values it returns               |
//! | `mkg.matmul`                          | `[.., M, K] @ [.., K, N]`, with batch broadcasting   |
//! | `mkg.vecmat`                          | `[.., K] x [.., K, N]`: each vector has its own matrix |
//! | `mkg.relu`, `mkg.silu`, `mkg.sigmoid`, `mkg.rsqrt` | a function of each element                           |
//! | `mkg.add`, `mkg.mul`, `mkg.min`, `mkg.max` | two tensors of the same type, element by element     |
//! | `mkg.cast`                            | the same elements in another dtype                   |
//! | `mkg.reduce`                          | the sum along some dimensions, which disappear       |
//! | `mkg.const`                           | a rank-0 constant                                    |
//! | `mkg.broadcast`, `mkg.transpose`      | the same elements, repeated or in another order      |
//! | `mkg.take`                            | slices along the first dimension, chosen by index    |
//! | `mkg.slice`, `mkg.reshape`            | a range of one dimension; another shape              |
//! | `mkg.rms_norm`                        | each row over its root mean square, times a gain     |
//! | `mkg.rope`                            | heads, rotated by the angles of their positions      |
//! | `mkg.cache_append`                    | a KV cache with one more row, written in place       |
//! | `mkg.attention`                       | one query per row over the tokens of its cache       |
//! | `mkg.decode_attention`                | attention with all steps that prepare the new token  |
//! | `mkg.gated_delta`                     | the recurrence of a Gated DeltaNet or DeltaProduct   |
//! | `mkg.gather`                          | rows of a table, chosen by index                     |
//! | `mkg.argmax`                          | the position of the largest element of each row      |
//! | `mkg.top_k_softmax`                   | the largest elements of each row, and their softmax  |
//!
//! `decode_attention`, `gated_delta`, `gather`, `argmax` and `top_k_softmax` are *structured ops*: no `mkf.kernel` can express
//! them, so they pass through `mkf` unchanged and describe themselves to the scheduler with
//! [`StructuredOpInterface`](interfaces::StructuredOpInterface).
//!
//! # Passes, in order
//!
//! 1. [`fuse_attention`](fn@passes::fuse_attention) turns each `mkg.attention`, and the slices,
//!    norms, rotations and appends in front of it, into one `mkg.decode_attention`. Those ops have
//!    no kernel of their own, so a graph that it cannot fuse does not compile.
//! 2. [`expand_rms_norms`](passes::expand_rms_norms) writes the other norms out in the ops above, so
//!    that nothing later has to know what a norm is.
//! 3. [`rewrite_graph`](passes::rewrite_graph) changes the algebra: it hoists scales past
//!    matmuls (AR1) and folds gains into weights (AR2). Both change rounding, so each has a
//!    switch. `docs/AlgebraicRewrites.md` derives them.
//! 4. [`split_init`](fn@passes::split_init) moves what depends only on parameters into a second
//!    graph, which runs once after the weights are loaded.
//!
//! The `mkf` crate then turns each op into a kernel. `mkg.graph` and `mkg.tensor` stay in use
//! down to `mks`, as the container of the kernels and the type of the values between them.
//!
//! # What the verifier guarantees
//!
//! - Every op's result has the shape that its operands imply. Two sizes are equal only if they
//!   are the same integer or the same symbol; a symbol is never assumed to be 1.
//! - An op's tensors are on one device.
//! - The graph uses no value from outside, and every symbol in it appears in the type of an
//!   input. So the host can read all sizes from the inputs, once, at launch.
//! - A value that an op updates in place is an input of the graph that nothing else uses.
//!
//! # Files
//!
//! | File                | Holds                                                               |
//! | ------------------- | ------------------------------------------------------------------- |
//! | `types/tensor.rs`   | `mkg.tensor`                                                        |
//! | `attributes.rs`     | the attributes that ops carry                                       |
//! | `interfaces.rs`     | what passes ask of an op without knowing which one it is            |
//! | `ops/graph/`        | `mkg.graph` and `mkg.output`: builder, text form, verifier          |
//! | `ops/elementwise/`  | the elementwise ops                                                 |
//! | `ops/*.rs`          | one file for each other op                                          |
//! | `passes/`           | one file for each pass                                              |
//! | `test.rs`           | a graph that the tests of later stages start from                   |
//!
//! `docs/Design.md` records why the level looks like this.
//!
//! # Linking
//!
//! Ops and types register themselves: `Context::new()` registers every one that is linked into
//! the binary. A binary that never names an item from this crate (e.g. a driver that only parses
//! text IR) must add `use dialect_mkg as _;`, or the crate is not linked and parsing fails with
//! `Unregistered dialect mkg`.

pub mod attributes;
pub mod interfaces;
pub mod ops;
pub mod passes;
pub mod test;
pub mod types;
