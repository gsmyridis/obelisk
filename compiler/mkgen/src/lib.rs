//! `mkgen`: from math to one GPU megakernel, as Mojo source, or to Metal source for a Mac.
//!
//! The dialects lower a tensor program step by step to a verified Stage-B `mkt.graph`: Tasks
//! that wait on and signal Events, each split into the roles loader, consumer and storer. This
//! crate runs those steps in order ([`pipeline`]) and then writes the Mojo that does what the
//! graph says. `mojo build` generates the GPU code.
//!
//! ```text
//!  mkt.graph ──extract──► MegakernelPlan ──check──► CtaLayout ──emit──► EmittedMojo
//!  (verified IR)          (plain data)              (one CTA for all)   (source + metadata)
//! ```
//!
//! Before that, a target may share Tasks among idle SMs (`dialect_mkt::passes::split_reductions`).
//!
//! # From a Task family to Mojo
//!
//! A `mkt.tasks` whose consumer multiplies `A @ B` tile by tile becomes one function, shortened
//! here. Task `(ti, tj)` runs on SM `task % num_sms`:
//!
//! ```text
//! def k0_tasks[with_events: Bool](descs, addresses, desc_at, address_at, pages, mbars, sm_id, ...):
//!     var task = sm_id
//!     while task < grid_m * grid_n:
//!         ...
//!         if wg_id == 0:
//!             if wid == 0:
//!                 # @loader: wait for the input's Event, then fill one page of A and of B per step
//!                 for k in range(8):
//!                     event_wait_acquire(...)
//!                     mbars[unsafe_offset=4 + a_stage].wait(a_phase)
//!                     descs[...].async_copy(smem_a, ...)
//!             elif wid == 1:
//!                 # @storer: write the result page to HBM, then signal
//!                 descs[...].async_store(smem_out, ...)
//!                 event_signal_release(...)
//!         else:
//!             # @consumer: accumulate the products in registers, then run the epilogue
//!             for _ in range(8):
//!                 K0_WGMMA.wgmma(smem_a, smem_b0, product0, cons_wg)
//!             smem_out[row, col] = k0_epilogue(product0[...])
//!         task += num_sms
//! ```
//!
//! The megakernel calls every family in turn. Only code that depends on the graph is emitted.
//! The rest is the Mojo package `runtime`, in `obelisk/mojo`, which the source imports.
//!
//! # Where things are
//!
//! | Module | Holds |
//! |---|---|
//! | [`pipeline`] | Every stage from `mkg` to Stage-B `mkt`, in order |
//! | [`plan`] | The plan's vocabulary. Read this first |
//! | [`extract`] | Reads the IR into a plan, and refuses what a plan cannot say |
//! | [`target::nvidia`] | What NVIDIA targets share: limits, checks and templates |
//! | [`target::hopper`] | The Hopper target: tile sizes, register budgets and WGMMA |
//! | [`target::blackwell`] | The Blackwell target: tile sizes, `tcgen05` and tensor memory |
//! | [`target::apple`] | Metal source for Apple GPUs. It starts from fused kernels and uses no plan |
//! | `elementwise` | The math of an epilogue or a row sum, as a list of ops |
//! | `init` | The host function that computes derived weights |
//! | `mojo` | How sizes, dtypes and Events are spelled in Mojo |
//! | `source` | The indenting writer that all templates use |
//!
//! Everything outside [`target`] is shared by the targets and knows no hardware.
//!
//! # Adding a target
//!
//! Add a module under [`target`] and a case to [`target::Target`]; targets use the shared modules,
//! never each other. Any target that runs Tasks needs
//!
//! 1. its hardware limits, and a check that refuses a plan beyond them with a [`CodegenErr`],
//! 2. a [`pipeline::ChooseConfigs`] function that picks tile sizes and register budgets,
//! 3. a function that calls [`extract::extract_plan`] and writes an [`EmittedMojo`],
//! 4. the kernels that structured Tasks call, in `obelisk/mojo/runtime`.
//!
//! [`target::nvidia`] has all but the second for GPUs of NVIDIA. What such a target adds is an
//! implementation of its trait `Generation`: how matrices are multiplied, and the limits of that.

mod artifact;
pub use artifact::{BufferAccess, BufferSpec, EmittedMojo, TaskFamilyInfo};

mod elementwise;

mod error;
pub use error::CodegenErr;

pub mod extract;

mod init;

mod mojo;

pub mod pipeline;

pub mod plan;

mod source;

pub mod target;
