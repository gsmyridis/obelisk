//! The GPUs that megakernels are emitted for: one module per GPU generation, and [`nvidia`] for
//! what those of NVIDIA share. A generation uses the shared module, never another generation.

pub mod hopper;

pub mod nvidia;
pub use nvidia::MegakernelConfig;

use dialect_mkg::passes::InitSplit;
use dialect_mkt::GraphOp;
use pliron::context::Context;

use crate::{CodegenErr, EmittedMojo, pipeline::ChooseConfigs};

/// A GPU generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// NVIDIA Hopper (`sm_90a`), such as the H100.
    Hopper,
}

impl Target {
    /// The target with this name, if there is one. The names are the values of
    /// `obelisk.compiler.Target`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "hopper" => Some(Self::Hopper),
            _ => None,
        }
    }

    /// SMs of the largest GPU of the generation.
    pub fn num_sms(self) -> u32 {
        match self {
            Self::Hopper => hopper::limits::NUM_SMS,
        }
    }

    /// The target's policy: the tile sizes, pipeline depth and register budgets for a graph.
    pub fn choose_configs(self) -> ChooseConfigs {
        match self {
            Self::Hopper => hopper::choose_configs,
        }
    }

    /// Lowers a verified Stage-B (warp-specialized) [`GraphOp`] into Mojo source. The graph should
    /// have been scheduled with [`choose_configs`](Self::choose_configs) of the same target.
    ///
    /// `init` computes the inputs of `graph` that are derived from model weights, if it has any.
    /// Its graph must be lowered to fused kernels. It is emitted as a host function next to the
    /// kernel.
    ///
    /// `graph` stays as it is. How far its Tasks are split depends on `config`, so that happens
    /// on a copy.
    pub fn emit_mojo(
        self,
        ctx: &mut Context,
        graph: GraphOp,
        init: Option<&InitSplit>,
        config: &MegakernelConfig,
    ) -> Result<EmittedMojo, CodegenErr> {
        match self {
            Self::Hopper => nvidia::emit_mojo(ctx, &hopper::Hopper, graph, init, config),
        }
    }
}
