//! The GPUs that code is emitted for.
//!
//! Megakernels run on GPUs of NVIDIA: one module per GPU generation, and [`nvidia`] for what they
//! share. A generation uses the shared module, never another generation. [`apple`] emits separate
//! dispatches instead, and shares nothing with them but the math.

pub mod apple;
pub use apple::emit_metal;

pub mod blackwell;

pub mod hopper;

pub mod nvidia;
pub use nvidia::MegakernelConfig;

use dialect_mkg::passes::InitSplit;
use dialect_mkt::GraphOp;
use pliron::context::Context;

use self::nvidia::generation::Generation;
use crate::{CodegenErr, EmittedMojo, pipeline::ChooseConfigs};

/// What a graph is compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    /// A megakernel for a GPU of NVIDIA.
    Nvidia(Target),
    /// Dispatches for an Apple GPU ([`apple`]).
    Apple,
}

impl Platform {
    /// The platform with this name, if there is one. The names are the values of
    /// `obelisk.compiler.Target`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "apple" => Some(Self::Apple),
            name => Target::from_name(name).map(Self::Nvidia),
        }
    }

    /// The policy that schedules kernels as Tasks, or `None` if the platform has no such stage.
    pub fn choose_configs(self) -> Option<ChooseConfigs> {
        match self {
            Self::Nvidia(target) => Some(target.choose_configs()),
            Self::Apple => None,
        }
    }
}

/// A GPU generation that megakernels are emitted for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// NVIDIA Hopper (`sm_90a`), such as the H100.
    Hopper,
    /// NVIDIA Blackwell for data centers (`sm_100a`), such as the B200.
    Blackwell,
}

impl Target {
    /// The target with this name, if there is one.
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "hopper" => Some(Self::Hopper),
            "blackwell" => Some(Self::Blackwell),
            _ => None,
        }
    }

    fn generation(self) -> &'static dyn Generation {
        match self {
            Self::Hopper => &hopper::Hopper,
            Self::Blackwell => &blackwell::Blackwell,
        }
    }

    /// SMs of the largest common GPU of the generation: an H100 SXM5 or a B200.
    pub fn num_sms(self) -> u32 {
        self.generation().num_sms()
    }

    /// The target's policy: the tile sizes, pipeline depth and register budgets for a graph.
    pub fn choose_configs(self) -> ChooseConfigs {
        self.generation().choose_configs()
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
        nvidia::emit_mojo(ctx, self.generation(), graph, init, config)
    }
}
