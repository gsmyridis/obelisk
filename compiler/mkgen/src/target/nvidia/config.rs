//! What a caller may tune about code generation.

use super::limits::THREADS_PER_WARP;
use crate::{CodegenErr, target::Target};

/// Tunable parameters of the emitted code. They stay parameters, not constants in the templates,
/// so that a benchmark can vary them (Criterion 8 in `CLAUDE.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MegakernelConfig {
    /// Upper bound on the CTAs launched, one per SM. The launcher clamps it to the device's SM count, because a CTA that is not resident
    /// can never signal the Events that resident CTAs spin on.
    pub num_sms: u32,
    /// Height, in tiles, of the groups in which a GEMM's grid is handed to SMs. SMs that run at
    /// the same time then read the same rows and columns, which L2 serves once.
    pub group_m: u32,
    /// Vectors that each thread of a decode-attention or argmax Task loads before it uses the
    /// first one: a power of two up to 32. More hide more memory latency and take more registers.
    pub loads_in_flight: u32,
    /// Whether GEMM Tasks fill the pages of their right operands before they wait for their left one.
    /// It applies to right operands that no Task writes, such as weights.
    pub early_weight_loads: bool,
    /// Most SMs that may share the reduction of one GEMM Task (Split-K). `1` disables it. See
    /// [`split_reductions`](dialect_mkt::split_reductions()) for when a Task is split.
    pub max_split_k: u32,
    /// Most SMs that may share the cached tokens of one attention Task (Split-KV). `1` disables
    /// it.
    pub max_split_kv: u32,
    /// Most SMs that may share one row in the search for its largest element (Split-Argmax). `1`
    /// disables it. One warp merges the parts, so its work grows with their number.
    pub max_split_argmax: u32,
    /// Fewest columns that such a part scans. The default of 2048 `bf16` elements is 4 KB, which
    /// an SM reads in about 0.2 us at its share of the bandwidth of HBM (3.35 TB/s over 132 SMs).
    /// A smaller part would spend most of its time waiting for the first bytes, and not finish
    /// much sooner.
    pub min_argmax_cols: u32,
    /// Also emit every Task family as a kernel of its own: the baseline that the megakernel is
    /// measured against.
    pub emit_baseline: bool,
    /// Emit a megakernel that records when each Task goes through its stages, to see where time is
    /// lost. Recording takes time itself, so speed is measured without it. Excludes
    /// `emit_baseline`: separate kernels have no Events and so no waits to look at.
    pub profile: bool,
    /// Also emit a CPU reference and a PTX audit, for tests.
    pub emit_checks: bool,
}

// No measurement behind `group_m`, `loads_in_flight` and the split limits is recorded in the
// repository.
impl MegakernelConfig {
    /// The defaults for `target`.
    pub fn new(target: Target) -> Self {
        Self {
            num_sms: target.num_sms(),
            group_m: 8,
            // To keep HBM busy, an SM needs its share of the bandwidth times the latency on their
            // way. With 1 us, which is an estimate, that is 25 KB on an H100 and 54 KB on a B200.
            // Attention with heads of 128 `bf16` elements loads K and V, so 8 warps with 8 tokens
            // each have 32 KB on their way, and with 16 tokens 64 KB. Only Blackwell has the
            // registers for the larger number.
            loads_in_flight: match target {
                Target::Hopper => 8,
                Target::Blackwell => 16,
            },
            // Not tried on Hopper yet.
            early_weight_loads: matches!(target, Target::Blackwell),
            max_split_k: 8,
            max_split_kv: 16,
            max_split_argmax: 64,
            min_argmax_cols: 2048,
            emit_baseline: true,
            profile: false,
            emit_checks: false,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CodegenErr> {
        let counts = [
            ("num_sms", self.num_sms),
            ("group_m", self.group_m),
            ("loads_in_flight", self.loads_in_flight),
            ("max_split_k", self.max_split_k),
            ("max_split_kv", self.max_split_kv),
            ("max_split_argmax", self.max_split_argmax),
            ("min_argmax_cols", self.min_argmax_cols),
        ];
        if self.profile && self.emit_baseline {
            return Err(CodegenErr::InvalidConfig {
                field: "profile",
                detail: "only the megakernel records its Tasks, so `emit_baseline` must be off",
            });
        }
        if !self.loads_in_flight.is_power_of_two() || self.loads_in_flight > THREADS_PER_WARP {
            return Err(CodegenErr::InvalidConfig {
                field: "loads_in_flight",
                detail: "must be a power of two up to 32, because the lanes of a warp divide the sums",
            });
        }
        match counts.into_iter().find(|&(_, value)| value == 0) {
            Some((field, _)) => Err(CodegenErr::InvalidConfig {
                field,
                detail: "must be > 0",
            }),
            None => Ok(()),
        }
    }
}
