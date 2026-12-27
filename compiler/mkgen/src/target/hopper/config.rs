//! What a caller may tune about Hopper code generation.

use crate::CodegenErr;

/// Tunable parameters of the emitted code. They stay parameters, not constants in the templates,
/// so that a benchmark can vary them (Criterion 8 in `CLAUDE.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HopperConfig {
    /// Upper bound on the CTAs launched, one per SM. The default is the SM count of an H100
    /// SXM5. The launcher clamps it to the device's SM count, because a CTA that is not resident
    /// can never signal the Events that resident CTAs spin on.
    pub num_sms: u32,
    /// Height, in tiles, of the groups in which a GEMM's grid is handed to SMs. SMs that run at
    /// the same time then read the same rows and columns, which L2 serves once.
    pub group_m: u32,
    /// Vectors that each thread of a decode-attention or argmax Task loads before it uses the
    /// first one. More hide more memory latency and take more registers.
    pub loads_in_flight: u32,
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
impl Default for HopperConfig {
    fn default() -> Self {
        Self {
            num_sms: 132,
            group_m: 8,
            loads_in_flight: 8,
            max_split_k: 8,
            max_split_kv: 16,
            max_split_argmax: 64,
            min_argmax_cols: 2048,
            emit_baseline: true,
            profile: false,
            emit_checks: false,
        }
    }
}

impl HopperConfig {
    pub(super) fn validate(&self) -> Result<(), CodegenErr> {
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
        match counts.into_iter().find(|&(_, value)| value == 0) {
            Some((field, _)) => Err(CodegenErr::InvalidConfig {
                field,
                detail: "must be > 0",
            }),
            None => Ok(()),
        }
    }
}
