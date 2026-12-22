//! Axis-aligned box footprints and static cross-SM Event trigger-count analysis.
//!
//! Because every `mkf.kernel` access map is a projected permutation (binding
//! each tensor dimension to at most one distinct axis or pinned `0`), every
//! Task's read/write footprint decomposes into independent 1D intervals per
//! tensor dimension. [`analyze_graph_events`] pairs producer output footprints
//! with consumer input footprints across every gated edge in an `mkg.graph` and
//! derives compile-time constant Event spans and trigger counts (Design
//! Criterion 5; `Design.md` §5).

use common::{Dim, ir::find_producer_in_block};
use dialect_mkf::{access::AccessEntry, axis::AxisId, ops::kernel::KernelOp};
use dialect_mkg::{
    ops::{GraphOp, OutputOp},
    types::TensorType,
};
use pliron::{
    context::{Context, Ptr},
    op::Op,
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::attributes::{AxisPlacement, KernelScheduleExt, ScheduleAttr, WaitGranularity};

// =======================================================================
// Errors
// =======================================================================

/// Errors produced when deriving cross-SM Event specifications on a scheduled
/// `mkg.graph`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EventAnalysisErr {
    #[error("op `{op_name}` inside mkg.graph is not a lowered mkf.kernel")]
    UnloweredOpInGraph { op_name: String },
    #[error("mkf.kernel is missing required `schedule` attribute")]
    MissingSchedule,
    #[error("mkf.kernel is malformed (missing accesses, schedule axis, or tensor type)")]
    MalformedKernel,
    #[error("dimension {dim} has non-positive static extent {extent}")]
    NonPositiveExtent { dim: usize, extent: i64 },
    #[error(
        "gated operand {operand_index} dim {dim} (symbolic `{symbol}`): \
         producer tile {producer_tile} must be an integer multiple of consumer tile {consumer_tile} \
         for a compile-time constant trigger count"
    )]
    MisalignedSymbolicDim {
        operand_index: usize,
        dim: usize,
        symbol: String,
        producer_tile: i64,
        consumer_tile: i64,
    },
    #[error(
        "gated operand {operand_index} dim {dim} (symbolic `{symbol}`): \
         consumer reads whole dimension while producer tiles it by {producer_tile} \
         (fan-in would depend on `{symbol}`)"
    )]
    SymbolicFanIn {
        operand_index: usize,
        dim: usize,
        symbol: String,
        producer_tile: i64,
    },
}

// =======================================================================
// Data Structures
// =======================================================================

/// How one kernel's Task (or stream step) tiles a single tensor dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimAccess {
    /// Whole dimension (`[0, E)`) or pinned zero (`[0, 1)`): one Task covers
    /// the entire dimension (or a single stream/wait covers the whole dim).
    Untiled,
    /// Fixed-size tile `[idx * tile_size, min((idx + 1) * tile_size, E))`.
    Tiled { axis: AxisId, tile_size: i64 },
}

/// Element span covered by a single Event counter along one tensor dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventSpan {
    /// Single Event spanning the whole dimension `[0, E)`.
    WholeDim,
    /// One Event per `span`-element slice `[g * span, min((g + 1) * span, E))`.
    Tiled(i64),
}

/// Compile-time constant producer completion count along one tensor dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimTriggerFactor {
    /// Every Event along this dimension (interior and tail) has the exact same
    /// trigger factor.
    Uniform(u64),
    /// Static padded dimension where the final partial Event span covers fewer
    /// producer tiles than interior spans (`N % G != 0`).
    WithTail { interior: u64, tail: u64 },
}

impl DimTriggerFactor {
    /// Interior trigger factor along this dimension.
    pub const fn interior(self) -> u64 {
        match self {
            Self::Uniform(n) | Self::WithTail { interior: n, .. } => n,
        }
    }

    /// Tail trigger factor along this dimension (equal to `interior` when uniform).
    pub const fn tail(self) -> u64 {
        match self {
            Self::Uniform(n) => n,
            Self::WithTail { tail, .. } => tail,
        }
    }
}

/// Derived Event specification for one tensor dimension of a gated edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimEventSpec {
    pub extent: Dim,
    pub producer_access: DimAccess,
    pub consumer_access: DimAccess,
    pub span: EventSpan,
    pub trigger: DimTriggerFactor,
}

/// Derived cross-SM Event family for one gated `producer -> consumer` edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeEventSpec {
    pub producer: Ptr<Operation>,
    pub producer_result_idx: usize,
    pub consumer: Ptr<Operation>,
    pub consumer_operand_idx: usize,
    pub wait_granularity: WaitGranularity,
    pub dims: Vec<DimEventSpec>,
}

impl EdgeEventSpec {
    /// Returns the total compile-time constant trigger count if every dimension
    /// has a [`DimTriggerFactor::Uniform`] factor (exact for all coordinates,
    /// including unaligned tails).
    pub fn uniform_trigger_count(&self) -> Option<u64> {
        let mut prod = 1u64;
        for dim in &self.dims {
            let DimTriggerFactor::Uniform(f) = dim.trigger else {
                return None;
            };
            prod = prod.checked_mul(f)?;
        }
        Some(prod)
    }

    /// Product of interior trigger factors across all tensor dimensions.
    pub fn interior_trigger_count(&self) -> Option<u64> {
        let mut prod = 1u64;
        for dim in &self.dims {
            prod = prod.checked_mul(dim.trigger.interior())?;
        }
        Some(prod)
    }
}

/// Complete cross-SM Event blueprint for every gated edge in a scheduled
/// `mkg.graph`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventPlan {
    pub edges: Vec<EdgeEventSpec>,
}

// =======================================================================
// Entry Point
// =======================================================================

/// Extracts axis-aligned footprints and derives compile-time constant Event
/// families for every gated edge in a scheduled `mkg.graph`.
///
/// Ungated operands (graph inputs from the entry block arguments) produce no
/// [`EdgeEventSpec`].
///
/// # Errors
///
/// Returns an error if the graph contains unlowered non-kernel ops, unscheduled
/// kernels, non-positive static dimensions, or any gated edge whose alignment
/// would make trigger counts depend on a symbolic dimension (§5 table rows 4–5).
pub fn analyze_graph_events(ctx: &Context, graph: GraphOp) -> Result<EventPlan> {
    let err_unlowered_op = |op: Ptr<Operation>| -> pliron::result::Result<EventPlan> {
        let op_name = Operation::get_opid(op, ctx).to_string();
        return verify_err!(
            op.deref(ctx).loc(),
            EventAnalysisErr::UnloweredOpInGraph { op_name }
        );
    };

    let entry = graph.get_entry_block(ctx);
    let mut edges = Vec::new();

    for op in entry.iter(ctx) {
        if Operation::is_op::<OutputOp>(op, ctx) {
            continue;
        }

        let Some(consumer) = Operation::get_op::<KernelOp>(op, ctx) else {
            return err_unlowered_op(op);
        };
        let Some(cons_sched) = consumer.schedule(ctx).map(|s| s.clone()) else {
            return verify_err!(consumer.loc(ctx), EventAnalysisErr::MissingSchedule);
        };

        for cons_opd_idx in 0..op.deref(ctx).get_num_operands() {
            let val = op.deref(ctx).get_operand(cons_opd_idx);
            let Some((prod_op, prod_res_idx)) = find_producer_in_block(ctx, val, entry) else {
                // Ungated graph input (block argument).
                continue;
            };

            let Some(producer) = Operation::get_op::<KernelOp>(prod_op, ctx) else {
                return err_unlowered_op(op);
            };
            let Some(prod_sched) = producer.schedule(ctx).map(|s| s.clone()) else {
                return verify_err!(producer.loc(ctx), EventAnalysisErr::MissingSchedule);
            };

            let edge = analyze_edge(
                ctx,
                producer,
                &prod_sched,
                prod_res_idx,
                consumer,
                &cons_sched,
                cons_opd_idx,
                val,
            )?;
            edges.push(edge);
        }
    }

    Ok(EventPlan { edges })
}

// =======================================================================
// Edge & 1D Alignment Analysis (§5)
// =======================================================================

#[allow(clippy::too_many_arguments)]
fn analyze_edge(
    ctx: &Context,
    producer: KernelOp,
    prod_sched: &ScheduleAttr,
    prod_res_idx: usize,
    consumer: KernelOp,
    cons_sched: &ScheduleAttr,
    cons_opd_idx: usize,
    crossing_val: Value,
) -> Result<EdgeEventSpec> {
    let loc = consumer.loc(ctx);
    let shape: Vec<Dim> = {
        let ty = crossing_val.get_type(ctx);
        let ty_ref = ty.deref(ctx);
        let Some(tensor) = ty_ref.downcast_ref::<TensorType>() else {
            return verify_err!(loc, EventAnalysisErr::MalformedKernel);
        };
        tensor.shape().to_vec()
    };

    let p_out_entries = {
        let Some(p_outs) = producer.get_attr_out_accesses(ctx) else {
            return verify_err!(producer.loc(ctx), EventAnalysisErr::MalformedKernel);
        };
        let Some(map) = p_outs.accesses().get(prod_res_idx) else {
            return verify_err!(producer.loc(ctx), EventAnalysisErr::MalformedKernel);
        };
        map.entries().to_vec()
    };

    let c_in_entries = {
        let Some(c_ins) = consumer.get_attr_in_accesses(ctx) else {
            return verify_err!(loc, EventAnalysisErr::MalformedKernel);
        };
        let Some(map) = c_ins.accesses().get(cons_opd_idx) else {
            return verify_err!(loc, EventAnalysisErr::MalformedKernel);
        };
        map.entries().to_vec()
    };

    if p_out_entries.len() != shape.len() || c_in_entries.len() != shape.len() {
        return verify_err!(loc, EventAnalysisErr::MalformedKernel);
    }

    let wait_granularity = cons_sched.wait_granularity(cons_opd_idx);
    let mut dims = Vec::with_capacity(shape.len());

    for (dim_idx, extent) in shape.into_iter().enumerate() {
        let prod_access =
            producer_dim_access(p_out_entries[dim_idx], prod_sched).ok_or_else(|| {
                pliron::verify_error!(producer.loc(ctx), EventAnalysisErr::MalformedKernel)
            })?;
        let cons_access = consumer_dim_access(c_in_entries[dim_idx], cons_sched, wait_granularity)
            .ok_or_else(|| pliron::verify_error!(loc.clone(), EventAnalysisErr::MalformedKernel))?;

        let (span, trigger) =
            match align_dim(cons_opd_idx, dim_idx, &extent, prod_access, cons_access) {
                Ok(pair) => pair,
                Err(err) => return verify_err!(loc, err),
            };

        dims.push(DimEventSpec {
            extent,
            producer_access: prod_access,
            consumer_access: cons_access,
            span,
            trigger,
        });
    }

    Ok(EdgeEventSpec {
        producer: producer.get_operation(),
        producer_result_idx: prod_res_idx,
        consumer: consumer.get_operation(),
        consumer_operand_idx: cons_opd_idx,
        wait_granularity,
        dims,
    })
}

/// Resolves a producer's output dimension access under `prod_sched`.
///
/// Only `grid` axes split writes across producer Tasks; `stream` axes and
/// pinned `0` are written wholly by one producer Task (`Untiled`).
pub(crate) fn producer_dim_access(entry: AccessEntry, sched: &ScheduleAttr) -> Option<DimAccess> {
    match entry {
        AccessEntry::PinnedZero => Some(DimAccess::Untiled),
        AccessEntry::Axis(axis) => match sched.placement(axis)? {
            AxisPlacement::Grid { tile, .. } => Some(DimAccess::Tiled {
                axis,
                tile_size: tile,
            }),
            AxisPlacement::Stream { .. } => Some(DimAccess::Untiled),
        },
    }
}

/// Resolves a consumer's input dimension access under `cons_sched` and `wait`.
///
/// `grid` axes are always tiled per Task; `stream` axes are tiled per step
/// under [`WaitGranularity::StreamStep`] and whole-dimension (`Untiled`) under
/// [`WaitGranularity::Task`].
pub(crate) fn consumer_dim_access(
    entry: AccessEntry,
    sched: &ScheduleAttr,
    wait: WaitGranularity,
) -> Option<DimAccess> {
    match entry {
        AccessEntry::PinnedZero => Some(DimAccess::Untiled),
        AccessEntry::Axis(axis) => match sched.placement(axis)? {
            AxisPlacement::Grid { tile, .. } => Some(DimAccess::Tiled {
                axis,
                tile_size: tile,
            }),
            AxisPlacement::Stream { tile, .. } => match wait {
                WaitGranularity::Task => Some(DimAccess::Untiled),
                WaitGranularity::StreamStep => Some(DimAccess::Tiled {
                    axis,
                    tile_size: tile,
                }),
            },
        },
    }
}

/// Applies the `Design.md` §5 1D alignment table to a single tensor dimension.
pub(crate) fn align_dim(
    operand_index: usize,
    dim: usize,
    extent: &Dim,
    producer: DimAccess,
    consumer: DimAccess,
) -> std::result::Result<(EventSpan, DimTriggerFactor), EventAnalysisErr> {
    if let Dim::Static(n) = *extent
        && n <= 0
    {
        return Err(EventAnalysisErr::NonPositiveExtent { dim, extent: n });
    }

    match (producer, consumer) {
        // Row 1: Producer untiled (stream or pinned 0) -> single completion.
        (DimAccess::Untiled, _) => Ok((EventSpan::WholeDim, DimTriggerFactor::Uniform(1))),

        // Row 2: T_p = m * T_c (m >= 1) -> exact trigger_count = 1 for every
        // static or symbolic extent (including unaligned tails).
        (DimAccess::Tiled { tile_size: tp, .. }, DimAccess::Tiled { tile_size: tc, .. })
            if tp % tc == 0 =>
        {
            Ok((EventSpan::Tiled(tp), DimTriggerFactor::Uniform(1)))
        }

        // Row 3a: Static N, consumer reads whole dimension -> direct ceil(N / T_p)
        // without computing lcm(T_p, N).
        (DimAccess::Tiled { tile_size: tp, .. }, DimAccess::Untiled) => match extent {
            Dim::Static(n) => {
                let count = ceil_div(*n as i128, tp as i128) as u64;
                Ok((EventSpan::WholeDim, DimTriggerFactor::Uniform(count)))
            }
            Dim::Symbolic(sym) => Err(EventAnalysisErr::SymbolicFanIn {
                operand_index,
                dim,
                symbol: sym.to_string(),
                producer_tile: tp,
            }),
        },

        // Row 3b & Row 4: T_p is NOT a multiple of T_c.
        (DimAccess::Tiled { tile_size: tp, .. }, DimAccess::Tiled { tile_size: tc, .. }) => {
            match extent {
                Dim::Static(n) => {
                    let n128 = *n as i128;
                    let tp128 = tp as i128;
                    let tc128 = tc as i128;
                    let g = lcm(tp128, tc128);
                    if g >= n128 {
                        let count = ceil_div(n128, tp128) as u64;
                        Ok((EventSpan::WholeDim, DimTriggerFactor::Uniform(count)))
                    } else {
                        let interior = (g / tp128) as u64;
                        let total_prod_tiles = ceil_div(n128, tp128) as u64;
                        let full_spans = (n128 / g) as u64;
                        let rem = n128 % g;
                        let trigger = if rem == 0 {
                            DimTriggerFactor::Uniform(interior)
                        } else {
                            let tail = total_prod_tiles - full_spans * interior;
                            if tail == interior {
                                DimTriggerFactor::Uniform(interior)
                            } else {
                                DimTriggerFactor::WithTail { interior, tail }
                            }
                        };
                        Ok((EventSpan::Tiled(g as i64), trigger))
                    }
                }
                Dim::Symbolic(sym) => Err(EventAnalysisErr::MisalignedSymbolicDim {
                    operand_index,
                    dim,
                    symbol: sym.to_string(),
                    producer_tile: tp,
                    consumer_tile: tc,
                }),
            }
        }
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm(a: i128, b: i128) -> i128 {
    (a / gcd(a, b)) * b
}

fn ceil_div(num: i128, den: i128) -> i128 {
    (num + den - 1) / den
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use common::Dim;
    use dialect_mkf::axis::AxisId;

    use super::*;

    fn tiled(axis: u8, tile_size: i64) -> DimAccess {
        DimAccess::Tiled {
            axis: AxisId::new(axis).unwrap(),
            tile_size,
        }
    }

    /// §5 Row 2: `T_p = m * T_c` (`m >= 1`) yields exact `Uniform(1)` even on a
    /// symbolic extent (Hero 1 `MatMul1 BN=128 -> MatMul2 BK=64` over `B`).
    #[test]
    fn align_dim_exact_multiple_on_symbolic_and_static() {
        let (span, trig) = align_dim(0, 0, &Dim::sym("B"), tiled(0, 128), tiled(0, 64)).unwrap();
        assert_eq!(span, EventSpan::Tiled(128));
        assert_eq!(trig, DimTriggerFactor::Uniform(1));
    }

    /// §5 Row 3a: static whole-dim consumer computes `ceil(N / T_p)` directly
    /// (catches computing `lcm(T_p, N)` when `T_p` does not divide `N`).
    #[test]
    fn align_dim_static_whole_dim_uses_ceil_div() {
        let (span, trig) =
            align_dim(0, 1, &Dim::Static(300), tiled(1, 128), DimAccess::Untiled).unwrap();
        assert_eq!(span, EventSpan::WholeDim);
        assert_eq!(trig, DimTriggerFactor::Uniform(3));
    }

    /// §5 Row 3b: static padded dim with `T_p = 64, T_c = 128, N = 320` yields
    /// `span = 128`, `interior = 2`, `tail = 1` (catches reporting uniform `2`
    /// on the partial tail span, which would deadlock!).
    #[test]
    fn align_dim_static_lcm_separates_interior_and_tail_trigger_counts() {
        let (span, trig) = align_dim(0, 1, &Dim::Static(320), tiled(1, 64), tiled(2, 128)).unwrap();
        assert_eq!(span, EventSpan::Tiled(128));
        assert_eq!(
            trig,
            DimTriggerFactor::WithTail {
                interior: 2,
                tail: 1
            }
        );
    }

    /// §5 Row 3b collapse: when `lcm(T_p, T_c) >= N`, collapses to `WholeDim`
    /// with `ceil(N / T_p)` instead of emitting a span wider than the tensor.
    #[test]
    fn align_dim_static_lcm_exceeding_extent_collapses_to_whole_dim() {
        let (span, trig) =
            align_dim(0, 1, &Dim::Static(200), tiled(1, 128), tiled(2, 192)).unwrap();
        assert_eq!(span, EventSpan::WholeDim);
        assert_eq!(trig, DimTriggerFactor::Uniform(2));
    }

    /// §5 Row 4 & Row 5: rejects symbolic misalignment (`T_p < T_c`) and
    /// symbolic whole-dim fan-in (Criterion 5).
    #[test]
    fn align_dim_rejects_symbolic_misalignment_and_fan_in() {
        assert_eq!(
            align_dim(0, 0, &Dim::sym("B"), tiled(0, 64), tiled(0, 128)),
            Err(EventAnalysisErr::MisalignedSymbolicDim {
                operand_index: 0,
                dim: 0,
                symbol: "B".into(),
                producer_tile: 64,
                consumer_tile: 128,
            })
        );

        assert_eq!(
            align_dim(0, 0, &Dim::sym("B"), tiled(0, 128), DimAccess::Untiled),
            Err(EventAnalysisErr::SymbolicFanIn {
                operand_index: 0,
                dim: 0,
                symbol: "B".into(),
                producer_tile: 128,
            })
        );
    }
}
