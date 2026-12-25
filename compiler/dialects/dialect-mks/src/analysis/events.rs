//! Axis-aligned box footprints and static cross-SM Event trigger-count analysis.
//!
//! Because every `mkf.kernel` access map is a projected permutation (binding
//! each tensor dimension to at most one distinct axis or pinned `0`), every
//! Task's read/write footprint decomposes into independent 1D intervals per
//! tensor dimension. [`analyze_graph_events`] pairs producer output footprints
//! with consumer input footprints across every gated edge in an `mkg.graph` and
//! derives compile-time constant Event spans and trigger counts (Design
//! Criterion 5; `Design.md` §5).

use std::fmt;

use common::{Dim, TypeExt, ceil_div, ir::find_producer_in_block, lcm};
use dialect_mkf::{access::AccessEntry, axis::AxisId, ops::kernel::KernelOp};
use dialect_mkg::{
    interfaces::{DimRead, StructuredOpInterface},
    ops::{GraphOp, OutputOp},
    types::TensorType,
};
use pliron::{
    combine::{self, Parser, attempt, choice, token},
    context::{Context, Ptr},
    identifier::Identifier,
    impl_printable_for_display, input_error,
    irfmt::parsers::{int_parser, location, spaced},
    location::Location,
    op::{op_cast, op_impls},
    operation::Operation,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
    result::Result,
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::attributes::{AxisPlacement, AxisTile, ScheduleAttr, WaitGranularity, op_schedule};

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
pub enum DimAccessPattern {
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
pub enum DimTriggerCount {
    /// Every Event along this dimension (interior and tail) has the exact same
    /// trigger count.
    Uniform(u64),
    /// Static padded dimension where the final partial Event span covers fewer
    /// producer tiles than interior spans (`N % G != 0`).
    WithTail { interior: u64, tail: u64 },
}

impl DimTriggerCount {
    /// Interior trigger count along this dimension.
    pub const fn interior(self) -> u64 {
        match self {
            Self::Uniform(n) | Self::WithTail { interior: n, .. } => n,
        }
    }

    /// Tail trigger count along this dimension (equal to `interior` when uniform).
    pub const fn tail(self) -> u64 {
        match self {
            Self::Uniform(n) => n,
            Self::WithTail { tail, .. } => tail,
        }
    }
}

impl fmt::Display for DimTriggerCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Uniform(n) => write!(f, "uniform({n})"),
            Self::WithTail { interior, tail } => write!(f, "with_tail({interior}, {tail})"),
        }
    }
}

impl_printable_for_display!(DimTriggerCount);

impl Parsable for DimTriggerCount {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let uniform_p = attempt(
            location()
                .and(Identifier::parser(()))
                .then(|(loc, kw): (Location, Identifier)| {
                    combine::parser(move |_: &mut StateStream<'a>| {
                        if kw.as_ref() == "uniform" {
                            Ok(()).into_parse_result()
                        } else {
                            Err(input_error!(loc.clone(), "expected `uniform`")).into_parse_result()
                        }
                    })
                })
                .with(spaced(token('(')))
                .with(spaced(int_parser::<u64>()))
                .skip(spaced(token(')')))
                .map(Self::Uniform),
        );

        let with_tail_p = location()
            .and(Identifier::parser(()))
            .then(|(loc, kw): (Location, Identifier)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    if kw.as_ref() == "with_tail" {
                        Ok(()).into_parse_result()
                    } else {
                        Err(input_error!(
                            loc.clone(),
                            "expected `uniform` or `with_tail`, got `{kw}`"
                        ))
                        .into_parse_result()
                    }
                })
            })
            .with(spaced(token('(')))
            .with(spaced(int_parser::<u64>()))
            .skip(spaced(token(',')))
            .and(spaced(int_parser::<u64>()))
            .skip(spaced(token(')')))
            .map(|(interior, tail)| Self::WithTail { interior, tail });

        choice((uniform_p, with_tail_p))
            .parse_stream(state_stream)
            .into()
    }
}

/// Derived Event specification for one tensor dimension of a gated edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimEventSpec {
    pub extent: Dim,
    pub producer_access: DimAccessPattern,
    pub consumer_access: DimAccessPattern,
    pub span: EventSpan,
    pub trigger: DimTriggerCount,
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
    /// has a [`DimTriggerCount::Uniform`] factor (exact for all coordinates,
    /// including unaligned tails).
    pub fn uniform_trigger_count(&self) -> Option<u64> {
        let mut prod = 1u64;
        for dim in &self.dims {
            let DimTriggerCount::Uniform(f) = dim.trigger else {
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

        if !is_schedulable_op(ctx, op) {
            return err_unlowered_op(op);
        }
        let Some(cons_sched) = op_schedule(ctx, op) else {
            return verify_err!(op.deref(ctx).loc(), EventAnalysisErr::MissingSchedule);
        };

        for cons_opd_idx in 0..op.deref(ctx).get_num_operands() {
            let val = op.deref(ctx).get_operand(cons_opd_idx);
            let Some((prod_op, prod_res_idx)) = find_producer_in_block(ctx, val, entry) else {
                // Ungated graph input (block argument).
                continue;
            };

            if !is_schedulable_op(ctx, prod_op) {
                return err_unlowered_op(prod_op);
            }
            let Some(prod_sched) = op_schedule(ctx, prod_op) else {
                return verify_err!(prod_op.deref(ctx).loc(), EventAnalysisErr::MissingSchedule);
            };

            let edge = analyze_producer_consumer_edge(
                ctx,
                prod_op,
                &prod_sched,
                prod_res_idx,
                op,
                &cons_sched,
                cons_opd_idx,
                val,
            )?;
            edges.push(edge);
        }
    }

    Ok(EventPlan { edges })
}

/// Whether `op` becomes a Task family: an `mkf.kernel` or a structured op.
pub fn is_schedulable_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    Operation::is_op::<KernelOp>(op, ctx)
        || op_impls::<dyn StructuredOpInterface>(&*Operation::get_op_dyn(op, ctx))
}

/// How the Tasks of `producer` tile each dimension of its result `result_idx`.
pub(crate) fn op_producer_dim_accesses(
    ctx: &Context,
    producer: Ptr<Operation>,
    schedule: &ScheduleAttr,
    result_idx: usize,
) -> Option<Vec<DimAccessPattern>> {
    if let Some(kernel) = Operation::get_op::<KernelOp>(producer, ctx) {
        let accesses = kernel.get_attr_out_accesses(ctx)?;
        return accesses
            .accesses()
            .get(result_idx)?
            .entries()
            .iter()
            .map(|&e| producer_dim_access(e, schedule))
            .collect();
    }
    let op = Operation::get_op_dyn(producer, ctx);
    op_cast::<dyn StructuredOpInterface>(&*op)?;
    // A structured op has one grid axis per result dimension, in order.
    Some(schedule.grid().iter().map(grid_tile).collect())
}

/// Which part of each dimension of operand `operand_idx` one Task of `consumer` reads.
pub(crate) fn op_consumer_dim_accesses(
    ctx: &Context,
    consumer: Ptr<Operation>,
    schedule: &ScheduleAttr,
    operand_idx: usize,
    wait: WaitGranularity,
) -> Option<Vec<DimAccessPattern>> {
    if let Some(kernel) = Operation::get_op::<KernelOp>(consumer, ctx) {
        let accesses = kernel.get_attr_in_accesses(ctx)?;
        return accesses
            .accesses()
            .get(operand_idx)?
            .entries()
            .iter()
            .map(|&e| consumer_dim_access(e, schedule, wait))
            .collect();
    }
    let op = Operation::get_op_dyn(consumer, ctx);
    op_cast::<dyn StructuredOpInterface>(&*op)?
        .operand_reads(ctx, operand_idx)
        .into_iter()
        .map(|read| match read {
            DimRead::Whole => Some(DimAccessPattern::Untiled),
            DimRead::Axis(axis) => schedule.grid().get(axis).map(grid_tile),
        })
        .collect()
}

fn grid_tile(at: &AxisTile) -> DimAccessPattern {
    DimAccessPattern::Tiled {
        axis: at.axis,
        tile_size: at.tile_size,
    }
}

// =======================================================================
// Edge & 1D Alignment Analysis (§5)
// =======================================================================

/// Derives the cross-SM [`EdgeEventSpec`] for one gated dataflow edge in
/// `mkg.graph` (`producer` result -> `consumer` operand, carrying
/// `gated_tensor`).
///
/// Because every `mkf.kernel` access map is a projected permutation, each
/// tensor dimension is aligned independently via [`align_dim`] to obtain its
/// 1D [`EventSpan`] and [`DimTriggerCount`].
#[allow(clippy::too_many_arguments)]
fn analyze_producer_consumer_edge(
    ctx: &Context,
    producer: Ptr<Operation>,
    producer_schedule: &ScheduleAttr,
    producer_result_idx: usize,
    consumer: Ptr<Operation>,
    consumer_schedule: &ScheduleAttr,
    consumer_operand_idx: usize,
    gated_tensor: Value,
) -> Result<EdgeEventSpec> {
    let loc = consumer.deref(ctx).loc().clone();
    let shape = TensorType::of_value(ctx, gated_tensor)
        .map_err(|_| verify_error!(loc.clone(), EventAnalysisErr::MalformedKernel))?
        .shape()
        .to_vec();

    let p_accesses =
        op_producer_dim_accesses(ctx, producer, producer_schedule, producer_result_idx)
            .ok_or_else(|| {
                verify_error!(producer.deref(ctx).loc(), EventAnalysisErr::MalformedKernel)
            })?;

    let wait_granularity = consumer_schedule.wait_granularity(consumer_operand_idx);
    let c_accesses = op_consumer_dim_accesses(
        ctx,
        consumer,
        consumer_schedule,
        consumer_operand_idx,
        wait_granularity,
    )
    .ok_or_else(|| verify_error!(loc.clone(), EventAnalysisErr::MalformedKernel))?;

    if p_accesses.len() != shape.len() || c_accesses.len() != shape.len() {
        return verify_err!(loc, EventAnalysisErr::MalformedKernel);
    }

    let mut dim_event_specs = Vec::with_capacity(shape.len());

    for (dim_idx, extent) in shape.into_iter().enumerate() {
        let producer_access = p_accesses[dim_idx];
        let consumer_access = c_accesses[dim_idx];

        let (span, trigger) = match align_dim(
            consumer_operand_idx,
            dim_idx,
            &extent,
            producer_access,
            consumer_access,
        ) {
            Ok(pair) => pair,
            Err(err) => return verify_err!(loc, err),
        };

        dim_event_specs.push(DimEventSpec {
            extent,
            producer_access,
            consumer_access,
            span,
            trigger,
        });
    }

    Ok(EdgeEventSpec {
        producer,
        producer_result_idx,
        consumer,
        consumer_operand_idx,
        wait_granularity,
        dims: dim_event_specs,
    })
}

/// Resolves a producer's output dimension access under `prod_sched`.
///
/// Only `grid` axes split writes across producer Tasks; `stream` axes and
/// pinned `0` are written wholly by one producer Task (`Untiled`).
pub(crate) fn producer_dim_access(
    entry: AccessEntry,
    sched: &ScheduleAttr,
) -> Option<DimAccessPattern> {
    match entry {
        AccessEntry::PinnedZero => Some(DimAccessPattern::Untiled),
        AccessEntry::Axis(axis) => match sched.placement(axis)? {
            AxisPlacement::Grid { tile, .. } => Some(DimAccessPattern::Tiled {
                axis,
                tile_size: tile,
            }),
            AxisPlacement::Stream { .. } => Some(DimAccessPattern::Untiled),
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
) -> Option<DimAccessPattern> {
    match entry {
        AccessEntry::PinnedZero => Some(DimAccessPattern::Untiled),
        AccessEntry::Axis(axis) => match sched.placement(axis)? {
            AxisPlacement::Grid { tile, .. } => Some(DimAccessPattern::Tiled {
                axis,
                tile_size: tile,
            }),
            AxisPlacement::Stream { tile, .. } => match wait {
                WaitGranularity::Task => Some(DimAccessPattern::Untiled),
                WaitGranularity::StreamStep => Some(DimAccessPattern::Tiled {
                    axis,
                    tile_size: tile,
                }),
            },
        },
    }
}

/// Computes the 1D `(EventSpan, DimTriggerCount)` for a single tensor dimension
/// of a producer → consumer edge (see `docs/EventPlanning.md`).
///
/// Chooses the smallest Event span `G` so each producer signals one Event and
/// each consumer wait polls one Event with a compile-time constant trigger count:
/// - **Producer `Untiled`:** `WholeDim` with `Uniform(1)`.
/// - **`T_p % T_c == 0`:** `Tiled(T_p)` with `Uniform(1)` (exact for any static
///   or symbolic extent, including partial tails).
/// - **Consumer `Untiled` (static `N`):** `WholeDim` with `Uniform(ceil(N / T_p))`.
/// - **Non-multiple `T_p`, `T_c` (static `N`):** `G = lcm(T_p, T_c)` (or
///   `WholeDim` when `G >= N`), emitting `WithTail` when the final partial span
///   covers fewer producer tiles than interior spans.
///
/// # Errors
///
/// Returns [`EventAnalysisErr::NonPositiveExtent`] if a static extent is `<= 0`,
/// [`EventAnalysisErr::SymbolicFanIn`] if an untiled consumer waits on a tiled
/// producer over a symbolic dimension, or [`EventAnalysisErr::MisalignedSymbolicDim`]
/// if `T_p % T_c != 0` on a symbolic dimension.
pub(crate) fn align_dim(
    operand_index: usize,
    dim: usize,
    extent: &Dim,
    producer: DimAccessPattern,
    consumer: DimAccessPattern,
) -> std::result::Result<(EventSpan, DimTriggerCount), EventAnalysisErr> {
    if let Dim::Static(n) = *extent
        && n <= 0
    {
        return Err(EventAnalysisErr::NonPositiveExtent { dim, extent: n });
    }

    match (producer, consumer) {
        (DimAccessPattern::Untiled, _) => Ok((EventSpan::WholeDim, DimTriggerCount::Uniform(1))),
        (
            DimAccessPattern::Tiled { tile_size: tp, .. },
            DimAccessPattern::Tiled { tile_size: tc, .. },
        ) if tp % tc == 0 => Ok((EventSpan::Tiled(tp), DimTriggerCount::Uniform(1))),
        (DimAccessPattern::Tiled { tile_size: tp, .. }, DimAccessPattern::Untiled) => {
            match extent {
                Dim::Static(n) => {
                    let count = ceil_div(*n as i128, tp as i128) as u64;
                    Ok((EventSpan::WholeDim, DimTriggerCount::Uniform(count)))
                }
                Dim::Symbolic(sym) => Err(EventAnalysisErr::SymbolicFanIn {
                    operand_index,
                    dim,
                    symbol: sym.to_string(),
                    producer_tile: tp,
                }),
            }
        }

        // Tp is NOT a multiple of Tc.
        (
            DimAccessPattern::Tiled { tile_size: tp, .. },
            DimAccessPattern::Tiled { tile_size: tc, .. },
        ) => match extent {
            Dim::Static(n) => {
                let n128 = *n as i128;
                let tp128 = tp as i128;
                let tc128 = tc as i128;
                let g = lcm(tp128, tc128);
                if g >= n128 {
                    let count = ceil_div(n128, tp128) as u64;
                    Ok((EventSpan::WholeDim, DimTriggerCount::Uniform(count)))
                } else {
                    let interior = (g / tp128) as u64;
                    let total_prod_tiles = ceil_div(n128, tp128) as u64;
                    let full_spans = (n128 / g) as u64;
                    let rem = n128 % g;
                    let trigger = if rem == 0 {
                        DimTriggerCount::Uniform(interior)
                    } else {
                        let tail = total_prod_tiles - full_spans * interior;
                        if tail == interior {
                            DimTriggerCount::Uniform(interior)
                        } else {
                            DimTriggerCount::WithTail { interior, tail }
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
        },
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use common::Dim;
    use dialect_mkf::axis::AxisId;

    use super::*;

    fn tiled(axis: u8, tile_size: i64) -> DimAccessPattern {
        DimAccessPattern::Tiled {
            axis: AxisId::new(axis).unwrap(),
            tile_size,
        }
    }

    /// §5 Row 2: `T_p = m * T_c` (`m >= 1`) yields exact `Uniform(1)` even on a
    /// symbolic extent (e.g. `BN=128 -> BK=64` over symbolic `B`).
    #[test]
    fn align_dim_exact_multiple_on_symbolic_and_static() {
        let (span, trig) = align_dim(0, 0, &Dim::sym("B"), tiled(0, 128), tiled(0, 64)).unwrap();
        assert_eq!(span, EventSpan::Tiled(128));
        assert_eq!(trig, DimTriggerCount::Uniform(1));
    }

    /// §5 Row 3a: static whole-dim consumer computes `ceil(N / T_p)` directly
    /// (catches computing `lcm(T_p, N)` when `T_p` does not divide `N`).
    #[test]
    fn align_dim_static_whole_dim_uses_ceil_div() {
        let (span, trig) = align_dim(
            0,
            1,
            &Dim::Static(300),
            tiled(1, 128),
            DimAccessPattern::Untiled,
        )
        .unwrap();
        assert_eq!(span, EventSpan::WholeDim);
        assert_eq!(trig, DimTriggerCount::Uniform(3));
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
            DimTriggerCount::WithTail {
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
        assert_eq!(trig, DimTriggerCount::Uniform(2));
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
            align_dim(
                0,
                0,
                &Dim::sym("B"),
                tiled(0, 128),
                DimAccessPattern::Untiled
            ),
            Err(EventAnalysisErr::SymbolicFanIn {
                operand_index: 0,
                dim: 0,
                symbol: "B".into(),
                producer_tile: 128,
            })
        );
    }
}
