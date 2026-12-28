//! Which Events order the Tasks of a scheduled graph, and how many completions each one needs.
//!
//! For every gated edge this finds the finest grid of Events such that a producer Task signals
//! one Event and one wait of the consumer polls one Event. The dimensions of the tensor are
//! independent, so each one is solved by itself in `align_dim`. Schedules for which a trigger
//! count would depend on a symbolic size are rejected.
//!
//! `docs/EventPlanning.md` derives the rules and compares them with enumerating Task pairs.

use common::{Dim, TypeExt, ceil_div, lcm};
use dialect_mkg::{ops::GraphOp, types::TensorType};
use pliron::{context::Context, result::Result, verify_err};
use thiserror::Error;

use super::{
    footprint::{DimAccessPattern, GatedEdge, consumer_footprint, producer_footprint},
    trigger_count::DimTriggerCount,
};
use crate::attributes::{ScheduleAttr, WaitGranularity, op_schedule};

// =======================================================================
// Errors
// =======================================================================

/// Reasons why a gated edge has no Events with constant trigger counts.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EventPlanErr {
    #[error("the accesses of gated operand {operand_index} do not match the shape of its tensor")]
    MalformedEdge { operand_index: usize },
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
// Event Plan
// =======================================================================

/// The Events of a scheduled graph: one grid of them per gated edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventPlan {
    pub edges: Vec<EdgeEvents>,
}

/// The grid of Events that orders the two sides of one gated edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeEvents {
    pub edge: GatedEdge,
    pub wait_granularity: WaitGranularity,
    /// One entry per dimension of the tensor, which is also one per dimension of the grid.
    pub dims: Vec<DimEvents>,
}

/// The Events of one edge along one dimension of its tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimEvents {
    /// Size of the tensor along this dimension.
    pub extent: Dim,
    pub span: EventSpan,
    pub trigger: DimTriggerCount,
}

/// The elements that one Event covers along one tensor dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventSpan {
    /// All of them: there is a single Event along the dimension.
    WholeDim,
    /// This many. The last Event may cover fewer.
    Tiled(i64),
}

// =======================================================================
// Planning
// =======================================================================

/// Derives the Events of every gated edge in `graph`.
///
/// Every op of `graph` must have a schedule that passed the per-op rules S1 to S4. Call
/// [`verify_scheduled_graph`](crate::verify_scheduled_graph) from outside this crate: it checks
/// them first and returns this plan.
///
/// # Errors
///
/// Returns an [`EventPlanErr`] if an edge needs a trigger count that is not a constant.
pub(crate) fn plan_events(ctx: &Context, graph: GraphOp) -> Result<EventPlan> {
    let mut edges = Vec::new();
    for consumer in graph.get_entry_block(ctx).iter(ctx) {
        // `mkg.output` has no schedule. It runs on no SM and waits for nothing.
        let Some(consumer_schedule) = op_schedule(ctx, consumer) else {
            continue;
        };
        for operand_idx in 0..consumer.deref(ctx).get_num_operands() {
            let Some(edge) = GatedEdge::into_operand(ctx, consumer, operand_idx) else {
                continue;
            };
            let producer_schedule =
                op_schedule(ctx, edge.producer).expect("the caller verified every schedule");
            let wait_granularity = consumer_schedule.wait_granularity(operand_idx);
            let dims = match align_edge(
                ctx,
                edge,
                &producer_schedule,
                &consumer_schedule,
                wait_granularity,
            ) {
                Ok(dims) => dims,
                Err(err) => return verify_err!(consumer.deref(ctx).loc(), err),
            };
            edges.push(EdgeEvents {
                edge,
                wait_granularity,
                dims,
            });
        }
    }
    Ok(EventPlan { edges })
}

/// The Events of `edge` along each dimension of its tensor, if the consumer waits per `wait`.
pub(crate) fn align_edge(
    ctx: &Context,
    edge: GatedEdge,
    producer_schedule: &ScheduleAttr,
    consumer_schedule: &ScheduleAttr,
    wait: WaitGranularity,
) -> std::result::Result<Vec<DimEvents>, EventPlanErr> {
    let operand_index = edge.consumer_operand_idx;
    let malformed = EventPlanErr::MalformedEdge { operand_index };

    let tensor = edge.consumer.deref(ctx).get_operand(operand_index);
    let Ok(tensor) = TensorType::of_value(ctx, tensor) else {
        return Err(malformed);
    };
    let shape = tensor.shape();
    let footprints = producer_footprint(
        ctx,
        edge.producer,
        producer_schedule,
        edge.producer_result_idx,
    )
    .zip(consumer_footprint(
        ctx,
        edge.consumer,
        consumer_schedule,
        operand_index,
        wait,
    ));
    let Some((written, read)) = footprints else {
        return Err(malformed);
    };
    if written.len() != shape.len() || read.len() != shape.len() {
        return Err(malformed);
    }

    (0..shape.len())
        .map(|dim| {
            let (span, trigger) =
                align_dim(operand_index, dim, &shape[dim], written[dim], read[dim])?;
            Ok(DimEvents {
                extent: shape[dim].clone(),
                span,
                trigger,
            })
        })
        .collect()
}

/// Finds the finest Events along one dimension such that no producer tile and no consumer tile
/// crosses from one Event into the next.
///
/// `T_p` and `T_c` are the producer's and the consumer's tile sizes and `N` a static extent:
///
/// | Producer | Consumer | Span | Producer tiles per Event |
/// | --- | --- | --- | --- |
/// | untiled | any | whole dimension | 1 |
/// | `T_p` | `T_c` that divides `T_p` | `T_p` | 1, for any extent |
/// | `T_p` | untiled | whole dimension | `ceil(N / T_p)` |
/// | `T_p` | any other `T_c` | `G = lcm(T_p, T_c)` | `G / T_p`, fewer in a partial last span |
///
/// The last two rows need a static extent, because the count depends on it.
fn align_dim(
    operand_index: usize,
    dim: usize,
    extent: &Dim,
    producer: DimAccessPattern,
    consumer: DimAccessPattern,
) -> std::result::Result<(EventSpan, DimTriggerCount), EventPlanErr> {
    if let Dim::Static(extent @ ..=0) = *extent {
        return Err(EventPlanErr::NonPositiveExtent { dim, extent });
    }

    let DimAccessPattern::Tiled(producer_tile) = producer else {
        return Ok((EventSpan::WholeDim, DimTriggerCount::Uniform(1)));
    };
    if let DimAccessPattern::Tiled(consumer_tile) = consumer
        && producer_tile % consumer_tile == 0
    {
        return Ok((EventSpan::Tiled(producer_tile), DimTriggerCount::Uniform(1)));
    }

    let extent = match extent {
        Dim::Static(n) => i128::from(*n),
        Dim::Symbolic(symbol) => {
            let symbol = symbol.to_string();
            return Err(match consumer {
                DimAccessPattern::Untiled => EventPlanErr::SymbolicFanIn {
                    operand_index,
                    dim,
                    symbol,
                    producer_tile,
                },
                DimAccessPattern::Tiled(consumer_tile) => EventPlanErr::MisalignedSymbolicDim {
                    operand_index,
                    dim,
                    symbol,
                    producer_tile,
                    consumer_tile,
                },
            });
        }
    };

    let producer_tile = i128::from(producer_tile);
    let producer_tiles = ceil_div(extent, producer_tile);
    let span = match consumer {
        DimAccessPattern::Untiled => extent,
        DimAccessPattern::Tiled(consumer_tile) => lcm(producer_tile, i128::from(consumer_tile)),
    };
    if span >= extent {
        let count = DimTriggerCount::Uniform(producer_tiles as u64);
        return Ok((EventSpan::WholeDim, count));
    }

    let interior = span / producer_tile;
    // Zero if the spans divide the extent, and then there is no partial last span.
    let tail = producer_tiles - (extent / span) * interior;
    let trigger = if tail == 0 || tail == interior {
        DimTriggerCount::Uniform(interior as u64)
    } else {
        DimTriggerCount::WithTail {
            interior: interior as u64,
            tail: tail as u64,
        }
    };
    Ok((EventSpan::Tiled(span as i64), trigger))
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use DimAccessPattern::{Tiled, Untiled};
    use rstest::rstest;

    /// Each case is one branch. The comments name the wrong answer it guards against.
    #[rstest]
    // A symbolic extent is fine as long as each Event has one producer.
    #[case(
        Dim::sym("B"),
        Tiled(128),
        Tiled(64),
        EventSpan::Tiled(128),
        DimTriggerCount::Uniform(1)
    )]
    // Rounding down to 2 would release the consumer before the last tile is written.
    #[case(
        Dim::Static(300),
        Tiled(128),
        Untiled,
        EventSpan::WholeDim,
        DimTriggerCount::Uniform(3)
    )]
    // A uniform 2 would wait forever on the last span, which has one producer tile.
    #[case(
        Dim::Static(320), Tiled(64), Tiled(128),
        EventSpan::Tiled(128), DimTriggerCount::WithTail { interior: 2, tail: 1 }
    )]
    // The spans divide the extent, so there is no last partial span with a count of 0.
    #[case(
        Dim::Static(256),
        Tiled(64),
        Tiled(128),
        EventSpan::Tiled(128),
        DimTriggerCount::Uniform(2)
    )]
    // The last span is partial, but it has as many producer tiles as the others.
    #[case(
        Dim::Static(250),
        Tiled(64),
        Tiled(128),
        EventSpan::Tiled(128),
        DimTriggerCount::Uniform(2)
    )]
    // `lcm` is 384, which is wider than the tensor.
    #[case(
        Dim::Static(200),
        Tiled(128),
        Tiled(192),
        EventSpan::WholeDim,
        DimTriggerCount::Uniform(2)
    )]
    fn align_dim_picks_span_and_count(
        #[case] extent: Dim,
        #[case] producer: DimAccessPattern,
        #[case] consumer: DimAccessPattern,
        #[case] span: EventSpan,
        #[case] trigger: DimTriggerCount,
    ) {
        assert_eq!(
            align_dim(0, 0, &extent, producer, consumer),
            Ok((span, trigger))
        );
    }

    /// Both counts would depend on `B`, so no constant is safe for every `B`.
    #[test]
    fn align_dim_rejects_symbolic_trigger_counts() {
        assert_eq!(
            align_dim(0, 0, &Dim::sym("B"), Tiled(64), Tiled(128)),
            Err(EventPlanErr::MisalignedSymbolicDim {
                operand_index: 0,
                dim: 0,
                symbol: "B".into(),
                producer_tile: 64,
                consumer_tile: 128,
            })
        );
        assert_eq!(
            align_dim(0, 0, &Dim::sym("B"), Tiled(128), Untiled),
            Err(EventPlanErr::SymbolicFanIn {
                operand_index: 0,
                dim: 0,
                symbol: "B".into(),
                producer_tile: 128,
            })
        );
    }
}
