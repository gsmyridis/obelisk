//! MKS dialect attributes (`mks.schedule`) and `KernelOp` attachment helpers.

use std::{cell::Ref, collections::BTreeMap, fmt};

use dialect_mkf::{
    axis::{AxisId, AxisSet},
    ops::kernel::KernelOp,
};
use pliron::{
    combine::{self, Parser, token},
    common_traits::Verify,
    context::{Context, Ptr},
    derive::pliron_attr,
    identifier::Identifier,
    impl_printable_for_display, input_error,
    irfmt::parsers::{delimited_list_parser, int_parser, location, spaced},
    location::Location,
    op::Op,
    operation::Operation,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
    printable::{self, Printable},
    result::Result,
    verify_err_noloc,
};
use thiserror::Error;

pliron::dict_key!(ATTR_KEY_SCHEDULE, "schedule");

// =======================================================================
// Errors
// =======================================================================

/// Errors from [`ScheduleAttr::verify`].
///
/// Cross-checks that depend on the host [`KernelOp`] or enclosing `mkg.graph`
/// (exact coverage of kernel axes, reduction axes in `stream`, `grid` axes
/// present in every yielded output, operand index bounds, `wait`/`reuse`
/// legality, and static cross-SM Event alignment) live in the kernel/graph
/// verifier.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScheduleAttrVerifyErr {
    #[error("tile size for axis `{axis}` must be > 0, got {tile}")]
    NonPositiveTile { axis: AxisId, tile: i64 },
    #[error("duplicate axis `{axis}` in schedule `grid`")]
    DuplicateAxisInGrid { axis: AxisId },
    #[error("duplicate axis `{axis}` in schedule `stream`")]
    DuplicateAxisInStream { axis: AxisId },
    #[error("axis `{axis}` appears in both schedule `grid` and `stream`")]
    AxisInBothGridAndStream { axis: AxisId },
    #[error("cluster size for axis `{axis}` must be > 0, got {size}")]
    NonPositiveClusterSize { axis: AxisId, size: i64 },
    #[error("duplicate axis `{axis}` in schedule `cluster`")]
    DuplicateAxisInCluster { axis: AxisId },
    #[error("cluster axis `{axis}` must appear in schedule `grid`")]
    ClusterAxisNotInGrid { axis: AxisId },
    #[error(
        "grid tile size {tile} for axis `{axis}` is not divisible by cluster size {cluster_size}"
    )]
    GridTileNotDivisibleByCluster {
        axis: AxisId,
        tile: i64,
        cluster_size: i64,
    },
}

// =======================================================================
// AxisTile & AxisPlacement
// =======================================================================

/// One `(axis, tile_size)` entry in `grid` or `stream` (e.g. `d0: 128`).
///
/// Non-positive tile sizes are accepted on parse and rejected by
/// [`ScheduleAttr::verify`] for clearer diagnostics, matching `Dim::Static`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisTile {
    pub axis: AxisId,
    pub tile_size: i64,
}

impl AxisTile {
    /// Creates a new [`AxisTile`] entry.
    pub const fn new(axis: AxisId, tile_size: i64) -> Self {
        Self { axis, tile_size }
    }
}

impl fmt::Display for AxisTile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.axis, self.tile_size)
    }
}

impl_printable_for_display!(AxisTile);

impl Parsable for AxisTile {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        AxisId::parser(())
            .skip(spaced(token(':')))
            .and(int_parser::<i64>())
            .map(|(axis, tile)| Self {
                axis,
                tile_size: tile,
            })
            .parse_stream(state_stream)
            .into()
    }
}

/// One `(axis, size)` entry in `cluster` (e.g. `d0: 2`), specifying how many
/// cooperating CTAs/SMs partition one logical `grid` tile along `axis`.
///
/// Non-positive cluster sizes are accepted on parse and rejected by
/// [`ScheduleAttr::verify`] for clearer diagnostics, matching [`AxisTile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisCluster {
    pub axis: AxisId,
    pub size: i64,
}

impl AxisCluster {
    /// Creates a new [`AxisCluster`] entry.
    pub const fn new(axis: AxisId, size: i64) -> Self {
        Self { axis, size }
    }
}

impl fmt::Display for AxisCluster {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.axis, self.size)
    }
}

impl_printable_for_display!(AxisCluster);

impl Parsable for AxisCluster {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        AxisId::parser(())
            .skip(spaced(token(':')))
            .and(int_parser::<i64>())
            .map(|(axis, size)| Self { axis, size })
            .parse_stream(state_stream)
            .into()
    }
}

/// Where a scheduled kernel axis sits (`grid` vs `stream`) along with its
/// positional index in that list and tile size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AxisPlacement {
    /// Partitioned across Tasks (space): `index` is this axis's coordinate
    /// position in the Task grid, and `tile` is its tile size in elements.
    Grid { index: usize, tile: i64 },
    /// Walked sequentially inside one Task (time): `index` is the outer-to-inner
    /// stream nesting depth (`0` = outermost), and `tile` is the tile size per
    /// stream step in elements.
    Stream { index: usize, tile: i64 },
}

impl AxisPlacement {
    /// Returns the tile size for this axis.
    pub const fn tile(self) -> i64 {
        match self {
            Self::Grid { tile, .. } | Self::Stream { tile, .. } => tile,
        }
    }
}

// =======================================================================
// WaitGranularity
// =======================================================================

/// Cross-SM wait granularity for a gated kernel operand in `mks.schedule`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WaitGranularity {
    /// Wait once before the Task starts for the whole slice read by the Task.
    #[default]
    Task,
    /// Wait inside the stream loop before each stream step for that step's tile.
    StreamStep,
}

impl WaitGranularity {
    /// Inverse of [`Self::keyword`].
    pub fn from_keyword(word: &str) -> Option<Self> {
        match word {
            "task" => Some(Self::Task),
            "stream_step" => Some(Self::StreamStep),
            _ => None,
        }
    }
}

impl fmt::Display for WaitGranularity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keyword = match self {
            Self::Task => "task",
            Self::StreamStep => "stream_step",
        };
        f.write_str(keyword)
    }
}

impl_printable_for_display!(WaitGranularity);

impl Parsable for WaitGranularity {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        location()
            .and(Identifier::parser(()))
            .then(|(loc, ident): (Location, Identifier)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    Self::from_keyword(ident.as_ref())
                        .ok_or_else(|| {
                            input_error!(
                                loc.clone(),
                                "unknown wait granularity `{ident}` (expected `task` or `stream_step`)"
                            )
                        })
                        .into_parse_result()
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}

// =======================================================================
// ReusePolicy
// =======================================================================

/// Multi-pass input reuse policy for a kernel operand consumed in ≥ 2 passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReusePolicy {
    /// Re-read the operand from HBM/L2 on each pass (saves SMEM).
    Reload,
    /// Keep the operand resident in SMEM across passes (saves HBM bandwidth).
    Retain,
}

impl ReusePolicy {
    /// Keyword used in textual IR.
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Reload => "reload",
            Self::Retain => "retain",
        }
    }

    /// Inverse of [`Self::keyword`].
    pub fn from_keyword(word: &str) -> Option<Self> {
        match word {
            "reload" => Some(Self::Reload),
            "retain" => Some(Self::Retain),
            _ => None,
        }
    }
}

impl fmt::Display for ReusePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.keyword())
    }
}

impl_printable_for_display!(ReusePolicy);

impl Parsable for ReusePolicy {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        location()
            .and(Identifier::parser(()))
            .then(|(loc, ident): (Location, Identifier)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    Self::from_keyword(ident.as_ref())
                        .ok_or_else(|| {
                            input_error!(
                                loc.clone(),
                                "unknown reuse policy `{ident}` (expected `reload` or `retain`)"
                            )
                        })
                        .into_parse_result()
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}

// =======================================================================
// ScheduleAttr
// =======================================================================

/// Declarative, target-neutral schedule attached to an `mkf.kernel` via
/// `schedule: mks.schedule <...>`.
///
/// ```text
/// mks.schedule <
///   grid    = [d0: 256, d1: 256],
///   cluster = [d0: 2, d1: 1],
///   stream  = [d2: 64],
///   wait    = { in 0: stream_step },
///   reuse   = { in 0: reload }
/// >
/// ```
///
/// - `grid` is ordered and defines the Task family's grid coordinate tuple.
/// - `cluster` is optional (default `1` along every `grid` axis) and specifies
///   how many cooperating CTAs/SMs split each logical `grid` tile (e.g.
///   Blackwell `cta_group::2` or Hopper TMA multicast).
/// - `stream` is ordered outer-to-inner and defines the sequential stream nest
///   inside each Task.
/// - `wait` and `reuse` reference kernel inputs by operand index (`in <idx>`),
///   never by SSA value names, because Pliron attributes cannot hold `Value`s.
#[pliron_attr(name = "mks.schedule")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScheduleAttr {
    grid: Vec<AxisTile>,
    cluster: Vec<AxisCluster>,
    stream: Vec<AxisTile>,
    wait: BTreeMap<usize, WaitGranularity>,
    reuse: BTreeMap<usize, ReusePolicy>,
}

impl ScheduleAttr {
    /// Creates a [`ScheduleAttr`] with the given `grid` and `stream` tilings
    /// and empty `cluster` / `wait` / `reuse` clauses.
    pub fn new(grid: Vec<AxisTile>, stream: Vec<AxisTile>) -> Self {
        Self {
            grid,
            cluster: Vec::new(),
            stream,
            wait: BTreeMap::new(),
            reuse: BTreeMap::new(),
        }
    }

    /// Creates a [`ScheduleAttr`] with explicit `grid`, `stream`, `wait`, and
    /// `reuse` maps (and empty `cluster`).
    pub fn with_policies(
        grid: Vec<AxisTile>,
        stream: Vec<AxisTile>,
        wait: BTreeMap<usize, WaitGranularity>,
        reuse: BTreeMap<usize, ReusePolicy>,
    ) -> Self {
        Self {
            grid,
            cluster: Vec::new(),
            stream,
            wait,
            reuse,
        }
    }

    /// Builder helper setting the optional `cluster` CTA-cooperation factors.
    pub fn with_cluster(mut self, cluster: Vec<AxisCluster>) -> Self {
        self.cluster = cluster;
        self
    }

    /// Builder helper setting the [`WaitGranularity`] for operand `operand_idx`.
    pub fn with_wait(mut self, operand_idx: usize, granularity: WaitGranularity) -> Self {
        self.wait.insert(operand_idx, granularity);
        self
    }

    /// Builder helper setting the [`ReusePolicy`] for operand `operand_idx`.
    pub fn with_reuse(mut self, operand_idx: usize, policy: ReusePolicy) -> Self {
        self.reuse.insert(operand_idx, policy);
        self
    }

    /// Ordered `grid` axis tilings.
    pub fn grid(&self) -> &[AxisTile] {
        &self.grid
    }

    /// Explicit `cluster` axis factors (empty when every `grid` axis has
    /// default cluster size `1`).
    pub fn cluster(&self) -> &[AxisCluster] {
        &self.cluster
    }

    /// Effective cluster CTA count along `axis` (defaults to `1` when omitted).
    pub fn cluster_size(&self, axis: AxisId) -> i64 {
        self.cluster
            .iter()
            .find(|c| c.axis == axis)
            .map_or(1, |c| c.size)
    }

    /// Total cooperating CTAs per logical `grid` Task (product of all `cluster`
    /// factors; `1` for single-SM schedules).
    pub fn total_cluster_size(&self) -> i64 {
        self.cluster
            .iter()
            .fold(1_i64, |acc, c| acc.saturating_mul(c.size))
    }

    /// Returns `true` if any `cluster` axis specifies more than 1 cooperating CTA.
    pub fn has_nontrivial_cluster(&self) -> bool {
        self.cluster.iter().any(|c| c.size > 1)
    }

    /// Per-CTA sub-tile size along a `grid` axis (`grid_tile / cluster_size`),
    /// or `None` if `axis` is not in `grid`.
    pub fn cta_tile_size(&self, axis: AxisId) -> Option<i64> {
        let entry = self.grid.iter().find(|e| e.axis == axis)?;
        let c = self.cluster_size(axis);
        (c > 0 && entry.tile_size % c == 0).then_some(entry.tile_size / c)
    }

    /// Ordered `stream` axis tilings (outer-to-inner).
    pub fn stream(&self) -> &[AxisTile] {
        &self.stream
    }

    /// Unordered set of axes in `grid`.
    pub fn grid_axes(&self) -> AxisSet {
        AxisSet::from_axes(self.grid.iter().map(|t| &t.axis))
    }

    /// Unordered set of axes in `stream`.
    pub fn stream_axes(&self) -> AxisSet {
        AxisSet::from_axes(self.stream.iter().map(|t| &t.axis))
    }

    /// Looks up whether `axis` is in `grid` or `stream`, returning its position
    /// and tile size.
    pub fn placement(&self, axis: AxisId) -> Option<AxisPlacement> {
        if let Some((index, entry)) = self.grid.iter().enumerate().find(|(_, e)| e.axis == axis) {
            return Some(AxisPlacement::Grid {
                index,
                tile: entry.tile_size,
            });
        }
        if let Some((index, entry)) = self.stream.iter().enumerate().find(|(_, e)| e.axis == axis) {
            return Some(AxisPlacement::Stream {
                index,
                tile: entry.tile_size,
            });
        }
        None
    }

    /// Explicit `wait` overrides keyed by kernel operand index.
    pub fn wait(&self) -> &BTreeMap<usize, WaitGranularity> {
        &self.wait
    }

    /// Effective [`WaitGranularity`] for `operand_idx` (defaults to
    /// [`WaitGranularity::Task`]).
    pub fn wait_granularity(&self, operand_idx: usize) -> WaitGranularity {
        self.wait.get(&operand_idx).copied().unwrap_or_default()
    }

    /// Explicit `reuse` policies keyed by kernel operand index.
    pub fn reuse_policies(&self) -> &BTreeMap<usize, ReusePolicy> {
        &self.reuse
    }

    /// Multi-pass [`ReusePolicy`] for `operand_idx`, if specified.
    pub fn reuse_policy(&self, operand_idx: usize) -> Option<ReusePolicy> {
        self.reuse.get(&operand_idx).copied()
    }
}

impl Verify for ScheduleAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        let mut grid_seen = AxisSet::EMPTY;
        for entry in &self.grid {
            if entry.tile_size <= 0 {
                return verify_err_noloc!(ScheduleAttrVerifyErr::NonPositiveTile {
                    axis: entry.axis,
                    tile: entry.tile_size,
                });
            }
            if !grid_seen.insert(entry.axis) {
                return verify_err_noloc!(ScheduleAttrVerifyErr::DuplicateAxisInGrid {
                    axis: entry.axis,
                });
            }
        }

        let mut stream_seen = AxisSet::EMPTY;
        for entry in &self.stream {
            if entry.tile_size <= 0 {
                return verify_err_noloc!(ScheduleAttrVerifyErr::NonPositiveTile {
                    axis: entry.axis,
                    tile: entry.tile_size,
                });
            }
            if !stream_seen.insert(entry.axis) {
                return verify_err_noloc!(ScheduleAttrVerifyErr::DuplicateAxisInStream {
                    axis: entry.axis,
                });
            }
            if grid_seen.contains(entry.axis) {
                return verify_err_noloc!(ScheduleAttrVerifyErr::AxisInBothGridAndStream {
                    axis: entry.axis,
                });
            }
        }

        let mut cluster_seen = AxisSet::EMPTY;
        for entry in &self.cluster {
            if entry.size <= 0 {
                return verify_err_noloc!(ScheduleAttrVerifyErr::NonPositiveClusterSize {
                    axis: entry.axis,
                    size: entry.size,
                });
            }
            if !cluster_seen.insert(entry.axis) {
                return verify_err_noloc!(ScheduleAttrVerifyErr::DuplicateAxisInCluster {
                    axis: entry.axis,
                });
            }
            let Some(grid_entry) = self.grid.iter().find(|g| g.axis == entry.axis) else {
                return verify_err_noloc!(ScheduleAttrVerifyErr::ClusterAxisNotInGrid {
                    axis: entry.axis,
                });
            };
            if grid_entry.tile_size % entry.size != 0 {
                return verify_err_noloc!(ScheduleAttrVerifyErr::GridTileNotDivisibleByCluster {
                    axis: entry.axis,
                    tile: grid_entry.tile_size,
                    cluster_size: entry.size,
                });
            }
        }

        Ok(())
    }
}

impl Printable for ScheduleAttr {
    fn fmt(
        &self,
        _ctx: &Context,
        _state: &printable::State,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "<grid = [")?;
        for (i, entry) in self.grid.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{entry}")?;
        }
        write!(f, "]")?;

        if !self.cluster.is_empty() {
            write!(f, ", cluster = [")?;
            for (i, entry) in self.cluster.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{entry}")?;
            }
            write!(f, "]")?;
        }

        write!(f, ", stream = [")?;
        for (i, entry) in self.stream.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{entry}")?;
        }
        write!(f, "]")?;

        if !self.wait.is_empty() {
            write!(f, ", wait = {{")?;
            for (i, (opd, gran)) in self.wait.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "in {opd}: {gran}")?;
            }
            write!(f, "}}")?;
        }

        if !self.reuse.is_empty() {
            write!(f, ", reuse = {{")?;
            for (i, (opd, policy)) in self.reuse.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "in {opd}: {policy}")?;
            }
            write!(f, "}}")?;
        }

        write!(f, ">")
    }
}

/// One parsed clause inside `mks.schedule <...>`.
enum ScheduleClause {
    Grid(Vec<AxisTile>),
    Cluster(Vec<AxisCluster>),
    Stream(Vec<AxisTile>),
    Wait(BTreeMap<usize, WaitGranularity>),
    Reuse(BTreeMap<usize, ReusePolicy>),
}

/// Parses `{ in <idx>: <V>, ... }`, rejecting duplicate operand indices.
fn operand_map_parser<'a, V>(
    clause_name: &'static str,
) -> impl Parser<StateStream<'a>, Output = BTreeMap<usize, V>>
where
    V: Parsable<Arg = (), Parsed = V> + Clone + 'static,
{
    let in_kw =
        location()
            .and(Identifier::parser(()))
            .then(move |(loc, ident): (Location, Identifier)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    if ident.as_ref() == "in" {
                        Ok(()).into_parse_result()
                    } else {
                        Err(input_error!(
                            loc.clone(),
                            "expected `in <operand_index>` in `{clause_name}`, got `{ident}`"
                        ))
                        .into_parse_result()
                    }
                })
            });

    let entry = location()
        .and(in_kw.with(spaced(int_parser::<usize>())))
        .skip(spaced(token(':')))
        .and(spaced(V::parser(())));

    delimited_list_parser('{', '}', ',', entry).then(move |entries: Vec<((Location, usize), V)>| {
        combine::parser(move |_: &mut StateStream<'a>| {
            let mut map = BTreeMap::new();
            for ((loc, opd), val) in &entries {
                if map.insert(*opd, val.clone()).is_some() {
                    return Err(input_error!(
                        loc.clone(),
                        "duplicate operand `in {opd}` in `{clause_name}`"
                    ))
                    .into_parse_result();
                }
            }
            Ok(map).into_parse_result()
        })
    })
}

impl Parsable for ScheduleAttr {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let clause = location()
            .and(Identifier::parser(()))
            .skip(spaced(token('=')))
            .then(|(loc, key): (Location, Identifier)| {
                combine::parser(move |stream: &mut StateStream<'a>| match key.as_ref() {
                    "grid" => delimited_list_parser('[', ']', ',', AxisTile::parser(()))
                        .map(|v| (loc.clone(), ScheduleClause::Grid(v)))
                        .parse_stream(stream)
                        .into(),
                    "cluster" => delimited_list_parser('[', ']', ',', AxisCluster::parser(()))
                        .map(|v| (loc.clone(), ScheduleClause::Cluster(v)))
                        .parse_stream(stream)
                        .into(),
                    "stream" => delimited_list_parser('[', ']', ',', AxisTile::parser(()))
                        .map(|v| (loc.clone(), ScheduleClause::Stream(v)))
                        .parse_stream(stream)
                        .into(),
                    "wait" => operand_map_parser::<WaitGranularity>("wait")
                        .map(|m| (loc.clone(), ScheduleClause::Wait(m)))
                        .parse_stream(stream)
                        .into(),
                    "reuse" => operand_map_parser::<ReusePolicy>("reuse")
                        .map(|m| (loc.clone(), ScheduleClause::Reuse(m)))
                        .parse_stream(stream)
                        .into(),
                    other => Err(input_error!(
                        loc.clone(),
                        "unknown `mks.schedule` clause `{other}` (expected `grid`, `cluster`, `stream`, `wait`, or `reuse`)"
                    ))
                    .into_parse_result(),
                })
            });

        location()
            .and(delimited_list_parser('<', '>', ',', clause))
            .then(
                |(attr_loc, clauses): (Location, Vec<(Location, ScheduleClause)>)| {
                    combine::parser(move |_: &mut StateStream<'a>| {
                        let mut grid: Option<Vec<AxisTile>> = None;
                        let mut cluster: Option<Vec<AxisCluster>> = None;
                        let mut stream: Option<Vec<AxisTile>> = None;
                        let mut wait: Option<BTreeMap<usize, WaitGranularity>> = None;
                        let mut reuse: Option<BTreeMap<usize, ReusePolicy>> = None;

                        for (loc, clause) in &clauses {
                            match clause {
                                ScheduleClause::Grid(v) => {
                                    if grid.replace(v.clone()).is_some() {
                                        return Err(input_error!(
                                            loc.clone(),
                                            "duplicate `grid` clause in `mks.schedule`"
                                        ))
                                        .into_parse_result();
                                    }
                                }
                                ScheduleClause::Cluster(v) => {
                                    if cluster.replace(v.clone()).is_some() {
                                        return Err(input_error!(
                                            loc.clone(),
                                            "duplicate `cluster` clause in `mks.schedule`"
                                        ))
                                        .into_parse_result();
                                    }
                                }
                                ScheduleClause::Stream(v) => {
                                    if stream.replace(v.clone()).is_some() {
                                        return Err(input_error!(
                                            loc.clone(),
                                            "duplicate `stream` clause in `mks.schedule`"
                                        ))
                                        .into_parse_result();
                                    }
                                }
                                ScheduleClause::Wait(m) => {
                                    if wait.replace(m.clone()).is_some() {
                                        return Err(input_error!(
                                            loc.clone(),
                                            "duplicate `wait` clause in `mks.schedule`"
                                        ))
                                        .into_parse_result();
                                    }
                                }
                                ScheduleClause::Reuse(m) => {
                                    if reuse.replace(m.clone()).is_some() {
                                        return Err(input_error!(
                                            loc.clone(),
                                            "duplicate `reuse` clause in `mks.schedule`"
                                        ))
                                        .into_parse_result();
                                    }
                                }
                            }
                        }

                        let Some(grid) = grid else {
                            return Err(input_error!(
                                attr_loc.clone(),
                                "`mks.schedule` is missing required `grid` clause"
                            ))
                            .into_parse_result();
                        };
                        let Some(stream) = stream else {
                            return Err(input_error!(
                                attr_loc.clone(),
                                "`mks.schedule` is missing required `stream` clause"
                            ))
                            .into_parse_result();
                        };

                        Ok(ScheduleAttr {
                            grid,
                            cluster: cluster.unwrap_or_default(),
                            stream,
                            wait: wait.unwrap_or_default(),
                            reuse: reuse.unwrap_or_default(),
                        })
                        .into_parse_result()
                    })
                },
            )
            .parse_stream(state_stream)
            .into()
    }
}

// =======================================================================
// KernelScheduleExt
// =======================================================================

/// Extension methods for reading and attaching [`ScheduleAttr`] on an
/// [`mkf.kernel`](KernelOp) without `dialect-mkf` knowing about `dialect-mks`.
pub trait KernelScheduleExt {
    /// Returns the attached `schedule` attribute, if present.
    fn schedule<'a>(&self, ctx: &'a Context) -> Option<Ref<'a, ScheduleAttr>>;

    /// Attaches (or replaces) the `schedule` attribute on this kernel.
    fn set_schedule(&self, ctx: &mut Context, schedule: ScheduleAttr);

    /// Removes the `schedule` attribute from this kernel, returning it if present.
    fn remove_schedule(&self, ctx: &mut Context) -> Option<ScheduleAttr>;
}

impl KernelScheduleExt for KernelOp {
    fn schedule<'a>(&self, ctx: &'a Context) -> Option<Ref<'a, ScheduleAttr>> {
        Ref::filter_map(self.get_operation().deref(ctx), |op| {
            op.attributes.get::<ScheduleAttr>(&ATTR_KEY_SCHEDULE)
        })
        .ok()
    }

    fn set_schedule(&self, ctx: &mut Context, schedule: ScheduleAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_SCHEDULE.clone(), schedule);
    }

    fn remove_schedule(&self, ctx: &mut Context) -> Option<ScheduleAttr> {
        remove_op_schedule(ctx, self.get_operation())
    }
}

/// Returns the attached `mks.schedule` on any operation, if present.
pub fn op_schedule(ctx: &Context, op: Ptr<Operation>) -> Option<ScheduleAttr> {
    op.deref(ctx)
        .attributes
        .get::<ScheduleAttr>(&ATTR_KEY_SCHEDULE)
        .cloned()
}

/// Attaches `schedule` to any operation's `attr_dict`.
pub fn set_op_schedule(ctx: &mut Context, op: Ptr<Operation>, schedule: ScheduleAttr) {
    op.deref_mut(ctx)
        .attributes
        .set(ATTR_KEY_SCHEDULE.clone(), schedule);
}

/// Removes and returns any `mks.schedule` attached to `op`.
pub fn remove_op_schedule(ctx: &mut Context, op: Ptr<Operation>) -> Option<ScheduleAttr> {
    op.deref_mut(ctx)
        .attributes
        .0
        .remove(&ATTR_KEY_SCHEDULE)
        .and_then(|attr| attr.downcast::<ScheduleAttr>().ok())
        .map(|boxed| *boxed)
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::{DType, parse::parse_from_str, test::parse_type};
    use dialect_mkf::{
        access::{AccessEntry, AccessMap},
        attributes::AccessesAttr,
        ops::{
            contract::ContractOp,
            elementwise::{CastOp, ReluOp},
        },
    };
    use dialect_mkg::ops::GraphOp;
    use pliron::{attribute::AttrObj, ident, operation::Operation, result::ExpectOk};
    use rstest::rstest;

    fn tile(i: u8, t: i64) -> AxisTile {
        AxisTile::new(AxisId::id(i), t)
    }

    fn cluster(i: u8, s: i64) -> AxisCluster {
        AxisCluster::new(AxisId::id(i), s)
    }

    fn verify_err(ctx: &Context, attr: &ScheduleAttr) -> ScheduleAttrVerifyErr {
        let err = attr
            .verify(ctx)
            .expect_err("schedule attribute verifier should reject");
        err.err
            .downcast_ref::<ScheduleAttrVerifyErr>()
            .unwrap_or_else(|| panic!("expected ScheduleAttrVerifyErr, got: {}", err.err))
            .clone()
    }

    #[test]
    fn schedule_attr_roundtrips_with_optional_clauses_and_clause_reordering() {
        let mut ctx = Context::new();
        let cases = [
            // Bare grid + stream (including empty stream for pure elementwise).
            ScheduleAttr::new(vec![tile(0, 128), tile(1, 128)], vec![]),
            // Empty grid (all-stream kernel).
            ScheduleAttr::new(vec![], vec![tile(0, 64)]),
            // Full schedule with cluster, wait, and reuse.
            ScheduleAttr::new(vec![tile(0, 256), tile(1, 256)], vec![tile(2, 64)])
                .with_cluster(vec![cluster(0, 2), cluster(1, 1)])
                .with_wait(0, WaitGranularity::StreamStep)
                .with_wait(1, WaitGranularity::Task)
                .with_reuse(0, ReusePolicy::Reload)
                .with_reuse(2, ReusePolicy::Retain),
        ];

        for attr in cases {
            let obj: AttrObj = Box::new(attr.clone());
            let printed = obj.disp(&ctx).to_string();
            let parsed = parse_from_str::<AttrObj>(&mut ctx, &printed).expect_ok(&ctx);
            parsed.verify(&ctx).expect_ok(&ctx);
            assert_eq!(parsed.downcast_ref::<ScheduleAttr>(), Some(&attr));
        }

        // Multiline, reordered clauses parse to the exact same canonical attr.
        let multiline = r#"mks.schedule <
            wait = { in 0: stream_step },
            stream = [d2: 64],
            cluster = [d0: 2],
            reuse = { in 0: retain },
            grid = [d0: 256, d1: 128]
        >"#;
        let parsed = parse_from_str::<AttrObj>(&mut ctx, multiline).expect_ok(&ctx);
        parsed.verify(&ctx).expect_ok(&ctx);
        let expected = ScheduleAttr::new(vec![tile(0, 256), tile(1, 128)], vec![tile(2, 64)])
            .with_cluster(vec![cluster(0, 2)])
            .with_wait(0, WaitGranularity::StreamStep)
            .with_reuse(0, ReusePolicy::Retain);
        assert_eq!(parsed.downcast_ref::<ScheduleAttr>(), Some(&expected));
    }

    #[rstest]
    #[case::missing_grid("mks.schedule <stream = [d2: 64]>")]
    #[case::missing_stream("mks.schedule <grid = [d0: 128]>")]
    #[case::duplicate_grid("mks.schedule <grid = [d0: 128], grid = [d1: 128], stream = []>")]
    #[case::duplicate_cluster(
        "mks.schedule <grid = [d0: 256], cluster = [d0: 2], cluster = [d0: 2], stream = []>"
    )]
    #[case::duplicate_stream("mks.schedule <grid = [], stream = [d0: 64], stream = [d1: 64]>")]
    #[case::duplicate_wait(
        "mks.schedule <grid = [], stream = [], wait = {in 0: task}, wait = {in 1: stream_step}>"
    )]
    #[case::duplicate_reuse(
        "mks.schedule <grid = [], stream = [], reuse = {in 0: reload}, reuse = {in 1: retain}>"
    )]
    #[case::unknown_clause("mks.schedule <grid = [], stream = [], warps = [4]>")]
    #[case::unknown_wait_granularity("mks.schedule <grid = [], stream = [], wait = {in 0: warp}>")]
    #[case::unknown_reuse_policy("mks.schedule <grid = [], stream = [], reuse = {in 0: spill}>")]
    #[case::bad_in_keyword("mks.schedule <grid = [], stream = [], wait = {in0: task}>")]
    #[case::duplicate_operand(
        "mks.schedule <grid = [], stream = [], wait = {in 0: task, in 0: stream_step}>"
    )]
    fn schedule_attr_parse_rejects_malformed_syntax(#[case] input: &str) {
        let mut ctx = Context::new();
        assert!(
            parse_from_str::<AttrObj>(&mut ctx, input).is_err(),
            "should reject malformed schedule: {input}"
        );
    }

    #[test]
    fn schedule_attr_verify_rejects_invalid_tiles_and_axis_conflicts() {
        let mut ctx = Context::new();

        // Non-positive tile sizes parse cleanly and are rejected by verify.
        let zero_grid =
            parse_from_str::<AttrObj>(&mut ctx, "mks.schedule <grid = [d0: 0], stream = [d1: 64]>")
                .expect_ok(&ctx);
        assert_eq!(
            verify_err(&ctx, zero_grid.downcast_ref::<ScheduleAttr>().unwrap()),
            ScheduleAttrVerifyErr::NonPositiveTile {
                axis: AxisId::id(0),
                tile: 0,
            }
        );

        let neg_stream = parse_from_str::<AttrObj>(
            &mut ctx,
            "mks.schedule <grid = [d0: 128], stream = [d1: -16]>",
        )
        .expect_ok(&ctx);
        assert_eq!(
            verify_err(&ctx, neg_stream.downcast_ref::<ScheduleAttr>().unwrap()),
            ScheduleAttrVerifyErr::NonPositiveTile {
                axis: AxisId::id(1),
                tile: -16,
            }
        );

        assert_eq!(
            verify_err(
                &ctx,
                &ScheduleAttr::new(vec![tile(0, 128), tile(0, 64)], vec![])
            ),
            ScheduleAttrVerifyErr::DuplicateAxisInGrid {
                axis: AxisId::id(0)
            }
        );

        assert_eq!(
            verify_err(
                &ctx,
                &ScheduleAttr::new(vec![], vec![tile(2, 64), tile(2, 32)])
            ),
            ScheduleAttrVerifyErr::DuplicateAxisInStream {
                axis: AxisId::id(2)
            }
        );

        assert_eq!(
            verify_err(
                &ctx,
                &ScheduleAttr::new(vec![tile(0, 128)], vec![tile(0, 64)])
            ),
            ScheduleAttrVerifyErr::AxisInBothGridAndStream {
                axis: AxisId::id(0)
            }
        );

        let zero_cluster = parse_from_str::<AttrObj>(
            &mut ctx,
            "mks.schedule <grid = [d0: 256], cluster = [d0: 0], stream = []>",
        )
        .expect_ok(&ctx);
        assert_eq!(
            verify_err(&ctx, zero_cluster.downcast_ref::<ScheduleAttr>().unwrap()),
            ScheduleAttrVerifyErr::NonPositiveClusterSize {
                axis: AxisId::id(0),
                size: 0,
            }
        );

        assert_eq!(
            verify_err(
                &ctx,
                &ScheduleAttr::new(vec![tile(0, 256)], vec![])
                    .with_cluster(vec![cluster(0, 2), cluster(0, 2)])
            ),
            ScheduleAttrVerifyErr::DuplicateAxisInCluster {
                axis: AxisId::id(0)
            }
        );

        assert_eq!(
            verify_err(
                &ctx,
                &ScheduleAttr::new(vec![tile(0, 256)], vec![tile(1, 64)])
                    .with_cluster(vec![cluster(1, 2)])
            ),
            ScheduleAttrVerifyErr::ClusterAxisNotInGrid {
                axis: AxisId::id(1)
            }
        );

        assert_eq!(
            verify_err(
                &ctx,
                &ScheduleAttr::new(vec![tile(0, 128)], vec![]).with_cluster(vec![cluster(0, 3)])
            ),
            ScheduleAttrVerifyErr::GridTileNotDivisibleByCluster {
                axis: AxisId::id(0),
                tile: 128,
                cluster_size: 3,
            }
        );
    }

    /// Attaches `mks.schedule` onto `mkf.kernel` ops via `attr_dict`,
    /// round-trips the full `mkg.graph` (print -> parse -> verify), and reads
    /// / removes the schedules through `KernelScheduleExt`.
    #[test]
    fn scheduled_kernels_roundtrip_through_attr_dict() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");

        let graph = GraphOp::new(ctx, ident!("scheduled"), vec![x_ty, w_ty]).expect_ok(ctx);
        let gbody = graph.get_entry_block(ctx);
        let [x, w] = [0, 1].map(|i| gbody.deref(ctx).get_argument(i));

        let am = |ids: &[u8]| {
            AccessMap::new(ids.iter().map(|&i| AccessEntry::axis(i).unwrap()).collect()).unwrap()
        };
        let matmul_in = AccessesAttr::new(vec![am(&[0, 2]), am(&[2, 1])]);
        let elem_access = AccessesAttr::new(vec![am(&[0, 1])]);

        // Producer: MatMul
        let k1 = KernelOp::new(ctx, vec![x, w], vec![x_ty], matmul_in, elem_access.clone())
            .expect_ok(ctx);
        k1.get_operation().insert_at_back(gbody, ctx);
        let b1 = k1.get_body_block(ctx);
        let [a1, w_f] = [0, 1].map(|i| b1.deref(ctx).get_argument(i));
        let acc = ContractOp::new(ctx, a1, w_f, AxisSet::singleton(AxisId::id(2)), DType::F32)
            .expect_ok(ctx);
        acc.get_operation().insert_at_back(b1, ctx);
        let f16 = CastOp::new(ctx, acc.get_result_res(ctx), DType::F16).expect_ok(ctx);
        f16.get_operation().insert_at_back(b1, ctx);
        k1.set_yield(ctx, vec![f16.get_result_res(ctx)])
            .expect_ok(ctx);

        let sched1 = ScheduleAttr::new(vec![tile(0, 128), tile(1, 128)], vec![tile(2, 64)]);
        k1.set_schedule(ctx, sched1.clone());

        // Consumer: ReLU with a `wait` clause on operand 0
        let h_val = k1.get_operation().deref(ctx).get_result(0);
        let k2 = KernelOp::new(
            ctx,
            vec![h_val],
            vec![x_ty],
            elem_access.clone(),
            elem_access,
        )
        .expect_ok(ctx);
        k2.get_operation().insert_at_back(gbody, ctx);
        let b2 = k2.get_body_block(ctx);
        let a2 = b2.deref(ctx).get_argument(0);
        let rel = ReluOp::new(ctx, a2).expect_ok(ctx);
        rel.get_operation().insert_at_back(b2, ctx);
        k2.set_yield(ctx, vec![rel.get_result_res(ctx)])
            .expect_ok(ctx);

        let sched2 = ScheduleAttr::new(vec![tile(0, 128)], vec![tile(1, 64)])
            .with_wait(0, WaitGranularity::StreamStep);
        k2.set_schedule(ctx, sched2.clone());

        let y_val = k2.get_operation().deref(ctx).get_result(0);
        graph.set_output(ctx, vec![y_val]).expect_ok(ctx);
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        // Full graph round-trip: print -> parse -> verify.
        let printed = graph.get_operation().disp(ctx).to_string();
        let parsed = pliron::parsable::parse_from_str(Operation::top_level_parser(), ctx, &printed)
            .expect_ok(ctx);
        parsed.deref(ctx).verify(ctx).expect_ok(ctx);

        let parsed_graph = Operation::get_op::<GraphOp>(parsed, ctx).expect("mkg.graph");
        let gops: Vec<_> = parsed_graph.get_entry_block(ctx).iter(ctx).collect();
        let pk1 = Operation::get_op::<KernelOp>(gops[0], ctx).expect("first mkf.kernel");
        let pk2 = Operation::get_op::<KernelOp>(gops[1], ctx).expect("second mkf.kernel");

        assert_eq!(pk1.schedule(ctx).as_deref(), Some(&sched1));
        assert_eq!(pk2.schedule(ctx).as_deref(), Some(&sched2));
        assert_eq!(pk1.remove_schedule(ctx), Some(sched1));
        assert!(pk1.schedule(ctx).is_none());
    }
}
