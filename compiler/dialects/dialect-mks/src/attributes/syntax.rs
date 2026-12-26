//! Textual form of `mks.schedule` and its entries.
//!
//! Clauses may be parsed in any order and are always printed in the same one. The parser accepts
//! sizes that are not positive: the verifier rejects them with a better message.

use std::{collections::BTreeMap, fmt};

use dialect_mkf::axis::AxisId;
use pliron::{
    combine::{self, Parser, token},
    context::Context,
    identifier::Identifier,
    impl_printable_for_display, input_err, input_error,
    irfmt::parsers::{delimited_list_parser, int_parser, location, spaced},
    location::Location,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
    printable::{self, Printable},
    result::Result,
};

use super::{AxisCluster, AxisTile, ReusePolicy, ScheduleAttr, WaitGranularity};

// =======================================================================
// Keywords
// =======================================================================

/// Parses one word and turns it into a value with `lookup`.
///
/// `expected` describes the legal words, for the error message on any other word.
pub fn keyword_parser<'a, T: 'a>(
    expected: &'static str,
    lookup: fn(&str) -> Option<T>,
) -> impl Parser<StateStream<'a>, Output = T> {
    location()
        .and(Identifier::parser(()))
        .then(move |(loc, word): (Location, Identifier)| {
            combine::parser(move |_: &mut StateStream<'a>| {
                lookup(word.as_ref())
                    .ok_or_else(|| input_error!(loc.clone(), "expected {expected}, got `{word}`"))
                    .into_parse_result()
            })
        })
}

impl fmt::Display for WaitGranularity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.keyword())
    }
}

impl_printable_for_display!(WaitGranularity);

impl Parsable for WaitGranularity {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        keyword_parser("`task` or `stream_step`", |word| {
            Self::ALL.into_iter().find(|g| g.keyword() == word)
        })
        .parse_stream(state_stream)
        .into()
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
        keyword_parser("`reload` or `retain`", |word| {
            Self::ALL.into_iter().find(|p| p.keyword() == word)
        })
        .parse_stream(state_stream)
        .into()
    }
}

// =======================================================================
// Axis Entries
// =======================================================================

impl fmt::Display for AxisTile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.axis, self.tile_size)
    }
}

impl fmt::Display for AxisCluster {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.axis, self.size)
    }
}

/// Parses `[d<i>: <size>, ...]`.
fn axis_sizes_parser<'a>() -> impl Parser<StateStream<'a>, Output = Vec<(AxisId, i64)>> {
    let entry = AxisId::parser(())
        .skip(spaced(token(':')))
        .and(int_parser::<i64>());
    delimited_list_parser('[', ']', ',', entry)
}

// =======================================================================
// ScheduleAttr
// =======================================================================

impl Printable for ScheduleAttr {
    fn fmt(
        &self,
        _ctx: &Context,
        _state: &printable::State,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "<grid = [{}]", comma_separated(&self.grid))?;
        if !self.cluster.is_empty() {
            write!(f, ", cluster = [{}]", comma_separated(&self.cluster))?;
        }
        write!(f, ", stream = [{}]", comma_separated(&self.stream))?;
        write_operand_clause(f, "wait", &self.wait)?;
        write_operand_clause(f, "reuse", &self.reuse)?;
        write!(f, ">")
    }
}

fn comma_separated<T: fmt::Display>(items: impl IntoIterator<Item = T>) -> String {
    let items: Vec<String> = items.into_iter().map(|item| item.to_string()).collect();
    items.join(", ")
}

/// Writes `, <clause> = {in 0: <value>, ...}`, or nothing if the clause is empty.
fn write_operand_clause<V: fmt::Display>(
    f: &mut fmt::Formatter<'_>,
    clause: &str,
    values: &BTreeMap<usize, V>,
) -> fmt::Result {
    if values.is_empty() {
        return Ok(());
    }
    let entries = values
        .iter()
        .map(|(opd, value)| format!("in {opd}: {value}"));
    write!(f, ", {clause} = {{{}}}", comma_separated(entries))
}

/// The value of one clause inside `mks.schedule <...>`.
#[derive(Clone)]
enum Clause {
    Grid(Vec<AxisTile>),
    Cluster(Vec<AxisCluster>),
    Stream(Vec<AxisTile>),
    Wait(Vec<OperandEntry<WaitGranularity>>),
    Reuse(Vec<OperandEntry<ReusePolicy>>),
}

/// One `in <idx>: <value>` entry and where it was written.
type OperandEntry<V> = ((Location, usize), V);

/// Parses `{in <idx>: <V>, ...}`.
fn operand_entries_parser<'a, V>() -> impl Parser<StateStream<'a>, Output = Vec<OperandEntry<V>>>
where
    V: Parsable<Arg = (), Parsed = V> + 'static,
{
    let in_keyword = keyword_parser("`in <operand index>`", |word| (word == "in").then_some(()));
    let entry = location()
        .and(in_keyword.with(spaced(int_parser::<usize>())))
        .skip(spaced(token(':')))
        .and(spaced(V::parser(())));
    delimited_list_parser('{', '}', ',', entry)
}

/// Parses the value of the clause called `name`.
fn parse_clause<'a>(
    stream: &mut StateStream<'a>,
    loc: &Location,
    name: &str,
) -> ParseResult<'a, Clause> {
    let tiles = |sizes: Vec<(AxisId, i64)>| -> Vec<AxisTile> {
        sizes
            .into_iter()
            .map(|(a, n)| AxisTile::new(a, n))
            .collect()
    };
    match name {
        "grid" => axis_sizes_parser()
            .map(|sizes| Clause::Grid(tiles(sizes)))
            .parse_stream(stream)
            .into(),
        "cluster" => axis_sizes_parser()
            .map(|sizes| {
                let entries = sizes.into_iter().map(|(a, n)| AxisCluster::new(a, n));
                Clause::Cluster(entries.collect())
            })
            .parse_stream(stream)
            .into(),
        "stream" => axis_sizes_parser()
            .map(|sizes| Clause::Stream(tiles(sizes)))
            .parse_stream(stream)
            .into(),
        "wait" => operand_entries_parser()
            .map(Clause::Wait)
            .parse_stream(stream)
            .into(),
        "reuse" => operand_entries_parser()
            .map(Clause::Reuse)
            .parse_stream(stream)
            .into(),
        other => Err(input_error!(
            loc.clone(),
            "unknown `mks.schedule` clause `{other}` (expected `grid`, `cluster`, `stream`, \
             `wait`, or `reuse`)"
        ))
        .into_parse_result(),
    }
}

impl Parsable for ScheduleAttr {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let clause = location()
            .and(Identifier::parser(()))
            .skip(spaced(token('=')))
            .then(|(loc, name): (Location, Identifier)| {
                let clause_loc = loc.clone();
                combine::parser(move |stream: &mut StateStream<'a>| {
                    parse_clause(stream, &loc, name.as_ref())
                })
                .map(move |clause| (clause_loc.clone(), clause))
            });

        location()
            .and(delimited_list_parser('<', '>', ',', clause))
            .then(|(loc, clauses): (Location, Vec<(Location, Clause)>)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    from_clauses(&loc, clauses.clone()).into_parse_result()
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}

/// Builds the attribute from its clauses. Rejects a repeated clause and a missing `grid` or
/// `stream`.
fn from_clauses(attr_loc: &Location, clauses: Vec<(Location, Clause)>) -> Result<ScheduleAttr> {
    let (mut grid, mut cluster, mut stream) = (None, None, None);
    let (mut wait, mut reuse) = (None, None);
    for (loc, clause) in clauses {
        match clause {
            Clause::Grid(tiles) => set_once(&mut grid, tiles, "grid", loc)?,
            Clause::Cluster(sizes) => set_once(&mut cluster, sizes, "cluster", loc)?,
            Clause::Stream(tiles) => set_once(&mut stream, tiles, "stream", loc)?,
            Clause::Wait(entries) => {
                set_once(&mut wait, by_operand(entries, "wait")?, "wait", loc)?;
            }
            Clause::Reuse(entries) => {
                set_once(&mut reuse, by_operand(entries, "reuse")?, "reuse", loc)?;
            }
        }
    }
    let missing = |clause: &str| {
        input_error!(
            attr_loc.clone(),
            "`mks.schedule` is missing required `{clause}` clause"
        )
    };
    Ok(ScheduleAttr {
        grid: grid.ok_or_else(|| missing("grid"))?,
        cluster: cluster.unwrap_or_default(),
        stream: stream.ok_or_else(|| missing("stream"))?,
        wait: wait.unwrap_or_default(),
        reuse: reuse.unwrap_or_default(),
    })
}

fn set_once<T>(slot: &mut Option<T>, value: T, clause: &str, loc: Location) -> Result<()> {
    if slot.replace(value).is_some() {
        return input_err!(loc, "duplicate `{clause}` clause in `mks.schedule`");
    }
    Ok(())
}

fn by_operand<V>(entries: Vec<OperandEntry<V>>, clause: &str) -> Result<BTreeMap<usize, V>> {
    let mut values = BTreeMap::new();
    for ((loc, operand), value) in entries {
        if values.insert(operand, value).is_some() {
            return input_err!(loc, "duplicate operand `in {operand}` in `{clause}`");
        }
    }
    Ok(values)
}
