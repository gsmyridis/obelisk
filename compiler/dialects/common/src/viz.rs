//! Graphviz (DOT) export of the def-use graph of any IR, plus a [`DumpDot`]
//! pass for tracing that graph across a pass pipeline.
//!
//! The drawing uses only dialect-agnostic structure, following MLIR's
//! `-view-op-graph`:
//!
//! - an op without regions is a box node;
//! - an op with regions is a cluster (a box drawn around its body);
//! - a block argument is an ellipse node;
//! - each SSA use is an edge from the value's definition to its user.
//!
//! On top of that, each op is coloured by its *provenance*: the
//! [`Location::Named`] leaves of its location. A pass that turns `matmul1`
//! into a kernel copies the location, and a fusion that merges `matmul1` and
//! `relu1` records `Fused[matmul1, relu1]`. Colours stay fixed across every
//! snapshot of a pipeline, so you can follow one source op from graph to
//! graph.
//!
//! Only one thing needs dialect knowledge: whether an op's operands *are*
//! its region's block arguments (as for `mkf.kernel`). A dialect supplies
//! that through a [`BindingHook`]; without one, operand edges stop at the
//! op's cluster boundary.

use std::{
    collections::HashMap,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

use pliron::{
    arg_error_noloc,
    basic_block::BasicBlock,
    builtin::attributes::{ATTR_KEY_GIVEN_NAMES, TypeAttr},
    common_traits::Named,
    context::{Context, Ptr},
    graph::visualize::DotLabel,
    identifier::Identifier,
    linked_list::ContainsLinkedList,
    location::Location,
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    printable::Printable,
    result::Result,
    r#type::Typed,
    value::Value,
};
use thiserror::Error;

// =======================================================================
// Dialect hook
// =======================================================================

/// How one operand of a region-holding op enters the op's region: the
/// operand *is* argument `arg` of the entry block of region `region`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperandBinding {
    pub region: usize,
    pub arg: usize,
    /// Extra text for the edge, such as an `mkf` access map.
    pub label: Option<String>,
}

/// Returns one [`OperandBinding`] per operand for ops whose operands feed
/// their region's arguments, and `None` for every other op.
pub type BindingHook = fn(&Context, Ptr<Operation>) -> Option<Vec<OperandBinding>>;

// =======================================================================
// Provenance and colours
// =======================================================================

/// The source names an op derives from: every [`Location::Named`] leaf of
/// `loc`, in order and without duplicates.
pub fn provenance(loc: &Location) -> Vec<String> {
    fn walk(loc: &Location, out: &mut Vec<String>) {
        match loc {
            Location::Named { name, .. } => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            Location::Fused { locations, .. } => {
                for l in locations {
                    walk(l, out);
                }
            }
            Location::CallSite { callee, .. } => walk(callee, out),
            Location::SrcPos { .. } | Location::Unknown => {}
        }
    }
    let mut out = Vec::new();
    walk(loc, &mut out);
    out
}

/// Fill, light fill and border colour for one provenance name.
struct Swatch {
    node: &'static str,
    light: &'static str,
    border: &'static str,
}

/// ColorBrewer blues / oranges / greens / purples / reds / greys.
const SWATCHES: [Swatch; 6] = [
    Swatch {
        node: "#9ecae1",
        light: "#deebf7",
        border: "#3182bd",
    },
    Swatch {
        node: "#fdae6b",
        light: "#fee6ce",
        border: "#e6550d",
    },
    Swatch {
        node: "#a1d99b",
        light: "#e5f5e0",
        border: "#31a354",
    },
    Swatch {
        node: "#bcbddc",
        light: "#efedf5",
        border: "#756bb1",
    },
    Swatch {
        node: "#fc9272",
        light: "#fee0d2",
        border: "#de2d26",
    },
    Swatch {
        node: "#bdbdbd",
        light: "#f0f0f0",
        border: "#636363",
    },
];

/// Assigns colours to provenance names in order of first appearance. Reuse
/// one palette across snapshots so a name keeps its colour.
#[derive(Debug, Default)]
pub struct Palette {
    names: Vec<String>,
}

impl Palette {
    fn swatch(&mut self, name: &str) -> &'static Swatch {
        let idx = match self.names.iter().position(|n| n == name) {
            Some(idx) => idx,
            None => {
                self.names.push(name.to_string());
                self.names.len() - 1
            }
        };
        &SWATCHES[idx % SWATCHES.len()]
    }

    /// DOT `style`, `fillcolor` and `color` for something derived from
    /// `names`, joined by `sep`. `light` picks the pale fills used for
    /// cluster backgrounds. Several names give stripes, one per name.
    fn style(&mut self, names: &[String], light: bool, base_style: &str, sep: &str) -> String {
        let swatches: Vec<&Swatch> = names.iter().map(|n| self.swatch(n)).collect();
        let fills: Vec<&str> = swatches
            .iter()
            .map(|s| if light { s.light } else { s.node })
            .collect();
        let (style, fill, border) = match swatches.first() {
            None => (base_style.to_string(), "white".to_string(), "#636363"),
            Some(s) if swatches.len() == 1 => (
                format!("filled,{base_style}"),
                fills[0].to_string(),
                s.border,
            ),
            Some(s) => ("striped".to_string(), fills.join(":"), s.border),
        };
        format!("style=\"{style}\"{sep}fillcolor=\"{fill}\"{sep}color=\"{border}\"")
    }
}

// =======================================================================
// DOT export
// =======================================================================

/// Renders the def-use graph of `root` (and everything nested in it) as a
/// Graphviz DOT digraph.
pub fn to_dot(
    ctx: &Context,
    root: Ptr<Operation>,
    palette: &mut Palette,
    bindings: Option<BindingHook>,
) -> String {
    let mut exporter = Exporter {
        ctx,
        palette,
        bindings,
        nodes: String::new(),
        edges: String::new(),
        op_ids: HashMap::new(),
        arg_ids: HashMap::new(),
    };
    exporter.emit_op(root, 1);
    exporter.emit_edges(root);

    format!(
        "digraph G {{\n  \
           compound=true;\n  \
           rankdir=TB;\n  \
           newrank=true;\n  \
           node [shape=box, fontname=\"Menlo\", fontsize=10];\n  \
           edge [fontname=\"Menlo\", fontsize=9, color=\"#555555\"];\n\
         {}{}}}\n",
        exporter.nodes, exporter.edges
    )
}

struct Exporter<'a> {
    ctx: &'a Context,
    palette: &'a mut Palette,
    bindings: Option<BindingHook>,
    nodes: String,
    edges: String,
    op_ids: HashMap<Ptr<Operation>, usize>,
    arg_ids: HashMap<Value, usize>,
}

impl Exporter<'_> {
    fn op_id(&mut self, op: Ptr<Operation>) -> usize {
        let next = self.op_ids.len();
        *self.op_ids.entry(op).or_insert(next)
    }

    fn arg_id(&mut self, arg: Value) -> usize {
        let next = self.arg_ids.len();
        *self.arg_ids.entry(arg).or_insert(next)
    }

    /// Op name, the attributes worth reading, and provenance.
    fn op_label(&self, op: Ptr<Operation>, names: &[String]) -> String {
        let ctx = self.ctx;
        let mut label = Operation::get_opid(op, ctx).to_string();
        let op_ref = op.deref(ctx);
        for (key, val) in op_ref.attributes.0.iter() {
            // Value names are already on the edges, and types are on the
            // edges and argument nodes; repeating them only adds noise.
            if *key == ATTR_KEY_GIVEN_NAMES || val.downcast_ref::<TypeAttr>().is_some() {
                continue;
            }
            let _ = write!(label, "\n{key}: {}", val.disp(ctx));
        }
        if !names.is_empty() {
            let _ = write!(label, "\nfrom: {}", names.join(" + "));
        }
        label
    }

    fn emit_op(&mut self, op: Ptr<Operation>, depth: usize) {
        let ctx = self.ctx;
        let id = self.op_id(op);
        let names = provenance(op.deref(ctx).loc());
        let label = self.op_label(op, &names);
        let pad = "  ".repeat(depth);
        let regions: Vec<_> = op.deref(ctx).regions().collect();

        if regions.is_empty() {
            let style = self.palette.style(&names, false, "solid", ", ");
            let _ = writeln!(
                self.nodes,
                "{pad}op{id} [label={}, {style}];",
                DotLabel(&label)
            );
            return;
        }

        let style = self.palette.style(&names, true, "rounded", "; ");
        let _ = writeln!(
            self.nodes,
            "{pad}subgraph cluster_op{id} {{\n{pad}  label={}; labeljust=l; {style};",
            DotLabel(&label),
        );
        let mut last_op = None;
        for region in regions {
            for block in region.iter::<BasicBlock>(ctx) {
                self.emit_block_args(block, depth + 1);
                for inner in block.iter::<Operation>(ctx) {
                    self.emit_op(inner, depth + 1);
                    last_op = Some(inner);
                }
            }
        }
        // The anchor is where edges into and out of the op as a whole attach.
        let op_ref = op.deref(ctx);
        if op_ref.get_num_operands() + op_ref.get_num_results() > 0 {
            let _ = writeln!(
                self.nodes,
                "{pad}  op{id} [shape=point, width=0.08, label=\"\"];"
            );
            // The terminator produces the op's results; draw it flowing into
            // the anchor so the anchor sits at the bottom of the cluster.
            if let (Some(term), true) = (last_op, op_ref.get_num_results() > 0) {
                let term_id = self.op_id(term);
                let _ = writeln!(
                    self.nodes,
                    "{pad}  op{term_id} -> op{id} [style=dashed, arrowhead=none];"
                );
            }
        }
        let _ = writeln!(self.nodes, "{pad}}}");
    }

    fn emit_block_args(&mut self, block: Ptr<BasicBlock>, depth: usize) {
        let ctx = self.ctx;
        let pad = "  ".repeat(depth);
        let args: Vec<Value> = block.deref(ctx).arguments().collect();
        for (i, arg) in args.into_iter().enumerate() {
            let id = self.arg_id(arg);
            let name = arg
                .given_name(ctx)
                .map_or_else(|| format!("arg{i}"), |n| n.to_string());
            let label = format!("{name}: {}", arg.get_type(ctx).disp(ctx));
            let _ = writeln!(
                self.nodes,
                "{pad}arg{id} [shape=ellipse, label={}];",
                DotLabel(&label)
            );
        }
    }

    /// Node id an edge leaving `value` starts from, plus any `ltail`.
    fn source(&mut self, value: Value) -> (String, Option<String>) {
        let ctx = self.ctx;
        match value.defining_op() {
            Some(def) => {
                let id = self.op_id(def);
                let tail = def
                    .deref(ctx)
                    .regions()
                    .next()
                    .map(|_| format!("ltail=cluster_op{id}"));
                (format!("op{id}"), tail)
            }
            None => (format!("arg{}", self.arg_id(value)), None),
        }
    }

    /// Edge text for `value`: its name and type for op results; nothing for
    /// block arguments, whose node already shows both.
    fn value_label(&self, value: Value) -> Option<String> {
        let ctx = self.ctx;
        let def = value.defining_op()?;
        let ty = value.get_type(ctx).disp(ctx).to_string();
        let name = value.given_name(ctx).map(|n| n.to_string()).or_else(|| {
            (def.deref(ctx).get_num_results() > 1)
                .then(|| format!("#{}", value.try_find_index(ctx).unwrap_or(0)))
        });
        Some(match name {
            Some(name) => format!("{name}: {ty}"),
            None => ty,
        })
    }

    fn emit_edges(&mut self, op: Ptr<Operation>) {
        let ctx = self.ctx;
        let id = self.op_id(op);
        let operands: Vec<Value> = op.deref(ctx).operands().collect();
        let has_regions = op.deref(ctx).regions().next().is_some();
        let bindings = self
            .bindings
            .and_then(|hook| hook(ctx, op))
            .filter(|b| b.len() == operands.len());

        for (i, value) in operands.into_iter().enumerate() {
            let (src, tail) = self.source(value);
            let (dst, head, label) = match bindings.as_ref().map(|b| &b[i]) {
                Some(binding) => {
                    let arg = self.bound_arg(op, binding);
                    let dst = format!("arg{}", self.arg_id(arg));
                    (dst, None, binding.label.clone())
                }
                None => (
                    format!("op{id}"),
                    has_regions.then(|| format!("lhead=cluster_op{id}")),
                    self.value_label(value),
                ),
            };
            let attrs: Vec<String> = [label.map(|l| format!("label={}", DotLabel(&l))), tail, head]
                .into_iter()
                .flatten()
                .collect();
            let _ = writeln!(self.edges, "  {src} -> {dst} [{}];", attrs.join(", "));
        }

        let nested: Vec<Ptr<Operation>> = op
            .deref(ctx)
            .regions()
            .flat_map(|r| r.iter::<BasicBlock>(ctx).collect::<Vec<_>>())
            .flat_map(|b| b.iter::<Operation>(ctx).collect::<Vec<_>>())
            .collect();
        for inner in nested {
            self.emit_edges(inner);
        }
    }

    fn bound_arg(&self, op: Ptr<Operation>, binding: &OperandBinding) -> Value {
        let ctx = self.ctx;
        let region = op.deref(ctx).get_region(binding.region);
        let entry = region
            .deref(ctx)
            .get_head()
            .expect("a bound region has an entry block");
        entry.deref(ctx).get_argument(binding.arg)
    }
}

// =======================================================================
// DumpDot pass
// =======================================================================

/// Errors produced by [`DumpDot`].
#[derive(Debug, Error)]
pub enum DumpDotErr {
    #[error("cannot write IR snapshot `{path}`: {msg}")]
    Io { path: PathBuf, msg: String },
}

/// Key of the shared [`Palette`] in the pass manager's custom state.
const PALETTE_KEY: &str = "dump_dot_palette";

/// A pass that changes nothing and snapshots the IR it runs on: the graph
/// as `<dir>/<tag>.dot` and the textual IR as `<dir>/<tag>.plir`. Interleave
/// it with real passes to trace a pipeline, as with MLIR's `-view-op-graph`.
///
/// All `DumpDot`s in one pipeline share a [`Palette`] (kept in the pass
/// manager's state), so a source op keeps its colour in every snapshot.
pub struct DumpDot {
    dir: PathBuf,
    tag: String,
    bindings: Option<BindingHook>,
}

impl DumpDot {
    pub fn new(dir: impl Into<PathBuf>, tag: impl Into<String>) -> Self {
        Self {
            dir: dir.into(),
            tag: tag.into(),
            bindings: None,
        }
    }

    /// Draws bound operands straight into region arguments (see
    /// [`BindingHook`]).
    pub fn with_bindings(mut self, hook: BindingHook) -> Self {
        self.bindings = Some(hook);
        self
    }

    /// Path of the snapshot file with extension `ext` (`dot` or `plir`).
    pub fn path(&self, ext: &str) -> PathBuf {
        self.dir.join(format!("{}.{ext}", self.tag))
    }
}

impl Pass for DumpDot {
    fn name(&self) -> &str {
        "dump-dot"
    }

    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let key = Identifier::try_from(PALETTE_KEY).expect("valid identifier");
        let palette = analyses
            .pm_data_mut()
            .state_mut()
            .custom_state
            .entry(key)
            .or_insert_with(|| Box::new(Palette::default()))
            .downcast_mut::<Palette>()
            .expect("`dump_dot_palette` state holds a Palette");
        let dot = to_dot(ctx, op, palette, self.bindings);
        write_file(&self.path("dot"), &dot)?;
        write_file(&self.path("plir"), &op.disp(ctx).to_string())?;
        Ok(PassResult::default())
    }
}

fn write_file(path: &Path, contents: &str) -> Result<()> {
    let io_err = |e: std::io::Error| {
        arg_error_noloc!(DumpDotErr::Io {
            path: path.to_path_buf(),
            msg: e.to_string(),
        })
    };
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(io_err)?;
    }
    fs::write(path, contents).map_err(io_err)
}
