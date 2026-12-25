//! Hopper (`sm_90a`) Mojo source code emitter for verified Stage-B `mkt.graph`s.
//!
//! Lowers a checked [`MegakernelPlan`] directly to:
//! 1. One persistent warp-specialized megakernel (`<name>_megakernel`) using
//!    `TMATensorTile`, `SharedMemBarrier`, `TensorCoreAsync` (`wgmma.mma_async`),
//!    `warpgroup_reg_alloc` / `warpgroup_reg_dealloc`, dynamic shared memory
//!    (`external_memory`), grouped-M L2 swizzling, and GPU-scope release/acquire
//!    cross-SM Events (`atom.add.release.gpu` / `ld.acquire.gpu`).
//! 2. Optional unfused per-Task-family baseline kernels (`<name>_baseline_*`)
//!    sharing the exact same TMA + WGMMA tile implementation (Criterion 8).
//! 3. Host code: `prepare_<name>` builds the launch tables once and `launch_<name>_*` starts a
//!    run from them. Buffers come as bytes, by position, and symbolic dimensions (`B`) as
//!    arguments.
//! 4. `Program` and `PyInit_<name>`, which make the file a Python module when it is built as a
//!    shared library. The `obelisk_rt` package does the rest.
//! 5. Optional checks for tests: a CPU reference, and `audit_<name>`, which cross-compiles the
//!    kernels to `sm_90a` PTX and audits instructions and spills on any host.
//!
//! Each Task family is one Mojo function that finds its TMA descriptors, buffers and Events in
//! two tables, through a cursor. Families whose code comes out identical share the function, and
//! a repeated run of them, such as the layers of a model, becomes a loop. So kernel parameters
//! have a fixed size and code size does not grow with depth.

use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
};

use common::{DType, Dim};
use dialect_mkt::BoundExpr;

use super::{
    check::CtaSpec,
    config::{HopperConfig, SWIZZLE_SPAN},
};
use crate::{
    Access, BufferSpec, EmittedMojo, MkgenError,
    host::EmittedInit,
    mojo,
    plan::{
        ArgmaxTaskSpec, AttentionTaskSpec, BufRef, BufSpec, ChannelSpec, CoordSource,
        EventSyncSpec, GatherTaskSpec, GemmTaskSpec, MegakernelPlan, TaskKind, TaskSpec,
        TransferSpec,
    },
};

/// An emitted init function and the megakernel buffer each of its results fills.
pub struct InitStep {
    pub init: EmittedInit,
    /// `(result of init, external buffer)` pairs.
    pub fills: Vec<(usize, usize)>,
}

pub fn emit_source(
    plan: &MegakernelPlan,
    init: Option<&InitStep>,
    cta: &CtaSpec,
    cfg: &HopperConfig,
) -> Result<EmittedMojo, MkgenError> {
    let mut out = String::with_capacity(16 * 1024);

    let families = Families::new(plan, cfg)?;
    emit_header(&mut out, plan, cta, cfg);
    emit_constants(&mut out, plan, cta, cfg);
    families.emit(&mut out, plan);
    emit_megakernel(&mut out, plan, &families, cfg);
    if cfg.emit_baseline {
        for task in families.distinct(plan) {
            emit_baseline_kernel(&mut out, plan, task);
        }
    }

    emit_host_launchers(&mut out, plan, &families, cfg);

    if let Some(step) = init {
        emit_init_step(&mut out, plan, step);
    }
    emit_program(&mut out, plan, init, cfg)?;
    if cfg.emit_checks {
        emit_rule(
            &mut out,
            "Checks for Tests (CPU Reference & sm_90a PTX Audit)",
        );
        emit_reference_fns(&mut out, plan, &families);
        emit_audit(&mut out, plan, &families, cfg);
    }

    Ok(EmittedMojo {
        source: out,
        buffers: plan
            .external_bufs
            .iter()
            .map(|b| buffer_spec(plan, b))
            .collect(),
        init_buffers: init.map_or_else(Vec::new, |step| {
            step.init
                .params
                .iter()
                .map(|p| BufferSpec::new(p, Access::Read))
                .collect()
        }),
        sym_dims: plan.sym_dims.clone(),
        graph_name: plan.graph_name.clone(),
        smem_bytes: cta.smem_bytes,
        threads_per_cta: cta.threads_per_cta,
        register_budget_per_cta: cta.total_regs_per_cta,
        num_task_families: plan.tasks.len(),
        num_event_families: plan.events.len(),
    })
}

// =======================================================================
// Formatting Helpers
// =======================================================================

fn tma_coords(t: &TransferSpec) -> (String, String) {
    // 2D row-major tensor: offsets[0] is row, offsets[1] is col.
    // TMA 2D coordinates are (col_offset, row_offset).
    let row = match t.offsets[0] {
        Some((src, stride)) => format!("{} * {stride}", mojo::coord_src(src)),
        None => "0".to_string(),
    };
    let col = match t.offsets[1] {
        Some((src, stride)) => format!("{} * {stride}", mojo::coord_src(src)),
        None => "0".to_string(),
    };
    (col, row)
}

fn buf_var_name(plan: &MegakernelPlan, bref: BufRef) -> &str {
    match bref {
        BufRef::External(i) => &plan.external_bufs[i].name,
        BufRef::Alloc(i) => &plan.alloc_bufs[i].name,
    }
}

fn buf_spec(plan: &MegakernelPlan, bref: BufRef) -> &BufSpec {
    match bref {
        BufRef::External(i) => &plan.external_bufs[i],
        BufRef::Alloc(i) => &plan.alloc_bufs[i],
    }
}

/// Appends `text` with every line indented by `ind`.
fn emit_lines(out: &mut String, ind: &str, text: &str) {
    for line in text.lines() {
        if line.is_empty() {
            out.push('\n');
        } else {
            let _ = writeln!(out, "{ind}{line}");
        }
    }
}

fn emit_rule(out: &mut String, title: &str) {
    let rule = "# =======================================================================";
    let _ = writeln!(out, "{rule}\n# {title}\n{rule}");
}

fn panel_elems(dtype: DType) -> i64 {
    (SWIZZLE_SPAN / dtype.size_bytes()) as i64
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PortKind {
    /// Left operand of the products: K-major, loaded every stream step.
    Lhs,
    /// Right operand of one product: MN-major, loaded every stream step.
    Rhs,
    /// Row-major tile for the epilogue, loaded once before the stream.
    Side,
    /// Row-major result tile.
    Out,
}

/// One channel of a Task family with its place in the SMEM pool and its mbarriers.
struct Port<'a> {
    /// Position among the family's TMA descriptors.
    index: usize,
    /// `a`, `b0`, `b1`, ..., `s0`, ..., `out`: names every variable of the port.
    label: String,
    kind: PortKind,
    channel: &'a ChannelSpec,
    transfer: &'a TransferSpec,
    /// Byte offset of its first page. Channels of one CTA may hold different dtypes.
    base: usize,
    /// Index in `mbars` of the "page is full" mbarrier of its first page.
    full: u32,
    /// Same for "page is empty".
    empty: u32,
}

impl Port<'_> {
    fn upper(&self) -> String {
        self.label.to_uppercase()
    }

    /// Whether the port moves through its pages, one per stream step.
    fn cycles(&self) -> bool {
        matches!(self.kind, PortKind::Lhs | PortKind::Rhs)
    }

    /// Current page: a variable for a cycling port, the only page used otherwise.
    fn stage(&self) -> String {
        if self.cycles() {
            format!("{}_stage", self.label)
        } else {
            "0".to_string()
        }
    }

    /// The port's TMA descriptor, used in place: TMA cannot read a copy on the stack.
    fn tma(&self, id: usize) -> String {
        format!(
            "descs.unsafe_offset(desc_at + {}).unsafe_bitcast[K{id}_TMA_{}_T]()[]",
            self.index,
            self.upper()
        )
    }

    fn mbar(&self, first: u32) -> String {
        if self.cycles() {
            format!("mbars[unsafe_offset={first} + {}]", self.stage())
        } else {
            format!("mbars[unsafe_offset={first}]")
        }
    }

    fn full_mbar(&self) -> String {
        self.mbar(self.full)
    }

    fn empty_mbar(&self) -> String {
        self.mbar(self.empty)
    }

    /// `var smem_<label> = <current page as a tile>`.
    fn page_tile(&self, id: usize) -> String {
        let (l, up) = (&self.label, self.upper());
        let offset = if self.cycles() {
            format!("{} + {} * K{id}_PAGE_{up}_BYTES", self.base, self.stage())
        } else {
            self.base.to_string()
        };
        format!(
            "var smem_{l} = TileTensor(pages.unsafe_offset({offset}).unsafe_bitcast[Scalar[K{id}_{up}_DTYPE]](), K{id}_{up}_SMEM_LAYOUT)\n"
        )
    }

    fn init_cursor(&self, phase: u32) -> String {
        let l = &self.label;
        format!("var {l}_stage = 0\nvar {l}_phase: UInt32 = {phase}\n")
    }

    fn advance(&self, id: usize) -> String {
        let (l, up) = (&self.label, self.upper());
        format!(
            "{l}_stage += 1\nif {l}_stage == K{id}_DEPTH_{up}:\n    {l}_stage = 0\n    {l}_phase ^= 1\n"
        )
    }

    /// `ch_acquire` + `load_async` + `ch_push_async`.
    fn load(&self, id: usize) -> String {
        let (l, up) = (&self.label, self.upper());
        let (col, row) = tma_coords(self.transfer);
        let phase = if self.cycles() {
            format!("{l}_phase")
        } else {
            "1".to_string()
        };
        let mut text = format!(
            "{empty}.wait({phase})\n\
             {tile}\
             {full}.expect_bytes(K{id}_PAGE_{up}_BYTES)\n\
             {tma}.async_copy(smem_{l}, {full}, ({col}, {row}))\n",
            tma = self.tma(id),
            empty = self.empty_mbar(),
            full = self.full_mbar(),
            tile = self.page_tile(id),
        );
        if self.cycles() {
            text.push_str(&self.advance(id));
        }
        text
    }
}

/// The ports of a GEMM task in SMEM pool order. `out` is last.
/// When `split_k > 1`, side inputs and output are accessed directly in Phase 2 (no TMA/SMEM).
fn gemm_ports<'a>(t: &'a GemmTaskSpec, split_k: usize) -> Vec<Port<'a>> {
    let mut ports = Vec::new();
    let (mut base, mut mbar) = (0, 0);
    let mut add = |label: String, kind, channel: &'a ChannelSpec, transfer: &'a TransferSpec| {
        let ChannelSpec { depth, .. } = *channel;
        ports.push(Port {
            index: ports.len(),
            label,
            kind,
            channel,
            transfer,
            base,
            full: mbar,
            empty: mbar + depth,
        });
        base += channel.total_bytes();
        mbar += 2 * depth;
    };
    add("a".into(), PortKind::Lhs, &t.a.channel, &t.a.load);
    for (i, b) in t.b.iter().enumerate() {
        add(format!("b{i}"), PortKind::Rhs, &b.channel, &b.load);
    }
    if split_k <= 1 {
        for (i, s) in t.side.iter().enumerate() {
            add(format!("s{i}"), PortKind::Side, &s.channel, &s.load);
        }
        add("out".into(), PortKind::Out, &t.ch_out, &t.store_out);
    }
    ports
}

fn ports<'a>(t: &'a GemmTaskSpec) -> Vec<Port<'a>> {
    gemm_ports(t, 1)
}

/// Chooses a deterministic Split-K factor `S > 1` for a static-grid GEMM that under-utilizes
/// `cfg.num_sms`. Returns `1` when the grid already fills the GPU or Split-K does not apply.
fn gemm_split_k(plan: &MegakernelPlan, task: &TaskSpec, cfg: &HopperConfig) -> usize {
    if cfg.max_split_k <= 1 {
        return 1;
    }
    let TaskKind::Gemm(t) = &task.kind else {
        return 1;
    };
    let ([BoundExpr::Static(gm), BoundExpr::Static(gn)], BoundExpr::Static(k_bound)) =
        (&t.grid, &t.k_bound)
    else {
        return 1;
    };
    let out_buf = buf_spec(plan, t.store_out.buf);
    if out_buf.shape.len() != 2
        || !matches!(out_buf.shape[0], Dim::Static(_))
        || !matches!(out_buf.shape[1], Dim::Static(_))
    {
        return 1;
    }
    // Split-K Phase 2 indexes `out` and `side` directly at `[gr, gc]`, so require standard 2D
    // `[ti * BM, tj * BN]` addressing.
    let standard_2d = |tr: &TransferSpec| {
        tr.offsets[0] == Some((CoordSource::Grid(0), t.bm))
            && tr.offsets[1] == Some((CoordSource::Grid(1), t.bn))
    };
    if !standard_2d(&t.store_out) || !t.side.iter().all(|s| standard_2d(&s.load)) {
        return 1;
    }
    let base_tasks = (*gm * *gn) as usize;
    let num_sms = cfg.num_sms as usize;
    if base_tasks == 0 || base_tasks >= num_sms {
        return 1;
    }
    let k = *k_bound as usize;
    let max_s = (cfg.max_split_k as usize).min(num_sms / base_tasks);
    for s in (2..=max_s).rev() {
        if k.is_multiple_of(s) && k / s >= 2 {
            return s;
        }
    }
    1
}

/// Chooses a Split-KV factor `S > 1` for static-grid decode attention that under-utilizes
/// `cfg.num_sms`. Returns `1` when the grid already fills the GPU or Split-KV does not apply.
fn attn_split_kv(task: &TaskSpec, cfg: &HopperConfig) -> usize {
    if cfg.max_split_kv <= 1 {
        return 1;
    }
    let TaskKind::Attention(a) = &task.kind else {
        return 1;
    };
    let BoundExpr::Static(gm) = a.grid_m else {
        return 1;
    };
    if a.tile_m != 1 {
        return 1;
    }
    let base_tasks = (gm * a.config.num_kv_heads) as usize;
    let num_sms = cfg.num_sms as usize;
    if base_tasks == 0 || base_tasks >= num_sms {
        return 1;
    }
    (num_sms / base_tasks).min(cfg.max_split_kv as usize).max(1)
}

fn any_split(plan: &MegakernelPlan, cfg: &HopperConfig) -> bool {
    plan.tasks
        .iter()
        .any(|t| gemm_split_k(plan, t, cfg) > 1 || attn_split_kv(t, cfg) > 1)
}

fn max_mbar_count(plan: &MegakernelPlan) -> u32 {
    plan.tasks
        .iter()
        .filter_map(TaskSpec::as_gemm)
        .map(|g| 2 * g.channels().map(|c| c.depth).sum::<u32>())
        .max()
        .unwrap_or(1)
        .max(1)
}

/// Buffers a structured (non-TMA) Task addresses directly, in the order of its table slots.
fn slot_bufs(t: &TaskSpec) -> Vec<BufRef> {
    match &t.kind {
        TaskKind::Gemm(_) => Vec::new(),
        TaskKind::Gather(g) => vec![g.table, g.indices, g.out],
        TaskKind::Attention(a) => {
            let mut bufs = vec![a.qkv, a.k_cache, a.v_cache, a.cos, a.sin, a.pos, a.out];
            if let Some((q, k)) = a.qk_norm {
                bufs.extend([q, k]);
            }
            bufs
        }
        TaskKind::Argmax(a) => vec![a.logits, a.out],
    }
}

fn step_waits(t: &TaskSpec) -> &[EventSyncSpec] {
    t.as_gemm().map_or(&[], |g| &g.step_waits)
}

/// Every Event operation of a Task, in the order of its table slots, which follow the buffers'.
fn slot_syncs(t: &TaskSpec) -> impl Iterator<Item = &EventSyncSpec> {
    t.task_waits.iter().chain(step_waits(t)).chain(&t.signals)
}

/// Number of extra slots prepended before `slot_syncs` for Split-K / Split-KV scratch & sync.
fn split_prefix_slots(plan: &MegakernelPlan, t: &TaskSpec, cfg: &HopperConfig) -> usize {
    match &t.kind {
        TaskKind::Gemm(g) if gemm_split_k(plan, t, cfg) > 1 => {
            // partial_prod[0..P] + partial_rsum[0..R] + side[0..Side] + out + split_ev
            g.b.len() + g.row_sums.len() + g.side.len() + 2
        }
        TaskKind::Attention(_) if attn_split_kv(t, cfg) > 1 => {
            // partial_attn + split_ev
            2
        }
        _ => 0,
    }
}

fn num_slots(plan: &MegakernelPlan, t: &TaskSpec, cfg: &HopperConfig) -> usize {
    slot_bufs(t).len() + split_prefix_slots(plan, t, cfg) + slot_syncs(t).count()
}

fn num_descs(plan: &MegakernelPlan, t: &TaskSpec, cfg: &HopperConfig) -> usize {
    match &t.kind {
        TaskKind::Gemm(g) => gemm_ports(g, gemm_split_k(plan, t, cfg)).len(),
        _ => 0,
    }
}

/// Address in slot `i` of a Task, read from the launch table.
fn slot(dtype: DType, i: usize) -> String {
    format!("slot_ptr[{}](slots, slot_at + {i})", mojo::dtype(dtype))
}

fn wait_lines(plan: &MegakernelPlan, waits: &[EventSyncSpec], first_slot: usize) -> String {
    let mut text = String::new();
    for (i, wait) in waits.iter().enumerate() {
        let ev = &plan.events[wait.event_id];
        let _ = writeln!(
            text,
            "event_wait_acquire({}, {}, {})",
            slot(DType::UI32, first_slot + i),
            mojo::event_linear_idx(ev, wait),
            mojo::event_trigger(ev, wait)
        );
    }
    text
}

fn step_wait_divisor(wait: &EventSyncSpec) -> Option<i64> {
    wait.coord_map.iter().find_map(|entry| match entry {
        Some((CoordSource::StreamStep, div)) => Some(*div),
        _ => None,
    })
}

fn step_wait_uses_tj(wait: &EventSyncSpec) -> bool {
    wait.coord_map
        .iter()
        .any(|entry| matches!(entry, Some((CoordSource::Grid(1), _))))
}

/// Emits `step_waits` guarded so redundant waits for the same Event counter and proxy fence
/// are skipped across consecutive `k` steps (and across waves of the same row `ti`).
fn step_wait_lines(
    plan: &MegakernelPlan,
    waits: &[EventSyncSpec],
    first_slot: usize,
    is_split_k: bool,
    skip_same_ti: bool,
) -> String {
    let mut text = String::new();
    for (i, wait) in waits.iter().enumerate() {
        let ev = &plan.events[wait.event_id];
        let call = format!(
            "event_wait_acquire({}, {}, {})",
            slot(DType::UI32, first_slot + i),
            mojo::event_linear_idx(ev, wait),
            mojo::event_trigger(ev, wait)
        );
        let k_cond = match step_wait_divisor(wait) {
            None => Some(if is_split_k {
                "k_off == 0".to_string()
            } else {
                "k == 0".to_string()
            }),
            Some(d) if d > 1 => Some(if is_split_k {
                format!("(k_off == 0 or k % {d} == 0)")
            } else {
                format!("k % {d} == 0")
            }),
            Some(_) => None,
        };
        let cond = match (skip_same_ti, k_cond) {
            (true, Some(kc)) => Some(format!("ti != prev_ti and {kc}")),
            (true, None) => Some("ti != prev_ti".to_string()),
            (false, kc) => kc,
        };
        if let Some(cond) = cond {
            let _ = writeln!(text, "if {cond}:\n    {call}");
        } else {
            let _ = writeln!(text, "{call}");
        }
    }
    text
}

fn signal_lines(plan: &MegakernelPlan, task: &TaskSpec, cfg: &HopperConfig) -> String {
    let mut text = String::new();
    let first_slot = num_slots(plan, task, cfg) - task.signals.len();
    for (i, signal) in task.signals.iter().enumerate() {
        let ev = &plan.events[signal.event_id];
        let _ = writeln!(
            text,
            "event_signal_release({}, {})",
            slot(DType::UI32, first_slot + i),
            mojo::event_linear_idx(ev, signal)
        );
    }
    text
}

/// `text` as the body of `comptime if with_events:`, or nothing.
fn if_events(text: &str) -> String {
    let mut out = String::new();
    if !text.is_empty() {
        out.push_str("comptime if with_events:\n");
        emit_lines(&mut out, "    ", text);
    }
    out
}

/// Buffers accessed via TMA descriptors across `tasks`.
fn all_tma_bufs(tasks: &[TaskSpec]) -> HashSet<BufRef> {
    let mut set = HashSet::new();
    for t in tasks {
        if let TaskKind::Gemm(g) = &t.kind {
            for inp in g.inputs() {
                set.insert(inp.load.buf);
            }
            set.insert(g.store_out.buf);
        }
    }
    set
}

/// The intermediate tensors of `prepare_<graph>`, in one list per dtype.
///
/// Every call that can raise destroys the locals of its function on the error path. With a
/// variable per buffer that cleanup grows with the square of the model's depth, and so does
/// the time Mojo takes to compile it.
#[derive(Default)]
struct BufferLists {
    lens: HashMap<&'static str, usize>,
    places: HashMap<usize, String>,
}

impl BufferLists {
    /// Emits the empty lists for `dtypes`.
    fn declare(out: &mut String, dtypes: impl Iterator<Item = DType>) {
        let mut seen = Vec::new();
        for dtype in dtypes {
            if !seen.contains(&dtype) {
                seen.push(dtype);
                let _ = writeln!(
                    out,
                    "    var {} = List[DeviceBuffer[{}]]()",
                    Self::list(dtype),
                    mojo::dtype(dtype)
                );
            }
        }
    }

    fn list(dtype: DType) -> String {
        format!("bufs_{}", mojo::dtype(dtype).trim_start_matches("DType."))
    }

    /// Emits the allocation of `buf`, which has `len` elements.
    fn push(&mut self, out: &mut String, buf: &BufSpec, len: &str) {
        let list = Self::list(buf.dtype);
        let at = self.lens.entry(mojo::dtype(buf.dtype)).or_insert(0);
        let _ = writeln!(
            out,
            "    prepared.add_tensor({list}, {len})  # {}",
            buf.name
        );
        self.places.insert(buf.id, format!("{list}[{at}]"));
        *at += 1;
    }

    /// An expression for the typed device buffer of `bref`.
    fn place(&self, plan: &MegakernelPlan, bref: BufRef) -> String {
        match bref {
            BufRef::External(i) => {
                let dtype = mojo::dtype(plan.external_bufs[i].dtype);
                format!("buffer_as[{dtype}](bufs, {i})")
            }
            BufRef::Alloc(i) => self.places[&plan.alloc_bufs[i].id].clone(),
        }
    }
}

/// The symbolic sizes, as the trailing parameters or arguments of an emitted function.
fn sym_list(plan: &MegakernelPlan, each: impl Fn(String) -> String) -> String {
    plan.sym_dims
        .iter()
        .map(|s| format!(", {}", each(mojo::sym(s))))
        .collect()
}

/// `[rows, s_max, ..]` of a KV cache, whose batch dimension is left out for a single row.
fn cache_len(cache: &BufSpec) -> &Dim {
    &cache.shape[cache.shape.len() - 2]
}

/// Widest vector of at most 16 bytes that divides a row of `cols` elements.
fn vec_width(dtype: DType, cols: &Dim) -> usize {
    let widest = 16 / dtype.size_bytes();
    match cols {
        Dim::Static(n) if (*n as usize).is_multiple_of(widest) => widest,
        _ => 1,
    }
}

// =======================================================================
// Families: Shared Code and Loops
// =======================================================================

/// The code of one Task family, with every name derived from an id.
#[derive(PartialEq, Eq)]
struct FamilyCode {
    constants: String,
    math: String,
    function: String,
    describe: String,
}

impl FamilyCode {
    fn new(
        plan: &MegakernelPlan,
        task: &TaskSpec,
        id: usize,
        cfg: &HopperConfig,
    ) -> Result<Self, MkgenError> {
        Ok(Self {
            constants: family_constants(plan, task, id, cfg),
            math: family_math(task, id)?,
            function: family_function(plan, task, id, cfg),
            describe: family_describe(plan, task, id, cfg),
        })
    }
}

/// `reps` consecutive runs of the families `start..start + period`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Repeat {
    start: usize,
    period: usize,
    reps: usize,
}

/// Which families share code, and how the megakernel goes through them.
struct Families {
    /// For each family, the first one with the same code. It names the shared code.
    class: Vec<usize>,
    code: HashMap<usize, FamilyCode>,
    schedule: Vec<Repeat>,
}

impl Families {
    /// Two families are the same if their code is, down to every size, coordinate and trigger
    /// count. Everything else a family uses comes from the launch tables.
    fn new(plan: &MegakernelPlan, cfg: &HopperConfig) -> Result<Self, MkgenError> {
        let mut firsts: Vec<(usize, FamilyCode)> = Vec::new();
        let mut class = Vec::with_capacity(plan.tasks.len());
        for (i, task) in plan.tasks.iter().enumerate() {
            let key = FamilyCode::new(plan, task, 0, cfg)?;
            let first = match firsts.iter().find(|(_, k)| *k == key) {
                Some(&(first, _)) => first,
                None => {
                    firsts.push((i, key));
                    i
                }
            };
            class.push(first);
        }
        let code = firsts
            .iter()
            .map(|&(i, _)| Ok((i, FamilyCode::new(plan, &plan.tasks[i], i, cfg)?)))
            .collect::<Result<_, MkgenError>>()?;
        let schedule = find_repeats(&class);
        Ok(Self {
            class,
            code,
            schedule,
        })
    }

    /// The first family of each class, in order.
    fn distinct<'a>(&self, plan: &'a MegakernelPlan) -> impl Iterator<Item = &'a TaskSpec> {
        let mut ids: Vec<usize> = self.code.keys().copied().collect();
        ids.sort_unstable();
        ids.into_iter().map(|i| &plan.tasks[i])
    }

    fn emit(&self, out: &mut String, plan: &MegakernelPlan) {
        for task in self.distinct(plan) {
            let id = task.index;
            let names: Vec<String> = plan
                .tasks
                .iter()
                .zip(&self.class)
                .filter(|&(_, &class)| class == id)
                .map(|(t, _)| format!("@{}", t.name))
                .collect();
            let shown = match names.as_slice() {
                [first, .., last] if names.len() > 3 => {
                    format!("{first} ... {last} ({} families)", names.len())
                }
                _ => names.join(", "),
            };
            let code = &self.code[&id];
            emit_rule(out, &format!("Task Family k{id}: {shown}"));
            let _ = writeln!(
                out,
                "\n{}\n{}{}\n{}",
                code.constants, code.math, code.function, code.describe
            );
        }
    }
}

/// Splits `items` into repeats, taking the one that saves the most first. An item outside any
/// repeat is a `Repeat` of one.
fn find_repeats(items: &[usize]) -> Vec<Repeat> {
    fn split(items: &[usize], offset: usize, out: &mut Vec<Repeat>) {
        let n = items.len();
        let mut best: Option<Repeat> = None;
        // Shorter periods first, so that the loop body is as small as it can be.
        for period in 1..=n / 2 {
            let mut start = 0;
            while start + 2 * period <= n {
                let same = (start..n - period)
                    .take_while(|&i| items[i] == items[i + period])
                    .count();
                let reps = same / period + 1;
                let saved = |r: &Repeat| (r.reps - 1) * r.period;
                let found = Repeat {
                    start,
                    period,
                    reps,
                };
                if reps > 1 && best.as_ref().is_none_or(|b| saved(&found) > saved(b)) {
                    best = Some(found);
                }
                start += same + 1;
            }
        }
        let Some(best) = best else {
            out.extend((0..n).map(|i| Repeat {
                start: offset + i,
                period: 1,
                reps: 1,
            }));
            return;
        };
        let end = best.start + best.period * best.reps;
        split(&items[..best.start], offset, out);
        out.push(Repeat {
            start: offset + best.start,
            ..best
        });
        split(&items[end..], offset + end, out);
    }
    let mut out = Vec::new();
    split(items, 0, &mut out);
    out
}

// =======================================================================
// Section 1: Header & Imports
// =======================================================================

fn emit_header(out: &mut String, plan: &MegakernelPlan, cta: &CtaSpec, cfg: &HopperConfig) {
    let _ = writeln!(
        out,
        "\"\"\"Auto-generated by Obelisk `mkgen` (NVIDIA Hopper `sm_90a` Stage B).\n\
         \n\
         Graph           : @{name}\n\
         Task families   : {tasks}\n\
         Event families  : {events}\n\
         Persistent grid : up to {sms} SMs, clamped to the device at launch (GROUP_M = {gm})\n\
         CTA layout      : {threads} threads ({swgs} service WG @ {sregs} regs + {cwgs} consumer WGs @ {cregs} regs = {tregs} regs/CTA)\n\
         Dynamic SMEM    : {smem} bytes ({smem_kb} KB)\n\
         \"\"\"\n",
        name = plan.graph_name,
        tasks = plan.tasks.len(),
        events = plan.events.len(),
        sms = cfg.num_sms,
        gm = cfg.group_m,
        threads = cta.threads_per_cta,
        swgs = cta.service_wgs,
        sregs = cta.service_regs,
        cwgs = cta.consumer_wgs,
        cregs = cta.consumer_regs,
        tregs = cta.total_regs_per_cta,
        smem = cta.smem_bytes,
        smem_kb = cta.smem_bytes / 1024,
    );

    let _ = writeln!(
        out,
        "from std.math import ceildiv, rsqrt\n\
         from std.memory import stack_allocation as smem_array\n\
         from std.python import PythonObject\n\
         from std.utils.static_tuple import StaticTuple\n\
         from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, thread_idx, block_idx, grid_dim, warp_id\n\
         from max.gpu.host import DeviceContext, DeviceBuffer\n\
         from max.gpu.memory import AddressSpace, fence_async_view_proxy, external_memory\n\
         from max.gpu.sync import barrier\n\
         from max.gpu.intrinsics import warpgroup_reg_alloc, warpgroup_reg_dealloc\n\
         from max.gpu.primitives import elect_one_sync, warp\n\
         from max.gpu.host.nvidia.tma import TMADescriptor, TensorMapSwizzle\n\
         from layout import TileTensor, Coord, Idx, row_major, stack_allocation\n\
         from layout.tma_async import SharedMemBarrier, TMATensorTile, create_tensor_tile\n\
         from layout.tensor_core_async import (\n\
         \x20   TensorCoreAsync,\n\
         \x20   tile_layout_k_major_typed,\n\
         \x20   tile_layout_mn_major_typed,\n\
         )\n\
from obelisk_rt.hopper import (\n\
         \x20   DESCRIPTOR_BYTES,\n\
         \x20   PreparedLaunch,\n\
         \x20   address_of,\n\
         \x20   dim_trigger_with_tail,\n\
         \x20   event_counters,\n\
         \x20   event_signal_release,\n\
         \x20   event_wait_acquire,\n\
         \x20   gpu_argmax_rows,\n\
         \x20   gpu_decode_attn,\n\
         \x20   gpu_decode_attn_merge,\n\
         \x20   gpu_decode_attn_split,\n\
         \x20   gpu_gather_rows,\n\
         \x20   half_row_offset,\n\
         \x20   row_sum_row,\n\
         \x20   share_row_sum,\n\
         \x20   slot_ptr,\n\
         \x20   swizzle_grid_2d,\n\
         \x20   tensor_bytes,\n\
         \x20   wait_store_visible,\n\
         \x20   wgmma_fragment_coord,\n\
         )\n\
         from obelisk_rt.host import (\n\
         \x20   Buffers,\n\
         \x20   FirstError,\n\
         \x20   Megakernel,\n\
         \x20   buffer_as,\n\
         \x20   python_module,\n\
         \x20   try_read_as_f32,\n\
         \x20   try_write_from_f32,\n\
         )\n\
         from obelisk_rt.scalar import relu, round_to, silu"
    );

    if cfg.emit_checks {
        let _ = writeln!(
            out,
            "from std.compile import compile_info\n\
             from max.gpu.host import get_gpu_target\n\
             from obelisk_rt.testing import (\n\
             \x20   audit_ptx,\n\
             \x20   reference_argmax_rows,\n\
             \x20   reference_decode_attn,\n\
             \x20   reference_gather_rows,\n\
             \x20   reference_matmul_row,\n\
             \x20   sample_rows,\n\
             )"
        );
    }
    let _ = writeln!(out);
}

// =======================================================================
// Section 2: Compile-Time Constants, SMEM Layouts, & TMA Type Aliases
// =======================================================================

fn emit_constants(out: &mut String, plan: &MegakernelPlan, cta: &CtaSpec, cfg: &HopperConfig) {
    let total_mbars = max_mbar_count(plan);

    let _ = writeln!(
        out,
        "# ======================================================================="
    );
    let _ = writeln!(out, "# Hopper CTA & SMEM Pool Constants");
    let _ = writeln!(
        out,
        "# ======================================================================="
    );
    let _ = writeln!(out, "comptime NUM_SMS = {}", cfg.num_sms);
    let _ = writeln!(out, "comptime GROUP_M = {}", cfg.group_m);
    let _ = writeln!(out, "comptime SERVICE_WGS = {}", cta.service_wgs);
    let _ = writeln!(out, "comptime CONSUMER_WGS = {}", cta.consumer_wgs);
    let _ = writeln!(out, "comptime SERVICE_REGS = {}", cta.service_regs);
    let _ = writeln!(out, "comptime CONSUMER_REGS = {}", cta.consumer_regs);
    let _ = writeln!(out, "comptime THREADS_PER_CTA = {}", cta.threads_per_cta);
    let _ = writeln!(out, "comptime SMEM_BYTES = {}", cta.smem_bytes);
    let _ = writeln!(out, "comptime MAX_MBARS = {total_mbars}");
    let _ = writeln!(out, "# The warps that compute, and those before them.");
    let _ = writeln!(out, "comptime CONSUMER_WARPS = CONSUMER_WGS * 4");
    let _ = writeln!(out, "comptime SERVICE_WARPS = SERVICE_WGS * 4");
    let (structured_warps, structured_first_warp) = if cta.service_regs >= 128 {
        ("SERVICE_WARPS + CONSUMER_WARPS", "0")
    } else {
        ("CONSUMER_WARPS", "SERVICE_WARPS")
    };
    let _ = writeln!(out, "comptime STRUCTURED_WARPS = {structured_warps}");
    let _ = writeln!(
        out,
        "comptime STRUCTURED_FIRST_WARP = {structured_first_warp}"
    );
    let _ = writeln!(out, "comptime LOADS_IN_FLIGHT = {}", cfg.loads_in_flight);
    if cfg.emit_checks {
        let _ = writeln!(out, "comptime NUM_REFERENCE_ROWS = 32");
    }
    let _ = writeln!(out);
}

/// Sizes, SMEM layouts and TMA types of a GEMM Task family.
fn family_constants(
    plan: &MegakernelPlan,
    task: &TaskSpec,
    id: usize,
    cfg: &HopperConfig,
) -> String {
    let mut text = String::new();
    let out = &mut text;
    if let TaskKind::Gemm(t) = &task.kind {
        let split_k = gemm_split_k(plan, task, cfg);
        let cons_wgs = t.consumer_warps / 4;
        let num_m_mmas = t.bm / (i64::from(cons_wgs) * 64);

        let _ = writeln!(
            out,
            "comptime K{id}_BM = {bm}\n\
             comptime K{id}_BN = {bn}\n\
             comptime K{id}_BK = {bk}\n\
             comptime K{id}_CONSUMER_WGS = {cons_wgs}\n\
             comptime K{id}_CONSUMER_THREADS = {threads}\n\
             comptime K{id}_NUM_M_MMAS = {num_m_mmas}\n\
             comptime K{id}_C_FRAG_SIZE = {frag}\n\
             comptime K{id}_C_REG_LAYOUT = row_major[K{id}_NUM_M_MMAS, K{id}_C_FRAG_SIZE]()",
            bm = t.bm,
            bn = t.bn,
            bk = t.bk,
            threads = cons_wgs * 128,
            frag = (64 * t.bn) / 128,
        );
        if !t.row_sums.is_empty() {
            let _ = writeln!(
                out,
                "comptime K{id}_ROW_SUM_LAYOUT = row_major[K{id}_NUM_M_MMAS]()\n\
                 # Elements in one 128-byte panel row, and in the 16-byte vectors it is read by.\n\
                 comptime K{id}_PANEL_ELEMS = {panel}\n\
                 comptime K{id}_VEC_ELEMS = {vec}",
                panel = panel_elems(t.in_dtype),
                vec = panel_elems(t.in_dtype) / 8,
            );
        }
        if split_k > 1 {
            let _ = writeln!(
                out,
                "comptime K{id}_OUT_DTYPE = {}",
                mojo::dtype(t.out_dtype)
            );
            for (i, s) in t.side.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "comptime K{id}_S{i}_DTYPE = {}",
                    mojo::dtype(s.channel.dtype)
                );
            }
        }
        for p in gemm_ports(t, split_k) {
            let up = p.upper();
            let _ = writeln!(
                out,
                "comptime K{id}_{up}_DTYPE = {dt}\n\
                 comptime K{id}_DEPTH_{up} = {depth}\n\
                 comptime K{id}_PAGE_{up}_BYTES = {bytes}",
                dt = mojo::dtype(p.channel.dtype),
                depth = p.channel.depth,
                bytes = p.channel.page_bytes(),
            );
            let panel = panel_elems(p.channel.dtype);
            let _ = match p.kind {
                PortKind::Lhs => writeln!(
                    out,
                    "comptime K{id}_{up}_SMEM_LAYOUT = tile_layout_k_major_typed[K{id}_{up}_DTYPE, K{id}_BM, K{id}_BK, TensorMapSwizzle.SWIZZLE_128B]\n\
                     comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[K{id}_BM], Idx[K{id}_BK]), Coord(Idx[K{id}_BM], Idx[{panel}]), is_k_major=True]"
                ),
                PortKind::Rhs => writeln!(
                    out,
                    "comptime K{id}_{up}_SMEM_LAYOUT = tile_layout_mn_major_typed[K{id}_{up}_DTYPE, K{id}_BN, K{id}_BK, TensorMapSwizzle.SWIZZLE_128B]\n\
                     # An MN-major tile is spelled `(BN, BK)`; its descriptor box stays in HBM order `(BK, n)`.\n\
                     comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[K{id}_BN], Idx[K{id}_BK]), Coord(Idx[K{id}_BK], Idx[{panel}]), is_k_major=False]"
                ),
                PortKind::Side | PortKind::Out => writeln!(
                    out,
                    "comptime K{id}_{up}_SMEM_LAYOUT = row_major[K{id}_BM, K{id}_BN]()\n\
                     comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[K{id}_BM], Idx[K{id}_BN]), Coord(Idx[K{id}_BM], Idx[K{id}_BN]), is_k_major=True]"
                ),
            };
        }
        let _ = writeln!(
            out,
            "comptime K{id}_WGMMA = TensorCoreAsync[\n\
             \x20   DType.float32,\n\
             \x20   K{id}_A_DTYPE,\n\
             \x20   K{id}_A_DTYPE,\n\
             \x20   Coord(Idx[64], Idx[K{id}_BN], Idx[16]),\n\
             \x20   a_swizzle=TensorMapSwizzle.SWIZZLE_128B,\n\
             \x20   b_swizzle=TensorMapSwizzle.SWIZZLE_128B,\n\
             \x20   transpose_b=False,\n\
             ]\n"
        );
    }
    text
}

/// Names of the epilogue's parameters, in the order of `GemmTaskSpec::epilogue`'s inputs.
fn epilogue_params(t: &GemmTaskSpec) -> Vec<String> {
    let numbered = |name: &str, n: usize| (0..n).map(|i| format!("{name}{i}")).collect::<Vec<_>>();
    let mut params = numbered("product", t.b.len());
    params.extend(numbered("row_sum", t.row_sums.len()));
    params.extend(numbered("side", t.side.len()));
    params
}

/// The elementwise math of a Task family, as functions that the kernels and the CPU reference
/// both call.
fn family_math(task: &TaskSpec, id: usize) -> Result<String, MkgenError> {
    let mut out = String::new();
    if let TaskKind::Gemm(t) = &task.kind {
        for (i, map) in t.row_sums.iter().enumerate() {
            let name = format!("k{id}_row_sum{i}");
            let function = mojo::scalar_fn(&name, &["a".to_string()], map)?;
            let _ = writeln!(out, "{function}\n");
        }
        let name = format!("k{id}_epilogue");
        let function = mojo::scalar_fn(&name, &epilogue_params(t), &t.epilogue)?;
        let _ = writeln!(out, "{function}\n");
    }
    Ok(out)
}

// =======================================================================
// Section 3: Persistent Warp-Specialized Megakernel
// =======================================================================

/// Emits a kernel's signature, thread coordinates and shared memory. `cursors` are extra
/// parameters after the tables.
fn emit_kernel_head(out: &mut String, plan: &MegakernelPlan, name: &str, cursors: &[&str]) {
    // The driver sizes the register pool that `setmaxnreg` draws from by the thread limit.
    let _ = writeln!(
        out,
        "@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS_PER_CTA)))\n\
         def {name}(\n\
         \x20   desc_table: MutPointer[UInt8, MutAnyOrigin],\n\
         \x20   slots: MutPointer[UInt64, MutAnyOrigin],"
    );
    for cursor in cursors {
        let _ = writeln!(out, "    {cursor}_arg: Int64,");
    }
    for sym in &plan.sym_dims {
        let _ = writeln!(out, "    {}_arg: Int64,", mojo::sym(sym));
    }
    let _ = writeln!(out, "):");
    let syms = plan.sym_dims.iter().map(mojo::sym);
    for name in cursors.iter().map(ToString::to_string).chain(syms) {
        let _ = writeln!(out, "    var {name} = Int({name}_arg)");
    }
    let _ = writeln!(
        out,
        "    var descs = desc_table.unsafe_bitcast[TMADescriptor]()\n\
         \x20   var tid = Int(thread_idx.x)\n\
         \x20   var sm_id = Int(block_idx.x)\n\
         \x20   var num_sms = Int(grid_dim.x)\n\
         \n\
         \x20   # One pool of SMEM pages, shared by every Task family.\n\
         \x20   var pages = external_memory[UInt8, address_space=AddressSpace.shared, alignment=128]()\n\
         \x20   var mbars = smem_array[MAX_MBARS, SharedMemBarrier, address_space=AddressSpace.shared]()\n\
         \n\
         \x20   # Move registers from the service warpgroup to the consumers, once.\n\
         \x20   if Int(warp_id()) < SERVICE_WARPS:\n\
         \x20       warpgroup_reg_dealloc[SERVICE_REGS]()\n\
         \x20   else:\n\
         \x20       warpgroup_reg_alloc[CONSUMER_REGS]()\n"
    );
}

fn family_call(plan: &MegakernelPlan, id: usize, with_events: &str) -> String {
    format!(
        "k{id}_tasks[{with_events}](descs, slots, desc_at, slot_at, pages, mbars, sm_id, num_sms, tid{})",
        sym_list(plan, |s| s)
    )
}

fn emit_megakernel(
    out: &mut String,
    plan: &MegakernelPlan,
    families: &Families,
    cfg: &HopperConfig,
) {
    let name = &plan.graph_name;
    emit_rule(
        out,
        &format!("Persistent Warp-Specialized Hopper Megakernel (@{name})"),
    );
    emit_kernel_head(out, plan, &format!("{name}_megakernel"), &[]);
    let _ = writeln!(out, "    var desc_at = 0\n    var slot_at = 0");
    for run in &families.schedule {
        let mut ind = "    ";
        if run.reps > 1 {
            let _ = writeln!(out, "    for _ in range({}):", run.reps);
            ind = "        ";
        }
        for task in &plan.tasks[run.start..run.start + run.period] {
            let _ = writeln!(
                out,
                "{ind}{}\n{ind}desc_at += {}\n{ind}slot_at += {}",
                family_call(plan, families.class[task.index], "True"),
                num_descs(plan, task, cfg),
                num_slots(plan, task, cfg),
            );
        }
    }
    let _ = writeln!(out);
}

/// `k<id>_tasks`: runs this SM's share of a Task family.
///
/// `desc_at` and `slot_at` say where the family's entries start in the launch tables. Without
/// events, the caller must run the families one after another.
fn family_function(
    plan: &MegakernelPlan,
    task: &TaskSpec,
    id: usize,
    cfg: &HopperConfig,
) -> String {
    let mut out = format!(
        "@always_inline\n\
         def k{id}_tasks[with_events: Bool](\n\
         \x20   descs: MutPointer[TMADescriptor, MutAnyOrigin],\n\
         \x20   slots: MutPointer[UInt64, MutAnyOrigin],\n\
         \x20   desc_at: Int,\n\
         \x20   slot_at: Int,\n\
         \x20   pages: MutPointer[UInt8, MutAnyOrigin, address_space=AddressSpace.shared],\n\
         \x20   mbars: MutPointer[SharedMemBarrier, MutAnyOrigin, address_space=AddressSpace.shared],\n\
         \x20   sm_id: Int,\n\
         \x20   num_sms: Int,\n\
         \x20   tid: Int{syms},\n\
         ):\n",
        syms = sym_list(plan, |s| format!("{s}: Int")),
    );
    match &task.kind {
        TaskKind::Gemm(g) => {
            let split_k = gemm_split_k(plan, task, cfg);
            if split_k > 1 {
                emit_gemm_split_k_loop(&mut out, plan, task, g, id, split_k, cfg);
            } else {
                emit_gemm_task_loop(&mut out, plan, task, g, id, cfg);
            }
        }
        TaskKind::Gather(g) => {
            let call = gather_call(plan, g);
            emit_structured_loop(
                &mut out, plan, task, &g.grid_m, None, g.tile_m, g.out, &call, cfg,
            );
        }
        TaskKind::Attention(a) => {
            let split_kv = attn_split_kv(task, cfg);
            if split_kv > 1 {
                emit_split_kv_attn_loop(&mut out, plan, task, a, split_kv, cfg);
            } else {
                let heads = Some(a.config.num_kv_heads);
                let call = attention_call(plan, a);
                emit_structured_loop(
                    &mut out, plan, task, &a.grid_m, heads, a.tile_m, a.out, &call, cfg,
                );
            }
        }
        TaskKind::Argmax(a) => {
            let call = argmax_call(plan, a);
            emit_structured_loop(
                &mut out, plan, task, &a.grid_m, None, a.tile_m, a.out, &call, cfg,
            );
        }
    }
    out
}

/// The loop over a structured family's Tasks: wait, `call`, signal. The grid is
/// `[grid_m, grid_n]`, and `call` works on rows `row0..row1`.
#[allow(clippy::too_many_arguments)]
fn emit_structured_loop(
    out: &mut String,
    plan: &MegakernelPlan,
    task: &TaskSpec,
    grid_m: &BoundExpr,
    grid_n: Option<i64>,
    tile_m: i64,
    result: BufRef,
    call: &str,
    cfg: &HopperConfig,
) {
    let grid_m = mojo::bound(grid_m);
    let grid_n = grid_n.unwrap_or(1);
    let total_rows = mojo::dim(&buf_spec(plan, result).shape[0]);
    // One thread synchronises for the CTA.
    let elect = |text: &str, before: &str, after: &str| {
        if text.is_empty() {
            return String::new();
        }
        let mut body = format!("{before}if tid == 0:\n");
        emit_lines(&mut body, "    ", text);
        body.push_str(after);
        if_events(&body)
    };
    let waits = wait_lines(plan, &task.task_waits, slot_bufs(task).len());
    let mut text = format!(
        "var task = sm_id\n\
         while task < {grid_m} * {grid_n}:\n\
         \x20   var ti = task // {grid_n}\n\
         \x20   var tj = task % {grid_n}\n\
         \x20   var row0 = ti * {tile_m}\n\
         \x20   var row1 = min(row0 + {tile_m}, {total_rows})\n"
    );
    emit_lines(&mut text, "    ", &elect(&waits, "", "barrier()\n"));
    emit_lines(&mut text, "    ", call);
    // Every call ends with a barrier, so the writes of all threads precede the signal.
    emit_lines(
        &mut text,
        "    ",
        &elect(&signal_lines(plan, task, cfg), "", ""),
    );
    text.push_str("    task += num_sms\n");
    emit_lines(out, "    ", &text);
}

/// Two-phase Split-KV decode attention: fans cached-token scanning across `split_kv` SMs per
/// `(row, kv_head)` and merges the partial softmax states from L2 in Phase 2.
fn emit_split_kv_attn_loop(
    out: &mut String,
    plan: &MegakernelPlan,
    task: &TaskSpec,
    a: &AttentionTaskSpec,
    split_kv: usize,
    cfg: &HopperConfig,
) {
    let cfg_a = a.config;
    let dt = buf_spec(plan, a.qkv).dtype;
    let grid_m = mojo::bound(&a.grid_m);
    let grid_n = cfg_a.num_kv_heads;
    let base_bufs = slot_bufs(task).len();
    let partial_slot = base_bufs;
    let split_ev_slot = base_bufs + 1;
    let wait_slot = base_bufs + 2;
    let (q_norm, k_norm) = if a.qk_norm.is_some() { (7, 8) } else { (0, 0) };
    let waits = wait_lines(plan, &task.task_waits, wait_slot);
    let signals = signal_lines(plan, task, cfg);

    let elect = |text: &str, after: &str| {
        if text.is_empty() {
            return String::new();
        }
        let mut body = "if tid == 0:\n".to_string();
        emit_lines(&mut body, "    ", text);
        body.push_str(after);
        if_events(&body)
    };

    let mut text = format!(
        "# Split-KV decode attention: base=[{grid_m}, {grid_n}], split_kv={split_kv}\n\
         var base_tasks = {grid_m} * {grid_n}\n\
         var task = sm_id\n\
         while task < base_tasks * {split_kv}:\n\
         \x20   var tile_idx = task % base_tasks\n\
         \x20   var split_idx = task // base_tasks\n\
         \x20   var ti = tile_idx // {grid_n}\n\
         \x20   var tj = tile_idx % {grid_n}\n"
    );
    emit_lines(&mut text, "    ", &elect(&waits, "barrier()\n"));
    let split_call = format!(
        "gpu_decode_attn_split[{t}, {hq}, {hkv}, {hd}, {has_norm}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, LOADS_IN_FLIGHT, {split_kv}](\n\
         \x20   {qkv}, {kc}, {vc},\n\
         \x20   {cos}, {sin}, {pos},\n\
         \x20   {qn}, {kn}, {partial},\n\
         \x20   pages.unsafe_bitcast[Float32](), ti, {s_max}, tj, tile_idx, split_idx,\n\
         \x20   Float32({scale:e}), Float32({eps:e}), tid,\n\
         )\n",
        t = mojo::dtype(dt),
        hq = cfg_a.num_heads,
        hkv = cfg_a.num_kv_heads,
        hd = cfg_a.head_dim,
        has_norm = if a.qk_norm.is_some() { "True" } else { "False" },
        qkv = slot(dt, 0),
        kc = slot(dt, 1),
        vc = slot(dt, 2),
        cos = slot(DType::F32, 3),
        sin = slot(DType::F32, 4),
        pos = slot(DType::SI32, 5),
        qn = slot(dt, q_norm),
        kn = slot(dt, k_norm),
        partial = slot(DType::F32, partial_slot),
        s_max = mojo::dim(cache_len(buf_spec(plan, a.k_cache))),
        scale = cfg_a.scale,
        eps = cfg_a.rms_norm_eps,
    );
    emit_lines(&mut text, "    ", &split_call);
    let _ = writeln!(
        text,
        "    if tid == 0:\n\
         \x20       event_signal_release({}, tile_idx)\n\
         \x20   task += num_sms\n\
         var mtask = sm_id\n\
         while mtask < base_tasks:\n\
         \x20   var ti = mtask // {grid_n}\n\
         \x20   var tj = mtask % {grid_n}\n\
         \x20   if tid == 0:\n\
         \x20       event_wait_acquire({}, mtask, UInt32({split_kv}))\n\
         \x20   barrier()\n\
         \x20   gpu_decode_attn_merge[{t}, {hq}, {hkv}, {hd}, STRUCTURED_FIRST_WARP, {split_kv}](\n\
         \x20       {partial}, {dst}, ti, tj, mtask, tid,\n\
         \x20   )",
        slot(DType::UI32, split_ev_slot),
        slot(DType::UI32, split_ev_slot),
        t = mojo::dtype(dt),
        hq = cfg_a.num_heads,
        hkv = cfg_a.num_kv_heads,
        hd = cfg_a.head_dim,
        partial = slot(DType::F32, partial_slot),
        dst = slot(dt, 6),
    );
    emit_lines(&mut text, "    ", &elect(&signals, ""));
    text.push_str("    mtask += num_sms\n");
    emit_lines(out, "    ", &text);
}

fn gather_call(plan: &MegakernelPlan, g: &GatherTaskSpec) -> String {
    let (table, indices) = (buf_spec(plan, g.table), buf_spec(plan, g.indices));
    format!(
        "gpu_gather_rows[{dt}, {idt}, {width}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP](\n\
         \x20   {src}, {idx}, {dst}, row0, row1, {cols}, tid\n\
         )\n",
        dt = mojo::dtype(table.dtype),
        idt = mojo::dtype(indices.dtype),
        width = vec_width(table.dtype, &table.shape[1]),
        src = slot(table.dtype, 0),
        idx = slot(indices.dtype, 1),
        dst = slot(table.dtype, 2),
        cols = mojo::dim(&table.shape[1]),
    )
}

fn attention_call(plan: &MegakernelPlan, a: &AttentionTaskSpec) -> String {
    let cfg = a.config;
    let dt = buf_spec(plan, a.qkv).dtype;
    // Without QK-norm the kernel never reads the gains.
    let (q_norm, k_norm) = if a.qk_norm.is_some() { (7, 8) } else { (0, 0) };
    format!(
        "gpu_decode_attn[{t}, {hq}, {hkv}, {hd}, {has_norm}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, LOADS_IN_FLIGHT](\n\
         \x20   {qkv}, {kc}, {vc},\n\
         \x20   {cos}, {sin}, {pos},\n\
         \x20   {qn}, {kn}, {dst},\n\
         \x20   pages.unsafe_bitcast[Float32](), row0, row1, {s_max}, tj,\n\
         \x20   Float32({scale:e}), Float32({eps:e}), tid,\n\
         )\n",
        t = mojo::dtype(dt),
        hq = cfg.num_heads,
        hkv = cfg.num_kv_heads,
        hd = cfg.head_dim,
        has_norm = if a.qk_norm.is_some() { "True" } else { "False" },
        qkv = slot(dt, 0),
        kc = slot(dt, 1),
        vc = slot(dt, 2),
        cos = slot(DType::F32, 3),
        sin = slot(DType::F32, 4),
        pos = slot(DType::SI32, 5),
        dst = slot(dt, 6),
        qn = slot(dt, q_norm),
        kn = slot(dt, k_norm),
        s_max = mojo::dim(cache_len(buf_spec(plan, a.k_cache))),
        scale = cfg.scale,
        eps = cfg.rms_norm_eps,
    )
}

fn argmax_call(plan: &MegakernelPlan, a: &ArgmaxTaskSpec) -> String {
    let logits = buf_spec(plan, a.logits);
    format!(
        "gpu_argmax_rows[{dt}, {width}, STRUCTURED_WARPS, STRUCTURED_FIRST_WARP, LOADS_IN_FLIGHT](\n\
         \x20   {src}, {dst},\n\
         \x20   pages.unsafe_bitcast[Float32](), pages.unsafe_offset(STRUCTURED_WARPS * 4).unsafe_bitcast[Int32](),\n\
         \x20   row0, row1, {cols}, tid,\n\
         )\n",
        dt = mojo::dtype(logits.dtype),
        width = vec_width(logits.dtype, &logits.shape[1]),
        src = slot(logits.dtype, 0),
        dst = slot(DType::SI32, 1),
        cols = mojo::dim(&logits.shape[1]),
    )
}

fn emit_gemm_task_loop(
    out: &mut String,
    plan: &MegakernelPlan,
    task: &TaskSpec,
    t: &GemmTaskSpec,
    id: usize,
    cfg: &HopperConfig,
) {
    let ind = "    ";
    let grid_m = mojo::bound(&t.grid[0]);
    let grid_n = mojo::bound(&t.grid[1]);
    let ports = ports(t);
    let task_ind = &format!("{ind}    ");
    let skip_task_ti =
        !task.task_waits.is_empty() && !task.task_waits.iter().any(step_wait_uses_tj);
    let skip_step_ti = !t.step_waits.is_empty() && !t.step_waits.iter().any(step_wait_uses_tj);
    let prev_ti_decl = if skip_task_ti || skip_step_ti {
        "var prev_ti = -1\n"
    } else {
        ""
    };

    emit_lines(
        out,
        ind,
        &format!(
            "# grid=[{grid_m}, {grid_n}], K={k}, products={products}\n\
             var wid = Int(warp_id())\n\
             var wg_id = wid >> 2\n\
             var grid_m = {grid_m}\n\
             var grid_n = {grid_n}\n\
             {prev_ti_decl}\
             var task = sm_id\n\
             while task < grid_m * grid_n:\n\
             \x20   var coords = swizzle_grid_2d[GROUP_M](task, grid_m, grid_n)\n\
             \x20   var ti = coords[0]\n\
             \x20   var tj = coords[1]\n",
            k = mojo::bound(&t.k_bound),
            products = t.b.len(),
        ),
    );

    let mut init =
        "\n# Initialize channel mbarriers cleanly for this Task.\nif tid == 0:\n".to_string();
    for p in &ports {
        let consumers = format!("K{id}_CONSUMER_THREADS");
        let (full, empty) = match p.kind {
            PortKind::Out => (consumers.as_str(), "1"),
            _ => ("1", consumers.as_str()),
        };
        let _ = write!(
            init,
            "    comptime for s in range(K{id}_DEPTH_{up}):\n\
             \x20       mbars[unsafe_offset={} + s].init({full})\n\
             \x20       mbars[unsafe_offset={} + s].init({empty})\n",
            p.full,
            p.empty,
            up = p.upper(),
        );
    }
    init.push_str("barrier()\n\n");
    emit_lines(out, task_ind, &init);

    // Service warpgroup (wg_id == 0): warp 0 = @loader, warp 1 = @storer.
    let role_ind = &format!("{task_ind}            ");
    emit_lines(
        out,
        task_ind,
        "if wg_id == 0:\n\
         \x20   if wid == 0:\n\
         \x20       # @loader role (TMA HBM -> SMEM)\n\
         \x20       if elect_one_sync():",
    );
    emit_lines(
        out,
        role_ind,
        &loader_body(plan, task, t, &ports, id, skip_task_ti, skip_step_ti),
    );
    emit_lines(
        out,
        task_ind,
        "\x20   elif wid == 1:\n\
         \x20       # @storer role (TMA SMEM -> HBM + cross-SM event signal)\n\
         \x20       if elect_one_sync():",
    );
    emit_lines(out, role_ind, &storer_body(plan, task, &ports, id, cfg));
    emit_lines(
        out,
        task_ind,
        &format!(
            "else:\n\
             \x20   # @consumer role (Hopper WGMMA + fused epilogue)\n\
             \x20   var cons_wg = wg_id - SERVICE_WGS\n\
             \x20   var tid_in_wg = tid & 127\n\
             \x20   if cons_wg < K{id}_CONSUMER_WGS:"
        ),
    );
    emit_lines(
        out,
        &format!("{task_ind}        "),
        &consumer_body(plan, id, t, &ports),
    );
    emit_lines(out, task_ind, "barrier()\ntask += num_sms\n");
}

/// Two-phase deterministic Split-K GEMM: splits `K` across `split_k` SMs per output tile in
/// Phase 1 (writing f32 partials to L2-resident scratch), then merges `0..split_k` in order
/// and writes the final epilogue output directly in Phase 2.
fn emit_gemm_split_k_loop(
    out: &mut String,
    plan: &MegakernelPlan,
    task: &TaskSpec,
    t: &GemmTaskSpec,
    id: usize,
    split_k: usize,
    cfg: &HopperConfig,
) {
    let ind = "    ";
    let task_ind = &format!("{ind}    ");
    let role_ind = &format!("{task_ind}            ");
    let grid_m = mojo::bound(&t.grid[0]);
    let grid_n = mojo::bound(&t.grid[1]);
    let BoundExpr::Static(k_total) = t.k_bound else {
        unreachable!("gemm_split_k requires static k_bound");
    };
    let k_part = k_total as usize / split_k;
    let out_buf = buf_spec(plan, t.store_out.buf);
    let total_rows = mojo::dim(&out_buf.shape[0]);
    let total_cols = mojo::dim(&out_buf.shape[1]);
    let ports = gemm_ports(t, split_k);

    // Slot layout: partial_prod[0..P], partial_rsum[0..R], side[0..Side], out, split_ev,
    //              task_waits, step_waits, signals.
    let p_count = t.b.len();
    let r_count = t.row_sums.len();
    let side_count = t.side.len();
    let rsum_slot0 = p_count;
    let side_slot0 = rsum_slot0 + r_count;
    let out_slot = side_slot0 + side_count;
    let split_ev_slot = out_slot + 1;
    let task_wait_slot = split_ev_slot + 1;
    let step_wait_slot = task_wait_slot + task.task_waits.len();

    emit_lines(
        out,
        ind,
        &format!(
            "# Split-K GEMM: grid=[{grid_m}, {grid_n}], K={k_total}, split_k={split_k}, K_part={k_part}, products={p_count}\n\
             var wid = Int(warp_id())\n\
             var wg_id = wid >> 2\n\
             var grid_m = {grid_m}\n\
             var grid_n = {grid_n}\n\
             var base_tasks = grid_m * grid_n\n\
             var task = sm_id\n\
             while task < base_tasks * {split_k}:\n\
             \x20   var tile_idx = task % base_tasks\n\
             \x20   var s = task // base_tasks\n\
             \x20   var ti = tile_idx // grid_n\n\
             \x20   var tj = tile_idx % grid_n\n\
             \x20   var k_start = s * {k_part}\n"
        ),
    );

    let mut init = "\nif tid == 0:\n".to_string();
    for p in &ports {
        let consumers = format!("K{id}_CONSUMER_THREADS");
        let _ = write!(
            init,
            "    comptime for st in range(K{id}_DEPTH_{up}):\n\
             \x20       mbars[unsafe_offset={} + st].init(1)\n\
             \x20       mbars[unsafe_offset={} + st].init({consumers})\n",
            p.full,
            p.empty,
            up = p.upper(),
        );
    }
    init.push_str("barrier()\n\n");
    emit_lines(out, task_ind, &init);

    // Phase 1 loader.
    emit_lines(
        out,
        task_ind,
        "if wg_id == 0:\n\
         \x20   if wid == 0:\n\
         \x20       if elect_one_sync():",
    );
    let mut loader = String::new();
    for p in &ports {
        let _ = writeln!(loader, "{}.prefetch_descriptor()", p.tma(id));
    }
    loader.push_str(&if_events(&wait_lines(
        plan,
        &task.task_waits,
        task_wait_slot,
    )));
    for p in &ports {
        loader.push_str(&p.init_cursor(1));
    }
    let _ = writeln!(loader, "for k_off in range({k_part}):");
    let _ = writeln!(loader, "    var k = k_start + k_off");
    let sw = step_wait_lines(plan, &t.step_waits, step_wait_slot, true, false);
    emit_lines(&mut loader, "    ", &if_events(&sw));
    for p in &ports {
        emit_lines(&mut loader, "    ", &p.load(id));
    }
    emit_lines(out, role_ind, &loader);

    // Phase 1 consumer: WGMMA + row_sums over K_part, then store f32 partials to scratch.
    emit_lines(
        out,
        task_ind,
        &format!(
            "else:\n\
             \x20   var cons_wg = wg_id - SERVICE_WGS\n\
             \x20   var tid_in_wg = tid & 127\n\
             \x20   if cons_wg < K{id}_CONSUMER_WGS:"
        ),
    );
    let zeros = |layout: &str| {
        format!(
            "stack_allocation[DType.float32, address_space=AddressSpace.local](K{id}_{layout}).fill(0)"
        )
    };
    let mut cons = String::new();
    for i in 0..p_count {
        let _ = writeln!(cons, "var product{i} = {}", zeros("C_REG_LAYOUT"));
        let _ = writeln!(cons, "comptime assert product{i}.flat_rank == 2");
    }
    for i in 0..r_count {
        let _ = writeln!(cons, "var half_sum{i} = {}", zeros("ROW_SUM_LAYOUT"));
        let _ = writeln!(cons, "comptime assert half_sum{i}.flat_rank == 1");
    }
    for p in &ports {
        cons.push_str(&p.init_cursor(0));
    }
    let _ = writeln!(cons, "for _ in range({k_part}):");
    let mut step = String::new();
    for p in &ports {
        let _ = writeln!(step, "{}.wait({}_phase)", p.full_mbar(), p.label);
    }
    for p in &ports {
        step.push_str(&p.page_tile(id));
    }
    let _ = writeln!(step, "K{id}_WGMMA.arrive()");
    for i in 0..p_count {
        let _ = writeln!(
            step,
            "K{id}_WGMMA.wgmma[num_warp_groups=K{id}_CONSUMER_WGS](smem_a, smem_b{i}, product{i}, cons_wg)"
        );
    }
    let _ = writeln!(step, "K{id}_WGMMA.commit_group()");
    if r_count > 0 {
        let a = &ports[0];
        let _ = write!(
            step,
            "var a_elems = pages.unsafe_offset({base} + {stage} * K{id}_PAGE_A_BYTES).unsafe_bitcast[Scalar[K{id}_A_DTYPE]]()\n\
             comptime for m_iter in range(K{id}_NUM_M_MMAS):\n\
             \x20   var row = row_sum_row(m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)\n\
             \x20   comptime for vec in range(K{id}_BK // (2 * K{id}_VEC_ELEMS)):\n\
             \x20       var a_vec = a_elems.unsafe_load[width=K{id}_VEC_ELEMS, alignment=16](half_row_offset[K{id}_BM, K{id}_PANEL_ELEMS, vec](row, tid_in_wg)).cast[DType.float32]()\n",
            base = a.base,
            stage = a.stage(),
        );
        for i in 0..r_count {
            let _ = writeln!(
                step,
                "        half_sum{i}[m_iter] += k{id}_row_sum{i}[K{id}_VEC_ELEMS](a_vec).reduce_add()"
            );
        }
    }
    let _ = writeln!(step, "K{id}_WGMMA.wait_group[0]()");
    for p in &ports {
        let _ = writeln!(step, "_ = {}.arrive()", p.empty_mbar());
    }
    for p in &ports {
        step.push_str(&p.advance(id));
    }
    emit_lines(&mut cons, "    ", &step);

    for i in 0..p_count {
        let _ = writeln!(cons, "var pprod{i} = {}", slot(DType::F32, i));
    }
    let _ = writeln!(
        cons,
        "comptime for m_iter in range(K{id}_NUM_M_MMAS):\n\
         \x20   comptime for frag in range(K{id}_C_FRAG_SIZE):\n\
         \x20       var at = wgmma_fragment_coord[frag](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)\n\
         \x20       var gr = ti * K{id}_BM + at[0]\n\
         \x20       var gc = tj * K{id}_BN + at[1]\n\
         \x20       if gr < {total_rows} and gc < {total_cols}:\n\
         \x20           var off = (s * {total_rows} + gr) * {total_cols} + gc"
    );
    for i in 0..p_count {
        let _ = writeln!(
            cons,
            "            pprod{i}[unsafe_offset=off] = rebind[Float32](product{i}[m_iter, frag])"
        );
    }
    if r_count > 0 {
        for i in 0..r_count {
            let _ = writeln!(cons, "var prsum{i} = {}", slot(DType::F32, rsum_slot0 + i));
        }
        let _ = writeln!(
            cons,
            "comptime for m_iter in range(K{id}_NUM_M_MMAS):\n\
             \x20   var lr = row_sum_row(m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)"
        );
        for i in 0..r_count {
            let _ = writeln!(
                cons,
                "    var h{i} = rebind[Float32](half_sum{i}[m_iter])\n\
                 \x20   var full{i} = h{i} + warp.shuffle_xor(h{i}, UInt32(1))"
            );
        }
        let _ = writeln!(
            cons,
            "    if (tid_in_wg & 1) == 0 and ti * K{id}_BM + lr < {total_rows}:\n\
             \x20       var roff = (s * base_tasks + tile_idx) * K{id}_BM + lr"
        );
        for i in 0..r_count {
            let _ = writeln!(cons, "        prsum{i}[unsafe_offset=roff] = full{i}");
        }
    }
    emit_lines(out, &format!("{task_ind}        "), &cons);
    emit_lines(
        out,
        task_ind,
        &format!(
            "barrier()\n\
             if tid == 0:\n\
             \x20   event_signal_release({}, tile_idx)\n\
             task += num_sms\n",
            slot(DType::UI32, split_ev_slot),
        ),
    );

    // Phase 2: merge f32 partials in deterministic order, apply epilogue, write output, signal.
    let mut merge = format!(
        "var mtask = sm_id\n\
         while mtask < base_tasks:\n\
         \x20   var ti = mtask // grid_n\n\
         \x20   var tj = mtask % grid_n\n\
         \x20   if tid == 0:\n\
         \x20       event_wait_acquire({}, mtask, UInt32({split_k}))\n\
         \x20   barrier()\n\
         \x20   var worker = tid - SERVICE_WARPS * 32\n\
         \x20   if worker >= 0 and worker < K{id}_CONSUMER_THREADS:\n",
        slot(DType::UI32, split_ev_slot),
    );
    for i in 0..p_count {
        let _ = writeln!(merge, "        var pprod{i} = {}", slot(DType::F32, i));
    }
    for i in 0..r_count {
        let _ = writeln!(
            merge,
            "        var prsum{i} = {}",
            slot(DType::F32, rsum_slot0 + i)
        );
    }
    for (i, s) in t.side.iter().enumerate() {
        let _ = writeln!(
            merge,
            "        var side_ptr{i} = {}",
            slot(s.channel.dtype, side_slot0 + i)
        );
    }
    let _ = writeln!(
        merge,
        "        var out_ptr = {}\n\
         \x20       var row0 = ti * K{id}_BM\n\
         \x20       var col0 = tj * K{id}_BN\n\
         \x20       var active_rows = min(K{id}_BM, {total_rows} - row0)\n\
         \x20       var active_cols = min(K{id}_BN, {total_cols} - col0)\n\
         \x20       var total_elems = active_rows * active_cols\n\
         \x20       var idx = worker\n\
         \x20       while idx < total_elems:\n\
         \x20           var lr = idx // active_cols\n\
         \x20           var lc = idx % active_cols\n\
         \x20           var gr = row0 + lr\n\
         \x20           var gc = col0 + lc\n\
         \x20           var goff = gr * {total_cols} + gc",
        slot(t.out_dtype, out_slot),
    );
    let mut epi_args = Vec::new();
    for i in 0..p_count {
        let _ = writeln!(
            merge,
            "            var acc{i} = Float32(0.0)\n\
             \x20           comptime for sp in range({split_k}):\n\
             \x20               acc{i} += pprod{i}[unsafe_offset=(sp * {total_rows} + gr) * {total_cols} + gc]"
        );
        epi_args.push(format!("acc{i}"));
    }
    for i in 0..r_count {
        let _ = writeln!(
            merge,
            "            var rsum{i} = Float32(0.0)\n\
             \x20           comptime for sp in range({split_k}):\n\
             \x20               rsum{i} += prsum{i}[unsafe_offset=(sp * base_tasks + mtask) * K{id}_BM + lr]"
        );
        epi_args.push(format!("rsum{i}"));
    }
    for i in 0..side_count {
        let _ = writeln!(
            merge,
            "            var side{i} = side_ptr{i}[unsafe_offset=goff].cast[DType.float32]()"
        );
        epi_args.push(format!("side{i}"));
    }
    let _ = writeln!(
        merge,
        "            var value = k{id}_epilogue[1]({})\n\
         \x20           out_ptr[unsafe_offset=goff] = value.cast[K{id}_OUT_DTYPE]()\n\
         \x20           idx += K{id}_CONSUMER_THREADS\n\
         \x20   barrier()",
        epi_args.join(", "),
    );
    let sigs = signal_lines(plan, task, cfg);
    if !sigs.is_empty() {
        let mut sig_block = "if tid == 0:\n".to_string();
        emit_lines(&mut sig_block, "    ", &sigs);
        emit_lines(&mut merge, "    ", &if_events(&sig_block));
    }
    merge.push_str("    mtask += num_sms\n");
    emit_lines(out, ind, &merge);
}

fn loader_body(
    plan: &MegakernelPlan,
    task: &TaskSpec,
    t: &GemmTaskSpec,
    ports: &[Port],
    id: usize,
    skip_task_ti: bool,
    skip_step_ti: bool,
) -> String {
    let mut text = String::new();
    // Fetched while the Task waits for its inputs.
    for p in ports {
        let _ = writeln!(text, "{}.prefetch_descriptor()", p.tma(id));
    }
    let task_waits = if skip_task_ti {
        let mut guarded = "if ti != prev_ti:\n".to_string();
        emit_lines(&mut guarded, "    ", &wait_lines(plan, &task.task_waits, 0));
        guarded
    } else {
        wait_lines(plan, &task.task_waits, 0)
    };
    text.push_str(&if_events(&task_waits));
    for p in ports.iter().filter(|p| p.kind == PortKind::Side) {
        text.push_str(&p.load(id));
    }
    let stream: Vec<&Port> = ports.iter().filter(|p| p.cycles()).collect();
    for p in &stream {
        text.push_str(&p.init_cursor(1));
    }
    let _ = writeln!(text, "for k in range({}):", mojo::bound(&t.k_bound));
    let step_waits = step_wait_lines(
        plan,
        &t.step_waits,
        task.task_waits.len(),
        false,
        skip_step_ti,
    );
    emit_lines(&mut text, "    ", &if_events(&step_waits));
    for p in &stream {
        emit_lines(&mut text, "    ", &p.load(id));
    }
    if skip_task_ti || skip_step_ti {
        text.push_str("comptime if with_events:\n    prev_ti = ti\n");
    }
    text
}

fn storer_body(
    plan: &MegakernelPlan,
    task: &TaskSpec,
    ports: &[Port],
    id: usize,
    cfg: &HopperConfig,
) -> String {
    let p = ports.last().expect("`out` is the last port");
    let (col, row) = tma_coords(p.transfer);
    let mut text = format!(
        "{full}.wait(0)\n\
         {tile}\
         {tma}.async_store(smem_out, ({col}, {row}))\n\
         {tma}.commit_group()\n\
         wait_store_visible()\n\
         _ = {empty}.arrive()\n",
        full = p.full_mbar(),
        empty = p.empty_mbar(),
        tile = p.page_tile(id),
        tma = p.tma(id),
    );
    text.push_str(&if_events(&signal_lines(plan, task, cfg)));
    text
}

fn consumer_body(plan: &MegakernelPlan, id: usize, t: &GemmTaskSpec, ports: &[Port]) -> String {
    let stream: Vec<&Port> = ports.iter().filter(|p| p.cycles()).collect();
    let sides: Vec<&Port> = ports.iter().filter(|p| p.kind == PortKind::Side).collect();
    let out = ports.last().expect("`out` is the last port");
    let total_rows = mojo::dim(&buf_spec(plan, t.store_out.buf).shape[0]);
    let zeros = |layout: &str| {
        format!(
            "stack_allocation[DType.float32, address_space=AddressSpace.local](K{id}_{layout}).fill(0)"
        )
    };

    let mut text = String::new();
    for i in 0..t.b.len() {
        let _ = writeln!(text, "var product{i} = {}", zeros("C_REG_LAYOUT"));
        let _ = writeln!(text, "comptime assert product{i}.flat_rank == 2");
    }
    for i in 0..t.row_sums.len() {
        let _ = writeln!(text, "var half_sum{i} = {}", zeros("ROW_SUM_LAYOUT"));
        let _ = writeln!(text, "comptime assert half_sum{i}.flat_rank == 1");
    }
    for p in &stream {
        text.push_str(&p.init_cursor(0));
    }

    // Stream loop.
    let _ = writeln!(text, "for _ in range({}):", mojo::bound(&t.k_bound));
    let mut step = String::new();
    for p in &stream {
        let _ = writeln!(step, "{}.wait({}_phase)", p.full_mbar(), p.label);
    }
    for p in &stream {
        step.push_str(&p.page_tile(id));
    }
    let _ = writeln!(step, "K{id}_WGMMA.arrive()");
    for i in 0..t.b.len() {
        let _ = writeln!(
            step,
            "K{id}_WGMMA.wgmma[num_warp_groups=K{id}_CONSUMER_WGS](smem_a, smem_b{i}, product{i}, cons_wg)"
        );
    }
    let _ = writeln!(step, "K{id}_WGMMA.commit_group()");
    if !t.row_sums.is_empty() {
        let a = &ports[0];
        let _ = write!(
            step,
            "# Row sums of A, computed while the products run.\n\
             var a_elems = pages.unsafe_offset({base} + {stage} * K{id}_PAGE_A_BYTES).unsafe_bitcast[Scalar[K{id}_A_DTYPE]]()\n\
             comptime for m_iter in range(K{id}_NUM_M_MMAS):\n\
             \x20   var row = row_sum_row(m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)\n\
             \x20   comptime for vec in range(K{id}_BK // (2 * K{id}_VEC_ELEMS)):\n\
             \x20       var a_vec = a_elems.unsafe_load[width=K{id}_VEC_ELEMS, alignment=16](half_row_offset[K{id}_BM, K{id}_PANEL_ELEMS, vec](row, tid_in_wg)).cast[DType.float32]()\n",
            base = a.base,
            stage = a.stage(),
        );
        for i in 0..t.row_sums.len() {
            let _ = writeln!(
                step,
                "        half_sum{i}[m_iter] += k{id}_row_sum{i}[K{id}_VEC_ELEMS](a_vec).reduce_add()"
            );
        }
    }
    let _ = writeln!(step, "K{id}_WGMMA.wait_group[0]()");
    for p in &stream {
        let _ = writeln!(step, "_ = {}.arrive()", p.empty_mbar());
    }
    for p in &stream {
        step.push_str(&p.advance(id));
    }
    emit_lines(&mut text, "    ", &step);

    // Epilogue.
    text.push_str("\n# Epilogue: elementwise math -> SMEM page -> fence -> ch_push\n");
    for p in &sides {
        let _ = writeln!(text, "{}.wait(0)", p.full_mbar());
        text.push_str(&p.page_tile(id));
        let _ = writeln!(text, "comptime assert smem_{}.flat_rank == 2", p.label);
    }
    let _ = write!(
        text,
        "{}.wait(1)\n\
         {}\
         comptime assert smem_out.flat_rank == 2\n\
         comptime for m_iter in range(K{id}_NUM_M_MMAS):\n",
        out.empty_mbar(),
        out.page_tile(id),
    );
    let mut args = Vec::new();
    for i in 0..t.b.len() {
        args.push(format!("rebind[Float32](product{i}[m_iter, frag])"));
    }
    for i in 0..t.row_sums.len() {
        let _ = writeln!(
            text,
            "    var row_sum{i} = share_row_sum(rebind[Float32](half_sum{i}[m_iter]), tid_in_wg)"
        );
        args.push(format!("row_sum{i}[(frag >> 1) & 1]"));
    }
    for p in &sides {
        args.push(format!(
            "rebind[Scalar[K{id}_{up}_DTYPE]](smem_{l}[at[0], at[1]]).cast[DType.float32]()",
            up = p.upper(),
            l = p.label,
        ));
    }
    let _ = write!(
        text,
        "    comptime for frag in range(K{id}_C_FRAG_SIZE):\n\
         \x20       var at = wgmma_fragment_coord[frag](m_iter, K{id}_CONSUMER_WGS, cons_wg, tid_in_wg)\n\
         \x20       if ti * K{id}_BM + at[0] < {total_rows}:\n\
         \x20           var value = k{id}_epilogue[1]({})\n\
         \x20           smem_out[at[0], at[1]] = rebind[smem_out.ElementType](value.cast[K{id}_OUT_DTYPE]())\n\
         fence_async_view_proxy()\n\
         _ = {}.arrive()\n",
        args.join(", "),
        out.full_mbar(),
    );
    for p in &sides {
        let _ = writeln!(text, "_ = {}.arrive()", p.empty_mbar());
    }
    text
}

// =======================================================================
// Section 4: Unfused Per-Task-Family Baseline Kernels (Criterion 8)
// =======================================================================

fn emit_baseline_kernel(out: &mut String, plan: &MegakernelPlan, task: &TaskSpec) {
    let id = task.index;
    emit_rule(
        out,
        &format!("Baseline: Task Family k{id} as a Separate Kernel (no cross-SM events)"),
    );
    let name = format!("{}_baseline_k{id}", plan.graph_name);
    emit_kernel_head(out, plan, &name, &["desc_at", "slot_at"]);
    let _ = writeln!(out, "    {}\n", family_call(plan, id, "False"));
}

// =======================================================================
// Section 5: Host Launchers (Symbolic B, Launch Tables)
// =======================================================================

fn emit_host_launchers(
    out: &mut String,
    plan: &MegakernelPlan,
    families: &Families,
    cfg: &HopperConfig,
) {
    emit_rule(out, "Host Launchers");
    emit_prepare(out, plan, families, cfg);

    let name = &plan.graph_name;
    let syms = sym_list(plan, |s| format!("{s}: Int"));
    let sym_args = sym_list(plan, |s| format!("Int64({s})"));
    let launch =
        "grid_dim=prepared.num_ctas, block_dim=THREADS_PER_CTA, shared_mem_bytes=SMEM_BYTES";
    let _ = writeln!(
        out,
        "def launch_{name}_megakernel(ctx: DeviceContext, mut prepared: PreparedLaunch{syms}) raises:\n\
         \x20   \"\"\"Starts one run. `prepared` and the buffers it was built from must outlive it.\"\"\"\n\
         \x20   prepared.events.enqueue_fill(UInt32(0))\n\
         \x20   ctx.enqueue_function[{name}_megakernel](prepared.descs.unsafe_ptr(), prepared.slots.unsafe_ptr(){sym_args}, {launch})\n\n"
    );
    if cfg.emit_baseline {
        let _ = writeln!(
            out,
            "def launch_{name}_baseline(ctx: DeviceContext, mut prepared: PreparedLaunch{syms}) raises:\n\
             \x20   \"\"\"The same run as one kernel per Task family.\"\"\""
        );
        if any_split(plan, cfg) {
            let _ = writeln!(out, "    prepared.events.enqueue_fill(UInt32(0))");
        }
        let (mut desc_at, mut slot_at) = (0, 0);
        for task in &plan.tasks {
            let _ = writeln!(
                out,
                "    ctx.enqueue_function[{name}_baseline_k{}](prepared.descs.unsafe_ptr(), prepared.slots.unsafe_ptr(), Int64({desc_at}), Int64({slot_at}){sym_args}, {launch})",
                families.class[task.index],
            );
            desc_at += num_descs(plan, task, cfg);
            slot_at += num_slots(plan, task, cfg);
        }
        let _ = writeln!(out, "\n");
    }
}

/// `prepare_<graph>`: checks the buffers, allocates the intermediates and fills the tables.
fn emit_prepare(out: &mut String, plan: &MegakernelPlan, families: &Families, cfg: &HopperConfig) {
    let name = &plan.graph_name;
    let _ = writeln!(
        out,
        "def prepare_{name}(ctx: DeviceContext, bufs: Buffers{}) raises -> PreparedLaunch:\n\
         \x20   \"\"\"Builds what every run on `bufs` shares.\"\"\"\n\
         \x20   var errors = FirstError()\n\
         \x20   errors.check_count(\"buffers\", len(bufs), {})\n\
         \x20   errors.check()",
        sym_list(plan, |s| format!("{s}: Int")),
        plan.external_bufs.len(),
    );
    let tma_bufs = all_tma_bufs(&plan.tasks);

    // Reject wrong sizes before anything reads or writes out of bounds.
    for (i, buf) in plan.external_bufs.iter().enumerate() {
        let uses_tma = tma_bufs.contains(&BufRef::External(i));
        emit_buffer_check(out, buf, &format!("len(bufs[{i}])"), uses_tma);
    }
    for (i, buf) in plan.alloc_bufs.iter().enumerate() {
        let uses_tma = tma_bufs.contains(&BufRef::Alloc(i));
        let len = format!("{} * {}", mojo::num_elems(buf), buf.dtype.size_bytes());
        emit_buffer_check(out, buf, &len, uses_tma);
    }

    let _ = writeln!(out, "    errors.check()");

    // Intermediates (`mkt.alloca`) share one allocation, Event counters another. No offset gets
    // a variable of its own, for the reason in `BufferLists`.
    let counts: Vec<String> = plan
        .events
        .iter()
        .map(|ev| {
            let bounds: Vec<String> = ev.bounds.iter().map(mojo::bound).collect();
            bounds.join(" * ")
        })
        .collect();
    let _ = writeln!(out, "    var arena_bytes = 0\n    var num_counters = 0");
    for buf in &plan.alloc_bufs {
        let (len, size) = (mojo::num_elems(buf), buf.dtype.size_bytes());
        let _ = writeln!(out, "    arena_bytes += tensor_bytes({len}, {size})");
    }
    for count in &counts {
        let _ = writeln!(out, "    num_counters += event_counters({count})");
    }
    // Reserve arena scratch and internal completion counters for Split-K and Split-KV tasks.
    for task in &plan.tasks {
        match &task.kind {
            TaskKind::Gemm(t) => {
                let split_k = gemm_split_k(plan, task, cfg);
                if split_k > 1 {
                    let [BoundExpr::Static(gm), BoundExpr::Static(gn)] = t.grid else {
                        unreachable!();
                    };
                    let base_tasks = (gm * gn) as usize;
                    let out_buf = buf_spec(plan, t.store_out.buf);
                    let out_elems = mojo::num_elems(out_buf);
                    for _ in 0..t.b.len() {
                        let _ = writeln!(
                            out,
                            "    arena_bytes += tensor_bytes({split_k} * {out_elems}, 4)"
                        );
                    }
                    for _ in 0..t.row_sums.len() {
                        let rsum_elems = split_k * base_tasks * (t.bm as usize);
                        let _ = writeln!(out, "    arena_bytes += tensor_bytes({rsum_elems}, 4)");
                    }
                    let _ = writeln!(out, "    num_counters += event_counters({base_tasks})");
                }
            }
            TaskKind::Attention(a) => {
                let split_kv = attn_split_kv(task, cfg);
                if split_kv > 1 {
                    let BoundExpr::Static(gm) = a.grid_m else {
                        unreachable!();
                    };
                    let base_tasks = (gm * a.config.num_kv_heads) as usize;
                    let group = (a.config.num_heads / a.config.num_kv_heads) as usize;
                    let slot_len = (a.config.head_dim + 2) as usize;
                    let partial_elems = base_tasks * split_kv * group * slot_len;
                    let _ = writeln!(out, "    arena_bytes += tensor_bytes({partial_elems}, 4)");
                    let _ = writeln!(out, "    num_counters += event_counters({base_tasks})");
                }
            }
            _ => {}
        }
    }
    let descs: usize = plan.tasks.iter().map(|t| num_descs(plan, t, cfg)).sum();
    let slots: usize = plan.tasks.iter().map(|t| num_slots(plan, t, cfg)).sum();
    let _ = writeln!(
        out,
        "    var prepared = PreparedLaunch(ctx, {descs}, {slots}, num_counters, arena_bytes, NUM_SMS)"
    );
    let mut allocs = BufferLists::default();
    BufferLists::declare(out, plan.alloc_bufs.iter().map(|b| b.dtype));
    for buf in &plan.alloc_bufs {
        let len = mojo::num_elems(buf);
        allocs.push(out, buf, &len);
    }
    for count in &counts {
        let _ = writeln!(out, "    prepared.add_events({count})");
    }

    let _ = writeln!(
        out,
        "    with prepared.descs.map_to_host() as desc_bytes, prepared.slots.map_to_host() as addresses:\n\
         \x20       var descs = desc_bytes.unsafe_ptr().unsafe_bitcast[TMADescriptor]()\n\
         \x20       var slots = addresses.unsafe_ptr()"
    );
    let (mut desc_at, mut slot_at) = (0, 0);
    for task in &plan.tasks {
        let _ = writeln!(out, "        # @{}", task.name);
        let mut slot_addrs: Vec<String> = slot_bufs(task)
            .into_iter()
            .map(|b| format!("address_of({})", allocs.place(plan, b)))
            .collect();
        match &task.kind {
            TaskKind::Gemm(t) => {
                let split_k = gemm_split_k(plan, task, cfg);
                let tensors: String = gemm_ports(t, split_k)
                    .iter()
                    .map(|p| format!(", {}", allocs.place(plan, p.transfer.buf)))
                    .collect();
                let _ = writeln!(
                    out,
                    "        k{}_describe(errors, ctx, descs.unsafe_offset({desc_at}){tensors}{})",
                    families.class[task.index],
                    sym_list(plan, |s| s)
                );
                if split_k > 1 {
                    let [BoundExpr::Static(gm), BoundExpr::Static(gn)] = t.grid else {
                        unreachable!();
                    };
                    let base_tasks = (gm * gn) as usize;
                    let out_buf = buf_spec(plan, t.store_out.buf);
                    let out_elems = mojo::num_elems(out_buf);
                    for _ in 0..t.b.len() {
                        slot_addrs
                            .push(format!("prepared.add_scratch({split_k} * {out_elems}, 4)"));
                    }
                    for _ in 0..t.row_sums.len() {
                        let rsum_elems = split_k * base_tasks * (t.bm as usize);
                        slot_addrs.push(format!("prepared.add_scratch({rsum_elems}, 4)"));
                    }
                    for s in &t.side {
                        slot_addrs.push(format!("address_of({})", allocs.place(plan, s.load.buf)));
                    }
                    slot_addrs.push(format!(
                        "address_of({})",
                        allocs.place(plan, t.store_out.buf)
                    ));
                    slot_addrs.push(format!("prepared.alloc_events({base_tasks})"));
                }
            }
            TaskKind::Attention(a) => {
                let split_kv = attn_split_kv(task, cfg);
                if split_kv > 1 {
                    let BoundExpr::Static(gm) = a.grid_m else {
                        unreachable!();
                    };
                    let base_tasks = (gm * a.config.num_kv_heads) as usize;
                    let group = (a.config.num_heads / a.config.num_kv_heads) as usize;
                    let slot_len = (a.config.head_dim + 2) as usize;
                    let partial_elems = base_tasks * split_kv * group * slot_len;
                    slot_addrs.push(format!("prepared.add_scratch({partial_elems}, 4)"));
                    slot_addrs.push(format!("prepared.alloc_events({base_tasks})"));
                }
            }
            _ => {}
        }
        slot_addrs.extend(
            slot_syncs(task).map(|sync| format!("prepared.event_address({})", sync.event_id)),
        );
        for (i, address) in slot_addrs.into_iter().enumerate() {
            let _ = writeln!(
                out,
                "        slots[unsafe_offset={}] = {address}",
                slot_at + i
            );
        }
        desc_at += num_descs(plan, task, cfg);
        slot_at += num_slots(plan, task, cfg);
    }
    let _ = writeln!(out, "    errors.check()\n    return prepared^\n\n");
}

/// `k<id>_describe`: writes the TMA descriptors of a GEMM family. Not inlined, so that `prepare`
/// stays small however many families share it.
fn family_describe(
    plan: &MegakernelPlan,
    task: &TaskSpec,
    id: usize,
    cfg: &HopperConfig,
) -> String {
    let TaskKind::Gemm(t) = &task.kind else {
        return String::new();
    };
    let split_k = gemm_split_k(plan, task, cfg);
    let ports = gemm_ports(t, split_k);
    let params: String = ports
        .iter()
        .map(|p| format!(", {}_buf: DeviceBuffer[K{id}_{}_DTYPE]", p.label, p.upper()))
        .collect();
    let mut out = format!(
        "@no_inline\n\
         def k{id}_describe(mut errors: FirstError, ctx: DeviceContext, descs: MutPointer[TMADescriptor, MutAnyOrigin]{params}{}):\n\
         \x20   try:\n",
        sym_list(plan, |s| format!("{s}: Int"))
    );
    for p in &ports {
        let layout = mojo::buf_layout(buf_spec(plan, p.transfer.buf));
        let tensor = format!("TileTensor({}_buf, {layout})", p.label);
        let _ = writeln!(
            out,
            "        descs[unsafe_offset={}] = {}.descriptor",
            p.index,
            descriptor(t, p, &tensor)
        );
    }
    out.push_str("    except e:\n        errors.record(e^)\n\n\n");
    out
}

/// `create_tensor_tile[...](ctx, <tensor>)` for one port.
fn descriptor(t: &GemmTaskSpec, p: &Port, tensor: &str) -> String {
    let (bm, bn, bk) = (t.bm, t.bn, t.bk);
    let params = match p.kind {
        PortKind::Lhs => format!(
            "Coord(Idx[{bm}], Idx[{bk}]), k_major_tma=True, swizzle_mode=TensorMapSwizzle.SWIZZLE_128B"
        ),
        PortKind::Rhs => format!(
            "Coord(Idx[{bn}], Idx[{bk}]), k_major_tma=False, swizzle_mode=TensorMapSwizzle.SWIZZLE_128B, __desc_shape=Coord(Idx[{bk}], Idx[{}])",
            panel_elems(p.channel.dtype)
        ),
        // Without `__desc_shape` the box is that of a swizzled panel, not the tile. The load then
        // moves fewer bytes than the mbarrier expects, and its consumer waits forever.
        PortKind::Side | PortKind::Out => format!(
            "Coord(Idx[{bm}], Idx[{bn}]), k_major_tma=True, swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE, __desc_shape=Coord(Idx[{bm}], Idx[{bn}])"
        ),
    };
    format!("create_tensor_tile[{params}](ctx, {tensor})")
}

fn emit_buffer_check(out: &mut String, buf: &BufSpec, len: &str, uses_tma: bool) {
    if uses_tma && buf.shape.len() == 2 {
        let _ = writeln!(
            out,
            "    errors.check_buffer(\"{}\", {len}, {}, {}, {})",
            buf.name,
            mojo::dim(&buf.shape[0]),
            mojo::dim(&buf.shape[1]),
            buf.dtype.size_bytes()
        );
    } else {
        let _ = writeln!(
            out,
            "    errors.check_length(\"{}\", {len}, {}, {})",
            buf.name,
            mojo::num_elems(buf),
            buf.dtype.size_bytes()
        );
    }
}

// =======================================================================
// Section 6: Python Binding
// =======================================================================

/// `Program`, which describes the graph to `obelisk_rt`, and the entry point of its Python module.
fn emit_program(
    out: &mut String,
    plan: &MegakernelPlan,
    init: Option<&InitStep>,
    cfg: &HopperConfig,
) -> Result<(), MkgenError> {
    let name = &plan.graph_name;
    emit_rule(out, "Python Module");
    let size_of = |sym: &String| {
        let at = plan.sym_dims.iter().position(|s| s == sym);
        at.map(|i| format!(", dims[{i}]"))
            .ok_or_else(|| MkgenError::Unsupported {
                detail: format!("only the init graph has the symbolic dimension `{sym}`"),
            })
    };
    let run_init = match init {
        Some(step) => {
            let syms: String = step
                .init
                .sym_dims
                .iter()
                .map(size_of)
                .collect::<Result<_, _>>()?;
            format!("run_{}(params, bufs{syms})", step.init.name)
        }
        None => "pass".to_string(),
    };
    let syms: String = plan
        .sym_dims
        .iter()
        .map(size_of)
        .collect::<Result<_, _>>()?;
    let separate = if cfg.emit_baseline {
        format!("launch_{name}_baseline(ctx, prepared{syms})")
    } else {
        "raise Error(\"emitted without separate kernels\")".to_string()
    };
    let _ = writeln!(
        out,
        "struct Program(Megakernel):\n\
         \x20   comptime Prepared = PreparedLaunch\n\
         \n\
         \x20   @staticmethod\n\
         \x20   def init(params: Buffers, bufs: Buffers, dims: List[Int]) raises:\n\
         \x20       {run_init}\n\
         \n\
         \x20   @staticmethod\n\
         \x20   def prepare(ctx: DeviceContext, bufs: Buffers, dims: List[Int]) raises -> PreparedLaunch:\n\
         \x20       var errors = FirstError()\n\
         \x20       errors.check_count(\"symbolic dimensions\", len(dims), {num_dims})\n\
         \x20       errors.check()\n\
         \x20       return prepare_{name}(ctx, bufs{syms})\n\
         \n\
         \x20   @staticmethod\n\
         \x20   def launch(ctx: DeviceContext, mut prepared: PreparedLaunch, dims: List[Int], separate: Bool) raises:\n\
         \x20       if separate:\n\
         \x20           {separate}\n\
         \x20       else:\n\
         \x20           launch_{name}_megakernel(ctx, prepared{syms})\n\
         \n\n\
         @export\n\
         def PyInit_{name}() abi(\"C\") -> PythonObject:\n\
         \x20   return python_module[Program](\"{name}\")\n\n",
        num_dims = plan.sym_dims.len(),
    );
    Ok(())
}

/// What a caller needs to know about one external buffer.
fn buffer_spec(plan: &MegakernelPlan, buf: &BufSpec) -> BufferSpec {
    let access = if is_output(plan, buf) {
        Access::Write
    } else if is_updated(plan, buf) {
        Access::ReadWrite
    } else {
        Access::Read
    };
    BufferSpec::new(buf, access)
}

fn is_output(plan: &MegakernelPlan, buf: &BufSpec) -> bool {
    plan.tasks
        .iter()
        .any(|t| t.out_buf() == BufRef::External(buf.id))
}

/// Whether a decode attention updates `buf`, one of its KV caches, in place.
fn is_updated(plan: &MegakernelPlan, buf: &BufSpec) -> bool {
    plan.tasks.iter().any(|t| match &t.kind {
        TaskKind::Attention(a) => [a.k_cache, a.v_cache].contains(&BufRef::External(buf.id)),
        _ => false,
    })
}

// =======================================================================
// Section 7: Checks for Tests
// =======================================================================

/// Rows of a buffer the CPU reference must compute.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RowSet {
    /// Evenly spaced rows, including the first and last.
    Sampled,
    /// Every row, because a later matmul reads the buffer as its right operand.
    All,
}

/// Works backwards from the graph outputs to the rows each Task's reference needs.
fn reference_rows(plan: &MegakernelPlan) -> Vec<RowSet> {
    let mut needed: HashMap<BufRef, RowSet> = HashMap::new();
    let mut rows = vec![RowSet::Sampled; plan.tasks.len()];
    for (i, task) in plan.tasks.iter().enumerate().rev() {
        let set = needed
            .get(&task.out_buf())
            .copied()
            .unwrap_or(RowSet::Sampled);
        rows[i] = set;
        match &task.kind {
            TaskKind::Gemm(t) => {
                for buf in [&t.a].into_iter().chain(&t.side).map(|i| i.load.buf) {
                    let entry = needed.entry(buf).or_insert(set);
                    *entry = (*entry).max(set);
                }
                for b in &t.b {
                    needed.insert(b.load.buf, RowSet::All);
                }
            }
            TaskKind::Gather(g) => {
                needed.insert(g.table, RowSet::All);
                needed.insert(g.indices, RowSet::All);
            }
            // The check compares the cache rows it writes for every batch row.
            TaskKind::Attention(a) => {
                needed.insert(a.qkv, RowSet::All);
            }
            TaskKind::Argmax(a) => {
                let entry = needed.entry(a.logits).or_insert(set);
                *entry = (*entry).max(set);
            }
        }
    }
    rows
}

/// Emits the init function, and says which launcher buffers its results are.
fn emit_init_step(out: &mut String, plan: &MegakernelPlan, step: &InitStep) {
    emit_rule(out, "Host-Side Init (runs once, after the weights load)");
    for &(result, buf) in &step.fills {
        let _ = writeln!(
            out,
            "# Result {result} of `run_{}` is `{}` of `@{}`.",
            step.init.name, plan.external_bufs[buf].name, plan.graph_name
        );
    }
    let _ = writeln!(out, "\n{}", step.init.source);
}

fn samples(rows: RowSet, num_rows: &str) -> &str {
    match rows {
        RowSet::Sampled => "NUM_REFERENCE_ROWS",
        RowSet::All => num_rows,
    }
}

/// Emits `reference_<graph>`, which computes the graph's outputs on the host with plain
/// loops, one Task family at a time.
fn emit_reference_fns(out: &mut String, plan: &MegakernelPlan, families: &Families) {
    for task in families.distinct(plan) {
        let TaskKind::Gemm(t) = &task.kind else {
            continue;
        };
        let id = task.index;
        let inputs: Vec<String> = ports(t)
            .iter()
            .filter(|p| p.kind != PortKind::Out)
            .map(|p| p.label.clone())
            .collect();
        let params: String = inputs
            .iter()
            .map(|l| format!("{l}: List[Float32], "))
            .collect();
        let _ = writeln!(
            out,
            "def reference_k{id}({params}k: Int, n: Int, rows: List[Int], num_rows: Int) -> List[Float32]:\n\
             \x20   \"\"\"The listed rows of the result; the others stay zero.\"\"\"\n\
             \x20   var out = List[Float32](length=num_rows * n, fill=0.0)\n\
             \x20   for r in rows:"
        );
        let mut args = Vec::new();
        for i in 0..t.b.len() {
            let _ = writeln!(
                out,
                "        var product{i} = reference_matmul_row(a, b{i}, k, n, r)"
            );
            args.push(format!("product{i}[j]"));
        }
        for i in 0..t.row_sums.len() {
            let _ = writeln!(
                out,
                "        var row_sum{i} = Float32(0.0)\n\
                 \x20       for c in range(k):\n\
                 \x20           row_sum{i} += k{id}_row_sum{i}[1](a[r * k + c])"
            );
            args.push(format!("row_sum{i}"));
        }
        for i in 0..t.side.len() {
            args.push(format!("s{i}[r * n + j]"));
        }
        let _ = writeln!(
            out,
            "        for j in range(n):\n\
             \x20           out[r * n + j] = k{id}_epilogue[1]({})\n\
             \x20   return out^\n\n",
            args.join(", ")
        );
    }

    let _ = write!(out, "def reference_{}(", plan.graph_name);
    for buf in &plan.external_bufs {
        let convention = if is_output(plan, buf) || is_updated(plan, buf) {
            "mut "
        } else {
            ""
        };
        let _ = write!(out, "{convention}{}: List[Float32], ", buf.name);
    }
    let syms: Vec<String> = plan
        .sym_dims
        .iter()
        .map(|s| format!("{}: Int", mojo::sym(s)))
        .collect();
    let _ = writeln!(
        out,
        "{}):\n\
         \x20   \"\"\"CPU reference on sampled rows. It shares the elementwise functions with the kernels,\n\
         \x20   but none of the tiling, streaming or synchronisation.\"\"\"",
        syms.join(", ")
    );
    for (task, rows) in plan.tasks.iter().zip(reference_rows(plan)) {
        let id = families.class[task.index];
        let out_ref = task.out_buf();
        let result = buf_var_name(plan, out_ref);
        let declare = match out_ref {
            BufRef::External(_) => "",
            BufRef::Alloc(_) => "var ",
        };
        match &task.kind {
            TaskKind::Gemm(t) => {
                let num_rows = mojo::dim(&buf_spec(plan, out_ref).shape[0]);
                let n = mojo::dim(&buf_spec(plan, out_ref).shape[1]);
                let k = mojo::dim(&buf_spec(plan, t.a.load.buf).shape[1]);
                let args: String = t
                    .inputs()
                    .map(|i| format!("{}, ", buf_var_name(plan, i.load.buf)))
                    .collect();
                let _ = writeln!(
                    out,
                    "    {declare}{result} = reference_k{id}({args}{k}, {n}, sample_rows({num_rows}, {}), {num_rows})",
                    samples(rows, &num_rows)
                );
            }
            TaskKind::Gather(g) => {
                let num_rows = mojo::dim(&buf_spec(plan, out_ref).shape[0]);
                let cols = mojo::dim(&buf_spec(plan, out_ref).shape[1]);
                let _ = writeln!(
                    out,
                    "    {declare}{result} = reference_gather_rows({}, {}, {num_rows}, {cols})",
                    buf_var_name(plan, g.table),
                    buf_var_name(plan, g.indices),
                );
            }
            TaskKind::Attention(a) => {
                let out_s = buf_spec(plan, out_ref);
                let kc_s = buf_spec(plan, a.k_cache);
                let num_rows = mojo::dim(&out_s.shape[0]);
                let s_max = mojo::dim(cache_len(kc_s));
                let (has_qk, qn, kn) = match a.qk_norm {
                    Some((q, k)) => (
                        "True",
                        buf_var_name(plan, q).to_string(),
                        buf_var_name(plan, k).to_string(),
                    ),
                    None => (
                        "False",
                        "List[Float32]()".to_string(),
                        "List[Float32]()".to_string(),
                    ),
                };
                let cfg = a.config;
                let _ = writeln!(
                    out,
                    "    {declare}{result} = reference_decode_attn[{}]({}, {}, {}, {}, {}, {}, {qn}, {kn}, {has_qk}, {num_rows}, {s_max}, {}, {}, {}, Float32({:e}), Float32({:e}))",
                    mojo::dtype(out_s.dtype),
                    buf_var_name(plan, a.qkv),
                    buf_var_name(plan, a.k_cache),
                    buf_var_name(plan, a.v_cache),
                    buf_var_name(plan, a.cos),
                    buf_var_name(plan, a.sin),
                    buf_var_name(plan, a.pos),
                    cfg.num_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    cfg.scale,
                    cfg.rms_norm_eps,
                );
            }
            TaskKind::Argmax(a) => {
                let ls = buf_spec(plan, a.logits);
                let num_rows = mojo::dim(&ls.shape[0]);
                let cols = mojo::dim(&ls.shape[1]);
                let _ = writeln!(
                    out,
                    "    {declare}{result} = reference_argmax_rows({}, {num_rows}, {cols})",
                    buf_var_name(plan, a.logits),
                );
            }
        }
    }
    let _ = writeln!(out, "\n");
}

/// `audit_<graph>`: cross-compiles every kernel to `sm_90a` PTX, on any host, and checks it.
fn emit_audit(out: &mut String, plan: &MegakernelPlan, families: &Families, cfg: &HopperConfig) {
    let name = &plan.graph_name;
    let has_gemm = plan.tasks.iter().any(|t| t.as_gemm().is_some());
    let has_tma_store = plan
        .tasks
        .iter()
        .any(|t| t.as_gemm().is_some() && gemm_split_k(plan, t, cfg) == 1);
    let mut kernels = vec![(
        format!("{name}_megakernel"),
        !plan.events.is_empty() || any_split(plan, cfg),
        has_gemm,
        has_tma_store,
    )];
    if cfg.emit_baseline {
        kernels.extend(families.distinct(plan).map(|t| {
            let kernel = format!("{name}_baseline_k{}", t.index);
            let split = gemm_split_k(plan, t, cfg) > 1 || attn_split_kv(t, cfg) > 1;
            let is_gemm = t.as_gemm().is_some();
            (
                kernel,
                split,
                is_gemm,
                is_gemm && gemm_split_k(plan, t, cfg) == 1,
            )
        }));
    }
    let _ = writeln!(out, "def audit_{name}() raises:");
    let bool = |b: bool| if b { "True" } else { "False" };
    for (i, (kernel, has_events, has_gemm, has_store)) in kernels.iter().enumerate() {
        let _ = writeln!(
            out,
            "    var ptx_{i} = compile_info[{kernel}, target=get_gpu_target[\"sm_90\"]()]()\n\
             \x20   audit_ptx(\"{kernel}\", ptx_{i}.asm, expect_events={}, expect_gemm={}, expect_tma_store={})",
            bool(*has_events),
            bool(*has_gemm),
            bool(*has_store),
        );
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    /// Catches a loop that skips, repeats or reorders Task families, which would run the
    /// model wrong without any error.
    #[rstest]
    #[case::layers_between_edges(&[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 9], 11)]
    #[case::partial_last_layer(&[1, 2, 3, 1, 2, 3, 1, 2], 5)]
    #[case::two_loops(&[7, 7, 7, 8, 1, 2, 1, 2], 4)]
    #[case::no_repeat(&[1, 2, 3], 3)]
    fn loops_visit_every_family_in_order(#[case] items: &[usize], #[case] max_calls: usize) {
        let schedule = find_repeats(items);

        let mut visited = Vec::new();
        for run in &schedule {
            for _ in 0..run.reps {
                visited.extend_from_slice(&items[run.start..run.start + run.period]);
            }
        }
        assert_eq!(visited, items);
        let calls: usize = schedule.iter().map(|run| run.period).sum();
        assert!(calls <= max_calls, "{schedule:?}");
    }
}
