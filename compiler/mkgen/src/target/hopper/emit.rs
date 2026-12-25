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
//! 3. Host launchers (`run_<name>_megakernel` / `run_<name>_baseline`) supporting
//!    runtime symbolic dimensions (`B`).
//! 4. Optional self-contained `main()` that cross-compiles to `sm_90a` PTX and
//!    audits instructions/spills on any host (including macOS), and runs GPU
//!    correctness + timing benchmarks when executed on NVIDIA Hopper hardware.

use std::{collections::HashMap, fmt::Write};

use common::DType;

use super::{
    RUNTIME,
    check::CtaSpec,
    config::{HopperConfig, SWIZZLE_SPAN},
};
use crate::{
    EmittedMojo, MkgenError,
    host::EmittedInit,
    mojo,
    plan::{BufRef, BufSpec, ChannelSpec, EventSyncSpec, MegakernelPlan, TaskSpec, TransferSpec},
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

    emit_header(&mut out, plan, cta, cfg);
    emit_constants_and_types(&mut out, plan, cta, cfg);
    emit_scalar_fns(&mut out, plan)?;
    emit_megakernel(&mut out, plan, cfg);

    if cfg.emit_baseline {
        for task in &plan.tasks {
            emit_baseline_kernel(&mut out, plan, task, cfg);
        }
    }

    emit_host_launchers(&mut out, plan, cfg);

    if let Some(step) = init {
        emit_init_step(&mut out, plan, step);
    }
    if cfg.emit_harness {
        emit_harness(&mut out, plan, init, cfg);
    }

    Ok(EmittedMojo {
        source: out,
        runtime: RUNTIME,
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
             tma_k{id}_{l}.async_copy(smem_{l}, {full}, ({col}, {row}))\n",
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

/// The ports of `t` in SMEM pool order. `out` is last.
fn ports<'a>(t: &'a TaskSpec) -> Vec<Port<'a>> {
    let mut ports = Vec::new();
    let (mut base, mut mbar) = (0, 0);
    let mut add = |label: String, kind, channel: &'a ChannelSpec, transfer: &'a TransferSpec| {
        let ChannelSpec { depth, .. } = *channel;
        ports.push(Port {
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
    for (i, s) in t.side.iter().enumerate() {
        add(format!("s{i}"), PortKind::Side, &s.channel, &s.load);
    }
    add("out".into(), PortKind::Out, &t.ch_out, &t.store_out);
    ports
}

fn max_mbar_count(plan: &MegakernelPlan) -> u32 {
    plan.tasks
        .iter()
        .map(|t| 2 * t.channels().map(|c| c.depth).sum::<u32>())
        .max()
        .unwrap_or(1)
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
         from std.utils.static_tuple import StaticTuple\n\
         from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, thread_idx, block_idx, grid_dim, warp_id\n\
         from max.gpu.host import DeviceAttribute, DeviceContext, DeviceBuffer\n\
         from max.gpu.memory import AddressSpace, fence_async_view_proxy, external_memory\n\
         from max.gpu.sync import barrier\n\
         from max.gpu.intrinsics import warpgroup_reg_alloc, warpgroup_reg_dealloc\n\
         from max.gpu.primitives import elect_one_sync\n\
         from max.gpu.host.nvidia.tma import TensorMapSwizzle\n\
         from layout import TileTensor, Coord, Idx, row_major, stack_allocation\n\
         from layout.tma_async import SharedMemBarrier, TMATensorTile, create_tensor_tile\n\
         from layout.tensor_core_async import (\n\
         \x20   TensorCoreAsync,\n\
         \x20   tile_layout_k_major_typed,\n\
         \x20   tile_layout_mn_major_typed,\n\
         )\n\
         from {rt} import (\n\
         \x20   event_signal_release,\n\
         \x20   event_wait_acquire,\n\
         \x20   dim_trigger_with_tail,\n\
         \x20   swizzle_grid_2d,\n\
         \x20   wgmma_fragment_coord,\n\
         \x20   row_sum_row,\n\
         \x20   half_row_offset,\n\
         \x20   share_row_sum,\n\
         \x20   relu,\n\
         \x20   silu,\n\
         \x20   round_to,\n\
         \x20   wait_store_visible,\n\
         \x20   check_buffer,\n\
         \x20   check_length,\n\
         \x20   read_as_f32,\n\
         \x20   write_from_f32,\n\
         )",
        rt = RUNTIME.name,
    );

    if cfg.emit_harness {
        let _ = writeln!(
            out,
            "from std.compile import compile_info\n\
             from std.sys import has_accelerator, CompilationTarget\n\
             from std.time import perf_counter_ns\n\
             from max.gpu.host import get_gpu_target\n\
             from {rt} import (\n\
             \x20   assert_rows_close,\n\
             \x20   audit_ptx,\n\
             \x20   fill_random,\n\
             \x20   reference_matmul_row,\n\
             \x20   sample_rows,\n\
             )",
            rt = RUNTIME.name,
        );
    }
    let _ = writeln!(out);
}

// =======================================================================
// Section 2: Compile-Time Constants, SMEM Layouts, & TMA Type Aliases
// =======================================================================

fn emit_constants_and_types(
    out: &mut String,
    plan: &MegakernelPlan,
    cta: &CtaSpec,
    cfg: &HopperConfig,
) {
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
    if cfg.emit_harness {
        let _ = writeln!(out, "comptime NUM_REFERENCE_ROWS = 32");
    }
    let _ = writeln!(out);

    for t in &plan.tasks {
        let id = t.index;
        let cons_wgs = t.consumer_warps / 4;
        let num_m_mmas = t.bm / (i64::from(cons_wgs) * 64);

        let _ = writeln!(
            out,
            "# --- Task family @{name} (k{id}) ---\n\
             comptime K{id}_BM = {bm}\n\
             comptime K{id}_BN = {bn}\n\
             comptime K{id}_BK = {bk}\n\
             comptime K{id}_CONSUMER_WGS = {cons_wgs}\n\
             comptime K{id}_CONSUMER_THREADS = {threads}\n\
             comptime K{id}_NUM_M_MMAS = {num_m_mmas}\n\
             comptime K{id}_C_FRAG_SIZE = {frag}\n\
             comptime K{id}_C_REG_LAYOUT = row_major[K{id}_NUM_M_MMAS, K{id}_C_FRAG_SIZE]()",
            name = t.name,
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
        for p in ports(t) {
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
}

/// Names of the epilogue's parameters, in the order of `TaskSpec::epilogue`'s inputs.
fn epilogue_params(t: &TaskSpec) -> Vec<String> {
    let numbered = |name: &str, n: usize| (0..n).map(|i| format!("{name}{i}")).collect::<Vec<_>>();
    let mut params = numbered("product", t.b.len());
    params.extend(numbered("row_sum", t.row_sums.len()));
    params.extend(numbered("side", t.side.len()));
    params
}

/// The elementwise math of each Task family, as functions that the kernels and the CPU
/// reference both call.
fn emit_scalar_fns(out: &mut String, plan: &MegakernelPlan) -> Result<(), MkgenError> {
    emit_rule(out, "Elementwise Math of Each Task Family");
    let _ = writeln!(out);
    for t in &plan.tasks {
        let id = t.index;
        for (i, map) in t.row_sums.iter().enumerate() {
            let name = format!("k{id}_row_sum{i}");
            let _ = writeln!(
                out,
                "{}\n",
                mojo::scalar_fn(&name, &["a".to_string()], map)?
            );
        }
        let name = format!("k{id}_epilogue");
        let function = mojo::scalar_fn(&name, &epilogue_params(t), &t.epilogue)?;
        let _ = writeln!(out, "{function}\n");
    }
    Ok(())
}

// =======================================================================
// Section 3: Persistent Warp-Specialized Megakernel
// =======================================================================

fn emit_megakernel(out: &mut String, plan: &MegakernelPlan, _cfg: &HopperConfig) {
    let _ = writeln!(
        out,
        "# ======================================================================="
    );
    let _ = writeln!(
        out,
        "# Persistent Warp-Specialized Hopper Megakernel (@{})",
        plan.graph_name
    );
    let _ = writeln!(
        out,
        "# ======================================================================="
    );

    emit_kernel_attributes(out, &plan.tasks);
    let _ = writeln!(out, "def {}_megakernel(", plan.graph_name);
    for t in &plan.tasks {
        emit_descriptor_params(out, t);
    }
    for ev in &plan.events {
        let _ = writeln!(out, "    {}: MutPointer[UInt32, MutAnyOrigin],", ev.name);
    }
    for sym in &plan.sym_dims {
        let _ = writeln!(out, "    {}_arg: Int64,", mojo::sym(sym));
    }
    let _ = writeln!(out, "):");
    for sym in &plan.sym_dims {
        let sym = mojo::sym(sym);
        let _ = writeln!(out, "    var {sym} = Int({sym}_arg)");
    }

    let _ = writeln!(out, "    var tid = Int(thread_idx.x)");
    let _ = writeln!(out, "    var wid = Int(warp_id())");
    let _ = writeln!(out, "    var wg_id = wid >> 2");
    let _ = writeln!(out, "    var sm_id = Int(block_idx.x)");
    let _ = writeln!(out, "    var num_sms = Int(grid_dim.x)");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "    # Unified dynamic SMEM page pool shared across every Task family."
    );
    let _ = writeln!(
        out,
        "    var pages = external_memory[UInt8, address_space=AddressSpace.shared, alignment=128]()"
    );
    let _ = writeln!(
        out,
        "    var mbars = smem_array[MAX_MBARS, SharedMemBarrier, address_space=AddressSpace.shared]()"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "    # Reallocate CTA register file once per persistent SM worker."
    );
    let _ = writeln!(out, "    if wg_id == 0:");
    let _ = writeln!(out, "        warpgroup_reg_dealloc[SERVICE_REGS]()");
    let _ = writeln!(out, "    else:");
    let _ = writeln!(out, "        warpgroup_reg_alloc[CONSUMER_REGS]()");
    let _ = writeln!(out);

    for t in &plan.tasks {
        emit_task_family_loop(out, plan, t, /*with_events=*/ true, "    ");
    }
}

/// Entry-point attributes that `sm_90a` needs for `setmaxnreg` and TMA to work:
/// - a thread limit (`.maxntid`), from which the driver sizes the register pool;
/// - `grid_constant` descriptors, so TMA reads them from `.param` space. Without it the
///   descriptor is copied to the stack, whose address TMA cannot use.
fn emit_kernel_attributes(out: &mut String, tasks: &[TaskSpec]) {
    let _ = writeln!(
        out,
        "@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS_PER_CTA)))"
    );
    for t in tasks {
        for p in ports(t) {
            let _ = writeln!(
                out,
                "@__llvm_arg_metadata(tma_k{}_{}, `nvvm.grid_constant`)",
                t.index, p.label
            );
        }
    }
}

fn emit_descriptor_params(out: &mut String, t: &TaskSpec) {
    let id = t.index;
    for p in ports(t) {
        let _ = writeln!(out, "    tma_k{id}_{}: K{id}_TMA_{}_T,", p.label, p.upper());
    }
}

/// `tma_k0_a, tma_k0_b0, ...`
fn descriptor_args(t: &TaskSpec) -> String {
    ports(t)
        .iter()
        .map(|p| format!("tma_k{}_{}", t.index, p.label))
        .collect::<Vec<_>>()
        .join(", ")
}

fn emit_task_family_loop(
    out: &mut String,
    plan: &MegakernelPlan,
    t: &TaskSpec,
    with_events: bool,
    ind: &str,
) {
    let id = t.index;
    let grid_m = mojo::bound(&t.grid[0]);
    let grid_n = mojo::bound(&t.grid[1]);
    let ports = ports(t);
    let task_ind = &format!("{ind}    ");

    let rule = "# -----------------------------------------------------------------";
    emit_lines(
        out,
        ind,
        &format!(
            "{rule}\n\
             # Task family @{name} (k{id}): grid=[{grid_m}, {grid_n}], K={k}, products={products}\n\
             {rule}\n\
             var k{id}_grid_m = {grid_m}\n\
             var k{id}_grid_n = {grid_n}\n\
             var k{id}_total = k{id}_grid_m * k{id}_grid_n\n\
             var k{id}_task = sm_id\n\
             while k{id}_task < k{id}_total:\n\
             \x20   var k{id}_coords = swizzle_grid_2d[GROUP_M](k{id}_task, k{id}_grid_m, k{id}_grid_n)\n\
             \x20   var ti = k{id}_coords[0]\n\
             \x20   var tj = k{id}_coords[1]\n",
            name = t.name,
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
    emit_lines(out, role_ind, &loader_body(plan, t, &ports, with_events));
    emit_lines(
        out,
        task_ind,
        "\x20   elif wid == 1:\n\
         \x20       # @storer role (TMA SMEM -> HBM + cross-SM event signal)\n\
         \x20       if elect_one_sync():",
    );
    emit_lines(out, role_ind, &storer_body(plan, t, &ports, with_events));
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
        &consumer_body(t, &ports),
    );
    emit_lines(
        out,
        task_ind,
        &format!("barrier()\nk{id}_task += num_sms\n\n"),
    );
}

fn event_waits(plan: &MegakernelPlan, waits: &[EventSyncSpec]) -> String {
    let mut text = String::new();
    for wait in waits {
        let ev = &plan.events[wait.event_id];
        let _ = writeln!(
            text,
            "event_wait_acquire({}, {}, {})",
            ev.name,
            mojo::event_linear_idx(ev, wait),
            mojo::event_trigger(ev, wait)
        );
    }
    text
}

fn loader_body(plan: &MegakernelPlan, t: &TaskSpec, ports: &[Port], with_events: bool) -> String {
    let id = t.index;
    let mut text = String::new();
    if with_events {
        text.push_str(&event_waits(plan, &t.task_waits));
    }
    for p in ports.iter().filter(|p| p.kind == PortKind::Side) {
        text.push_str(&p.load(id));
    }
    let stream: Vec<&Port> = ports.iter().filter(|p| p.cycles()).collect();
    for p in &stream {
        text.push_str(&p.init_cursor(1));
    }
    let _ = writeln!(text, "for k in range({}):", mojo::bound(&t.k_bound));
    if with_events {
        emit_lines(&mut text, "    ", &event_waits(plan, &t.step_waits));
    }
    for p in &stream {
        emit_lines(&mut text, "    ", &p.load(id));
    }
    text
}

fn storer_body(plan: &MegakernelPlan, t: &TaskSpec, ports: &[Port], with_events: bool) -> String {
    let id = t.index;
    let p = ports.last().expect("`out` is the last port");
    let (col, row) = tma_coords(p.transfer);
    let mut text = format!(
        "{full}.wait(0)\n\
         {tile}\
         tma_k{id}_out.async_store(smem_out, ({col}, {row}))\n\
         tma_k{id}_out.commit_group()\n\
         wait_store_visible()\n\
         _ = {empty}.arrive()\n",
        full = p.full_mbar(),
        empty = p.empty_mbar(),
        tile = p.page_tile(id),
    );
    if with_events {
        for sig in &t.signals {
            let ev = &plan.events[sig.event_id];
            let _ = writeln!(
                text,
                "event_signal_release({}, {})",
                ev.name,
                mojo::event_linear_idx(ev, sig)
            );
        }
    }
    text
}

fn consumer_body(t: &TaskSpec, ports: &[Port]) -> String {
    let id = t.index;
    let stream: Vec<&Port> = ports.iter().filter(|p| p.cycles()).collect();
    let sides: Vec<&Port> = ports.iter().filter(|p| p.kind == PortKind::Side).collect();
    let out = ports.last().expect("`out` is the last port");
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
         \x20       var value = k{id}_epilogue[1]({})\n\
         \x20       smem_out[at[0], at[1]] = rebind[smem_out.ElementType](value.cast[K{id}_OUT_DTYPE]())\n\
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

fn emit_baseline_kernel(
    out: &mut String,
    plan: &MegakernelPlan,
    t: &TaskSpec,
    _cfg: &HopperConfig,
) {
    let id = t.index;

    let _ = writeln!(
        out,
        "# ======================================================================="
    );
    let _ = writeln!(
        out,
        "# Baseline Separate Kernel for @{name} (k{id}, no cross-SM events)",
        name = t.name
    );
    let _ = writeln!(
        out,
        "# ======================================================================="
    );
    emit_kernel_attributes(out, std::slice::from_ref(t));
    let _ = writeln!(out, "def {}_baseline_k{id}(", plan.graph_name);
    emit_descriptor_params(out, t);
    for sym in &plan.sym_dims {
        let _ = writeln!(out, "    {}_arg: Int64,", mojo::sym(sym));
    }
    let _ = writeln!(out, "):");
    for sym in &plan.sym_dims {
        let sym = mojo::sym(sym);
        let _ = writeln!(out, "    var {sym} = Int({sym}_arg)");
    }
    let _ = writeln!(out, "    var tid = Int(thread_idx.x)");
    let _ = writeln!(out, "    var wid = Int(warp_id())");
    let _ = writeln!(out, "    var wg_id = wid >> 2");
    let _ = writeln!(out, "    var sm_id = Int(block_idx.x)");
    let _ = writeln!(out, "    var num_sms = Int(grid_dim.x)");
    let _ = writeln!(
        out,
        "    var pages = external_memory[UInt8, address_space=AddressSpace.shared, alignment=128]()"
    );
    let _ = writeln!(
        out,
        "    var mbars = smem_array[MAX_MBARS, SharedMemBarrier, address_space=AddressSpace.shared]()"
    );
    let _ = writeln!(out, "    if wg_id == 0:");
    let _ = writeln!(out, "        warpgroup_reg_dealloc[SERVICE_REGS]()");
    let _ = writeln!(out, "    else:");
    let _ = writeln!(out, "        warpgroup_reg_alloc[CONSUMER_REGS]()");
    let _ = writeln!(out);

    emit_task_family_loop(out, plan, t, /*with_events=*/ false, "    ");
}

// =======================================================================
// Section 5: Host Launchers (Symbolic B, TMA Setup, Event Buffers)
// =======================================================================

fn emit_host_launchers(out: &mut String, plan: &MegakernelPlan, cfg: &HopperConfig) {
    let _ = writeln!(
        out,
        "# ======================================================================="
    );
    let _ = writeln!(out, "# Host Launchers (Megakernel + Baseline)");
    let _ = writeln!(
        out,
        "# ======================================================================="
    );

    emit_single_launcher(out, plan, /*is_baseline=*/ false);
    if cfg.emit_baseline {
        emit_single_launcher(out, plan, /*is_baseline=*/ true);
    }
}

fn emit_single_launcher(out: &mut String, plan: &MegakernelPlan, is_baseline: bool) {
    let fn_name = if is_baseline {
        format!("run_{}_baseline", plan.graph_name)
    } else {
        format!("run_{}_megakernel", plan.graph_name)
    };

    let _ = writeln!(out, "def {fn_name}(");
    let _ = writeln!(out, "    ctx: DeviceContext,");
    for buf in &plan.external_bufs {
        let dt = mojo::dtype(buf.dtype);
        let _ = writeln!(out, "    {}: DeviceBuffer[{dt}],", buf.name);
    }
    for sym in &plan.sym_dims {
        let _ = writeln!(out, "    {}: Int,", mojo::sym(sym));
    }
    let _ = writeln!(out, ") raises:");

    // Reject wrong sizes before anything reads or writes out of bounds.
    for buf in &plan.external_bufs {
        emit_buffer_check(out, buf, &format!("len({})", buf.name));
    }
    for buf in &plan.alloc_bufs {
        emit_buffer_check(out, buf, &mojo::num_elems(buf));
    }

    // Tasks are striped over CTAs and waiters spin, so every CTA must be resident at once.
    let _ = writeln!(
        out,
        "    var num_ctas = min(NUM_SMS, ctx.device().get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT))"
    );

    // Allocate Stage-1 intermediate HBM buffers (`mkt.alloca`).
    for buf in &plan.alloc_bufs {
        let dt = mojo::dtype(buf.dtype);
        let elems = mojo::num_elems(buf);
        let _ = writeln!(
            out,
            "    var {} = ctx.enqueue_create_buffer[{dt}]({elems})",
            buf.name
        );
    }

    // Allocate and zero-initialize cross-SM Event counter arrays (`mkt.events`).
    if !is_baseline {
        for ev in &plan.events {
            let count = ev
                .bounds
                .iter()
                .map(mojo::bound)
                .collect::<Vec<_>>()
                .join(" * ");
            let _ = writeln!(
                out,
                "    var {}_buf = ctx.enqueue_create_buffer[DType.uint32]({count})",
                ev.name
            );
            let _ = writeln!(out, "    {}_buf.enqueue_fill(UInt32(0))", ev.name);
        }
    }

    // Wrap every external and allocated buffer in a TileTensor for TMA descriptor creation.
    for buf in plan.external_bufs.iter().chain(&plan.alloc_bufs) {
        let layout_expr = mojo::buf_layout(buf);
        let _ = writeln!(
            out,
            "    var {}_t = TileTensor({}, {layout_expr})",
            buf.name, buf.name
        );
    }

    // Build per-task TMA descriptors.
    for t in &plan.tasks {
        let id = t.index;
        for p in ports(t) {
            let l = &p.label;
            let buf = buf_var_name(plan, p.transfer.buf);
            let _ = match p.kind {
                PortKind::Lhs => writeln!(
                    out,
                    "    var tma_k{id}_{l} = create_tensor_tile[Coord(Idx[K{id}_BM], Idx[K{id}_BK]), k_major_tma=True, swizzle_mode=TensorMapSwizzle.SWIZZLE_128B](ctx, {buf}_t)"
                ),
                PortKind::Rhs => writeln!(
                    out,
                    "    var tma_k{id}_{l} = create_tensor_tile[Coord(Idx[K{id}_BN], Idx[K{id}_BK]), k_major_tma=False, swizzle_mode=TensorMapSwizzle.SWIZZLE_128B, __desc_shape=Coord(Idx[K{id}_BK], Idx[{panel}])](ctx, {buf}_t)",
                    panel = panel_elems(p.channel.dtype),
                ),
                PortKind::Side | PortKind::Out => writeln!(
                    out,
                    "    var tma_k{id}_{l} = create_tensor_tile[Coord(Idx[K{id}_BM], Idx[K{id}_BN]), k_major_tma=True, swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE](ctx, {buf}_t)"
                ),
            };
        }
    }

    if is_baseline {
        for t in &plan.tasks {
            let id = t.index;
            let _ = write!(
                out,
                "    ctx.enqueue_function[{}_baseline_k{id}]({}",
                plan.graph_name,
                descriptor_args(t)
            );
            for sym in &plan.sym_dims {
                let _ = write!(out, ", Int64({})", mojo::sym(sym));
            }
            let _ = writeln!(
                out,
                ", grid_dim=num_ctas, block_dim=THREADS_PER_CTA, shared_mem_bytes=SMEM_BYTES)"
            );
        }
    } else {
        let _ = write!(
            out,
            "    ctx.enqueue_function[{}_megakernel](",
            plan.graph_name
        );
        let mut first = true;
        for t in &plan.tasks {
            if !first {
                let _ = write!(out, ", ");
            }
            first = false;
            out.push_str(&descriptor_args(t));
        }
        for ev in &plan.events {
            if !first {
                let _ = write!(out, ", ");
            }
            first = false;
            let _ = write!(out, "{}_buf.unsafe_ptr()", ev.name);
        }
        for sym in &plan.sym_dims {
            if !first {
                let _ = write!(out, ", ");
            }
            first = false;
            let _ = write!(out, "Int64({})", mojo::sym(sym));
        }
        let _ = writeln!(
            out,
            ", grid_dim=num_ctas, block_dim=THREADS_PER_CTA, shared_mem_bytes=SMEM_BYTES)"
        );
    }

    // Descriptors hold raw addresses, which do not keep a buffer alive: Mojo would otherwise
    // destroy it right after the descriptor is built, before the launch is enqueued.
    for buf in &plan.alloc_bufs {
        let _ = writeln!(out, "    _ = {}^", buf.name);
    }
    if !is_baseline {
        for ev in &plan.events {
            let _ = writeln!(out, "    _ = {}_buf^", ev.name);
        }
    }
    let _ = writeln!(out);
}

fn emit_buffer_check(out: &mut String, buf: &BufSpec, len: &str) {
    let _ = writeln!(
        out,
        "    check_buffer(\"{}\", {len}, {}, {}, {})",
        buf.name,
        mojo::dim(&buf.shape[0]),
        mojo::dim(&buf.shape[1]),
        buf.dtype.size_bytes()
    );
}

// =======================================================================
// Section 6: Verification & Benchmark Harness (`main`)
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
    for (i, t) in plan.tasks.iter().enumerate().rev() {
        let set = needed
            .get(&t.store_out.buf)
            .copied()
            .unwrap_or(RowSet::Sampled);
        rows[i] = set;
        // The left operand and side inputs are read row by row, right operands whole.
        for buf in [&t.a].into_iter().chain(&t.side).map(|i| i.load.buf) {
            let rows = needed.entry(buf).or_insert(set);
            *rows = (*rows).max(set);
        }
        for b in &t.b {
            needed.insert(b.load.buf, RowSet::All);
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
            "# `out_{result}` of `run_{}` is `{}` of `run_{}_megakernel`.",
            step.init.name, plan.external_bufs[buf].name, plan.graph_name
        );
    }
    let _ = writeln!(out, "\n{}", step.init.source);
}

fn emit_harness(
    out: &mut String,
    plan: &MegakernelPlan,
    init: Option<&InitStep>,
    cfg: &HopperConfig,
) {
    emit_rule(
        out,
        "Verification & Benchmark Harness (sm_90a PTX Audit + H100 Execution)",
    );
    emit_reference_fns(out, plan);
    emit_verify_fn(out, plan, init, cfg);
    emit_benchmark_fn(out, plan, init, cfg);
    emit_main(out, plan, cfg);
}

fn is_output(plan: &MegakernelPlan, buf: &BufSpec) -> bool {
    plan.tasks
        .iter()
        .any(|t| t.store_out.buf == BufRef::External(buf.id))
}

/// Emits `def <name>(ctx, <symbols>) raises:` and the test buffers it works on.
fn emit_harness_fn_head(
    out: &mut String,
    plan: &MegakernelPlan,
    init: Option<&InitStep>,
    cfg: &HopperConfig,
    name: &str,
) {
    let is_derived = |id: usize| init.is_some_and(|s| s.fills.iter().any(|&(_, buf)| buf == id));
    let _ = write!(out, "def {name}(ctx: DeviceContext");
    for sym in &plan.sym_dims {
        let _ = write!(out, ", {}: Int", mojo::sym(sym));
    }
    let _ = writeln!(out, ") raises:");
    for buf in &plan.external_bufs {
        let dt = mojo::dtype(buf.dtype);
        let elems = mojo::num_elems(buf);
        let mut names = vec![buf.name.clone()];
        if is_output(plan, buf) && cfg.emit_baseline {
            names.push(format!("base_{}", buf.name));
        }
        for n in names {
            let _ = writeln!(
                out,
                "    var {n} = ctx.enqueue_create_buffer[{dt}]({elems})"
            );
            if is_output(plan, buf) {
                let _ = writeln!(out, "    {n}.enqueue_fill(0.0)");
            } else if !is_derived(buf.id) {
                let _ = writeln!(out, "    fill_random({n})");
            }
        }
    }
    // Derived weights come from random model weights, as they would in deployment.
    let Some(step) = init else { return };
    let mut args: Vec<String> = Vec::new();
    for p in &step.init.params {
        let _ = writeln!(
            out,
            "    var {0} = ctx.enqueue_create_buffer[{1}]({2})\n    fill_random({0})",
            p.name,
            mojo::dtype(p.dtype),
            mojo::num_elems(p)
        );
        args.push(p.name.clone());
    }
    for result in 0..step.init.results.len() {
        let &(_, buf) = step
            .fills
            .iter()
            .find(|&&(r, _)| r == result)
            .expect("every init result feeds the megakernel");
        args.push(plan.external_bufs[buf].name.clone());
    }
    args.extend(step.init.sym_dims.iter().map(mojo::sym));
    let _ = writeln!(out, "    run_{}({})", step.init.name, args.join(", "));
}

/// `run_<graph>_<which>(...)` on the harness buffers.
fn launch_call(plan: &MegakernelPlan, is_baseline: bool) -> String {
    let mut args = vec!["ctx".to_string()];
    for buf in &plan.external_bufs {
        if is_baseline && is_output(plan, buf) {
            args.push(format!("base_{}", buf.name));
        } else {
            args.push(buf.name.clone());
        }
    }
    args.extend(plan.sym_dims.iter().map(mojo::sym));
    format!(
        "run_{}_{}({})",
        plan.graph_name,
        if is_baseline {
            "baseline"
        } else {
            "megakernel"
        },
        args.join(", ")
    )
}

fn samples(rows: RowSet, num_rows: &str) -> &str {
    match rows {
        RowSet::Sampled => "NUM_REFERENCE_ROWS",
        RowSet::All => num_rows,
    }
}

/// Emits `reference_<graph>`, which computes the graph's outputs on the host with plain
/// loops, one Task family at a time.
fn emit_reference_fns(out: &mut String, plan: &MegakernelPlan) {
    for t in &plan.tasks {
        let id = t.index;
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
             \x20   \"\"\"The listed rows of @{name}'s result; the others stay zero.\"\"\"\n\
             \x20   var out = List[Float32](length=num_rows * n, fill=0.0)\n\
             \x20   for r in rows:",
            name = t.name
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
        let convention = if is_output(plan, buf) { "mut " } else { "" };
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
    for (t, rows) in plan.tasks.iter().zip(reference_rows(plan)) {
        let id = t.index;
        let result = buf_var_name(plan, t.store_out.buf);
        let num_rows = mojo::dim(&buf_spec(plan, t.store_out.buf).shape[0]);
        let n = mojo::dim(&buf_spec(plan, t.store_out.buf).shape[1]);
        let k = mojo::dim(&buf_spec(plan, t.a.load.buf).shape[1]);
        let args: String = t
            .inputs()
            .map(|i| format!("{}, ", buf_var_name(plan, i.load.buf)))
            .collect();
        let declare = match t.store_out.buf {
            BufRef::External(_) => "",
            BufRef::Alloc(_) => "var ",
        };
        let _ = writeln!(
            out,
            "    {declare}{result} = reference_k{id}({args}{k}, {n}, sample_rows({num_rows}, {}), {num_rows})",
            samples(rows, &num_rows)
        );
    }
    let _ = writeln!(out, "\n");
}

fn emit_verify_fn(
    out: &mut String,
    plan: &MegakernelPlan,
    init: Option<&InitStep>,
    cfg: &HopperConfig,
) {
    let name = &plan.graph_name;
    emit_harness_fn_head(out, plan, init, cfg, &format!("verify_{name}"));
    let _ = writeln!(out, "    {}", launch_call(plan, false));
    if cfg.emit_baseline {
        let _ = writeln!(out, "    {}", launch_call(plan, true));
    }
    let _ = writeln!(out, "    ctx.synchronize()\n");
    let mut args = Vec::new();
    for buf in &plan.external_bufs {
        let source = if is_output(plan, buf) {
            "List[Float32]()".to_string()
        } else {
            format!("read_as_f32({})", buf.name)
        };
        let _ = writeln!(out, "    var host_{} = {source}", buf.name);
        args.push(format!("host_{}", buf.name));
    }
    args.extend(plan.sym_dims.iter().map(mojo::sym));
    let _ = writeln!(out, "    reference_{name}({})", args.join(", "));
    let rows = reference_rows(plan);
    for t in &plan.tasks {
        let BufRef::External(i) = t.store_out.buf else {
            continue;
        };
        let buf = &plan.external_bufs[i];
        let b = &buf.name;
        let (m, n) = (mojo::dim(&buf.shape[0]), mojo::dim(&buf.shape[1]));
        // About ten units in the last place of the stored dtype.
        let tol = if buf.dtype == DType::BF16 {
            "4e-2"
        } else {
            "1e-2"
        };
        let _ = writeln!(out, "    var got_{b} = read_as_f32({b})");
        let _ = writeln!(
            out,
            "    assert_rows_close(\"megakernel vs CPU reference, {b}\", got_{b}, host_{b}, {n}, sample_rows({m}, {rows}), {tol})",
            rows = samples(rows[t.index], &m)
        );
        if cfg.emit_baseline {
            let _ = writeln!(
                out,
                "    assert_rows_close(\"megakernel vs separate kernels, {b}\", got_{b}, read_as_f32(base_{b}), {n}, sample_rows({m}, {m}), {tol})"
            );
        }
    }
    let _ = writeln!(out);
}

fn emit_benchmark_fn(
    out: &mut String,
    plan: &MegakernelPlan,
    init: Option<&InitStep>,
    cfg: &HopperConfig,
) {
    emit_harness_fn_head(
        out,
        plan,
        init,
        cfg,
        &format!("benchmark_{}", plan.graph_name),
    );
    let mut variants = vec![("mk", false)];
    if cfg.emit_baseline {
        variants.push(("base", true));
    }
    for (var, is_baseline) in variants {
        let call = launch_call(plan, is_baseline);
        let _ = writeln!(out, "    for _ in range(5):");
        let _ = writeln!(out, "        {call}");
        let _ = writeln!(out, "    ctx.synchronize()");
        let _ = writeln!(out, "    var {var}_t0 = perf_counter_ns()");
        let _ = writeln!(out, "    for _ in range(20):");
        let _ = writeln!(out, "        {call}");
        let _ = writeln!(out, "    ctx.synchronize()");
        let _ = writeln!(
            out,
            "    var {var}_ms = Float64(perf_counter_ns() - {var}_t0) / 20.0e6"
        );
    }
    let _ = writeln!(out, "    print(\"Megakernel (ms):\", mk_ms)");
    if cfg.emit_baseline {
        let _ = writeln!(
            out,
            "    # Same tile code launched as separate kernels: measures fusion, not GEMM quality."
        );
        let _ = writeln!(
            out,
            "    print(\"Separate kernels (ms):\", base_ms, \"| Speedup:\", base_ms / mk_ms)"
        );
    }
    let _ = writeln!(out);
}

fn emit_main(out: &mut String, plan: &MegakernelPlan, cfg: &HopperConfig) {
    let name = &plan.graph_name;
    let _ = writeln!(out, "def main() raises:");
    let _ = writeln!(
        out,
        "    # 1. Cross-compile to NVIDIA Hopper (sm_90a) PTX on any host (incl. macOS)."
    );
    let expect_ev = if plan.events.is_empty() {
        "False"
    } else {
        "True"
    };
    let mut kernels = vec![(format!("{name}_megakernel"), expect_ev)];
    if cfg.emit_baseline {
        for t in &plan.tasks {
            kernels.push((format!("{name}_baseline_k{}", t.index), "False"));
        }
    }
    for (i, (kernel, expect_events)) in kernels.iter().enumerate() {
        let _ = writeln!(
            out,
            "    var ptx_{i} = compile_info[{kernel}, target=get_gpu_target[\"sm_90\"]()]()"
        );
        let _ = writeln!(
            out,
            "    audit_ptx(\"{kernel}\", ptx_{i}.asm, expect_events={expect_events})"
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "    # 2. On NVIDIA Hopper hardware, check the results, then time them."
    );
    let _ = writeln!(
        out,
        "    comptime if has_accelerator() and not CompilationTarget.is_macos():"
    );
    let _ = writeln!(out, "        var ctx = DeviceContext()");
    let _ = writeln!(out, "        if ctx.api() == \"cuda\":");
    let size = cfg.harness_sym_size;
    let call_with = |size: i64| {
        let mut args = vec!["ctx".to_string()];
        args.extend(plan.sym_dims.iter().map(|_| size.to_string()));
        args.join(", ")
    };
    let _ = writeln!(out, "            verify_{name}({})", call_with(size));
    // A second size leaves partial tiles. Subtracting 24 keeps every row pitch 16B-aligned.
    if !plan.sym_dims.is_empty() && size > 24 && size % 8 == 0 {
        let _ = writeln!(out, "            verify_{name}({})", call_with(size - 24));
    }
    let _ = writeln!(
        out,
        "            print(\"Correctness checks passed for @{name}.\")"
    );
    let _ = writeln!(out, "            benchmark_{name}({})", call_with(size));
    let _ = writeln!(out, "        else:");
    let _ = writeln!(
        out,
        "            print(\"Non-CUDA GPU host; only the sm_90a PTX audit ran for @{name}.\")"
    );
    let _ = writeln!(out, "    else:");
    let _ = writeln!(
        out,
        "        print(\"Non-NVIDIA host; only the sm_90a PTX audit ran for @{name}.\")"
    );
}
