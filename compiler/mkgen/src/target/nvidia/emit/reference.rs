//! `reference_<graph>`, for tests: computes the graph's outputs on the host with plain loops,
//! one Task family at a time.
//!
//! It calls the same elementwise functions as the kernels, but shares none of the tiling,
//! streaming or synchronization, so a test that compares the two finds mistakes there.

use std::collections::HashMap;

use super::{
    Emission, access,
    attention::{max_tokens, sliding_window},
    bool_literal, elementwise,
};
use crate::{
    BufferAccess, mojo,
    plan::{
        BufferId, ElementwiseTask, GemmTask, MegakernelPlan, RhsFormat, TaskCoord, TaskFamily,
        TaskKind,
    },
    source::{SourceWriter, emit},
};

pub fn emit_reference(w: &mut SourceWriter, e: &Emission) {
    for family in e.families.distinct() {
        match &family.task.kind {
            TaskKind::Gemm(t) => emit_gemm_reference(w, e.plan, family.id, t),
            TaskKind::Elementwise(t) => emit_elementwise_reference(w, e.plan, family.id, t),
            _ => {}
        }
    }

    let plan = e.plan;
    let buffers = plan.external_buffers.iter().enumerate().map(|(i, buffer)| {
        let convention = match access(plan, BufferId::External(i)) {
            BufferAccess::Read => "",
            BufferAccess::Write | BufferAccess::ReadWrite => "mut ",
        };
        format!("{convention}{}: List[Float32], ", buffer.name)
    });
    let syms = plan.sym_dims.iter();
    let syms: Vec<String> = syms.map(|s| format!("{}: Int", mojo::sym(s))).collect();
    emit!(
        w,
        r#"
        def reference_{name}({buffers}{syms}):
            """CPU reference on sampled rows. It shares the elementwise functions with the kernels,
            but none of the tiling, streaming or synchronisation."""
        "#,
        name = plan.graph_name,
        buffers = buffers.collect::<String>(),
        syms = syms.join(", "),
    );
    w.indented(|w| {
        for (family, rows) in e.families.all.iter().zip(reference_rows(plan)) {
            for output in family.task.outputs() {
                let declare = match output {
                    BufferId::External(_) => "",
                    BufferId::Internal(_) => "var ",
                };
                let result = &plan.buffer(output).name;
                let call = reference_call(plan, family.task, family.id, rows, output);
                emit!(w, "{declare}{result} = {call}");
            }
        }
    });
    w.blank();
    w.blank();
}

/// Emits `reference_k<id>`, which computes a GEMM family from whole tensors.
fn emit_gemm_reference(w: &mut SourceWriter, plan: &MegakernelPlan, id: usize, t: &GemmTask) {
    let numbered = |name, count| (0..count).map(move |i| format!("{name}{i}: List[Float32], "));
    let tensors: String = std::iter::once("a: List[Float32], ".to_string())
        .chain(numbered("b", t.b.len()))
        .chain(numbered("s", t.side.len()))
        .chain(numbered(
            "f",
            t.lhs_map.as_ref().map_or(0, |map| map.factors.len()),
        ))
        .chain(numbered("i", t.index_reads.len()))
        .collect();
    emit!(
        w,
        r#"
        def reference_k{id}({tensors}k: Int, n: Int, rows: List[Int], num_rows: Int) -> List[Float32]:
            """The listed rows of the result; the others stay zero."""
            var out = List[Float32](length=num_rows * n, fill=0.0)
        "#
    );
    w.indented(|w| {
        w.block("for r in rows:", |w| {
            // In the order of `GemmTask::epilogue`'s inputs.
            let mut args = Vec::new();
            for (i, read) in t.index_reads.iter().enumerate() {
                let element = row_of(read.element, 1);
                emit!(w, "var index{i} = Int(i{i}[{element}])");
            }
            let a_row = row_of(t.a.load.offsets[0], t.bm);
            // The rows of the left operand that the products read, and which of them is this one.
            let (lhs, lhs_row) = match &t.lhs_map {
                None => ("a", a_row.as_str()),
                Some(map) => {
                    let factors: String =
                        (0..map.factors.len()).map(|i| format!(", f{i}[c]")).collect();
                    emit!(
                        w,
                        "var lhs = [k{id}_lhs_map[1](a[{a_row} * k + c]{factors}) for c in range(k)]"
                    );
                    ("lhs", "0")
                }
            };
            for (i, b) in t.b.iter().enumerate() {
                let first_row = b.load.matrix.map_or(String::new(), |matrix| {
                    format!(", index{} * {}", matrix.index_read, matrix.rows)
                });
                let multiply = match t.rhs {
                    RhsFormat::Plain => "reference_matmul_row",
                    RhsFormat::Mxfp4 => "reference_mxfp4_row",
                };
                emit!(
                    w,
                    "var product{i} = {multiply}({lhs}, b{i}, k, n, {lhs_row}{first_row})"
                );
                args.push(format!("product{i}[j]"));
            }
            for i in 0..t.row_sums.len() {
                emit!(
                    w,
                    r#"
                    var row_sum{i} = Float32(0.0)
                    for c in range(k):
                        row_sum{i} += k{id}_row_sum{i}[1](a[{a_row} * k + c])
                    "#
                );
                args.push(format!("row_sum{i}"));
            }
            args.extend(t.side.iter().enumerate().map(|(i, side)| {
                let row = match side.load.matrix {
                    Some(matrix) => format!("index{} * {}", matrix.index_read, matrix.rows),
                    None => row_of(side.load.offsets[0], t.bm),
                };
                if side.is_per_row() {
                    let [_, cols] = mojo::matrix_dims(plan.buffer(side.load.buffer));
                    let col = row_of(side.load.offsets[1], t.bm);
                    format!("s{i}[({row}) * {cols} + {col}]")
                } else {
                    format!("s{i}[({row}) * n + j]")
                }
            }));
            emit!(
                w,
                r#"
                for j in range(n):
                    out[r * n + j] = k{id}_epilogue[1]({args})
                "#,
                args = args.join(", "),
            );
        });
        emit!(w, "return out^");
    });
    w.blank();
    w.blank();
}

/// The row of a buffer that belongs to row `r` of the result, if the tile of a Task, which has
/// `tile_rows` rows, starts at `offset`.
fn row_of(offset: Option<(TaskCoord, i64)>, tile_rows: i64) -> String {
    match offset {
        None => "0".to_string(),
        Some((TaskCoord::RowQuotient(n), stride)) => format!("(r // {n}) * {stride}"),
        Some((TaskCoord::RowRemainder(n), stride)) => format!("(r % {n}) * {stride}"),
        // The tiles of both lie side by side, so the stride only says how large they are.
        Some((_, stride)) => {
            assert_eq!(
                stride, tile_rows,
                "the tile of an input has the rows of the result"
            );
            "r".to_string()
        }
    }
}

/// Emits `reference_k<id>`, which computes a family without a matrix product from whole tensors.
fn emit_elementwise_reference(
    w: &mut SourceWriter,
    plan: &MegakernelPlan,
    id: usize,
    t: &ElementwiseTask,
) {
    let count = t.summed.len() + t.inputs.len();
    let tensors: String = (0..count)
        .map(|i| format!("in{i}: List[Float32], "))
        .collect();
    emit!(
        w,
        r#"
        def reference_k{id}({tensors}n: Int, rows: List[Int], num_rows: Int{syms}) -> List[Float32]:
            """The listed rows of the result; the others stay zero."""
            var out = List[Float32](length=num_rows * n, fill=0.0)
            for gr in rows:
                for gc in range(n):
        "#,
        syms = mojo::sym_params(&plan.sym_dims),
    );
    w.indented(|w| {
        w.indented(|w| {
            w.indented(|w| {
                elementwise::emit_value(w, id, t, 1, |i, input| {
                    format!("in{i}[{}]", mojo::element(plan.buffer(input.buffer), input))
                });
                emit!(w, "out[gr * n + gc] = value");
            });
        });
        emit!(w, "return out^");
    });
    w.blank();
    w.blank();
}

/// The call that computes `rows` of `result`, an output of a family.
fn reference_call(
    plan: &MegakernelPlan,
    task: &TaskFamily,
    id: usize,
    rows: ReferenceRows,
    result: BufferId,
) -> String {
    let name = |id| plan.buffer(id).name.as_str();
    let size = |id, axis: usize| mojo::dim(&plan.buffer(id).shape[axis]);
    let [num_rows, cols] = mojo::matrix_dims(plan.buffer(result));
    let samples = match rows {
        ReferenceRows::Sampled => format!("sample_rows({num_rows}, NUM_REFERENCE_ROWS)"),
        ReferenceRows::All => format!("sample_rows({num_rows}, {num_rows})"),
    };
    match &task.kind {
        TaskKind::Gemm(t) => {
            let tiles = t.inputs().map(|i| i.load.buffer);
            let inputs = tiles.chain(t.index_reads.iter().map(|read| read.buffer));
            let inputs: String = inputs.map(|i| format!("{}, ", name(i))).collect();
            let [_, k] = mojo::matrix_dims(plan.buffer(t.a.load.buffer));
            format!("reference_k{id}({inputs}{k}, {cols}, {samples}, {num_rows})")
        }
        TaskKind::Elementwise(t) => {
            let inputs = t.summed.iter().chain(&t.inputs);
            let inputs: String = inputs.map(|i| format!("{}, ", name(i.buffer))).collect();
            format!(
                "reference_k{id}({inputs}{cols}, {samples}, {num_rows}{})",
                mojo::sym_args(&plan.sym_dims)
            )
        }
        TaskKind::TopKSoftmax(t) if result == t.indices => format!(
            "reference_top_k_indices({}, {num_rows}, {}, {cols})",
            name(t.logits),
            size(t.logits, 1)
        ),
        TaskKind::TopKSoftmax(t) => format!(
            "reference_top_k_probs({}, {num_rows}, {}, {cols})",
            name(t.logits),
            size(t.logits, 1)
        ),
        TaskKind::Gather(g) => format!(
            "reference_gather_rows({}, {}, {}, {})",
            name(g.table),
            name(g.indices),
            size(result, 0),
            size(result, 1)
        ),
        TaskKind::Attention(a) => {
            let inputs = {
                let i = &a.inputs;
                [i.qkv, i.k_cache, i.v_cache, i.cos, i.sin, i.pos].map(name)
            };
            let no_gain = "List[Float32]()";
            let (q_gain, k_gain) = a
                .inputs
                .qk_norm
                .map_or((no_gain, no_gain), |(q, k)| (name(q), name(k)));
            let sinks = a.inputs.sinks.map_or(no_gain, name);
            let config = a.config;
            format!(
                "reference_decode_attn[{dtype}]({inputs}, {q_gain}, {k_gain}, {has_qk_norm}, {sinks}, {num_rows}, {max_tokens}, {}, {}, {}, Float32({:e}), Float32({:e}), {sliding_window})",
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                config.scale,
                config.rms_norm_eps,
                dtype = mojo::dtype(plan.buffer(result).dtype),
                inputs = inputs.join(", "),
                has_qk_norm = bool_literal(a.inputs.qk_norm.is_some()),
                num_rows = size(result, 0),
                sliding_window = sliding_window(config),
                max_tokens = max_tokens(plan, a),
            )
        }
        TaskKind::Argmax(a) => format!(
            "reference_argmax_rows({}, {}, {})",
            name(a.logits),
            size(a.logits, 0),
            size(a.logits, 1)
        ),
    }
}

/// Rows of a result that the reference computes: only what a test compares or a later Task
/// needs, because plain loops over whole weights are slow.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ReferenceRows {
    /// Evenly spaced rows, including the first and last.
    Sampled,
    /// Every row, because a later product reads the buffer as its right operand.
    All,
}

/// Works backwards from the graph's outputs to the rows that each family's reference needs.
fn reference_rows(plan: &MegakernelPlan) -> Vec<ReferenceRows> {
    let mut needed: HashMap<BufferId, ReferenceRows> = HashMap::new();
    // Adds `rows` to what is needed of a buffer, and returns the total.
    let mut need = |buffer, rows: ReferenceRows| {
        let total = needed.entry(buffer).or_insert(rows);
        *total = rows.max(*total);
        *total
    };
    let mut per_family = Vec::with_capacity(plan.tasks.len());
    for task in plan.tasks.iter().rev() {
        let outputs = task.outputs().into_iter();
        let rows = outputs.map(|output| need(output, ReferenceRows::Sampled));
        let rows = rows.max().expect("every Task has an output");
        per_family.push(rows);
        match &task.kind {
            TaskKind::Gemm(t) => {
                for input in std::iter::once(&t.a).chain(&t.side) {
                    // Only a buffer with the rows of the result needs the same of them.
                    let has_same_rows =
                        matches!(input.load.offsets[0], Some((TaskCoord::GridRow, _)));
                    let rows = if has_same_rows {
                        rows
                    } else {
                        ReferenceRows::All
                    };
                    need(input.load.buffer, rows);
                }
                for read in &t.index_reads {
                    need(read.buffer, ReferenceRows::All);
                }
                let factors = t.lhs_map.iter().flat_map(|map| &map.factors);
                for b in t.b.iter().chain(factors) {
                    need(b.load.buffer, ReferenceRows::All);
                }
            }
            TaskKind::Elementwise(t) => {
                for input in t.summed.iter().chain(&t.inputs) {
                    need(input.buffer, ReferenceRows::All);
                }
            }
            TaskKind::TopKSoftmax(t) => {
                need(t.logits, ReferenceRows::All);
            }
            TaskKind::Gather(g) => {
                need(g.table, ReferenceRows::All);
                need(g.indices, ReferenceRows::All);
            }
            // The check compares the cache rows it writes for every batch row.
            TaskKind::Attention(a) => {
                need(a.inputs.qkv, ReferenceRows::All);
            }
            TaskKind::Argmax(a) => {
                need(a.logits, rows);
            }
        }
    }
    per_family.reverse();
    per_family
}
