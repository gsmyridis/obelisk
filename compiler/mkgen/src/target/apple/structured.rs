//! The ops that `obelisk/metal/runtime` implements as a whole: attention, gather, argmax and top-k.
//! What is emitted for them is a struct of constants and a kernel that passes it on.

use common::{AttentionConfig, DType, Dim, OptionalInputs, TypeExt, rows_per_sequence};
use dialect_mkg::{
    ops::{ArgmaxOp, DecodeAttentionOp, GatedDeltaOp, GatedDeltaSizes, GatherOp, TopKSoftmaxOp},
    types::TensorType,
};
use pliron::{
    context::{Context, Ptr},
    operation::Operation,
    value::Value,
};

use super::{
    entry::{Kernel, NAME, SHARED},
    groups::{Grouping, SortedPairs},
    msl,
    plan::{Arg, BufferId, Work},
    schedule::{self, AttentionSchedule},
};
use crate::{
    CodegenErr,
    source::{SourceWriter, emit},
};

/// Elements of a row that one SIMD group searches for the largest: 8 vectors of 4 in each lane.
/// Never tuned. A step has a single argmax, which takes about 0.1% of it.
const ARGMAX_BLOCK: i64 = 1024;

/// Elements of a row that one SIMD group copies at once: a vector of 4 in each lane.
const GATHER_BLOCK: i64 = 128;

/// Columns of queries, keys and values that one SIMD group mixes: a vector of 4 in each lane.
const DELTA_BLOCK: i64 = 128;

/// A kernel launch before it has a name, and a place among the others.
pub struct Launch {
    pub kind: &'static str,
    pub kernel: Kernel,
    pub args: Vec<Arg>,
    pub work: Work,
}

/// A tensor that an op reads or writes.
#[derive(Clone)]
struct Tensor {
    buffer: BufferId,
    dtype: DType,
    shape: Vec<Dim>,
}

/// A buffer that a function of the runtime takes: its type and name, and what is passed.
struct Param {
    text: String,
    name: &'static str,
    arg: Arg,
}

impl Tensor {
    fn param(&self, space: &str, name: &'static str, writes: bool) -> Result<Param, CodegenErr> {
        Ok(Param {
            text: format!("{space} {}* {name}", msl::dtype(self.dtype)?),
            name,
            arg: Arg {
                buffer: self.buffer,
                writes,
            },
        })
    }

    fn read(&self, name: &'static str) -> Result<Param, CodegenErr> {
        self.param("device const", name, false)
    }

    /// For what a later dispatch of the same run reads.
    fn write(&self, name: &'static str) -> Result<Param, CodegenErr> {
        self.param("FOR_ALL_CORES", name, true)
    }

    /// For what only the task that writes it reads in this run.
    fn update(&self, name: &'static str) -> Result<Param, CodegenErr> {
        self.param("device", name, true)
    }
}

/// Emits `op`, or returns `None` if it is another op. `scratch` makes a buffer for elements between
/// two launches.
pub fn emit_op(
    ctx: &Context,
    op: Ptr<Operation>,
    buffer: impl Fn(Value) -> BufferId,
    mut scratch: impl FnMut(DType, Vec<Dim>) -> BufferId,
) -> Result<Option<Vec<Launch>>, CodegenErr> {
    let scratch = |dtype, shape: Vec<Dim>| Tensor {
        buffer: scratch(dtype, shape.clone()),
        dtype,
        shape,
    };
    let tensor = |value: Value| {
        let ty = TensorType::of_value(ctx, value)
            .map_err(|_| CodegenErr::unsupported("an operand that is not a tensor"))?;
        Ok(Tensor {
            buffer: buffer(value),
            dtype: ty.dtype(),
            shape: ty.shape().to_vec(),
        })
    };
    let read = || -> Result<(Vec<Tensor>, Vec<Tensor>), CodegenErr> {
        let op = op.deref(ctx);
        let operands = op.operands().map(tensor).collect::<Result<_, _>>()?;
        let results = op.results().map(tensor).collect::<Result<_, _>>()?;
        Ok((operands, results))
    };
    if let Some(attention) = Operation::get_op::<DecodeAttentionOp>(op, ctx) {
        let (inputs, results) = read()?;
        emit_attention(attention.config(ctx), &inputs, &results[0], scratch).map(Some)
    } else if let Some(delta) = Operation::get_op::<GatedDeltaOp>(op, ctx) {
        let (inputs, results) = read()?;
        let sizes = delta.sizes(ctx).expect("the graph is verified");
        emit_gated_delta(sizes, delta.eps(ctx), &inputs, &results[0], scratch).map(Some)
    } else if Operation::is_op::<GatherOp>(op, ctx) {
        let (inputs, results) = read()?;
        emit_gather(&inputs[0], &inputs[1], &results[0]).map(Some)
    } else if Operation::is_op::<ArgmaxOp>(op, ctx) {
        let (inputs, results) = read()?;
        emit_argmax(&inputs[0], &results[0], scratch).map(Some)
    } else if Operation::is_op::<TopKSoftmaxOp>(op, ctx) {
        let (inputs, results) = read()?;
        emit_top_k(&inputs[0], &results).map(Some)
    } else {
        Ok(None)
    }
}

/// The constants of a kernel, which a function of the runtime takes as a type.
#[derive(Default)]
struct Constants {
    /// The type of the elements, if the function does not take it from its arguments.
    element: Option<DType>,
    fields: Vec<(&'static str, String)>,
}

impl Constants {
    fn emit(&self) -> Result<String, CodegenErr> {
        let element = self.element.map(msl::dtype).transpose()?;
        let mut w = SourceWriter::new();
        w.block(&format!("struct {NAME}_config {{"), |w| {
            if let Some(element) = element {
                emit!(w, "using Element = {element};");
            }
            for (name, value) in &self.fields {
                let ty = if value.ends_with('f') {
                    "float"
                } else {
                    "uint"
                };
                emit!(w, "static constant constexpr {ty} {name} = {value};");
            }
        });
        w.append("};");
        w.blank();
        Ok(w.finish())
    }
}

/// A launch of `function`, which takes `params` in this order, a null pointer for each `None`, and then
/// its threadgroup memory if it has any.
fn call(
    kind: &'static str,
    function: &str,
    constants: &Constants,
    params: Vec<Option<Param>>,
    work: Work,
) -> Result<Launch, CodegenErr> {
    let names = params.iter().map(|param| param.as_ref().map(|p| p.name));
    let mut names: Vec<String> = names.map(|name| name.unwrap_or("nullptr").into()).collect();
    if work.threadgroup_bytes > 0 {
        names.push(SHARED.into());
    }
    let (params, args) = params
        .into_iter()
        .flatten()
        .map(|p| (p.text, p.arg))
        .unzip();
    Ok(Launch {
        kind,
        kernel: Kernel {
            functions: constants.emit()?,
            params,
            function: format!("{function}<{NAME}_config>"),
            args: names,
        },
        args,
        work,
    })
}

fn uint(value: i64) -> String {
    format!("{value}u")
}

fn float(value: f64) -> String {
    format!("{:e}f", value as f32)
}

fn count(size: i64) -> (Dim, i64) {
    (Dim::Static(size), 1)
}

fn emit_attention(
    config: AttentionConfig,
    inputs: &[Tensor],
    out: &Tensor,
    mut scratch: impl FnMut(DType, Vec<Dim>) -> Tensor,
) -> Result<Vec<Launch>, CodegenErr> {
    let (required, optional) = inputs.split_at(config.num_inputs());
    let [qkv, k_cache, v_cache, tables @ .., pos] = required else {
        return Err(CodegenErr::unsupported("attention misses an input"));
    };
    let optional: Vec<&Tensor> = optional.iter().collect();
    let OptionalInputs { qk_norm, sinks } = OptionalInputs::of(&optional)
        .ok_or_else(|| CodegenErr::unsupported("attention has too many inputs"))?;
    // A lane holds 2, 4 or 8 elements of each head.
    if !matches!(config.head_dim, 64 | 128 | 256) {
        return Err(CodegenErr::unsupported(format!(
            "attention with {} elements per head on an Apple GPU, which has kernels for 64, 128 and 256",
            config.head_dim
        )));
    }
    let batch = &qkv.shape[0];
    let max_tokens = &k_cache.shape[k_cache.shape.len() - 2];
    let tokens = tokens_per_sequence(batch, k_cache, 2);
    let AttentionSchedule {
        queries,
        parts,
        simdgroups,
    } = schedule::schedule_attention(config, batch, max_tokens);
    let constants = Constants {
        element: Some(qkv.dtype),
        fields: vec![
            ("ROWS", msl::dim(batch)),
            ("TOKENS", msl::dim(&tokens)),
            ("HEADS", uint(config.num_heads)),
            ("KV_HEADS", uint(config.num_kv_heads)),
            ("HEAD_DIM", uint(config.head_dim)),
            ("MAX_TOKENS", msl::dim(max_tokens)),
            ("WINDOW", uint(config.sliding_window.unwrap_or(0))),
            ("QUERIES", uint(queries)),
            ("PARTS", uint(parts)),
            ("SCALE", float(config.scale)),
            ("EPS", float(config.rms_norm_eps)),
        ],
    };
    let gain = |name, of: fn((&Tensor, &Tensor)) -> Tensor| {
        qk_norm.map(|(q, k)| of((q, k)).read(name)).transpose()
    };
    let q_gain = gain("q_gain", |(q, _)| q.clone())?;
    let k_gain = gain("k_gain", |(_, k)| k.clone())?;
    let sinks = sinks.map(|sinks| sinks.read("sinks")).transpose()?;
    let table = |table: Option<&Tensor>, name| table.map(|t| t.read(name)).transpose();
    let positions = || {
        let (cos, sin) = (table(tables.first(), "cos")?, table(tables.last(), "sin")?);
        Ok::<_, CodegenErr>([cos, sin, Some(pos.read("pos")?)])
    };

    // Rows that are tokens of the same sequence share a cache. All their keys and values are written first, so
    // that attention then finds them there.
    if tokens != Dim::ONE {
        // A SIMD group attends from 8 rows to one cache.
        if tokens != *batch && !matches!(tokens, Dim::Static(tokens) if tokens % 8 == 0) {
            return Err(CodegenErr::unsupported(format!(
                "attention for several sequences with {tokens} tokens each, which is no multiple of 8"
            )));
        }
        let mut append = vec![
            Some(qkv.read("qkv")?),
            Some(k_cache.write("k_cache")?),
            Some(v_cache.write("v_cache")?),
        ];
        append.extend(positions()?);
        append.push(k_gain);
        let mut attend = vec![
            Some(qkv.read("qkv")?),
            Some(k_cache.read("k_cache")?),
            Some(v_cache.read("v_cache")?),
        ];
        attend.extend(positions()?);
        attend.extend([q_gain, sinks, Some(out.write("out")?)]);
        let tokens = vec![(batch.clone(), 1), count(config.num_kv_heads)];
        let tiles = vec![(batch.clone(), 8), count(config.num_heads)];
        // It holds 8 queries of a head.
        let bytes = (8 * config.head_dim * 4) as usize;
        return Ok(vec![
            call(
                "attention",
                "append_chunk",
                &constants,
                append,
                Work::per_core(tokens, schedule::APPEND_SIMDGROUPS),
            )?,
            call(
                "attention",
                "attend_chunk",
                &constants,
                attend,
                Work::per_task(tiles, 1).with_memory(bytes),
            )?,
        ]);
    }

    let partial = schedule::partial_floats(config);
    let mut params = vec![
        Some(qkv.read("qkv")?),
        Some(k_cache.update("k_cache")?),
        Some(v_cache.update("v_cache")?),
    ];
    params.extend(positions()?);
    params.extend([q_gain, k_gain, sinks]);
    let mut merge = None;
    if parts == 1 {
        params.extend([Some(out.write("out")?), None]);
    } else {
        let heads = Dim::Static(config.num_heads);
        let shape = vec![batch.clone(), heads, Dim::Static(parts * partial)];
        let partials = scratch(DType::F32, shape);
        params.extend([None, Some(partials.write("partials")?)]);
        merge = Some(call(
            "attention",
            "merge_attention",
            &constants,
            vec![Some(partials.read("partials")?), Some(out.write("out")?)],
            Work::per_core(vec![(batch.clone(), 1), count(config.num_heads)], 8),
        )?);
    }
    let tasks = vec![
        (batch.clone(), 1),
        (Dim::Static(config.num_heads), queries),
        count(parts),
    ];
    let bytes = (i64::from(simdgroups) * queries * partial * 4) as usize;
    let work = Work::per_core(tasks, simdgroups).with_memory(bytes);
    let mut launches = vec![call("attention", "attention", &constants, params, work)?];
    launches.extend(merge);
    Ok(launches)
}

/// How many of `rows` each sequence of `state` has, whose last `rank` dimensions are those of one sequence.
fn tokens_per_sequence(rows: &Dim, state: &Tensor, rank: usize) -> Dim {
    let sequences = &state.shape[..state.shape.len() - rank];
    rows_per_sequence(rows, sequences).expect("the graph is verified")
}

/// The recurrence of a Gated DeltaNet, in two kernels: what the state is updated with, and the state.
fn emit_gated_delta(
    sizes: GatedDeltaSizes,
    eps: f64,
    inputs: &[Tensor],
    out: &Tensor,
    mut scratch: impl FnMut(DType, Vec<Dim>) -> Tensor,
) -> Result<Vec<Launch>, CodegenErr> {
    let [
        projections,
        conv,
        history,
        state,
        decay_log,
        decay_bias,
        pos,
    ] = inputs
    else {
        return Err(CodegenErr::unsupported("a recurrence misses an input"));
    };
    let GatedDeltaSizes {
        num_heads,
        num_key_heads,
        key_dim,
        value_dim,
        kernel_size,
        num_updates,
    } = sizes;
    // A SIMD group mixes a block of columns, which are whole heads if they are normalized. Another one
    // updates 8 rows of the state, each in 4 lanes that have vectors of 4 elements.
    if !matches!(key_dim, 32 | 64 | 128)
        || value_dim % 8 != 0
        || sizes.keys_dim() % DELTA_BLOCK != 0
        || sizes.mixed_dim() % DELTA_BLOCK != 0
    {
        return Err(CodegenErr::unsupported(format!(
            "a recurrence with {num_key_heads} heads of {key_dim} elements and {num_heads} of {value_dim} on an Apple GPU"
        )));
    }
    let rows = &projections.shape[0];
    let tokens = tokens_per_sequence(rows, state, 3);
    let sequences = match &state.shape[..] {
        [sequences, _, _, _] => sequences.clone(),
        _ => Dim::ONE,
    };
    let constants = Constants {
        element: Some(projections.dtype),
        fields: vec![
            ("SEQUENCES", msl::dim(&sequences)),
            ("TOKENS", msl::dim(&tokens)),
            ("HEADS", uint(num_heads)),
            ("KEY_HEADS", uint(num_key_heads)),
            ("KEY_DIM", uint(key_dim)),
            ("VALUE_DIM", uint(value_dim)),
            ("UPDATES", uint(num_updates)),
            ("KERNEL", uint(kernel_size)),
            ("EPS", float(eps)),
        ],
    };
    let mixed = scratch(
        DType::F32,
        vec![rows.clone(), Dim::Static(sizes.mixed_dim())],
    );
    let launch = |function, params: Vec<Param>, tasks| {
        let work = Work::per_core(tasks, schedule::DELTA_SIMDGROUPS);
        let params = params.into_iter().map(Some).collect();
        call("gated_delta", function, &constants, params, work)
    };
    Ok(vec![
        launch(
            "mix_tokens",
            vec![
                projections.read("projections")?,
                conv.read("conv")?,
                pos.read("pos")?,
                history.write("history")?,
                mixed.write("mixed")?,
            ],
            vec![
                (sequences.clone(), 1),
                (Dim::Static(sizes.mixed_dim()), DELTA_BLOCK),
            ],
        )?,
        launch(
            "update_state",
            vec![
                projections.read("projections")?,
                mixed.read("mixed")?,
                decay_log.read("decay_log")?,
                decay_bias.read("decay_bias")?,
                pos.read("pos")?,
                state.write("state")?,
                out.write("out")?,
            ],
            vec![
                (sequences, 1),
                count(num_heads),
                (Dim::Static(value_dim), 8),
            ],
        )?,
    ])
}

fn emit_gather(table: &Tensor, indices: &Tensor, out: &Tensor) -> Result<Vec<Launch>, CodegenErr> {
    let [rows, cols] = &out.shape[..] else {
        return Err(CodegenErr::unsupported("a gather that is no matrix"));
    };
    let constants = Constants {
        element: None,
        fields: vec![("ROWS", msl::dim(rows)), ("COLS", msl::dim(cols))],
    };
    let params = vec![
        Some(table.read("table")?),
        Some(indices.read("indices")?),
        Some(out.write("out")?),
    ];
    let tasks = vec![(rows.clone(), 1), (cols.clone(), GATHER_BLOCK)];
    let work = Work::per_core(tasks, 1);
    Ok(vec![call("gather", "gather", &constants, params, work)?])
}

fn emit_argmax(
    logits: &Tensor,
    out: &Tensor,
    mut scratch: impl FnMut(DType, Vec<Dim>) -> Tensor,
) -> Result<Vec<Launch>, CodegenErr> {
    let [rows, Dim::Static(cols)] = &logits.shape[..] else {
        return Err(CodegenErr::unsupported("argmax over a symbolic dimension"));
    };
    let blocks = (*cols as u64).div_ceil(ARGMAX_BLOCK as u64) as i64;
    let constants = Constants {
        element: None,
        fields: vec![
            ("ROWS", msl::dim(rows)),
            ("COLS", uint(*cols)),
            ("BLOCK", uint(ARGMAX_BLOCK)),
            ("BLOCKS", uint(blocks)),
        ],
    };
    // The value and the column of the best element of a block, as the bits of 32-bit words.
    let shape = vec![rows.clone(), Dim::Static(blocks), Dim::Static(2)];
    let best = scratch(DType::UI32, shape);
    Ok(vec![
        call(
            "argmax",
            "argmax",
            &constants,
            vec![Some(logits.read("logits")?), Some(best.write("best")?)],
            Work::per_core(vec![(rows.clone(), 1), count(blocks)], 4),
        )?,
        call(
            "argmax",
            "merge_argmax",
            &constants,
            vec![Some(best.read("best")?), Some(out.write("out")?)],
            Work::per_core(vec![(rows.clone(), 1)], 4),
        )?,
    ])
}

fn emit_top_k(logits: &Tensor, results: &[Tensor]) -> Result<Vec<Launch>, CodegenErr> {
    let ([rows, Dim::Static(cols)], [probs, indices]) = (&logits.shape[..], results) else {
        return Err(CodegenErr::unsupported("top-k over a symbolic dimension"));
    };
    let Dim::Static(k) = probs.shape[1] else {
        return Err(CodegenErr::unsupported(
            "a symbolic number of elements to select",
        ));
    };
    let constants = Constants {
        element: None,
        fields: vec![
            ("ROWS", msl::dim(rows)),
            ("COLS", uint(*cols)),
            ("K", uint(k)),
        ],
    };
    let params = vec![
        Some(logits.read("logits")?),
        Some(probs.write("probs")?),
        Some(indices.write("indices")?),
    ];
    let work = Work::per_core(vec![(rows.clone(), 1)], 1);
    Ok(vec![call(
        "top_k",
        "top_k_softmax",
        &constants,
        params,
        work,
    )?])
}

/// Sorts the pairs of a row and a slot by the matrix that `chosen` has for them.
pub fn emit_sort_pairs(
    grouping: &Grouping,
    chosen: BufferId,
    pairs: SortedPairs,
) -> Result<Launch, CodegenErr> {
    let constants = Constants {
        element: None,
        fields: vec![
            ("ROWS", uint(grouping.num_rows)),
            ("SLOTS", uint(grouping.num_slots)),
            ("MATRICES", uint(grouping.num_matrices)),
            ("SIZE", uint(grouping.size())),
            ("GROUPS", uint(grouping.max_groups())),
        ],
    };
    let integers = |buffer| Tensor {
        buffer,
        dtype: DType::SI32,
        shape: Vec::new(),
    };
    let params = vec![
        Some(integers(chosen).read("chosen")?),
        Some(integers(pairs.rows).write("rows")?),
        Some(integers(pairs.slots).write("slots")?),
        Some(integers(pairs.matrices).write("matrices")?),
    ];
    // One core does it, because SIMD groups count in its threadgroup memory.
    let bytes = (3 * grouping.num_matrices * 4) as usize;
    let work = Work::per_core(vec![count(1)], 8).with_memory(bytes);
    call("sort_pairs", "sort_pairs", &constants, params, work)
}
