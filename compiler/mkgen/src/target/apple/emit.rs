//! Writes a [`KernelMath`] as a Metal kernel, with the loops that its [`KernelSchedule`] says.
//!
//! The kernel of `y[d0, d1] = relu(sum over d2 of x[d0, d2] * w[d2, d1])` for one row, shortened:
//!
//! ```text
//! static void k0_tasks(device const bfloat* in0, device const bfloat* in1, device bfloat* out0, Place at) {
//!     for (uint task = at.first_task(); task < 512u; task += at.next_task()) {
//!         const uint d0 = 0u;
//!         const uint t1 = task;
//!         float sum0[4] = {};
//!         for (uint step = at.lane; step < 512u; step += LANES) {
//!             const float4 x0 = load4(in0 + d0 * 2048u, step);
//!             float4 x1[4];
//!             for (uint i1 = 0; i1 < 4; ++i1) { ... x1[i1] = load4(in1 + d1 * 2048u, step); }
//!             for (uint i1 = 0; i1 < 4; ++i1) sum0[i1] = add_products(sum0[i1], x0, x1[i1]);
//!         }
//!         ...
//!     }
//! }
//! ```
//!
//! A task computes a tile of the outputs, `d<n>` is the position along axis `n`, `t<n>` that of the
//! tile and `i<n>` the one inside it. Loops over a tile have a constant length, and Metal unrolls
//! them.

use common::{DType, Dim};
use dialect_mkf::{
    access::AccessEntry,
    axis::{AxisId, AxisSet},
};

use super::{
    entry::{Kernel, NAME, SHARED},
    kernel::{KernelMath, Term},
    msl::{self, braces},
    plan::{Layout, MetalBuffer},
    schedule::{KernelSchedule, LANES, Lanes},
};
use crate::{
    CodegenErr,
    elementwise::ElementwiseFn,
    source::{SourceWriter, emit},
};

pub mod matrix;

/// Elements that a block of 4-bit weights has, which a lane decodes together: those that 16 bytes
/// hold.
const BLOCK: i64 = 32;

/// Writes the functions of `math` and the kernel that calls them.
pub fn emit_kernel(
    math: &KernelMath,
    schedule: &KernelSchedule,
    buffers: &[MetalBuffer],
) -> Result<Kernel, CodegenErr> {
    let mut functions = SourceWriter::new();
    let mut body = SourceWriter::new();
    let mut emitter = Emitter {
        math,
        schedule,
        buffers,
        functions: &mut functions,
        streamed: Vec::new(),
        num_functions: 0,
    };
    match schedule.lanes {
        Lanes::Summed => emitter.emit_sums_by_lane(&mut body)?,
        Lanes::Tile { .. } => emitter.emit_sums_by_tile(&mut body)?,
        Lanes::Free => emitter.emit_outputs_by_lane(&mut body)?,
    }

    let mut params = Vec::new();
    for (i, operand) in math.operands.iter().enumerate() {
        params.push(format!(
            "device const {}* in{i}",
            msl::dtype(operand.dtype)?
        ));
    }
    for (i, store) in math.stores.iter().enumerate() {
        params.push(format!(
            "FOR_ALL_CORES {}* out{i}",
            msl::dtype(store.to.dtype)?
        ));
    }
    let mut args: Vec<String> = (0..math.operands.len()).map(|i| format!("in{i}")).collect();
    args.extend((0..math.stores.len()).map(|i| format!("out{i}")));
    let mut all = params.clone();
    if schedule.threadgroup_bytes > 0 {
        args.push(SHARED.into());
        all.push(format!("threadgroup float* {SHARED}"));
    }
    let mut w = functions;
    let function = format!("{NAME}_tasks");
    let header = format!("static void {function}({}, Place at)", all.join(", "));
    braces(&mut w, &header, |w| w.append(&body.finish()));
    w.blank();
    Ok(Kernel {
        functions: w.finish(),
        params,
        function,
        args,
    })
}

struct Emitter<'a> {
    math: &'a KernelMath,
    schedule: &'a KernelSchedule,
    buffers: &'a [MetalBuffer],
    functions: &'a mut SourceWriter,
    /// The functions of streamed operands that the current loop computes, each once. The products
    /// of a SwiGLU share the one of their left operand.
    streamed: Vec<ElementwiseFn>,
    num_functions: usize,
}

impl Emitter<'_> {
    // -------------------------------------------------------------------
    // Tasks
    // -------------------------------------------------------------------

    /// The loop over the tasks of a SIMD group, or of a threadgroup if several work on each. `body` sees
    /// `t<n>`, and `d<n>` of each axis of which a task has one position.
    fn emit_tasks(
        &self,
        w: &mut SourceWriter,
        body: impl FnOnce(&mut SourceWriter) -> Result<(), CodegenErr>,
    ) -> Result<(), CodegenErr> {
        let (first, step) = match self.schedule.lanes {
            Lanes::Tile {
                sharing: Some(_), ..
            } => ("at.threadgroup_index", "at.num_threadgroups"),
            _ => ("at.first_task()", "at.next_task()"),
        };
        let count = self.num_tasks();
        let header = format!("for (uint task = {first}; task < {count}; task += {step})");
        let mut result = Ok(());
        braces(w, &header, |w| {
            result = self.emit_task_place(w).and_then(|()| body(w));
        });
        result
    }

    /// The number of positions of each axis among the tasks.
    fn task_counts(&self) -> Vec<String> {
        let tiles = self.schedule.tiles.iter();
        tiles
            .map(|&(axis, tile)| msl::num_tiles(self.math.size(axis), tile))
            .collect()
    }

    fn num_tasks(&self) -> String {
        msl::product(self.task_counts())
    }

    /// Defines `t<n>` or `d<n>` for the current `task`.
    fn emit_task_place(&self, w: &mut SourceWriter) -> Result<(), CodegenErr> {
        let tiles = &self.schedule.tiles;
        let counts = self.task_counts();
        for (i, &(axis, tile)) in tiles.iter().enumerate() {
            let inner = msl::product(counts[i + 1..].iter().cloned());
            let id = axis.index();
            let place = match (&counts[i][..], i, &inner[..]) {
                ("1u", ..) => "0u".to_string(),
                (_, 0, "1u") => "task".to_string(),
                (_, 0, _) => format!("task / ({inner})"),
                (count, _, "1u") => format!("task % {count}"),
                (count, ..) => format!("task / ({inner}) % {count}"),
            };
            let name = if tile == 1 { "d" } else { "t" };
            emit!(w, "const uint {name}{id} = {place};");
        }
        Ok(())
    }

    /// The tile of `axis`, or 1 if it is not a free axis.
    fn tile(&self, axis: AxisId) -> i64 {
        let tiles = self.schedule.tiles.iter();
        tiles
            .copied()
            .find_map(|(a, tile)| (a == axis).then_some(tile))
            .unwrap_or(1)
    }

    /// The axes of `axes` of which a task has several positions, outermost first.
    fn tiled(&self, axes: AxisSet) -> impl Iterator<Item = (AxisId, i64)> {
        let tiles = self.schedule.tiles.iter().copied();
        tiles.filter(move |&(axis, tile)| tile > 1 && axes.contains(axis))
    }

    /// `[4][2]`: the size of an array with an element for each position in the tile along `axes`.
    fn extents(&self, axes: AxisSet) -> String {
        self.tiled(axes)
            .map(|(_, tile)| format!("[{tile}]"))
            .collect()
    }

    /// `[i0][i1]`: the element of such an array for the current position.
    fn place(&self, axes: AxisSet) -> String {
        self.tiled(axes)
            .map(|(axis, _)| format!("[i{}]", axis.index()))
            .collect()
    }

    /// Whether the last tile along `axis` may reach beyond the end.
    fn is_padded(&self, axis: AxisId) -> bool {
        match self.math.size(axis) {
            Dim::Static(size) => size % self.tile(axis) != 0,
            Dim::Symbolic(_) => true,
        }
    }

    /// Loops over the positions in the tile along `axes`. Beyond the end of an axis the last
    /// position repeats, so that nothing is read outside of a buffer.
    fn nest(&self, w: &mut SourceWriter, axes: AxisSet, body: &mut dyn FnMut(&mut SourceWriter)) {
        let axes: Vec<_> = self.tiled(axes).collect();
        self.nest_over(w, &axes, body);
    }

    fn nest_over(
        &self,
        w: &mut SourceWriter,
        axes: &[(AxisId, i64)],
        body: &mut dyn FnMut(&mut SourceWriter),
    ) {
        let Some((&(axis, tile), inner)) = axes.split_first() else {
            return body(w);
        };
        let id = axis.index();
        let header = format!("for (uint i{id} = 0; i{id} < {tile}; ++i{id})");
        braces(w, &header, |w| {
            if self.is_padded(axis) {
                let size = msl::dim(self.math.size(axis));
                emit!(
                    w,
                    "const uint d{id} = min(t{id} * {tile}u + i{id}, {size} - 1u);"
                );
            } else {
                emit!(w, "const uint d{id} = t{id} * {tile}u + i{id};");
            }
            self.nest_over(w, inner, body);
        });
    }

    // -------------------------------------------------------------------
    // The Lanes Share a Sum
    // -------------------------------------------------------------------

    fn emit_sums_by_lane(&mut self, w: &mut SourceWriter) -> Result<(), CodegenErr> {
        let math = self.math;
        let sums: Vec<usize> = (0..math.sums.len()).collect();
        let mut tasks = SourceWriter::new();
        for &s in &sums {
            let extents = self.extents(math.sums[s].axes);
            emit!(tasks, "float sum{s}{extents};");
        }
        self.emit_stream(&mut tasks, &sums)?;
        self.emit_stores(&mut tasks)?;
        let tasks = tasks.finish();
        self.emit_tasks(w, |w| {
            w.append(&tasks);
            Ok(())
        })
    }

    /// Goes along the summed axis once and computes `sums`.
    fn emit_stream(&mut self, w: &mut SourceWriter, sums: &[usize]) -> Result<(), CodegenErr> {
        let math = self.math;
        let axis = math.sum_axis.expect("a kernel with sums has a summed axis");
        let mut used: Vec<usize> = sums
            .iter()
            .flat_map(|&s| math.sums[s].term.functions())
            .flat_map(msl::inputs)
            .collect();
        used.sort_unstable();
        used.dedup();
        let is_packed = |&i: &usize| math.operands[i].dtype.is_packed();
        let packed: Vec<usize> = used.iter().copied().filter(is_packed).collect();
        let (vector, load, width) = match math.size(axis) {
            Dim::Static(size) if size % 4 == 0 => ("float4", "load4", 4),
            _ => ("float", "load1", 1),
        };
        let steps = if packed.is_empty() {
            msl::num_tiles(math.size(axis), width)
        } else {
            match math.size(axis) {
                Dim::Static(size) if size % BLOCK == 0 => format!("{}u", size / BLOCK),
                size => {
                    return Err(CodegenErr::unsupported(format!(
                        "4-bit weights with {size} inputs, which are no whole number of blocks of {BLOCK}"
                    )));
                }
            }
        };

        // Written first, because it defines the functions that `body` calls.
        self.streamed.clear();
        let mut additions = SourceWriter::new();
        let mut packed_of = Vec::new();
        // The factors of packed weights. If these have an offset, it is multiplied by the sum of a factor.
        let mut totals: Vec<(String, AxisSet)> = Vec::new();
        for &s in sums {
            let axes = math.sums[s].axes;
            let place = self.place(axes);
            match &math.sums[s].term {
                Term::Of(f) => {
                    let value = self.streamed_value(f)?;
                    self.nest(&mut additions, axes, &mut |w| {
                        emit!(w, "sum{s}{place} = add_elements(sum{s}{place}, {value});");
                    });
                }
                Term::Product(lhs, rhs) => {
                    let factor = self.streamed_value(lhs)?;
                    let weight = self.streamed_value(rhs)?;
                    let of = msl::inputs(rhs).into_iter().find(is_packed);
                    let total = if of.is_some() { "partial" } else { "sum" };
                    if let Some(i) = of {
                        let known = totals.iter().position(|(value, _)| *value == factor);
                        let n = known.unwrap_or_else(|| {
                            totals.push((factor.clone(), self.axes_of(lhs)));
                            totals.len() - 1
                        });
                        packed_of.push((s, i, n));
                    }
                    self.nest(&mut additions, axes, &mut |w| {
                        emit!(
                            w,
                            "{total}{s}{place} = add_products({total}{s}{place}, {factor}, {weight});"
                        );
                    });
                }
            }
        }

        let skipped = Some(AccessEntry::Axis(axis));
        let mut loads = SourceWriter::new();
        for &i in &used {
            let operand = &math.operands[i];
            let (extents, place) = (self.extents(operand.axes), self.place(operand.axes));
            emit!(loads, "{vector} x{i}{extents};");
            let step = if packed.is_empty() {
                "step"
            } else {
                "step * 8u + part"
            };
            let value = if operand.dtype.is_packed() {
                format!("w{i}{place}.part(part)")
            } else {
                let base = msl::index(&math.operands, operand, self.buffers, skipped)?;
                if math.is_streamed(i) {
                    format!("{load}(in{i} + {base}, {step})")
                } else {
                    format!("{vector}(float(in{i}[{base}]))")
                }
            };
            self.nest(&mut loads, operand.axes, &mut |w| {
                emit!(w, "x{i}{place} = {value};");
            });
        }
        let functions = std::mem::take(&mut self.streamed);
        for (n, f) in functions.iter().enumerate() {
            let name = format!("{NAME}_f{}", self.num_functions + n);
            msl::emit_function(self.functions, &name, f)?;
            let axes = self.axes_of(f);
            let args = msl::inputs(f).into_iter();
            let args = args.map(|i| format!("x{i}{}", self.place(math.operands[i].axes)));
            let args: Vec<String> = args.collect();
            let (extents, place) = (self.extents(axes), self.place(axes));
            emit!(loads, "{vector} f{n}{extents};");
            self.nest(&mut loads, axes, &mut |w| {
                emit!(w, "f{n}{place} = {name}({});", args.join(", "));
            });
        }
        self.num_functions += functions.len();

        for &s in sums {
            let place = self.place(math.sums[s].axes);
            self.nest(w, math.sums[s].axes, &mut |w| {
                emit!(w, "sum{s}{place} = 0.0f;");
            });
        }
        let header = format!("for (uint step = at.lane; step < {steps}; step += LANES)");
        // The compiler does not unroll this loop by itself. The next loads then start before these
        // products are added up, which matters most when there are many of them: Llama 3.2 1B took
        // 8% less for each step of 8 rows, and 0.4% less with one row.
        if packed.is_empty() {
            emit!(w, "_Pragma(\"clang loop unroll_count(2)\")");
        }
        let (loads, additions) = (loads.finish(), additions.finish());
        if packed.is_empty() {
            braces(w, &header, |w| {
                w.append(&loads);
                w.append(&additions);
            });
        } else {
            let mut weights = SourceWriter::new();
            for &i in &packed {
                let operand = &math.operands[i];
                let row = self.packed_row(i, &operand.dtype.to_string())?;
                let (extents, place) = (self.extents(operand.axes), self.place(operand.axes));
                let reader = match operand.dtype {
                    DType::AFFINE4 => "Affine4Weights",
                    _ => "Mxfp4Weights",
                };
                emit!(weights, "{reader} w{i}{extents};");
                self.nest(&mut weights, operand.axes, &mut |w| {
                    emit!(w, "w{i}{place}.load({row}, {steps}, step);");
                });
            }
            braces(w, &header, |w| {
                w.append(&weights.finish());
                for &(s, ..) in &packed_of {
                    let extents = self.extents(math.sums[s].axes);
                    emit!(w, "float partial{s}{extents} = {{}};");
                }
                for (n, (_, axes)) in totals.iter().enumerate() {
                    emit!(w, "float total{n}{} = {{}};", self.extents(*axes));
                }
                braces(w, "for (uint part = 0; part < 8; ++part)", |w| {
                    w.append(&loads);
                    w.append(&additions);
                    for (n, (value, axes)) in totals.iter().enumerate() {
                        let place = self.place(*axes);
                        self.nest(w, *axes, &mut |w| {
                            emit!(
                                w,
                                "total{n}{place} = add_elements(total{n}{place}, {value});"
                            );
                        });
                    }
                });
                for &(s, i, n) in &packed_of {
                    let place = self.place(math.sums[s].axes);
                    let weights = self.place(math.operands[i].axes);
                    let total = self.place(totals[n].1);
                    self.nest(w, math.sums[s].axes, &mut |w| {
                        emit!(
                            w,
                            "w{i}{weights}.add_to(sum{s}{place}, partial{s}{place}, total{n}{total});"
                        );
                    });
                }
            });
        }
        for &s in sums {
            let place = self.place(math.sums[s].axes);
            self.nest(w, math.sums[s].axes, &mut |w| {
                emit!(w, "sum{s}{place} = simd_sum(sum{s}{place});");
            });
        }
        Ok(())
    }

    /// Where the value of `f` is at the current step: an operand, or a result `f<n>` that the loop
    /// computes.
    fn streamed_value(&mut self, f: &ElementwiseFn) -> Result<String, CodegenErr> {
        let inputs = msl::inputs(f);
        if msl::is_identity(f) {
            let place = self.place(self.math.operands[inputs[0]].axes);
            return Ok(format!("x{}{place}", inputs[0]));
        }
        if inputs
            .iter()
            .any(|&i| self.math.operands[i].dtype.is_packed())
        {
            // The scale of a block is applied after its products are added up.
            return Err(CodegenErr::unsupported("math on 4-bit weights"));
        }
        let known = self.streamed.iter().position(|g| g == f);
        let n = known.unwrap_or_else(|| {
            self.streamed.push(f.clone());
            self.streamed.len() - 1
        });
        Ok(format!("f{n}{}", self.place(self.axes_of(f))))
    }

    /// What the result of a function of operands depends on.
    fn axes_of(&self, f: &ElementwiseFn) -> AxisSet {
        msl::inputs(f).into_iter().fold(AxisSet::EMPTY, |axes, i| {
            axes.union(self.math.operands[i].axes)
        })
    }

    /// Where the current row of 4-bit operand `i` begins.
    fn packed_row(&self, i: usize, format: &str) -> Result<String, CodegenErr> {
        let operand = &self.math.operands[i];
        let shape = &self.buffers[operand.buffer].shape;
        let [stack @ .., inputs, _] = &shape[..] else {
            return Err(CodegenErr::unsupported("4-bit weights that are no matrix"));
        };
        debug_assert_eq!(self.buffers[operand.buffer].layout, Layout::PackedRows);
        let entries = operand.map.entries();
        let mut row = String::from("0u");
        let outer = (0..stack.len()).chain([shape.len() - 1]);
        for dimension in outer {
            let position = match entries[dimension] {
                AccessEntry::Axis(axis) => axis.to_string(),
                AccessEntry::PinnedZero => "0u".to_string(),
                AccessEntry::Gathered { operand } => {
                    msl::gathered_position(&self.math.operands, operand, self.buffers)?
                }
            };
            row = format!("({row}) * {} + {position}", msl::dim(&shape[dimension]));
        }
        let blocks = msl::num_tiles(inputs, BLOCK);
        Ok(format!("in{i} + ({row}) * {format}_row_words({blocks})"))
    }

    /// Computes the outputs of the tile from the sums, in all lanes alike, and stores them from the
    /// first.
    fn emit_stores(&mut self, w: &mut SourceWriter) -> Result<(), CodegenErr> {
        let math = self.math;
        for (o, store) in math.stores.iter().enumerate() {
            let value = self.result_value(&store.value, |s| {
                format!("sum{s}{}", self.place(math.sums[s].axes))
            })?;
            let value = self.call_result(o, &store.value, value)?;
            let to = msl::index(&math.operands, &store.to, self.buffers, None)?;
            let dtype = msl::dtype(store.to.dtype)?;
            let inside: String = self
                .tiled(store.to.axes)
                .filter(|&(axis, _)| self.is_padded(axis))
                .map(|(axis, tile)| {
                    let (id, size) = (axis.index(), msl::dim(math.size(axis)));
                    format!(" && t{id} * {tile}u + i{id} < {size}")
                })
                .collect();
            self.nest(w, store.to.axes, &mut |w| {
                emit!(w, "const float y = {value};");
                braces(w, &format!("if (at.lane == 0{inside})"), |w| {
                    emit!(w, "out{o}[{to}] = {dtype}(y);");
                });
            });
        }
        Ok(())
    }

    /// The arguments of `f`, a function of operands and sums.
    fn result_value(
        &self,
        f: &ElementwiseFn,
        sum: impl Fn(usize) -> String,
    ) -> Result<Vec<String>, CodegenErr> {
        let operands = &self.math.operands;
        msl::inputs(f)
            .into_iter()
            .map(|i| match i.checked_sub(operands.len()) {
                Some(s) => Ok(sum(s)),
                None => {
                    let place = msl::index(operands, &operands[i], self.buffers, None)?;
                    Ok(format!("float(in{i}[{place}])"))
                }
            })
            .collect()
    }

    /// Defines the function of output `o` and returns a call of it.
    fn call_result(
        &mut self,
        o: usize,
        f: &ElementwiseFn,
        args: Vec<String>,
    ) -> Result<String, CodegenErr> {
        if msl::is_identity(f) && args.len() == 1 {
            return Ok(args.into_iter().next().expect("it has one argument"));
        }
        let name = format!("{NAME}_out{o}");
        msl::emit_function(self.functions, &name, f)?;
        Ok(format!("{name}<float>({})", args.join(", ")))
    }

    // -------------------------------------------------------------------
    // Each Lane Computes Other Outputs
    // -------------------------------------------------------------------

    fn emit_outputs_by_lane(&mut self, w: &mut SourceWriter) -> Result<(), CodegenErr> {
        let math = self.math;
        let &(last, _) = self
            .schedule
            .tiles
            .last()
            .ok_or_else(|| CodegenErr::unsupported("a kernel without a free axis"))?;
        if math.operands.iter().any(|o| o.dtype.is_packed()) {
            return Err(CodegenErr::unsupported("4-bit weights outside of a sum"));
        }
        let mut body = SourceWriter::new();
        if let Some(axis) = math.sum_axis {
            let mut additions = SourceWriter::new();
            for (s, sum) in math.sums.iter().enumerate() {
                emit!(body, "float sum{s} = 0.0f;");
                let mut factors = Vec::new();
                for f in sum.term.functions() {
                    let args = self.result_value(f, |_| {
                        unreachable!("the terms of a sum are functions of operands")
                    })?;
                    let name = format!("{NAME}_f{}", self.num_functions);
                    self.num_functions += 1;
                    msl::emit_function(self.functions, &name, f)?;
                    factors.push(format!("{name}<float>({})", args.join(", ")));
                }
                let term = factors.join(", ");
                match &sum.term {
                    Term::Of(_) => emit!(additions, "sum{s} += {term};"),
                    Term::Product(..) => emit!(additions, "sum{s} = fma({term}, sum{s});"),
                }
            }
            let id = axis.index();
            let size = msl::dim(math.size(axis));
            let header = format!("for (uint d{id} = 0; d{id} < {size}; ++d{id})");
            braces(&mut body, &header, |w| w.append(&additions.finish()));
        }
        for (o, store) in math.stores.iter().enumerate() {
            let args = self.result_value(&store.value, |s| format!("sum{s}"))?;
            let value = self.call_result(o, &store.value, args)?;
            let to = msl::index(&math.operands, &store.to, self.buffers, None)?;
            let dtype = msl::dtype(store.to.dtype)?;
            emit!(body, "out{o}[{to}] = {dtype}({value});");
        }
        let body = body.finish();
        let (id, size) = (last.index(), msl::dim(math.size(last)));
        self.emit_tasks(w, |w| {
            emit!(w, "const uint d{id} = t{id} * {LANES}u + at.lane;");
            braces(w, &format!("if (d{id} < {size})"), |w| w.append(&body));
            Ok(())
        })
    }
}
