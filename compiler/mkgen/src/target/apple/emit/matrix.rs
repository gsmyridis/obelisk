//! Sums as products of 8 x 8 matrices, whose elements the lanes of a SIMD group share.
//!
//! The kernel of `y[d0, d1] = sum over d2 of x[d0, d2] * w[d2, d1]`, shortened:
//!
//! ```text
//! const Tile tile(at.lane);
//! simdgroup_float8x8 sum0[1][2];                    // 8 rows and 2 times 8 columns.
//! for (uint block = 0; block < K / 64; ++block) {
//!     Affine4Block w1[2]; ...                       // 64 weights of the output `tile.row`.
//!     simdgroup_float8x8 product0[1][2]; ...
//!     for (uint part = 0; part < 8; ++part) {
//!         const uint d2 = block * 64u + part * 8u + tile.row;
//!         float2 x0[1]; ...                         // x[d0, d2] and x[d0 + 1, d2]
//!         add_product(product0[b][c], w1[c].pair(part, tile.column), x0[b]);
//!     }
//!     w1[c].add_to(sum0[b][c], product0[b][c], ...);
//! }
//! ```
//!
//! What is multiplied are transposed matrices: a sum has the outputs as rows and the rows of the batch as
//! columns. A lane has two neighbors of a row. Of weights these are two inputs of one output, which are
//! next to each other in memory.

use std::collections::BTreeSet;

use common::{DType, Dim};
use dialect_mkf::{access::AccessEntry, axis::AxisId};

use super::Emitter;
use crate::{
    CodegenErr,
    source::{SourceWriter, emit},
    target::apple::{
        entry::{NAME, SHARED},
        kernel::{KernelMath, Term},
        msl::{self, braces},
        schedule::{LANES, Lanes},
    },
};

/// Rows and columns of a matrix that the lanes of a SIMD group share.
pub const TILE: i64 = 8;

/// Elements of a sum that a reader of weights takes at once: the group size of `affine4`, and two blocks
/// of `mxfp4`.
pub const BLOCK: i64 = 64;

const UNROLL: &str = "_Pragma(\"clang loop unroll(full)\")";

/// The loops over the 8 x 8 tiles of a task: `b` counts those along the rows of the batch, and `c` those
/// along the outputs of the weights.
struct Tiles {
    row: AxisId,
    column: AxisId,
    row_tiles: i64,
    column_tiles: i64,
    /// The first position along `row` of the task, or of the SIMD group if several share the weights.
    first_row: String,
    /// The SIMD groups that share unpacked weights, if they are unpacked.
    sharing: Option<i64>,
    /// The positions along `column` of the outputs that a lane has in tile `c`.
    first_column: String,
}

impl Tiles {
    fn each_row(&self) -> String {
        format!("{UNROLL} for (uint b = 0; b < {}; ++b)", self.row_tiles)
    }

    fn each_column(&self) -> String {
        format!("{UNROLL} for (uint c = 0; c < {}; ++c)", self.column_tiles)
    }

    /// Writes `body` for each tile.
    fn each(&self, w: &mut SourceWriter, body: impl FnOnce(&mut SourceWriter)) {
        braces(
            w,
            &format!("{} {}", self.each_row(), self.each_column()),
            body,
        );
    }

    /// The declaration of a matrix for each tile.
    fn matrices(&self, name: &str) -> String {
        format!(
            "simdgroup_float8x8 {name}[{}][{}];",
            self.row_tiles, self.column_tiles
        )
    }
}

/// Whether the summed axis is a whole number of blocks, as tiles need it.
pub fn is_whole(math: &KernelMath) -> bool {
    let size = math.sum_axis.map(|axis| math.size(axis));
    matches!(size, Some(Dim::Static(size)) if size % BLOCK == 0)
}

/// The 4-bit operands that `math` multiplies with.
pub fn packed_weights(math: &KernelMath) -> Vec<usize> {
    let is_packed = |&i: &usize| math.operands[i].dtype.is_packed();
    (0..math.operands.len()).filter(is_packed).collect()
}

/// Floats that the totals of all inputs of `math` take: for 8 rows, one for each block of 64 elements.
/// None are needed without weights that have offsets.
pub fn total_floats(math: &KernelMath) -> i64 {
    let has_offsets = math
        .operands
        .iter()
        .any(|operand| operand.dtype == DType::AFFINE4);
    let axis = math.sum_axis.expect("a kernel with sums has a summed axis");
    match (math.size(axis), has_offsets) {
        (Dim::Static(size), true) => inputs(math).len() as i64 * TILE * (size / BLOCK),
        _ => 0,
    }
}

/// The operands that weights are multiplied with.
fn inputs(math: &KernelMath) -> BTreeSet<usize> {
    let lhs = math.sums.iter().filter_map(|sum| match &sum.term {
        Term::Product(lhs, _) => Some(msl::inputs(lhs)),
        Term::Of(_) => None,
    });
    lhs.flatten().collect()
}

impl Emitter<'_> {
    /// Writes a kernel with the schedule [`Lanes::Tile`]. It was
    /// [split](crate::target::apple::kernel::KernelMath::split_factors), so all that it sums are products
    /// of two operands.
    pub(super) fn emit_sums_by_tile(&mut self, w: &mut SourceWriter) -> Result<(), CodegenErr> {
        let Lanes::Tile {
            row,
            column,
            parts,
            sharing,
        } = self.schedule.lanes
        else {
            unreachable!("the caller matched this schedule");
        };
        let height = self.tile(row);
        let first_row = format!("t{} * {height}u", row.index());
        let height = height / sharing.unwrap_or(1);
        let width = self.tile(column);
        let tiles = Tiles {
            row,
            column,
            row_tiles: height / TILE,
            column_tiles: width / TILE,
            first_row: match sharing {
                None | Some(1) => first_row,
                Some(_) => format!("{first_row} + at.simdgroup * {height}u"),
            },
            sharing,
            first_column: format!("t{} * {width}u + c * {TILE}u + tile.row", column.index()),
        };
        emit!(w, "const Tile tile(at.lane);");
        if self.schedule.has_totals {
            self.emit_totals(w, &tiles)?;
        }
        if parts == 1 {
            let mut body = SourceWriter::new();
            self.emit_tile_sums(&mut body, &tiles, parts)?;
            self.emit_tile_stores(&mut body, &tiles)?;
            let body = body.finish();
            if sharing.is_some() {
                let floats = tiles.column_tiles * TILE * BLOCK;
                for (place, i) in (0..).zip(packed_weights(self.math)) {
                    let first: i64 = place * floats;
                    emit!(w, "threadgroup float* unpacked{i} = {SHARED} + {first}u;");
                }
            }
            return self.emit_tasks(w, |w| {
                w.append(&body);
                Ok(())
            });
        }
        self.emit_shared_tiles(w, &tiles, parts)
    }

    /// Writes the totals of 64 elements of each input for each row, `totals<x>[block * 8 + row]`.
    fn emit_totals(&self, w: &mut SourceWriter, tiles: &Tiles) -> Result<(), CodegenErr> {
        let math = self.math;
        let axis = math.sum_axis.expect("a kernel with sums has a summed axis");
        let size = msl::num_tiles(math.size(axis), BLOCK);
        let rows = msl::dim(math.size(tiles.row));
        for (place, i) in inputs(math).into_iter().enumerate() {
            let at = msl::index(
                &math.operands,
                &math.operands[i],
                self.buffers,
                Some(AccessEntry::Axis(axis)),
            )?;
            let r = tiles.row.index();
            emit!(
                w,
                "threadgroup float* totals{i} = {SHARED} + {place}u * {TILE}u * {size};"
            );
            let header = format!(
                "for (uint i = at.simdgroup * LANES + at.lane; i < {TILE}u * {size}; \
                 i += at.num_simdgroups * LANES)"
            );
            braces(w, &header, |w| {
                emit!(w, "const uint d{r} = min(i % {TILE}u, {rows} - 1u);");
                emit!(
                    w,
                    "if (!at.is_idle()) totals{i}[i] = total_of_64(in{i} + {at} + i / {TILE}u * {BLOCK}u);"
                );
            });
        }
        emit!(w, "threadgroup_barrier(mem_flags::mem_threadgroup);");
        Ok(())
    }

    /// Writes the loop over tasks for tiles whose sums are computed in `parts`, by as many SIMD groups.
    ///
    /// These add up their parts in threadgroup memory. All SIMD groups of a threadgroup take part in each
    /// barrier, so they go through the loop equally often, also those that find no task.
    fn emit_shared_tiles(
        &mut self,
        w: &mut SourceWriter,
        tiles: &Tiles,
        parts: i64,
    ) -> Result<(), CodegenErr> {
        let mut sums = SourceWriter::new();
        self.emit_tile_sums(&mut sums, tiles, parts)?;
        let mut stores = SourceWriter::new();
        self.emit_tile_stores(&mut stores, tiles)?;
        let num_sums = self.math.sums.len();
        let count = self.num_tasks();
        let slot = |part: &str, s: usize| {
            let (rows, columns) = (tiles.row_tiles, tiles.column_tiles);
            format!(
                "sums_of_parts[((((at.simdgroup * {parts}u + {part}) * {num_sums}u + {s}u) * {rows}u + b) \
                 * {columns}u + c) * LANES + at.lane]"
            )
        };

        let used = match self.schedule.has_totals {
            true => total_floats(self.math),
            false => 0,
        };
        emit!(w, "const uint part_of_tile = at.simdgroup % {parts}u;");
        emit!(w, "at.simdgroup /= {parts}u;");
        emit!(w, "at.num_simdgroups /= {parts}u;");
        emit!(
            w,
            "threadgroup float2* sums_of_parts = (threadgroup float2*)({SHARED} + {used}u);"
        );
        let header = format!(
            "for (uint first = at.threadgroup_index; first < {count}; first += at.next_task())"
        );
        let mut result = Ok(());
        braces(w, &header, |w| {
            emit!(
                w,
                "const uint task = first + at.simdgroup * at.num_threadgroups;"
            );
            emit!(w, "const bool has_task = !at.is_idle() && task < {count};");
            result = self.emit_task_place(w);
            braces(w, "if (has_task)", |w| {
                w.append(&sums.finish());
                tiles.each(w, |w| {
                    for s in 0..num_sums {
                        emit!(w, "{} = elements(sum{s}[b][c]);", slot("part_of_tile", s));
                    }
                });
            });
            emit!(w, "threadgroup_barrier(mem_flags::mem_threadgroup);");
            braces(w, "if (has_task && part_of_tile == 0)", |w| {
                self.emit_tile_rows(w, tiles);
                for s in 0..num_sums {
                    emit!(w, "{}", tiles.matrices(&format!("sum{s}")));
                }
                tiles.each(w, |w| {
                    for s in 0..num_sums {
                        emit!(w, "elements(sum{s}[b][c]) = {};", slot("0", s));
                        emit!(
                            w,
                            "for (uint part = 1; part < {parts}; ++part) elements(sum{s}[b][c]) += {};",
                            slot("part", s)
                        );
                    }
                });
                w.append(&stores.finish());
            });
            emit!(w, "threadgroup_barrier(mem_flags::mem_threadgroup);");
        });
        result
    }

    /// The first place of a task whose rows are sorted pairs.
    fn first_place(&self, tiles: &Tiles) -> Option<String> {
        let grouped = self.math.grouped?;
        Some(format!("t{} * {}u", tiles.row.index(), grouped.size))
    }

    /// Writes `rows[b]`, the two rows of the batch that a lane has in tile `b`. A tile may go beyond the
    /// last row, which it then repeats.
    fn emit_tile_rows(&self, w: &mut SourceWriter, tiles: &Tiles) {
        let rows = msl::dim(self.math.size(tiles.row));
        let first = &tiles.first_row;
        emit!(w, "uint2 rows[{}];", tiles.row_tiles);
        emit!(
            w,
            "{} rows[b] = min({first} + b * {TILE}u + tile.column + uint2(0, 1), {rows} - 1u);",
            tiles.each_row()
        );
    }

    /// Writes `sum<s>[b][c]`, the sums of each tile, or the part `part_of_tile` of them.
    fn emit_tile_sums(
        &self,
        w: &mut SourceWriter,
        tiles: &Tiles,
        parts: i64,
    ) -> Result<(), CodegenErr> {
        let math = self.math;
        let axis = math.sum_axis.expect("a kernel with sums has a summed axis");
        let products = math.sums.iter().map(|sum| {
            let Term::Product(lhs, rhs) = &sum.term else {
                return Err(CodegenErr::unsupported("a sum in tiles that is no product"));
            };
            match (&msl::inputs(lhs)[..], &msl::inputs(rhs)[..]) {
                (&[x], &[weight]) => Ok((x, weight)),
                _ => Err(CodegenErr::unsupported(
                    "a product in tiles of more than two operands",
                )),
            }
        });
        let products: Vec<(usize, usize)> = products.collect::<Result<_, _>>()?;
        let inputs = inputs(math);
        let has_totals = self.schedule.has_totals;
        let weights: BTreeSet<usize> = products.iter().map(|&(_, weight)| weight).collect();

        let mut load_weights = SourceWriter::new();
        let mut parts_of_scale = BLOCK / TILE;
        let mut has_scales = false;
        if let Some(sharing) = tiles.sharing {
            self.emit_unpacking(&mut load_weights, tiles, sharing, axis)?;
        }
        for &i in &weights {
            let dtype = math.operands[i].dtype;
            if tiles.sharing.is_some() && dtype.is_packed() {
                emit!(load_weights, "UnpackedBlock w{i}[{}];", tiles.column_tiles);
                emit!(
                    load_weights,
                    "{} w{i}[c].weights = unpacked{i} + (c * {TILE}u + tile.row) * {BLOCK}u;",
                    tiles.each_column()
                );
                continue;
            }
            let (reader, from) = self.weight_reader(i, axis)?;
            emit!(load_weights, "{reader} w{i}[{}];", tiles.column_tiles);
            braces(&mut load_weights, &tiles.each_column(), |w| {
                if let Some(place) = self.first_place(tiles) {
                    // All rows of the task have the same weights.
                    emit!(w, "const uint d{} = {place};", tiles.row.index());
                }
                let (c, columns) = (tiles.column.index(), math.size(tiles.column));
                let (first, columns) = (&tiles.first_column, msl::dim(columns));
                emit!(w, "const uint d{c} = min({first}, {columns} - 1u);");
                emit!(w, "w{i}[c].load({from}, block);");
            });
            has_scales |= dtype.is_packed();
            if dtype == DType::MXFP4 {
                parts_of_scale = 4;
            }
        }
        let mut load_inputs = SourceWriter::new();
        for &x in &inputs {
            self.load_rows(&mut load_inputs, x, tiles)?;
        }
        let load_inputs = load_inputs.finish();

        if let (Some(grouped), Some(place)) = (math.grouped, self.first_place(tiles)) {
            emit!(w, "if (in{}[{place}] < 0) continue;", grouped.matrices);
        }
        self.emit_tile_rows(w, tiles);
        for s in 0..products.len() {
            emit!(w, "{}", tiles.matrices(&format!("sum{s}")));
        }
        tiles.each(w, |w| {
            for s in 0..products.len() {
                emit!(w, "sum{s}[b][c] = simdgroup_float8x8(0.0f);");
            }
        });
        let blocks = msl::num_tiles(math.size(axis), BLOCK);
        let header = if parts == 1 {
            format!("for (uint block = 0; block < {blocks}; ++block)")
        } else {
            format!(
                "for (uint block = part_of_tile * {blocks} / {parts}u; \
                 block < (part_of_tile + 1) * {blocks} / {parts}u; ++block)"
            )
        };
        // Adds the products of the parts `begin` to `end` of a block to the matrices `to<s>`.
        let add_products = |w: &mut SourceWriter, to: &str, begin: i64, end: i64| {
            let header = format!("{UNROLL} for (uint part = {begin}; part < {end}; ++part)");
            braces(w, &header, |w| {
                let k = axis.index();
                emit!(
                    w,
                    "const uint d{k} = block * {BLOCK}u + part * {TILE}u + tile.row;"
                );
                w.append(&load_inputs);
                if has_scales && !has_totals {
                    for x in &inputs {
                        emit!(w, "{} total{x}[b] += x{x}[b];", tiles.each_row());
                    }
                }
                tiles.each(w, |w| {
                    for (s, (x, i)) in products.iter().enumerate() {
                        emit!(
                            w,
                            "add_product({to}{s}[b][c], w{i}[c].pair(part, tile.column), x{x}[b]);"
                        );
                    }
                });
            });
        };
        braces(w, &header, |w| {
            w.append(&load_weights.finish());
            if !has_scales {
                add_products(w, "sum", 0, BLOCK / TILE);
                return;
            }
            for begin in (0..BLOCK / TILE).step_by(parts_of_scale as usize) {
                braces(w, "", |w| {
                    for x in &inputs {
                        emit!(w, "float2 total{x}[{}] = {{}};", tiles.row_tiles);
                        if has_totals {
                            emit!(
                                w,
                                "total{x}[0] = *(threadgroup const float2*)\
                                 (totals{x} + block * {TILE}u + tile.column);"
                            );
                        }
                    }
                    for s in 0..products.len() {
                        emit!(w, "{}", tiles.matrices(&format!("product{s}")));
                    }
                    tiles.each(w, |w| {
                        for s in 0..products.len() {
                            emit!(w, "product{s}[b][c] = simdgroup_float8x8(0.0f);");
                        }
                    });
                    add_products(w, "product", begin, begin + parts_of_scale);
                    for x in inputs.iter().filter(|_| !has_totals) {
                        let each_row = tiles.each_row();
                        emit!(w, "{each_row} total{x}[b] = sum_of_columns(total{x}[b]);");
                    }
                    tiles.each(w, |w| {
                        for (s, (x, i)) in products.iter().enumerate() {
                            emit!(
                                w,
                                "w{i}[c].add_to(sum{s}[b][c], product{s}[b][c], total{x}[b], {});",
                                begin / 4
                            );
                        }
                    });
                });
            }
        });
        Ok(())
    }

    /// Writes how the lanes of `sharing` SIMD groups unpack a block of weights for all outputs of a task.
    /// Each lane takes the 8 weights of a word at a time.
    fn emit_unpacking(
        &self,
        w: &mut SourceWriter,
        tiles: &Tiles,
        sharing: i64,
        axis: AxisId,
    ) -> Result<(), CodegenErr> {
        let math = self.math;
        // Others may still read the last block, and may not read this one before it is complete.
        let barrier = match sharing {
            1 => "simdgroup_barrier(mem_flags::mem_threadgroup);",
            _ => "threadgroup_barrier(mem_flags::mem_threadgroup);",
        };
        let (c, width) = (tiles.column.index(), tiles.column_tiles * TILE);
        let (words, lanes) = (width * BLOCK / 8, sharing * LANES);
        emit!(w, "{barrier}");
        let turns = (words + lanes - 1) / lanes;
        let header = format!("{UNROLL} for (uint turn = 0; turn < {turns}; ++turn)");
        let mut calls = SourceWriter::new();
        for i in packed_weights(math) {
            let format = math.operands[i].dtype.to_string();
            let row = self.packed_row(i, &format)?;
            let blocks = msl::num_tiles(math.size(axis), super::BLOCK);
            emit!(
                calls,
                "unpack_{format}(unpacked{i} + word * 8u, {row}, {blocks}, block * 8u + word % 8u);"
            );
        }
        braces(w, &header, |w| {
            emit!(
                w,
                "const uint word = (turn * {sharing}u + at.simdgroup) * LANES + at.lane;"
            );
            if words % lanes != 0 {
                emit!(w, "if (word >= {words}u) break;");
            }
            if let Some(place) = self.first_place(tiles) {
                emit!(w, "const uint d{} = {place};", tiles.row.index());
            }
            let columns = msl::dim(math.size(tiles.column));
            emit!(
                w,
                "const uint d{c} = min(t{c} * {width}u + word / 8u, {columns} - 1u);"
            );
            w.append(&calls.finish());
        });
        emit!(w, "{barrier}");
        Ok(())
    }

    /// Writes what follows from the sums of each tile to the outputs.
    fn emit_tile_stores(&mut self, w: &mut SourceWriter, tiles: &Tiles) -> Result<(), CodegenErr> {
        let math = self.math;
        let (r, c) = (tiles.row.index(), tiles.column.index());
        let (rows, columns) = (
            msl::dim(math.size(tiles.row)),
            msl::dim(math.size(tiles.column)),
        );
        let num_operands = math.operands.len();
        let values = math.stores.iter();
        let side_inputs: BTreeSet<usize> = values
            .flat_map(|store| msl::inputs(&store.value))
            .filter(|&i| i < num_operands)
            .collect();
        let mut stores = SourceWriter::new();
        for i in side_inputs {
            self.load_rows(&mut stores, i, tiles)?;
        }
        let mut each_row = SourceWriter::new();
        for (o, store) in math.stores.iter().enumerate() {
            let args = msl::inputs(&store.value).into_iter();
            let args = args.map(|i| match i.checked_sub(num_operands) {
                None => format!("x{i}[b]"),
                Some(s) => format!("elements(sum{s}[b][c])"),
            });
            let args: Vec<String> = args.collect();
            let value = if msl::is_identity(&store.value) {
                args[0].clone()
            } else {
                let name = format!("{NAME}_out{o}");
                msl::emit_function(self.functions, &name, &store.value)?;
                format!("{name}<float2>({})", args.join(", "))
            };
            let to = msl::index(&math.operands, &store.to, self.buffers, None)?;
            let dtype = msl::dtype(store.to.dtype)?;
            emit!(each_row, "const float2 y{o} = {value};");
            let header = format!("{UNROLL} for (uint r = 0; r < 2; ++r)");
            braces(&mut each_row, &header, |w| {
                let first = &tiles.first_row;
                emit!(
                    w,
                    "const uint d{r} = {first} + b * {TILE}u + tile.column + r;"
                );
                emit!(w, "if (d{r} < {rows}) out{o}[{to}] = {dtype}(y{o}[r]);");
            });
        }
        braces(w, &tiles.each_column(), |w| {
            emit!(w, "const uint d{c} = {};", tiles.first_column);
            braces(w, &format!("if (d{c} < {columns})"), |w| {
                w.append(&stores.finish());
                braces(w, &tiles.each_row(), |w| w.append(&each_row.finish()));
            });
        });
        Ok(())
    }

    /// Reads operand `i` for the rows that a lane has in each tile, `x<i>[b]`.
    fn load_rows(&self, w: &mut SourceWriter, i: usize, tiles: &Tiles) -> Result<(), CodegenErr> {
        let operands = &self.math.operands;
        let at = msl::index(operands, &operands[i], self.buffers, None)?;
        emit!(w, "float2 x{i}[{}];", tiles.row_tiles);
        let header = format!("{} {UNROLL} for (uint r = 0; r < 2; ++r)", tiles.each_row());
        braces(w, &header, |w| {
            emit!(w, "const uint d{} = rows[b][r];", tiles.row.index());
            emit!(w, "x{i}[b][r] = float(in{i}[{at}]);");
        });
        Ok(())
    }

    /// The type in `obelisk/metal/runtime/matrix.metal` that reads weights of operand `i`, and what it
    /// needs to find those of an output.
    fn weight_reader(&self, i: usize, axis: AxisId) -> Result<(String, String), CodegenErr> {
        let operand = &self.math.operands[i];
        let reader = match operand.dtype {
            DType::AFFINE4 => "Affine4Block",
            DType::MXFP4 => "Mxfp4Block",
            dtype => {
                let at = msl::index(
                    &self.math.operands,
                    operand,
                    self.buffers,
                    Some(AccessEntry::Axis(axis)),
                )?;
                let reader = format!("DenseBlock<{}>", msl::dtype(dtype)?);
                return Ok((reader, format!("in{i} + {at}")));
            }
        };
        let blocks = msl::num_tiles(self.math.size(axis), super::BLOCK);
        let row = self.packed_row(i, &operand.dtype.to_string())?;
        Ok((reader.to_string(), format!("{row}, {blocks}")))
    }
}
