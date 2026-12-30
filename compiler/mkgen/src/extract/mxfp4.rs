//! How weights of 4-bit elements ([`DType::MXFP4`]) are stored.
//!
//! The IR says which elements a tile has. The plan says where bytes are, so this file turns the
//! first into the second: for a target, such a buffer or page is a matrix of 32-bit words, which it
//! copies like any other. Only the code that multiplies has to know what the words mean
//! ([`RhsFormat`](crate::plan::RhsFormat)).
//!
//! A group of 128 steps along `K` takes 17 words of each column:
//!
//! ```text
//!              column 0            column 1
//! word 0       codes of k = 0..8   codes of k = 0..8   ...
//! word 1       codes of k = 8..16
//! ...
//! word 15      codes of k = 120..128
//! word 16      scales of k = 0..32, 32..64, 64..96, 96..128, a byte for each
//! ```
//!
//! So a stream step loads the codes and their scales with a single copy, and a thread that computes a
//! few columns finds the words for them side by side. The 32 bits of a word of codes are arranged for
//! the instructions that decode them, as `_CODE_BITS` in `obelisk/mxfp4.py` says. The codes and scales are those of the Open
//! Compute Project's *Microscaling Formats (MX) Specification*: a code has the sign in its highest
//! bit, then two bits of exponent and one of mantissa, and a scale `s` stands for `2^(s - 127)`. A
//! last group that is not full is padded with zeros.
//!
//! `obelisk/mxfp4.py` packs weights this way, and `obelisk/mojo/runtime/nvidia/mxfp4.mojo` reads
//! them.

use common::{DType, Dim};

use crate::{
    CodegenErr,
    plan::{Channel, StackedMatrix, TileInput, TileTransfer},
};

/// Steps of a group.
const GROUP_STEPS: i64 = 128;

/// Words that a group takes in each column.
const GROUP_WORDS: i64 = 17;

/// The element type in which a target copies the words.
const WORD: DType = DType::UI32;

/// The shape and element type in which a buffer `shape` of `dtype` is stored.
pub fn stored(name: &str, shape: &[Dim], dtype: DType) -> Result<(Vec<Dim>, DType), CodegenErr> {
    match dtype {
        DType::MXFP4 => {}
        DType::AFFINE4 => {
            return Err(CodegenErr::unsupported(format!(
                "`{name}` has elements of type `{dtype}`, which only Apple GPUs have kernels for"
            )));
        }
        _ => return Ok((shape.to_vec(), dtype)),
    }
    let [stack @ .., Dim::Static(steps), cols] = shape else {
        return Err(CodegenErr::unsupported(format!(
            "`{name}` has 4-bit elements, so its second-to-last dimension must have a fixed size"
        )));
    };
    let rows = Dim::Static(stored_rows(*steps));
    Ok(([stack, &[rows, cols.clone()]].concat(), WORD))
}

/// `tile` as a tile of what [`stored`] returns, if whole groups fill it.
pub fn stored_tile(tile: &TileInput) -> Option<TileInput> {
    let groups = |steps: i64| (steps % GROUP_STEPS == 0).then(|| steps / GROUP_STEPS * GROUP_WORDS);
    let [steps, cols] = tile.channel.shape;
    let [row, col] = tile.load.offsets;
    let row = match row {
        Some((coord, stride)) => Some((coord, groups(stride)?)),
        None => None,
    };
    Some(TileInput {
        channel: Channel {
            depth: tile.channel.depth,
            shape: [groups(steps)?, cols],
            dtype: WORD,
        },
        load: TileTransfer {
            buffer: tile.load.buffer,
            matrix: tile.load.matrix.map(|matrix| StackedMatrix {
                rows: stored_rows(matrix.rows),
                ..matrix
            }),
            offsets: [row, col],
        },
    })
}

/// Rows of words that a matrix with `steps` rows takes.
fn stored_rows(steps: i64) -> i64 {
    (steps as u64).div_ceil(GROUP_STEPS as u64) as i64 * GROUP_WORDS
}
