//! Checks shared by the ops whose operands end in a list of `mkt.coord` values: transfers between
//! HBM and the chip, and Event signals and waits.

use common::TypeExt;
use pliron::{
    context::{Context, Ptr},
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::types::CoordType;

/// An op's coordinate operands do not fit its offset or Event coordinate attribute.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoordErr {
    #[error("{op_name} coordinate operand {index} must have type mkt.coord")]
    NotACoord { op_name: String, index: usize },
    #[error("{op_name} has {entries} entries for a value with {rank} dimensions")]
    RankMismatch {
        op_name: String,
        entries: usize,
        rank: usize,
    },
    #[error("{op_name} references c{arg_idx}, out of bounds for {num_coords} coordinates")]
    IndexOutOfBounds {
        op_name: String,
        arg_idx: usize,
        num_coords: usize,
    },
}

/// Checks that `coords` are coordinates and that `entries`, the coordinate index in each attribute
/// entry, has one entry for each of `rank` dimensions and names existing coordinates.
pub(super) fn verify_coords(
    ctx: &Context,
    op: Ptr<Operation>,
    coords: &[Value],
    entries: impl ExactSizeIterator<Item = Option<usize>>,
    rank: usize,
) -> Result<()> {
    let loc = op.deref(ctx).loc().clone();
    let op_name = Operation::get_opid(op, ctx).to_string();
    let not_coord = |&value: &Value| CoordType::of_value(ctx, value).is_err();
    if let Some(index) = coords.iter().position(not_coord) {
        return verify_err!(loc, CoordErr::NotACoord { op_name, index });
    }
    if entries.len() != rank {
        let entries = entries.len();
        return verify_err!(
            loc,
            CoordErr::RankMismatch {
                op_name,
                entries,
                rank
            }
        );
    }
    let num_coords = coords.len();
    match entries.flatten().find(|&arg_idx| arg_idx >= num_coords) {
        Some(arg_idx) => verify_err!(
            loc,
            CoordErr::IndexOutOfBounds {
                op_name,
                arg_idx,
                num_coords,
            }
        ),
        None => Ok(()),
    }
}
