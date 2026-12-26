//! How `mkf` kernels are drawn by [`common::viz`].

use common::viz::OperandBinding;
use pliron::{
    context::{Context, Ptr},
    operation::Operation,
};

use crate::ops::KernelOp;

/// The [`BindingHook`](common::viz::BindingHook) for `mkf.kernel`: operand `i` is body argument
/// `i`, read through access map `i`.
///
/// The drawing then has an edge `x -[d0, d2]-> a` into the body instead of one that ends at the
/// kernel's border, which shows directly why two kernels can or cannot fuse.
pub fn kernel_bindings(ctx: &Context, op: Ptr<Operation>) -> Option<Vec<OperandBinding>> {
    let kernel = Operation::get_op::<KernelOp>(op, ctx)?;
    let bindings = kernel
        .get_attr_in_accesses(ctx)?
        .accesses()
        .iter()
        .enumerate()
        .map(|(arg, access)| OperandBinding {
            region: 0,
            arg,
            label: Some(access.to_string()),
        })
        .collect();
    Some(bindings)
}
