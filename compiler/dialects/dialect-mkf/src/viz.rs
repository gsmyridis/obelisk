//! `mkf`'s hook for [`common::viz`].

use common::viz::OperandBinding;
use pliron::{
    context::{Context, Ptr},
    operation::Operation,
};

use crate::ops::kernel::KernelOp;

/// [`BindingHook`](common::viz::BindingHook) for `mkf.kernel`: operand `i`
/// is body argument `i`, read through access map `in_accesses[i]`. The
/// graph then draws `x -[d0, d2]-> a` instead of an edge into the kernel's
/// border, which shows directly why two kernels can or cannot fuse.
pub fn kernel_bindings(ctx: &Context, op: Ptr<Operation>) -> Option<Vec<OperandBinding>> {
    let kernel = Operation::get_op::<KernelOp>(op, ctx)?;
    let in_accesses = kernel.get_attr_in_accesses(ctx)?;
    let bindings = in_accesses
        .accesses()
        .iter()
        .enumerate()
        .map(|(i, access)| OperandBinding {
            region: 0,
            arg: i,
            label: Some(access.to_string()),
        })
        .collect();
    Some(bindings)
}
