//! `k<id>_describe`: the host function that builds the TMA descriptors of a GEMM family.
//!
//! A descriptor tells TMA the shape of the tensor in HBM and the box it copies per request.

use super::{
    super::family::LoweredFamily,
    channels::{ChannelUse, PlacedChannel},
    panel_elems,
};
use crate::{
    mojo,
    plan::GemmTask,
    source::{SourceWriter, emit},
};

/// Emits `k<id>_describe`. It is not inlined, so that `prepare_<graph>` stays small however many
/// families share it.
pub fn emit_describe_fn(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let params = family
        .channels
        .iter()
        .map(|c| format!("{}_buf: DeviceBuffer[K{id}_{}_DTYPE]", c.label, c.upper()));
    emit!(
        w,
        r#"
        @no_inline
        def k{id}_describe(mut errors: DeferredError, ctx: DeviceContext, descs: MutPointer[TMADescriptor, MutAnyOrigin]{params}{syms}):
            try:
        "#,
        params = mojo::trailing(params),
        syms = mojo::sym_params(&family.plan.sym_dims),
    );
    for c in &family.channels {
        let layout = mojo::matrix_layout(family.plan.buffer(c.transfer.buffer));
        emit!(
            w,
            "        descs[unsafe_offset={}] = create_tensor_tile[{}](ctx, TileTensor({}_buf, {layout})).descriptor",
            c.descriptor,
            box_params(t, c),
            c.label
        );
    }
    w.append("    except e:\n        errors.record(e^)");
    w.blank();
    w.blank();
}

/// The parameters of `create_tensor_tile` that describe the box of a channel.
fn box_params(t: &GemmTask, c: &PlacedChannel) -> String {
    let (bm, bn, bk) = (t.bm, t.bn, t.bk);
    match c.usage {
        ChannelUse::Lhs => format!(
            "Coord(Idx[{bm}], Idx[{bk}]), k_major_tma=True, swizzle_mode=TensorMapSwizzle.SWIZZLE_128B"
        ),
        ChannelUse::Rhs => format!(
            "Coord(Idx[{bn}], Idx[{bk}]), k_major_tma=False, swizzle_mode=TensorMapSwizzle.SWIZZLE_128B, __desc_shape=Coord(Idx[{bk}], Idx[{}])",
            panel_elems(c.channel.dtype)
        ),
        ChannelUse::ResidentLhs => plain_box([bm, bk]),
        ChannelUse::PlainRhs => plain_box(c.channel.shape),
        ChannelUse::SwappedLhs => format!(
            "Coord(Idx[{bm}], Idx[{}]), k_major_tma=True, swizzle_mode=TensorMapSwizzle.SWIZZLE_128B",
            panel_elems(c.channel.dtype)
        ),
        ChannelUse::SwappedRhs => format!(
            "Coord(Idx[{bn}], Idx[{bk}]), k_major_tma=False, swizzle_mode=swapped_swizzle[{bn}](), __desc_shape=Coord(Idx[{bk}], Idx[swapped_panel[{bn}]()])"
        ),
        ChannelUse::Side | ChannelUse::Out => plain_box(c.channel.shape),
    }
}

/// The parameters for a box that keeps its rows in order in SMEM.
fn plain_box([rows, cols]: [i64; 2]) -> String {
    // Without `__desc_shape` the box is that of a swizzled panel, not the tile. The load then
    // moves fewer bytes than the mbarrier expects, and its consumer waits forever.
    format!(
        "Coord(Idx[{rows}], Idx[{cols}]), k_major_tma=True, swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE, __desc_shape=Coord(Idx[{rows}], Idx[{cols}])"
    )
}
