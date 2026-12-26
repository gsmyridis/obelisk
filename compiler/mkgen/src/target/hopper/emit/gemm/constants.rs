//! The constants of a GEMM family: sizes, SMEM layouts and the types of its TMA descriptors.

use super::{
    super::family::LoweredFamily,
    channels::{ChannelUse, PlacedChannel},
    panel_elems,
};
use crate::{
    mojo,
    plan::GemmTask,
    source::{SourceWriter, emit},
    target::hopper::limits::{THREADS_PER_WG, WARPS_PER_WG, WGMMA_ROWS},
};

pub fn emit_constants(w: &mut SourceWriter, family: &LoweredFamily, t: &GemmTask) {
    let id = family.id;
    let consumer_wgs = t.consumer.warps / WARPS_PER_WG;
    emit!(
        w,
        r#"
        comptime K{id}_BM = {bm}
        comptime K{id}_BN = {bn}
        comptime K{id}_BK = {bk}
        comptime K{id}_CONSUMER_WGS = {consumer_wgs}
        comptime K{id}_CONSUMER_THREADS = {threads}
        comptime K{id}_NUM_M_MMAS = {num_m_mmas}
        comptime K{id}_C_FRAG_SIZE = {fragment}
        comptime K{id}_C_REG_LAYOUT = row_major[K{id}_NUM_M_MMAS, K{id}_C_FRAG_SIZE]()
        "#,
        bm = t.bm,
        bn = t.bn,
        bk = t.bk,
        threads = consumer_wgs * THREADS_PER_WG,
        num_m_mmas = t.bm / (i64::from(consumer_wgs) * WGMMA_ROWS),
        fragment = WGMMA_ROWS * t.bn / i64::from(THREADS_PER_WG),
    );
    if !t.row_sums.is_empty() {
        let panel = panel_elems(t.a.channel.dtype);
        emit!(
            w,
            r#"
            comptime K{id}_ROW_SUM_LAYOUT = row_major[K{id}_NUM_M_MMAS]()
            # Elements in one 128-byte panel row, and in the 16-byte vectors it is read by.
            comptime K{id}_PANEL_ELEMS = {panel}
            comptime K{id}_VEC_ELEMS = {vector}
            "#,
            vector = panel / 8,
        );
    }
    // Each channel defines its dtype below, but these tiles have no channel in a split Task.
    if family.split > 1 {
        emit!(w, "comptime K{id}_OUT_DTYPE = {}", mojo::dtype(t.out.dtype));
        for (i, s) in t.side.iter().enumerate() {
            let dtype = mojo::dtype(s.channel.dtype);
            emit!(w, "comptime K{id}_S{i}_DTYPE = {dtype}");
        }
    }
    for channel in &family.channels {
        emit_channel_constants(w, id, channel);
    }
    emit!(
        w,
        r#"
        comptime K{id}_WGMMA = TensorCoreAsync[
            DType.float32,
            K{id}_A_DTYPE,
            K{id}_A_DTYPE,
            Coord(Idx[64], Idx[K{id}_BN], Idx[16]),
            a_swizzle=TensorMapSwizzle.SWIZZLE_128B,
            b_swizzle=TensorMapSwizzle.SWIZZLE_128B,
            transpose_b=False,
        ]

        "#
    );
}

fn emit_channel_constants(w: &mut SourceWriter, id: usize, c: &PlacedChannel) {
    let up = c.upper();
    let panel = panel_elems(c.channel.dtype);
    emit!(
        w,
        r#"
        comptime K{id}_{up}_DTYPE = {dtype}
        comptime K{id}_DEPTH_{up} = {depth}
        comptime K{id}_PAGE_{up}_BYTES = {bytes}
        "#,
        dtype = mojo::dtype(c.channel.dtype),
        depth = c.channel.depth,
        bytes = c.channel.page_bytes(),
    );
    match c.usage {
        ChannelUse::Lhs => emit!(
            w,
            r#"
            comptime K{id}_{up}_SMEM_LAYOUT = tile_layout_k_major_typed[K{id}_{up}_DTYPE, K{id}_BM, K{id}_BK, TensorMapSwizzle.SWIZZLE_128B]
            comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[K{id}_BM], Idx[K{id}_BK]), Coord(Idx[K{id}_BM], Idx[{panel}]), is_k_major=True]
            "#
        ),
        ChannelUse::Rhs => emit!(
            w,
            r#"
            comptime K{id}_{up}_SMEM_LAYOUT = tile_layout_mn_major_typed[K{id}_{up}_DTYPE, K{id}_BN, K{id}_BK, TensorMapSwizzle.SWIZZLE_128B]
            # An MN-major tile is spelled `(BN, BK)`; its descriptor box stays in HBM order `(BK, n)`.
            comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[K{id}_BN], Idx[K{id}_BK]), Coord(Idx[K{id}_BK], Idx[{panel}]), is_k_major=False]
            "#
        ),
        ChannelUse::Side | ChannelUse::Out => emit!(
            w,
            r#"
            comptime K{id}_{up}_SMEM_LAYOUT = row_major[K{id}_BM, K{id}_BN]()
            comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[K{id}_BM], Idx[K{id}_BN]), Coord(Idx[K{id}_BM], Idx[K{id}_BN]), is_k_major=True]
            "#
        ),
    }
}
