//! The constants of a GEMM family: sizes, SMEM layouts and the types of its TMA descriptors.

use super::{
    super::family::LoweredFamily,
    GemmForm,
    channels::{ChannelUse, PlacedChannel},
    few_rows, panel_elems, shared_rhs,
};
use crate::{
    mojo,
    plan::{GemmTask, RhsFormat},
    source::{SourceWriter, emit},
    target::nvidia::limits::{THREADS_PER_WG, WARPS_PER_WG},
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
        "#,
        bm = t.bm,
        bn = t.bn,
        bk = t.bk,
        threads = consumer_wgs * THREADS_PER_WG,
    );
    let form = GemmForm::of(family.generation, family.task, t);
    let has_few_rows = matches!(form, GemmForm::FewRows(_) | GemmForm::SharedRhs);
    if !t.row_sums.is_empty() && !has_few_rows {
        let panel = panel_elems(t.a.channel.dtype);
        emit!(
            w,
            r#"
            # Elements in one 128-byte panel row, and in the 16-byte vectors it is read by.
            comptime K{id}_PANEL_ELEMS = {panel}
            comptime K{id}_VEC_ELEMS = {vector}
            "#,
            vector = panel / 8,
        );
    }
    // Each channel defines its dtype below, but these tiles have no channel in a split Task or one with few rows.
    if family.split > 1 || has_few_rows {
        emit!(w, "comptime K{id}_OUT_DTYPE = {}", mojo::dtype(t.out.dtype));
        for (i, s) in t.side.iter().enumerate() {
            let dtype = mojo::dtype(s.channel.dtype);
            emit!(w, "comptime K{id}_S{i}_DTYPE = {dtype}");
        }
    }
    for channel in &family.channels {
        emit_channel_constants(w, id, t, channel);
    }
    match form {
        GemmForm::FewRows(products) => few_rows::emit_constants(w, family, t, products),
        GemmForm::SharedRhs => shared_rhs::emit_constants(w, family, t),
        GemmForm::Whole | GemmForm::Split => family.generation.emit_gemm_constants(w, family, t),
    }
    w.blank();
}

fn emit_channel_constants(w: &mut SourceWriter, id: usize, t: &GemmTask, c: &PlacedChannel) {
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
        depth = c.depth,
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
        ChannelUse::ResidentLhs | ChannelUse::PlainRhs => {
            let [rows, cols] = match c.usage {
                ChannelUse::PlainRhs => {
                    let rows = match t.rhs {
                        RhsFormat::Plain => format!("K{id}_BK"),
                        RhsFormat::Mxfp4 => c.channel.shape[0].to_string(),
                    };
                    [rows, format!("K{id}_BN")]
                }
                _ => [format!("K{id}_BM"), format!("K{id}_BK")],
            };
            emit!(
                w,
                r#"
                comptime K{id}_{up}_SMEM_LAYOUT = row_major[{rows}, {cols}]()
                comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[{rows}], Idx[{cols}]), Coord(Idx[{rows}], Idx[{cols}]), is_k_major=True]
                "#
            );
        }
        ChannelUse::SwappedLhs => emit!(
            w,
            r#"
            comptime K{id}_{up}_SMEM_LAYOUT = tile_layout_k_major_typed[K{id}_{up}_DTYPE, K{id}_BM, {panel}, TensorMapSwizzle.SWIZZLE_128B]
            comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[K{id}_BM], Idx[{panel}]), Coord(Idx[K{id}_BM], Idx[{panel}]), is_k_major=True]
            "#
        ),
        ChannelUse::SwappedRhs => emit!(
            w,
            r#"
            comptime K{id}_{up}_SMEM_LAYOUT = tile_layout_mn_major_typed[K{id}_{up}_DTYPE, K{id}_BN, K{id}_BK, swapped_swizzle[K{id}_BN]()]
            comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[K{id}_BN], Idx[K{id}_BK]), Coord(Idx[K{id}_BK], Idx[swapped_panel[K{id}_BN]()]), is_k_major=False]
            "#
        ),
        ChannelUse::Side | ChannelUse::Out => {
            let rows = match c.channel.shape[0] {
                1 => "1".to_string(),
                _ => format!("K{id}_BM"),
            };
            emit!(
                w,
                r#"
                comptime K{id}_{up}_SMEM_LAYOUT = row_major[{rows}, K{id}_BN]()
                comptime K{id}_TMA_{up}_T = TMATensorTile[K{id}_{up}_DTYPE, Coord(Idx[{rows}], Idx[K{id}_BN]), Coord(Idx[{rows}], Idx[K{id}_BN]), is_k_major=True]
                "#
            );
        }
    }
}
