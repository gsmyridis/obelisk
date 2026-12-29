//! Where the channels of a GEMM live in SMEM, and the code that moves pages through them.
//!
//! A channel of `depth` pages is a ring. Each page has two mbarriers: "full", on which the
//! consumer of the page waits, and "empty", on which its producer waits. An mbarrier's phase
//! flips each time it completes, so a role that goes around the ring keeps a *cursor*: the
//! current page (`<label>_stage`) and the phase it waits for (`<label>_phase`).

use crate::{
    mojo,
    plan::{Channel, GemmTask, TaskCoord, TileInput, TileTransfer},
    source::{SourceWriter, emit},
    target::nvidia::{generation::Generation, limits::TMA_PAGE_ALIGN},
};

/// What the pages of a channel hold, which decides their layout and how often they are loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelUse {
    /// Left operand of every product: K-major, one page per stream step.
    Lhs,
    /// Right operand of one product: MN-major, one page per stream step.
    Rhs,
    /// Left operand of a Task with few rows: a row-major tile per stream step, all of which are in
    /// SMEM at the same time. There is one pair of mbarriers for all.
    ResidentLhs,
    /// Right operand of a product with few rows: row-major `[k, n]`, one page per stream step.
    PlainRhs,
    /// Like `ResidentLhs`, but K-major, for `multiply_swapped_pages`.
    SwappedLhs,
    /// Like `PlainRhs`, but MN-major, for `multiply_swapped_pages`.
    SwappedRhs,
    /// Row-major tile for the epilogue, loaded once per Task, after the stream.
    Side,
    /// Row-major tile of the result.
    Out,
}

impl ChannelUse {
    /// Whether it carries the right operand of a product.
    pub fn is_rhs(self) -> bool {
        matches!(self, Self::Rhs | Self::PlainRhs | Self::SwappedRhs)
    }
}

/// A channel with its place in the page pool, its mbarriers and its TMA descriptor.
pub struct PlacedChannel<'a> {
    /// `a`, `b0`, `b1`, ..., `s0`, ..., `out`: part of the name of every variable about it.
    pub label: String,
    pub usage: ChannelUse,
    pub channel: &'a Channel,
    /// Pages of the ring. At least as many as the plan asks for, which cannot cause a deadlock.
    pub depth: u32,
    pub transfer: &'a TileTransfer,
    /// Whether it loads weights, which no Task writes.
    pub is_weight: bool,
    /// Position among the family's TMA descriptors.
    pub descriptor: usize,
    /// Offset of its first page in the pool. In bytes, because the channels of one CTA may hold
    /// different dtypes.
    pool_offset: usize,
    /// Index of the "full" mbarrier of its first page. Those of the other pages follow.
    first_full: u32,
    /// Index of the "empty" mbarrier of its first page.
    first_empty: u32,
    /// Id of the Task family, which prefixes the names of its constants.
    pub id: usize,
}

/// Places the channels of `task` that have pages one after another, `out` last.
pub fn place_channels(task: &GemmTask, id: usize) -> Vec<PlacedChannel<'_>> {
    let mut channels = vec![(
        "a".to_string(),
        ChannelUse::Lhs,
        &task.a.channel,
        &task.a.load,
    )];
    for (i, b) in task.b.iter().enumerate() {
        channels.push((format!("b{i}"), ChannelUse::Rhs, &b.channel, &b.load));
    }
    for (i, s) in task.side.iter().enumerate() {
        channels.push((format!("s{i}"), ChannelUse::Side, &s.channel, &s.load));
    }
    channels.push(("out".to_string(), ChannelUse::Out, &task.out, &task.store));
    channels.retain(|(_, _, channel, _)| channel.depth > 0);

    let (mut pool_offset, mut mbarrier) = (0, 0);
    let mut placed = Vec::with_capacity(channels.len());
    for (descriptor, (label, usage, channel, transfer)) in channels.into_iter().enumerate() {
        placed.push(PlacedChannel {
            label,
            usage,
            channel,
            depth: channel.depth,
            transfer,
            is_weight: false,
            descriptor,
            pool_offset,
            first_full: mbarrier,
            first_empty: mbarrier + channel.depth,
            id,
        });
        // The plan counts pages without gaps. With tiles of at least 64 rows there are none.
        assert_eq!(page_stride(channel), channel.page_bytes(), "a gap");
        pool_offset += channel.total_bytes();
        mbarrier += 2 * channel.depth;
    }
    placed
}

/// Places the channels that a Task with few rows uses: the left operand, of which SMEM holds all
/// `num_steps` tiles, and then the right operands in rings of `depth` pages.
pub fn place_few_row_channels(
    task: &GemmTask,
    id: usize,
    [lhs, rhs]: [ChannelUse; 2],
    lhs_bytes: usize,
    depth: u32,
) -> Vec<PlacedChannel<'_>> {
    let mut placed = vec![PlacedChannel {
        label: "a".to_string(),
        usage: lhs,
        channel: &task.a.channel,
        depth: 1,
        transfer: &task.a.load,
        is_weight: false,
        descriptor: 0,
        pool_offset: 0,
        first_full: 0,
        first_empty: 1,
        id,
    }];
    let mut pool_offset = lhs_bytes;
    let mut mbarrier = 2;
    for (i, b) in task.b.iter().enumerate() {
        placed.push(PlacedChannel {
            label: format!("b{i}"),
            usage: rhs,
            channel: &b.channel,
            depth,
            transfer: &b.load,
            is_weight: false,
            descriptor: 1 + i,
            pool_offset,
            first_full: mbarrier,
            first_empty: mbarrier + depth,
            id,
        });
        pool_offset += depth as usize * page_stride(&b.channel);
        mbarrier += 2 * depth;
    }
    placed
}

/// Bytes from one page of `channel` to the next, which is more than a page has if TMA could not write
/// to the byte after it.
pub fn page_stride(channel: &Channel) -> usize {
    channel.page_bytes().next_multiple_of(TMA_PAGE_ALIGN)
}

/// The channels that move one page per stream step.
pub fn streamed<'c, 'a>(
    channels: &'c [PlacedChannel<'a>],
) -> impl Iterator<Item = &'c PlacedChannel<'a>> + Clone {
    channels.iter().filter(|c| c.is_streamed())
}

/// The channels that hold the tiles the epilogue reads.
pub fn sides<'c, 'a>(
    channels: &'c [PlacedChannel<'a>],
) -> impl Iterator<Item = &'c PlacedChannel<'a>> {
    channels.iter().filter(|c| c.usage == ChannelUse::Side)
}

/// Where the epilogue finds `side` in its buffer, which has `cols` columns, without SMEM: the element
/// that belongs to row `gr` and column `gc` of the result, whose own element is `goff`. The row in the
/// tile is `lr`.
pub fn side_element(side: &TileInput, cols: &str) -> String {
    let [row, col] = mojo::tile_origin(&side.load);
    if side.is_per_row() {
        format!("({row}) * {cols} + {col} + lr")
    } else if side.is_per_column() {
        match side.load.matrix {
            Some(_) => format!("({row}) * {cols} + gc"),
            None => "gc".to_string(),
        }
    } else {
        match side.load.offsets[0] {
            Some((TaskCoord::GridRow, _)) => "goff".to_string(),
            _ => format!("({row} + lr) * {cols} + gc"),
        }
    }
}

impl PlacedChannel<'_> {
    /// The label as it appears in the names of constants, such as `K<id>_PAGE_B0_BYTES`.
    pub fn upper(&self) -> String {
        self.label.to_uppercase()
    }

    fn is_streamed(&self) -> bool {
        matches!(
            self.usage,
            ChannelUse::Lhs | ChannelUse::Rhs | ChannelUse::PlainRhs | ChannelUse::SwappedRhs
        )
    }

    /// Where its current page starts in the pool, given an explicit stage expression.
    pub fn page_offset_at(&self, stage: &str) -> String {
        if self.is_streamed() || self.usage == ChannelUse::ResidentLhs {
            format!(
                "{} + {stage} * {}",
                self.pool_offset,
                page_stride(self.channel)
            )
        } else {
            self.pool_offset.to_string()
        }
    }

    /// Its TMA descriptor, used in place: TMA cannot read a copy on the stack.
    pub fn descriptor_ref(&self) -> String {
        format!(
            "descs.unsafe_offset(desc_at + {}).unsafe_bitcast[K{}_TMA_{}_T]()[]",
            self.descriptor,
            self.id,
            self.upper()
        )
    }

    /// The "full" mbarrier of its current page.
    pub fn full(&self) -> String {
        self.mbarrier(self.first_full)
    }

    /// The "full" mbarrier at an explicit stage expression.
    pub fn full_at(&self, stage: &str) -> String {
        format!("mbars[unsafe_offset={} + {stage}]", self.first_full)
    }

    /// The "empty" mbarrier of its current page.
    pub fn empty(&self) -> String {
        self.mbarrier(self.first_empty)
    }

    /// The "empty" mbarrier of an explicit stage expression (used when pipelining WGMMA releases).
    pub fn empty_at(&self, stage: &str) -> String {
        format!("mbars[unsafe_offset={} + {stage}]", self.first_empty)
    }

    fn mbarrier(&self, first: u32) -> String {
        if self.is_streamed() {
            format!("mbars[unsafe_offset={first} + {}_stage]", self.label)
        } else {
            format!("mbars[unsafe_offset={first}]")
        }
    }

    /// Where its tile starts in HBM. TMA counts from the innermost dimension, so the column
    /// comes first.
    pub fn tma_coords(&self) -> String {
        let [row, col] = mojo::tile_origin(self.transfer);
        format!("({col}, {row})")
    }

    /// Emits the initialization of its mbarriers, with `page` as the loop variable.
    ///
    /// An mbarrier counts the arrivals at it. One thread fills or drains a page on behalf of a
    /// service role, but every consumer thread arrives for itself. With few rows, one per warp
    /// does: a page then takes little time, and each arrival at an mbarrier waits for the others.
    /// How the products are done with
    /// a page depends on the generation.
    pub fn emit_init(
        &self,
        w: &mut SourceWriter,
        generation: &dyn Generation,
        t: &GemmTask,
        page: &str,
    ) {
        let consumers = format!("K{}_CONSUMER_THREADS", self.id);
        let one = "1".to_string();
        let (producers, consumers) = match self.usage {
            ChannelUse::Lhs | ChannelUse::Rhs => (one, generation.page_arrivals(self, t)),
            ChannelUse::PlainRhs => (one, t.consumer.warps.to_string()),
            ChannelUse::SwappedRhs | ChannelUse::SwappedLhs | ChannelUse::ResidentLhs => {
                (one.clone(), one)
            }
            ChannelUse::Side => (one, consumers),
            ChannelUse::Out => (consumers, one),
        };
        emit!(
            w,
            r#"
            comptime for {page} in range(K{id}_DEPTH_{up}):
                mbars[unsafe_offset={full} + {page}].init({producers})
                mbars[unsafe_offset={empty} + {page}].init({consumers})
            "#,
            id = self.id,
            up = self.upper(),
            full = self.first_full,
            empty = self.first_empty,
        );
    }

    /// Emits a cursor at the first page, waiting for `phase`. A fresh mbarrier is in phase 0, so
    /// waiting for 1 returns at once, as it must for a producer that finds every page empty.
    pub fn emit_cursor(&self, w: &mut SourceWriter, phase: u32) {
        let label = &self.label;
        if self.is_streamed() {
            emit!(w, "var {label}_stage = 0");
        }
        emit!(w, "var {label}_phase: UInt32 = {phase}");
    }

    /// Emits the step of the cursor to the next page (or phase flip for single-page channels).
    pub fn emit_advance(&self, w: &mut SourceWriter) {
        if self.is_streamed() {
            emit!(
                w,
                r#"
                {label}_stage += 1
                if {label}_stage == K{id}_DEPTH_{up}:
                    {label}_stage = 0
                    {label}_phase ^= 1
                "#,
                label = self.label,
                id = self.id,
                up = self.upper(),
            );
        } else {
            emit!(w, "{}_phase ^= 1", self.label);
        }
    }

    /// Emits `smem_<label>`, its page at an explicit stage expression, as a tile.
    pub fn emit_tile_at(&self, w: &mut SourceWriter, stage: &str) {
        emit!(
            w,
            "var smem_{label} = TileTensor(pages.unsafe_offset({offset}).unsafe_bitcast[Scalar[K{id}_{up}_DTYPE]](), K{id}_{up}_SMEM_LAYOUT)",
            label = self.label,
            offset = self.page_offset_at(stage),
            id = self.id,
            up = self.upper(),
        );
    }

    /// Emits `smem_<label>`, its current page as a tile.
    pub fn emit_tile(&self, w: &mut SourceWriter) {
        self.emit_tile_at(w, &format!("{}_stage", self.label));
    }

    /// Emits the load of one page: `ch_acquire`, `load_async` and `ch_push_async`. TMA itself
    /// completes the "full" mbarrier when the last byte arrives.
    pub fn emit_load(&self, w: &mut SourceWriter) {
        emit!(w, "{}.wait({}_phase)", self.empty(), self.label);
        self.emit_tile(w);
        // The next step reads a weight again only after it has long left L2, so L2 should drop it first
        // and keep the results that other Tasks are about to read. Tasks that read the same weights at
        // about the same time, such as rows that pick the same expert, were still faster this way.
        let policy = if self.is_weight {
            "[eviction_policy=CacheEviction.EVICT_FIRST]"
        } else {
            ""
        };
        emit!(
            w,
            r#"
            {full}.expect_bytes(K{id}_PAGE_{up}_BYTES)
            {descriptor}.async_copy{policy}(smem_{label}, {full}, {at})
            "#,
            full = self.full(),
            id = self.id,
            up = self.upper(),
            descriptor = self.descriptor_ref(),
            label = self.label,
            at = self.tma_coords(),
        );
        self.emit_advance(w);
    }
}
