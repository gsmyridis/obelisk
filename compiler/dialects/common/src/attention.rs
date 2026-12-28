//! The hyperparameters of grouped-query decode attention, shared by `mkg.attention` and
//! `mkt.decode_attn`.

use std::{
    fmt,
    hash::{Hash, Hasher},
};

use pliron::{
    builtin::attributes::FPDoubleAttr,
    combine::{Parser, token},
    impl_printable_for_display,
    irfmt::parsers::spaced,
    parsable::{Parsable, ParseResult, StateStream},
};

/// Hyperparameters of decode attention with grouped queries and rotary position embedding.
///
/// Grouped-query attention has fewer key/value heads than query heads, so
/// [`group_size`](Self::group_size) query heads read the same keys and values. In the IR:
///
/// ```text
/// <heads = 16, kv_heads = 8, head_dim = 128, scale = 0.08838834764831845, eps = 1e-6>
/// ```
///
/// Two configurations are equal when their floats have the same bits. IR attributes must
/// implement `Eq` and `Hash`, which `f64` does not.
#[derive(Debug, Clone, Copy)]
pub struct AttentionConfig {
    /// Number of query heads.
    pub num_heads: i64,
    /// Number of key/value heads. Divides `num_heads`.
    pub num_kv_heads: i64,
    /// Elements per head. Even, because rotary embedding rotates pairs of elements.
    pub head_dim: i64,
    /// Factor applied to `Q K^T` before the softmax, usually `1 / sqrt(head_dim)`.
    pub scale: f64,
    /// Epsilon of the RMSNorm over each query and key head. Unused by an op without those norms.
    pub rms_norm_eps: f64,
}

impl AttentionConfig {
    /// Collects the hyperparameters. Nothing is checked until [`validate`](Self::validate).
    pub const fn new(
        num_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
        scale: f64,
        rms_norm_eps: f64,
    ) -> Self {
        Self {
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            rms_norm_eps,
        }
    }

    /// Number of query heads that share one key/value head.
    pub const fn group_size(self) -> i64 {
        self.num_heads / self.num_kv_heads
    }

    /// Columns of the operand that holds queries, keys and values side by side.
    pub const fn qkv_dim(self) -> i64 {
        (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
    }

    /// Columns of the result: all query heads side by side.
    pub const fn out_dim(self) -> i64 {
        self.num_heads * self.head_dim
    }

    /// Elements one position takes in the key cache, and in the value cache.
    pub const fn kv_dim(self) -> i64 {
        self.num_kv_heads * self.head_dim
    }

    /// Checks the invariants stated on the fields. The other methods rely on them.
    ///
    /// # Errors
    ///
    /// Returns the first violated rule. The dialects' attributes add their own name to it.
    pub fn validate(self) -> Result<(), &'static str> {
        if self.num_heads <= 0 {
            return Err("num_heads must be > 0");
        }
        if self.num_kv_heads <= 0 {
            return Err("num_kv_heads must be > 0");
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err("num_heads must be a multiple of num_kv_heads");
        }
        if self.head_dim <= 0 || self.head_dim % 2 != 0 {
            return Err("head_dim must be a positive even integer");
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err("scale must be finite and > 0");
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err("rms_norm_eps must be finite and > 0");
        }
        Ok(())
    }
}

impl PartialEq for AttentionConfig {
    fn eq(&self, other: &Self) -> bool {
        self.num_heads == other.num_heads
            && self.num_kv_heads == other.num_kv_heads
            && self.head_dim == other.head_dim
            && self.scale.to_bits() == other.scale.to_bits()
            && self.rms_norm_eps.to_bits() == other.rms_norm_eps.to_bits()
    }
}

impl Eq for AttentionConfig {}

impl Hash for AttentionConfig {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.num_heads.hash(state);
        self.num_kv_heads.hash(state);
        self.head_dim.hash(state);
        self.scale.to_bits().hash(state);
        self.rms_norm_eps.to_bits().hash(state);
    }
}

impl_printable_for_display!(AttentionConfig);

impl fmt::Display for AttentionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<heads = {}, kv_heads = {}, head_dim = {}, scale = {:?}, eps = {:?}>",
            self.num_heads, self.num_kv_heads, self.head_dim, self.scale, self.rms_norm_eps,
        )
    }
}

impl Parsable for AttentionConfig {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        use pliron::combine::parser::char::string;
        let int_field = |label: &'static str| {
            spaced(string(label))
                .with(spaced(token('=')))
                .with(spaced(i64::parser(())))
        };
        let fp_field = |label: &'static str| {
            spaced(string(label))
                .with(spaced(token('=')))
                .with(spaced(FPDoubleAttr::parser(())))
        };

        spaced(token('<'))
            .with(int_field("heads"))
            .skip(spaced(token(',')))
            .and(int_field("kv_heads"))
            .skip(spaced(token(',')))
            .and(int_field("head_dim"))
            .skip(spaced(token(',')))
            .and(fp_field("scale"))
            .skip(spaced(token(',')))
            .and(fp_field("eps"))
            .skip(spaced(token('>')))
            .map(
                |((((num_heads, num_kv_heads), head_dim), scale), eps)| Self {
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    scale: scale.into(),
                    rms_norm_eps: eps.into(),
                },
            )
            .parse_stream(state_stream)
            .into()
    }
}
