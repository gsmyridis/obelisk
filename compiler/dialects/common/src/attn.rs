//! Shared configuration for grouped-query decode attention (`mkg.attention`, `mkt.decode_attn`).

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

/// Static hyperparameters of a grouped-query decode attention op with RoPE
/// and optional per-head QK RMSNorm (Qwen3 vs. Llama-3).
#[derive(Debug, Clone, Copy)]
pub struct AttnConfig {
    pub num_heads: i64,
    pub num_kv_heads: i64,
    pub head_dim: i64,
    pub scale: f64,
    pub rms_norm_eps: f64,
}

impl AttnConfig {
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

    /// Number of query heads sharing one KV head (`num_heads / num_kv_heads`).
    pub const fn group_size(self) -> i64 {
        self.num_heads / self.num_kv_heads
    }

    /// Column width of the packed `[Q, K, V]` input tensor.
    pub const fn qkv_dim(self) -> i64 {
        (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
    }

    /// Column width of the attention output tensor (`num_heads * head_dim`).
    pub const fn out_dim(self) -> i64 {
        self.num_heads * self.head_dim
    }

    /// Column width of one KV cache tensor (`num_kv_heads * head_dim`).
    pub const fn kv_dim(self) -> i64 {
        self.num_kv_heads * self.head_dim
    }

    /// Validates all positive/divisibility/finiteness invariants.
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

impl PartialEq for AttnConfig {
    fn eq(&self, other: &Self) -> bool {
        self.num_heads == other.num_heads
            && self.num_kv_heads == other.num_kv_heads
            && self.head_dim == other.head_dim
            && self.scale.to_bits() == other.scale.to_bits()
            && self.rms_norm_eps.to_bits() == other.rms_norm_eps.to_bits()
    }
}

impl Eq for AttnConfig {}

impl Hash for AttnConfig {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.num_heads.hash(state);
        self.num_kv_heads.hash(state);
        self.head_dim.hash(state);
        self.scale.to_bits().hash(state);
        self.rms_norm_eps.to_bits().hash(state);
    }
}

impl_printable_for_display!(AttnConfig);

impl fmt::Display for AttnConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<heads = {}, kv_heads = {}, head_dim = {}, scale = {:?}, eps = {:?}>",
            self.num_heads, self.num_kv_heads, self.head_dim, self.scale, self.rms_norm_eps,
        )
    }
}

impl Parsable for AttnConfig {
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
