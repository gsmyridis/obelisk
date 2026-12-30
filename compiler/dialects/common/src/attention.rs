//! The hyperparameters of grouped-query decode attention, shared by `mkg.decode_attention` and
//! `mkt.decode_attn`.

use std::{
    fmt,
    hash::{Hash, Hasher},
};

use pliron::{
    builtin::attributes::FPDoubleAttr,
    combine::{Parser, attempt, optional, token},
    impl_printable_for_display,
    irfmt::parsers::spaced,
    parsable::{Parsable, ParseResult, StateStream},
};
use thiserror::Error;

use crate::{DType, Dim, fmt_shape};

/// Hyperparameters of decode attention with grouped queries.
///
/// Grouped-query attention has fewer key/value heads than query heads, so
/// [`group_size`](Self::group_size) query heads read the same keys and values. In the IR:
///
/// ```text
/// <heads = 16, kv_heads = 8, head_dim = 128, scale = 0.08838834764831845, eps = 1e-6>
/// <heads = 64, kv_heads = 8, head_dim = 64, scale = 0.125, eps = 1e-6, window = 128>
/// <heads = 24, kv_heads = 8, head_dim = 128, scale = 0.08838834764831845, eps = 1e-6, unrotated>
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
    /// How many tokens a query attends to at most: the new one and those right before it. `None`
    /// means all of them.
    pub sliding_window: Option<i64>,
    /// Whether queries and keys are rotated by their positions (RoPE). In a model without it, other
    /// layers tell tokens at different positions apart.
    pub is_rotated: bool,
}

impl AttentionConfig {
    /// Collects the hyperparameters of attention to all tokens, with RoPE. Nothing is checked until
    /// [`validate`](Self::validate).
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
            sliding_window: None,
            is_rotated: true,
        }
    }

    /// The same attention, but only to the last `sliding_window` tokens if that is given.
    pub const fn with_sliding_window(self, sliding_window: Option<i64>) -> Self {
        Self {
            sliding_window,
            ..self
        }
    }

    /// The same attention, with RoPE or without it.
    pub const fn with_rotation(self, is_rotated: bool) -> Self {
        Self { is_rotated, ..self }
    }

    /// How many inputs are always there. See [`check_inputs`](Self::check_inputs).
    pub const fn num_inputs(self) -> usize {
        if self.is_rotated { 6 } else { 4 }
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
        if self.sliding_window.is_some_and(|tokens| tokens <= 0) {
            return Err("sliding_window must be > 0");
        }
        Ok(())
    }

    /// Checks the shapes and dtypes of the inputs against the config and each other. They are, in
    /// order:
    ///
    /// | Input     | Shape                                                   | Dtype           |
    /// | --------- | ------------------------------------------------------- | --------------- |
    /// | `qkv`     | `[B, qkv_dim]`                                          | floating point  |
    /// | `k_cache` | `[B, S_max, kv_dim]`, or `[S_max, kv_dim]`              | that of `qkv`   |
    /// | `v_cache` | that of `k_cache`                                       | that of `qkv`   |
    /// | `cos`     | `[S_max, head_dim / 2]`, only with RoPE                 | `f32`           |
    /// | `sin`     | `[S_max, head_dim / 2]`, only with RoPE                 | `f32`           |
    /// | `pos`     | `[B]`                                                   | `si32`          |
    /// | `q_norm`  | `[head_dim]`, optional                                  | that of `qkv`   |
    /// | `k_norm`  | `[head_dim]`, optional                                  | that of `qkv`   |
    /// | `sinks`   | `[num_heads]`, optional                                 | that of `qkv`   |
    ///
    /// With a cache `[S_max, kv_dim]` all rows belong to one sequence, whatever their number. A cache of
    /// several sequences may have fewer of them than there are rows, as [`rows_per_sequence`] says.
    ///
    /// Returns `B` and the dtype of `qkv`, which are also those of the result.
    ///
    /// # Errors
    ///
    /// Returns the first input that does not fit.
    ///
    /// # Panics
    ///
    /// Panics if there are fewer than [`num_inputs`](Self::num_inputs), or more than [`OptionalInputs`] knows.
    pub fn check_inputs(
        self,
        inputs: &[(Vec<Dim>, DType)],
    ) -> Result<(Dim, DType), AttentionInputErr> {
        let (required, optional) = inputs.split_at(self.num_inputs());
        let [qkv, k_cache, v_cache, tables @ .., pos] = required else {
            unreachable!("attention has at least 4 inputs");
        };
        let optional: Vec<_> = optional.iter().collect();
        let OptionalInputs { qk_norm, sinks } =
            OptionalInputs::of(&optional).expect("the caller checks the number of inputs");
        let mismatch = |name, expected| Err(AttentionInputErr { name, expected });

        let dtype = qkv.1;
        let batch = match &qkv.0[..] {
            [batch, cols] if *cols == Dim::Static(self.qkv_dim()) && dtype.is_float() => batch,
            _ => return mismatch("qkv", format!("[B, {}] float", self.qkv_dim())),
        };
        let kv = Dim::Static(self.kv_dim());
        let s_max = match &k_cache.0[..] {
            [sequences @ .., s_max, cols]
                if *cols == kv && rows_per_sequence(batch, sequences).is_some() =>
            {
                s_max
            }
            _ => return mismatch("k_cache", format!("[{batch}, S_max, {kv}] {dtype}")),
        };

        // A step reads row `pos` of the rotation tables, so they need a row for every position that
        // the caches have.
        let angles = [s_max.clone(), Dim::Static(self.head_dim / 2)];
        let gain = [Dim::Static(self.head_dim)];
        let per_head = [Dim::Static(self.num_heads)];
        let expected = [
            ("k_cache", Some(k_cache), &k_cache.0[..], dtype),
            ("v_cache", Some(v_cache), &k_cache.0, dtype),
            ("cos", tables.first(), &angles, DType::F32),
            ("sin", tables.last(), &angles, DType::F32),
            ("pos", Some(pos), std::slice::from_ref(batch), DType::SI32),
            ("q_norm", qk_norm.map(|(q, _)| q), &gain, dtype),
            ("k_norm", qk_norm.map(|(_, k)| k), &gain, dtype),
            ("sinks", sinks, &per_head, dtype),
        ];
        for (name, found, shape, dtype) in expected {
            if found.is_some_and(|found| found.0 != shape || found.1 != dtype) {
                return mismatch(name, format!("{} {dtype}", fmt_shape(shape)));
            }
        }
        Ok((batch.clone(), dtype))
    }
}

/// How many of `rows` belong to each sequence of a state, such as a KV cache, whose leading dimensions are
/// `sequences`. `None` if they cannot be spread evenly.
///
/// The rows of a sequence are consecutive tokens, and come before those of the next one. Without a leading
/// dimension there is one sequence. In a decode step each has one row, and in a chunk of prompts several.
pub fn rows_per_sequence(rows: &Dim, sequences: &[Dim]) -> Option<Dim> {
    match (rows, sequences) {
        (_, []) => Some(rows.clone()),
        (_, [count]) if count == rows => Some(Dim::ONE),
        (&Dim::Static(rows), &[Dim::Static(count)]) if count > 0 && rows % count == 0 => {
            Some(Dim::Static(rows / count))
        }
        _ => None,
    }
}

/// The inputs of attention that not every model has. They come after the others, in this order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptionalInputs<T> {
    /// The gains of the RMSNorm over each query head and over each key head.
    pub qk_norm: Option<(T, T)>,
    /// For every query head, the score of a token that does not exist. Its value is zero, so it
    /// only takes weight from the others and lets a head attend to nothing much. The scale does
    /// not apply to it.
    pub sinks: Option<T>,
}

impl<T: Copy> OptionalInputs<T> {
    /// Tells the inputs apart by their number, or returns `None` if there cannot be as many.
    pub fn of(inputs: &[T]) -> Option<Self> {
        let (qk_norm, sinks) = match *inputs {
            [] => (None, None),
            [sinks] => (None, Some(sinks)),
            [q, k] => (Some((q, k)), None),
            [q, k, sinks] => (Some((q, k)), Some(sinks)),
            _ => return None,
        };
        Some(Self { qk_norm, sinks })
    }

    /// Those that are there, in the order in which [`of`](Self::of) takes them.
    pub fn iter(self) -> impl Iterator<Item = T> {
        let gains = self.qk_norm.into_iter().flat_map(|(q, k)| [q, k]);
        gains.chain(self.sinks)
    }
}

/// An input of attention that does not fit the config or the other inputs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("`{name}` must be {expected}")]
pub struct AttentionInputErr {
    pub name: &'static str,
    pub expected: String,
}

impl PartialEq for AttentionConfig {
    fn eq(&self, other: &Self) -> bool {
        self.num_heads == other.num_heads
            && self.num_kv_heads == other.num_kv_heads
            && self.head_dim == other.head_dim
            && self.scale.to_bits() == other.scale.to_bits()
            && self.rms_norm_eps.to_bits() == other.rms_norm_eps.to_bits()
            && self.sliding_window == other.sliding_window
            && self.is_rotated == other.is_rotated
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
        self.sliding_window.hash(state);
        self.is_rotated.hash(state);
    }
}

impl_printable_for_display!(AttentionConfig);

impl fmt::Display for AttentionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<heads = {}, kv_heads = {}, head_dim = {}, scale = {:?}, eps = {:?}",
            self.num_heads, self.num_kv_heads, self.head_dim, self.scale, self.rms_norm_eps,
        )?;
        if let Some(tokens) = self.sliding_window {
            write!(f, ", window = {tokens}")?;
        }
        if !self.is_rotated {
            write!(f, ", unrotated")?;
        }
        write!(f, ">")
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
            .and(optional(attempt(token(',').with(int_field("window")))))
            .and(optional(token(',').with(spaced(string("unrotated")))))
            .skip(spaced(token('>')))
            .map(
                |(
                    (((((num_heads, num_kv_heads), head_dim), scale), eps), sliding_window),
                    unrotated,
                )| Self {
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    scale: scale.into(),
                    rms_norm_eps: eps.into(),
                    sliding_window,
                    is_rotated: unrotated.is_none(),
                },
            )
            .parse_stream(state_stream)
            .into()
    }
}
