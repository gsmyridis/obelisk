//! The elementwise functions, and how an op says which of them it computes.
//!
//! `mkg`, `mkf` and `mkt` each have one op per function, on tensors, fields and tiles. All of them
//! implement [`ElementwiseKindInterface`], so a lowering turns any of them into its own op of the
//! same kind, without naming one.
//!
//! A new function takes a variant here, an op in the `elementwise` files of each dialect and in their
//! [`impl_elementwise_ops!`](crate::impl_elementwise_ops), a Mojo function of the same name in the
//! `runtime` package, and one in the front end.

use pliron::{
    context::{Context, Ptr},
    derive::op_interface,
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
};

/// An elementwise function of one or two operands of the result's dtype. Casts are not among them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElementwiseKind {
    Unary(UnaryKind),
    Binary(BinaryKind),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryKind {
    /// `max(x, 0)`.
    Relu,
    /// `x / (1 + exp(-x))`.
    Silu,
    /// `1 / sqrt(x)`.
    Rsqrt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryKind {
    Add,
    Mul,
    /// The smaller one.
    Min,
    /// The larger one.
    Max,
}

impl UnaryKind {
    const ALL: [Self; 3] = [Self::Relu, Self::Silu, Self::Rsqrt];

    /// Its name in the front end, in the names of ops, and in emitted Mojo.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Relu => "relu",
            Self::Silu => "silu",
            Self::Rsqrt => "rsqrt",
        }
    }

    /// Inverse of [`name`](Self::name).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }
}

impl BinaryKind {
    const ALL: [Self; 4] = [Self::Add, Self::Mul, Self::Min, Self::Max];

    /// Its name in the front end and in the names of ops.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Mul => "mul",
            Self::Min => "min",
            Self::Max => "max",
        }
    }

    /// Inverse of [`name`](Self::name).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }
}

/// An op that computes one [`ElementwiseKind`].
#[op_interface]
pub trait ElementwiseKindInterface {
    fn kind(&self) -> ElementwiseKind;

    fn verify(_op: &dyn Op, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// The function that `op` computes, or `None` if it is another op.
pub fn elementwise_kind(ctx: &Context, op: Ptr<Operation>) -> Option<ElementwiseKind> {
    let op = Operation::get_op_dyn(op, ctx);
    op_cast::<dyn ElementwiseKindInterface>(&*op).map(|op| op.kind())
}

/// Says which op of a dialect computes each [`ElementwiseKind`]. Implements
/// [`ElementwiseKindInterface`] for them, and `build_elementwise`, which creates the op of a kind.
///
/// ```text
/// impl_elementwise_ops! {
///     Unary { Relu => ReluOp, Silu => SiluOp, Rsqrt => RsqrtOp }
///     Binary { Add => AddOp, Mul => MulOp, Min => MinOp, Max => MaxOp }
/// }
/// ```
#[macro_export]
macro_rules! impl_elementwise_ops {
    (
        Unary { $($unary:ident => $unary_op:ty),* $(,)? }
        Binary { $($binary:ident => $binary_op:ty),* $(,)? }
    ) => {
        $($crate::impl_elementwise_ops!(@interface Unary, UnaryKind::$unary, $unary_op);)*
        $($crate::impl_elementwise_ops!(@interface Binary, BinaryKind::$binary, $binary_op);)*

        /// Creates the op of this `kind` on the first one or two of `args`. The new op is not
        /// inserted into any block.
        ///
        /// # Errors
        ///
        /// Returns an error if the op does not take operands of these types.
        ///
        /// # Panics
        ///
        /// Panics if `args` has fewer values than `kind` has operands.
        pub fn build_elementwise(
            ctx: &mut ::pliron::context::Context,
            kind: $crate::elementwise::ElementwiseKind,
            args: &[::pliron::value::Value],
        ) -> ::pliron::result::Result<::pliron::context::Ptr<::pliron::operation::Operation>> {
            use ::pliron::op::Op as _;
            use $crate::elementwise::{BinaryKind, ElementwiseKind, UnaryKind};
            Ok(match kind {
                $(ElementwiseKind::Unary(UnaryKind::$unary) => {
                    <$unary_op>::new(ctx, args[0])?.get_operation()
                })*
                $(ElementwiseKind::Binary(BinaryKind::$binary) => {
                    <$binary_op>::new(ctx, args[0], args[1])?.get_operation()
                })*
            })
        }
    };
    (@interface $arity:ident, $kinds:ident::$kind:ident, $op:ty) => {
        #[::pliron::derive::op_interface_impl]
        impl $crate::elementwise::ElementwiseKindInterface for $op {
            fn kind(&self) -> $crate::elementwise::ElementwiseKind {
                $crate::elementwise::ElementwiseKind::$arity(
                    $crate::elementwise::$kinds::$kind,
                )
            }
        }
    };
}
