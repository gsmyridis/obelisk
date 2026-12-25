use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    input_err_noloc, input_error_noloc,
    op::Op,
    operation::Operation,
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use common::{DType, Dim, TypeExt, fmt_shape, impl_no_side_effects};

use crate::{interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ShapeError {
    #[error("matmul operands must have rank >= 1")]
    ScalarInput,
    #[error("matmul contracted dimensions differ: lhs has {lhs}, rhs has {rhs}")]
    InnerDimMismatch { lhs: Dim, rhs: Dim },
    #[error(
        "matmul batch dimensions at axis {axis} cannot broadcast: lhs has {lhs}, rhs has {rhs}"
    )]
    BatchDimMismatch { axis: usize, lhs: Dim, rhs: Dim },
}

// =======================================================================
// MatmulOp (`mkg.matmul`)
// =======================================================================

/// Matrix product of two tensors, with batch broadcasting.
///
/// The last two dimensions of each operand are the matrices:
/// `[.., M, K] @ [.., K, N] -> [.., M, N]`. Any leading dimensions are batch
/// dimensions and broadcast against each other, aligned from the right.
///
/// A rank-1 operand is read as a row `[1, K]` on the left or a column
/// `[K, 1]` on the right, and that extra `1` is dropped from the result:
///
/// ```text
/// [M, K]    @ [K, N] -> [M, N]
/// [K]       @ [K, N] -> [N]
/// [M, K]    @ [K]    -> [M]
/// [K]       @ [K]    -> []
/// [B, M, K] @ [K, N] -> [B, M, N]
/// ```
///
/// Shapes are checked at compile time, without guessing about symbols:
/// - The contracted dimensions `K` must be provably equal, i.e. the same
///   integer or the same symbol.
/// - A batch dimension broadcasts only if it is the literal `1`. Otherwise
///   both sides must be provably equal. A symbol is never assumed to be `1`,
///   so `[A, ..]` against `[B, ..]` is an error.
/// - Rank-0 operands are rejected.
///
/// The operands may have different dtypes; the result dtype is chosen by the
/// creator (e.g. `bf16 @ bf16 -> f32`). Operands and result share one device.
#[pliron_op(
    name = "mkg.matmul",
    format = "`(` operands(CharSpace(`,`)) `) : ` typesig",
    operands = (lhs: TensorType, rhs: TensorType),
    results = (res: TensorType),
    interfaces=[
        NOpdsInterface<2>,
        OneResultInterface,
        SingleDeviceInterface,
    ],
)]
#[derive(Debug)]
pub struct MatmulOp;

impl_no_side_effects!(MatmulOp);

impl MatmulOp {
    /// Creates `lhs @ rhs`, inferring the result shape from the operands.
    ///
    /// The result has dtype `result_dtype` and lives on the operands' device.
    /// The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an operand is not a tensor, if the operands are on
    /// different devices, or if their shapes are incompatible (see the op's
    /// documentation for the shape rules).
    pub fn new(
        ctx: &mut Context,
        lhs: Value,
        rhs: Value,
        result_dtype: DType,
    ) -> pliron::result::Result<Self> {
        let (shape, device) = {
            let lhs_ty = TensorType::of_value(ctx, lhs)?;
            let rhs_ty = TensorType::of_value(ctx, rhs)?;

            if lhs_ty.device() != rhs_ty.device() {
                return input_err_noloc!(
                    "operands must be on the same device: ({}, {})",
                    lhs_ty.device(),
                    rhs_ty.device()
                );
            }
            let shape = MatmulOp::compute_shape(lhs_ty.shape(), rhs_ty.shape())
                .map_err(|e| input_error_noloc!(e))?;
            (shape, lhs_ty.device())
        };

        let res_ty = TensorType::get(ctx, shape, result_dtype, device);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![res_ty.into()],
            vec![lhs, rhs],
            vec![],
            0,
        );
        Ok(Self { op })
    }

    fn compute_shape(lhs: &[Dim], rhs: &[Dim]) -> Result<Vec<Dim>, ShapeError> {
        if lhs.is_empty() || rhs.is_empty() {
            return Err(ShapeError::ScalarInput);
        }
        let (l, r) = expand_shapes(lhs, rhs);
        let full = l.len();

        // Inner dimensions must be provably equal.
        if l[full - 1] != r[full - 2] {
            return Err(ShapeError::InnerDimMismatch {
                lhs: l[full - 1].clone(),
                rhs: r[full - 2].clone(),
            });
        }
        let mut out = Vec::with_capacity(full);
        // Batch dimensions
        for axis in 0..full - 2 {
            if l[axis] == Dim::ONE {
                out.push(r[axis].clone());
            } else if r[axis] == Dim::ONE || l[axis] == r[axis] {
                out.push(l[axis].clone());
            } else {
                return Err(ShapeError::BatchDimMismatch {
                    axis,
                    lhs: l[axis].clone(),
                    rhs: r[axis].clone(),
                });
            }
        }
        // Matrix dimensions. A rank-1 input's paddid 1 is squeezed away.
        if lhs.len() != 1 {
            out.push(l[full - 2].clone());
        }
        if rhs.len() != 1 {
            out.push(r[full - 1].clone());
        }
        Ok(out)
    }
}

fn expand_shapes(lhs: &[Dim], rhs: &[Dim]) -> (Vec<Dim>, Vec<Dim>) {
    let len = lhs.len().max(rhs.len()).max(2);
    // `vector_axis_offset` is the offset from the right,
    // where a rank-1 shape's only dimension goes.
    //
    // # Example
    //
    // expand_shape([D], 1) -> [.., 1, D]
    // expand_shape([D], 2) -> [.., D, 1]
    let expand_shape = |shape: &[Dim], vector_axis_offset: usize| -> Vec<Dim> {
        let mut padded = vec![Dim::ONE; len];
        if shape.len() == 1 {
            padded[len - vector_axis_offset] = shape[0].clone();
        } else {
            padded[len - shape.len()..].clone_from_slice(shape)
        }
        padded
    };
    (expand_shape(lhs, 1), expand_shape(rhs, 2))
}

impl Verify for MatmulOp {
    fn verify(&self, ctx: &Context) -> pliron::result::Result<()> {
        let loc = self.loc(ctx);
        let lhs = TensorType::of_value(ctx, self.get_operand_lhs(ctx))?;
        let rhs = TensorType::of_value(ctx, self.get_operand_rhs(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;

        let expected = MatmulOp::compute_shape(lhs.shape(), rhs.shape())
            .map_err(|e| verify_error!(loc.clone(), e))?;
        if res.shape() != expected.as_slice() {
            return verify_err!(
                loc,
                "result shape {} does not match inferred shape {}",
                fmt_shape(res.shape()),
                fmt_shape(&expected)
            );
        }
        Ok(())
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::test::{parse_dims, parse_type, parse_values};
    use pliron::{result::ExpectOk, r#type::Typed};
    use rstest::rstest;

    #[rstest]
    #[case::matrix_matrix(&["4", "8"], &["8", "16"], &["4", "16"])]
    #[case::vector_vector(&["8"], &["8"], &[])]
    #[case::vector_matrix(&["8"], &["8", "16"], &["16"])]
    #[case::matrix_vector(&["4", "8"], &["8"], &["4"])]
    #[case::symbolic_batch_and_inner(&["B", "4", "K"], &["K", "16"], &["B", "4", "16"])]
    #[case::one_broadcasts_to_symbolic(&["1", "4", "8"], &["B", "8", "16"], &["B", "4", "16"])]
    #[case::vector_batched_matrix(&["8"], &["B", "8", "16"], &["B", "16"])]
    #[case::batched_matrix_vector(&["B", "4", "8"], &["8"], &["B", "4"])]
    #[case::multi_axis_broadcast(&["2", "1", "4", "8"], &["3", "8", "16"], &["2", "3", "4", "16"])]
    fn infers_shape(#[case] lhs: &[&str], #[case] rhs: &[&str], #[case] expected: &[&str]) {
        assert_eq!(
            MatmulOp::compute_shape(&parse_dims(lhs), &parse_dims(rhs)),
            Ok(parse_dims(expected))
        );
    }

    #[rstest]
    #[case::scalar_input(&[], &["8"], ShapeError::ScalarInput)]
    #[case::inner_dim_mismatch(
        &["4", "K"], &["J", "16"],
        ShapeError::InnerDimMismatch { lhs: Dim::sym("K"), rhs: Dim::sym("J") },
    )]
    #[case::batch_dim_mismatch(
        &["A", "4", "8"], &["B", "8", "16"],
        ShapeError::BatchDimMismatch { axis: 0, lhs: Dim::sym("A"), rhs: Dim::sym("B") },
    )]
    #[case::symbolic_vs_static_inner(
        &["4", "K"], &["8", "16"],
        ShapeError::InnerDimMismatch { lhs: Dim::sym("K"), rhs: Dim::Static(8) },
    )]
    #[case::symbolic_vs_static_batch(
        &["B", "4", "8"], &["8", "8", "16"],
        ShapeError::BatchDimMismatch { axis: 0, lhs: Dim::sym("B"), rhs: Dim::Static(8) },
    )]
    // `axis` counts positions in the rank-aligned shape: the mismatch is at
    // axis 1 of lhs but axis 0 of rhs, and is reported as axis 1.
    #[case::batch_axis_is_rank_aligned(
        &["2", "3", "4", "8"], &["5", "8", "16"],
        ShapeError::BatchDimMismatch { axis: 1, lhs: Dim::Static(3), rhs: Dim::Static(5) },
    )]
    fn rejects_shape(#[case] lhs: &[&str], #[case] rhs: &[&str], #[case] expected: ShapeError) {
        assert_eq!(
            MatmulOp::compute_shape(&parse_dims(lhs), &parse_dims(rhs)),
            Err(expected)
        );
    }

    #[test]
    fn new_infers_result_type() {
        let ctx = &mut Context::new();
        let v = parse_values(
            ctx,
            &[
                "mkg.tensor <[B, 4, K], bf16, gpu:0>",
                "mkg.tensor <[K, 16], bf16, gpu:0>",
            ],
        );
        let op = MatmulOp::new(ctx, v[0], v[1], DType::F32).expect_ok(ctx);

        let expected = parse_type(ctx, "mkg.tensor <[B, 4, 16], f32, gpu:0>");
        assert_eq!(op.get_result_res(ctx).get_type(ctx), expected);
        // Anything `new` builds must also pass the verifier.
        op.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
    }

    #[test]
    fn new_rejects_operands_on_different_devices() {
        let ctx = &mut Context::new();
        let v = parse_values(
            ctx,
            &[
                "mkg.tensor <[4, 8], f32, gpu:0>",
                "mkg.tensor <[8, 16], f32, gpu:1>",
            ],
        );
        assert!(MatmulOp::new(ctx, v[0], v[1], DType::F32).is_err());
    }

    /// Builds the op directly, bypassing `new`, to give it a bad result type.
    #[rstest]
    #[case::wrong_result_shape("mkg.tensor <[4, 17], f32, gpu:0>")]
    #[case::result_on_other_device("mkg.tensor <[4, 16], f32, gpu:1>")]
    fn verify_rejects_result_type(#[case] result: &str) {
        let ctx = &mut Context::new();
        let operands = parse_values(
            ctx,
            &[
                "mkg.tensor <[4, 8], f32, gpu:0>",
                "mkg.tensor <[8, 16], f32, gpu:0>",
            ],
        );
        let result = parse_type(ctx, result);
        let op = Operation::new(
            ctx,
            MatmulOp::get_concrete_op_info(),
            vec![result],
            operands,
            vec![],
            0,
        );
        assert!(op.deref(ctx).verify(ctx).is_err());
    }
}
