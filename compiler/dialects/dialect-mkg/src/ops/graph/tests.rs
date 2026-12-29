use super::*;
use crate::ops::ReluOp;
use common::test::{parse_type, parse_values};
use pliron::{builtin::ops::FuncOp, result::ExpectOk};

const X: &str = "mkg.tensor <[B, 4096], f16, gpu:0>";

/// A graph with the given inputs and an empty body.
fn graph(ctx: &mut Context, inputs: &[&str]) -> GraphOp {
    let inputs = inputs.iter().map(|t| parse_type(ctx, t)).collect();
    GraphOp::new(ctx, ident!("g"), inputs).expect_ok(ctx)
}

/// Appends `relu(value)` to the graph body, with result type `result`.
/// Built raw so the result type can be one `ReluOp::new` would not pick.
fn append_relu(ctx: &mut Context, graph: GraphOp, value: Value, result: &str) -> Value {
    let result = parse_type(ctx, result);
    let op = Operation::new(
        ctx,
        ReluOp::get_concrete_op_info(),
        vec![result],
        vec![value],
        vec![],
        0,
    );
    op.insert_at_back(graph.get_entry_block(ctx), ctx);
    op.deref(ctx).get_result(0)
}

fn input(ctx: &Context, graph: GraphOp, index: usize) -> Value {
    graph.get_entry_block(ctx).deref(ctx).get_argument(index)
}

/// Runs only the graph's own verifier, not those of the ops in its body,
/// so that a body op's own checks cannot mask the graph's.
fn graph_error(ctx: &Context, graph: GraphOp) -> GraphErr {
    let err = graph
        .verify(ctx)
        .expect_err("the graph verifier should reject");
    err.err
        .downcast_ref::<GraphErr>()
        .unwrap_or_else(|| panic!("expected a GraphErr, got: {}", err.err))
        .clone()
}

#[test]
fn verify_rejects_output_types_differing_from_signature() {
    let ctx = &mut Context::new();
    let g = graph(ctx, &[X]);
    let x = input(ctx, g, 0);
    g.set_output(ctx, vec![x]).expect_ok(ctx);
    let inputs = g.input_types(ctx);
    let wrong = parse_type(ctx, "mkg.tensor <[B, 4096], f32, gpu:0>");
    g.set_signature(ctx, inputs, vec![wrong]);

    assert_eq!(graph_error(ctx, g), GraphErr::OutputTypesMismatch);
}

/// E.g. a pass that changes an input's type in the signature but not on
/// the block argument.
#[test]
fn verify_rejects_entry_args_differing_from_signature() {
    let ctx = &mut Context::new();
    let g = graph(ctx, &[X]);
    let x = input(ctx, g, 0);
    g.set_output(ctx, vec![x]).expect_ok(ctx);
    let x_ty = parse_type(ctx, X);
    let other = parse_type(ctx, "mkg.tensor <[B, 4096], f32, gpu:0>");
    g.set_signature(ctx, vec![other], vec![x_ty]);

    assert_eq!(graph_error(ctx, g), GraphErr::EntryArgsMismatch);
}

#[test]
fn verify_rejects_non_tensor_input() {
    let ctx = &mut Context::new();
    let g = graph(ctx, &[X]);
    let x = input(ctx, g, 0);
    g.set_output(ctx, vec![x]).expect_ok(ctx);
    let int = parse_type(ctx, "builtin.integer si64");
    let x_ty = parse_type(ctx, X);
    g.set_signature(ctx, vec![int], vec![x_ty]);

    assert_eq!(graph_error(ctx, g), GraphErr::NonTensorInput { index: 0 });
}

/// `N` appears in a body op's result and in the graph's result, but no
/// input binds it, so its size would be unknown at launch.
#[test]
fn verify_rejects_symbol_not_bound_by_inputs() {
    let ctx = &mut Context::new();
    let g = graph(ctx, &[X]);
    let x = input(ctx, g, 0);
    let y = append_relu(ctx, g, x, "mkg.tensor <[N, 4096], f16, gpu:0>");
    g.set_output(ctx, vec![y]).expect_ok(ctx);

    assert_eq!(
        graph_error(ctx, g),
        GraphErr::UnboundSymbol {
            symbol: ident!("N")
        }
    );
}

#[test]
fn verify_rejects_value_defined_outside_graph() {
    let ctx = &mut Context::new();
    let outer = parse_values(ctx, &[X])[0];
    let g = graph(ctx, &[X]);
    let y = append_relu(ctx, g, outer, X);
    g.set_output(ctx, vec![y]).expect_ok(ctx);

    assert!(matches!(
        graph_error(ctx, g),
        GraphErr::UsesOuterValue { .. }
    ));
}

/// Such an op would read the elements as if each had an address of its own.
#[test]
fn verify_rejects_elementwise_op_on_packed_value() {
    let ctx = &mut Context::new();
    let packed = "mkg.tensor <[4096, 64], mxfp4, gpu:0>";
    let g = graph(ctx, &[packed]);
    let w = input(ctx, g, 0);
    let y = append_relu(ctx, g, w, packed);
    g.set_output(ctx, vec![y]).expect_ok(ctx);

    let dtype = DType::MXFP4;
    assert_eq!(graph_error(ctx, g), GraphErr::PackedValue { dtype });
}

#[test]
fn verify_rejects_output_outside_graph() {
    let ctx = &mut Context::new();
    let x_ty = parse_type(ctx, X);
    let func_ty = FunctionType::get(ctx, vec![x_ty], vec![]);
    let func = FuncOp::new(ctx, ident!("f"), func_ty);
    let block = func.get_entry_block(ctx);
    let x = block.deref(ctx).get_argument(0);
    let op = Operation::new(
        ctx,
        OutputOp::get_concrete_op_info(),
        vec![],
        vec![x],
        vec![],
        0,
    );
    op.insert_at_back(block, ctx);

    let err = op.deref(ctx).verify(ctx).expect_err("should reject");
    assert_eq!(
        err.err.downcast_ref::<GraphErr>(),
        Some(&GraphErr::OutputOutsideGraph)
    );
}
