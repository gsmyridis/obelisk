//! What Blackwell refuses that Hopper accepts. `obelisk/tests` compiles what is emitted, and the
//! tests of [`hopper`](crate::target::hopper) cover the checks that both share.

use std::collections::HashSet;

use dialect_mkt::{BoundExpr, GraphOp, RoleBudget, warp_specialize_graph};
use pliron::{context::Context, operation::Operation, parsable::parse_from_str, result::ExpectOk};
use rstest::rstest;

use super::{Blackwell, policy::many_row_configs};
use crate::{
    extract::extract_plan,
    plan::{GemmTask, TaskFamily},
    target::nvidia::{
        emit::gemm::few_rows::{self, FewRowProducts},
        generation::Generation,
    },
};

/// Two chained matrix products. The first Task family has the roles of a Hopper GPU, and the
/// second has none yet.
const TWO_LAYER: &str =
    include_str!("../../../../dialects/dialect-mkt/src/verify/testdata/two_layer.mkt");

/// The second product of [`TWO_LAYER`] with the roles that Blackwell's own policy gives it.
fn accepted_task() -> GemmTask {
    let ctx = &mut Context::new();
    let op = parse_from_str(Operation::top_level_parser(), ctx, TWO_LAYER).expect_ok(ctx);
    let graph = Operation::get_op::<GraphOp>(op, ctx).expect("mkt.graph");
    warp_specialize_graph(ctx, graph, &many_row_configs().warps).expect_ok(ctx);
    let plan = extract_plan(ctx, graph).unwrap();
    let last = plan.tasks.last().and_then(TaskFamily::as_gemm);
    last.expect("a product").clone()
}

/// Each case would compile, and then be wrong on the GPU:
///
/// - a second consumer warpgroup arrives for pages that the mbarriers do not expect,
/// - a product with other rows does not have the layout that the threads read it in,
/// - columns beyond 512 are never allocated, so the kernel waits for them forever,
/// - a thread that needs more than 256 registers spills.
#[rstest]
#[case::two_consumer_warpgroups(|t: &mut GemmTask| t.consumer.warps = 8)]
#[case::rows_of_no_mma(|t: &mut GemmTask| t.bm = 256)]
#[case::more_columns_than_tensor_memory(|t: &mut GemmTask| t.b = vec![t.b[0].clone(); 5])]
#[case::more_registers_than_a_thread_has(|t: &mut GemmTask| t.loader = RoleBudget::new(1, 264))]
fn refuses_what_tensor_memory_cannot_do(#[case] change: fn(&mut GemmTask)) {
    let mut task = accepted_task();
    Blackwell.check_gemm("second", &task).unwrap();
    change(&mut task);
    assert!(Blackwell.check_gemm("second", &task).is_err());
}

/// Each case would compile, and then be wrong on the GPU:
///
/// - a right operand that another Task computes is loaded before it is there,
/// - no swizzle has panels of 8 elements, which 24 columns would need,
/// - a page with half a panel of the left operand would be loaded and multiplied as if it had all.
#[rstest]
#[case::computed_right_operand(|t: &mut GemmTask| t.b[0].load.buffer = t.a.load.buffer)]
#[case::no_whole_panels(|t: &mut GemmTask| t.bn = 24)]
#[case::half_a_panel(|t: &mut GemmTask| t.bk = 32)]
fn refuses_what_products_with_few_rows_cannot_do(#[case] change: fn(&mut GemmTask)) {
    let mut task = accepted_task();
    let written = HashSet::from([task.a.load.buffer]);
    task.bm = 4;
    task.bn = 32;
    task.num_steps = BoundExpr::Static(8);
    task.step_waits.clear();
    let check = |task: &GemmTask| {
        let products = FewRowProducts::of(&Blackwell, task).expect("4 rows are few");
        few_rows::check(products, "second", task, &written)
    };
    check(&task).unwrap();
    change(&mut task);
    assert!(check(&task).is_err());
}
