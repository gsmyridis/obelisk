use rstest::rstest;

use super::*;
use crate::test_util::{Boundary, MATMUL_IN, MATMUL_OUT, parse_kernel, schedule};

/// Writes phases as text, e.g. `d2 { pass(0, 1) [acc]; epilogue [out] }`. Empty phases are left
/// out, and `names` holds the result name of every op.
fn describe(body: &PhaseBody, names: &HashMap<OpPtr, String>) -> String {
    let phases = match body {
        PhaseBody::Flat(ops) => {
            let ops: Vec<&str> = ops.iter().map(|op| names[op].as_str()).collect();
            return format!("[{}]", ops.join(", "));
        }
        PhaseBody::Stream(phases) => phases,
    };
    let mut parts = vec![("prologue".to_string(), &phases.prologue)];
    for (p, pass) in phases.passes.iter().enumerate() {
        let inputs: Vec<String> = pass.demanded_inputs.iter().map(|i| i.to_string()).collect();
        parts.push((format!("pass({})", inputs.join(", ")), &pass.body));
        if let Some(between) = phases.inter_pass.get(p) {
            parts.push(("inter-pass".to_string(), between));
        }
    }
    parts.push(("epilogue".to_string(), &phases.epilogue));
    let parts: Vec<String> = parts
        .into_iter()
        .filter(|(_, body)| body.as_flat() != Some(&[]))
        .map(|(phase, body)| format!("{phase} {}", describe(body, names)))
        .collect();
    format!("{} {{ {} }}", phases.axis, parts.join("; "))
}

/// Checks the phases of a kernel, and how many passes load each of its inputs.
#[track_caller]
fn check(
    inputs: &[Boundary],
    body: &str,
    clauses: &str,
    expected_phases: &str,
    expected_pass_counts: &[usize],
) {
    let ctx = &mut Context::new();
    let output = match inputs {
        [_] => ("[B, 4096], f16", "d0, d1"),
        _ => MATMUL_OUT,
    };
    let kernel = parse_kernel(ctx, inputs, &[output], body);
    let names = body.split(';').filter_map(|op| op.split_once(" = "));
    let names = names.map(|(name, _)| name.trim().to_string());
    let names = kernel.get_body_block(ctx).iter(ctx).zip(names).collect();

    let schedule = schedule(ctx, clauses);
    let phases = derive_phases(ctx, kernel, &schedule);
    assert_eq!(describe(&phases, &names), expected_phases);
    let pass_counts: Vec<usize> = (0..inputs.len()).map(|i| phases.pass_count(i)).collect();
    assert_eq!(pass_counts, expected_pass_counts);
}

const MATMUL_RELU: &str = "
    acc = mkf.contract (in0, in1) reduce {d2} : mkf.field <{d0, d1}, f32>;
    f16 = mkf.cast (acc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>);
    rel = mkf.relu (f16) : mkf.field <{d0, d1}, f16>;
    mkf.yield (rel)";

#[test]
fn single_pass_with_epilogue() {
    check(
        &MATMUL_IN,
        MATMUL_RELU,
        "grid = [d0: 128, d1: 128], stream = [d2: 64]",
        "d2 { pass(0, 1) [acc]; epilogue [f16, rel] }",
        &[1, 1],
    );
}

/// `f16` and `rel` have the stream axis `d1`, but must wait for the inner loop to finish. The
/// inputs are loaded by one pass per level, which does not add up to two.
#[test]
fn inner_epilogue_runs_inside_outer_pass() {
    check(
        &MATMUL_IN,
        MATMUL_RELU,
        "grid = [d0: 128], stream = [d1: 128, d2: 64]",
        "d1 { pass(0, 1) d2 { pass(0, 1) [acc]; epilogue [f16, rel] } }",
        &[1, 1],
    );
}

/// Without a reduction, only the output itself asks for a pass.
#[rstest]
#[case::no_stream_axis("grid = [d0: 128, d1: 128], stream = []", "[rel]", 0)]
#[case::streamed_output("grid = [d0: 128], stream = [d1: 64]", "d1 { pass(0) [rel] }", 1)]
fn elementwise_kernel(#[case] clauses: &str, #[case] phases: &str, #[case] pass_count: usize) {
    let body = "rel = mkf.relu (in0) : mkf.field <{d0, d1}, f16>; mkf.yield (rel)";
    check(&[MATMUL_OUT], body, clauses, phases, &[pass_count]);
}

/// A normalisation before a product, which needs a second pass over `d2`:
///
/// - `in1` is only used by the second pass, so the first one must not load it.
/// - `ss` is complete after the first pass, so the second one must not compute it again.
/// - `inv` is needed between the passes, but `aux` only by the output, so it waits.
/// - `dead` is used by nothing.
#[test]
fn two_passes_load_only_what_they_use() {
    check(
        &[MATMUL_IN[0], MATMUL_IN[1], ("[4096], f16", "d1")],
        "scale = mkf.const <0.5> : mkf.field <{}, f16>;
         xs = mkf.mul (in0, scale) : mkf.field <{d0, d2}, f16>;
         ss = mkf.contract (xs, in0) reduce {d2} : mkf.field <{d0}, f16>;
         inv = mkf.rsqrt (ss) : mkf.field <{d0}, f16>;
         aux = mkf.relu (ss) : mkf.field <{d0}, f16>;
         dead = mkf.relu (inv) : mkf.field <{d0}, f16>;
         sx = mkf.mul (in0, ss) : mkf.field <{d0, d2}, f16>;
         nx = mkf.mul (sx, inv) : mkf.field <{d0, d2}, f16>;
         acc = mkf.contract (nx, in1) reduce {d2} : mkf.field <{d0, d1}, f32>;
         acc16 = mkf.cast (acc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>);
         biased = mkf.add (acc16, in2) : mkf.field <{d0, d1}, f16>;
         out = mkf.add (biased, aux) : mkf.field <{d0, d1}, f16>;
         mkf.yield (out)",
        "grid = [d0: 128, d1: 128], stream = [d2: 64]",
        "d2 { prologue [scale]; pass(0) [xs, ss]; inter-pass [inv]; \
         pass(0, 1) [sx, nx, acc]; epilogue [aux, acc16, biased, out] }",
        &[2, 1, 0],
    );
}

/// `ss` does not depend on `d1`, so it is reduced once, before the loop over `d1`. Both it and
/// the pass read `rel`, whose tiles are not kept, so both have to compute it.
#[test]
fn reduction_without_outer_axis_is_hoisted_with_its_inputs() {
    check(
        &MATMUL_IN,
        "rel = mkf.relu (in0) : mkf.field <{d0, d2}, f16>;
         ss = mkf.contract (rel, rel) reduce {d2} : mkf.field <{d0}, f16>;
         acc = mkf.contract (rel, in1) reduce {d2} : mkf.field <{d0, d1}, f16>;
         out = mkf.mul (acc, ss) : mkf.field <{d0, d1}, f16>;
         mkf.yield (out)",
        "grid = [d0: 128], stream = [d1: 128, d2: 64]",
        "d1 { prologue d2 { pass(0) [rel, ss] }; \
         pass(0, 1) d2 { pass(0, 1) [rel, acc]; epilogue [out] } }",
        &[1, 1],
    );
}
