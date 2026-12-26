//! The Python module of the graph: a `Program` that tells `obelisk_rt.host` how to prepare and
//! launch it, and the entry point that Python calls.

use super::emit_title;
use crate::{
    CodegenErr,
    init::InitFn,
    mojo,
    plan::MegakernelPlan,
    source::{SourceWriter, emit},
    target::hopper::config::HopperConfig,
};

pub fn emit_python_module(
    w: &mut SourceWriter,
    plan: &MegakernelPlan,
    init: Option<&InitFn>,
    config: &HopperConfig,
) -> Result<(), CodegenErr> {
    let name = &plan.graph_name;
    let syms = size_args(plan, &plan.sym_dims)?;
    let run_init = match init {
        Some(init) => format!(
            "run_{}(params, bufs{})",
            init.name,
            size_args(plan, &init.sym_dims)?
        ),
        None => "pass".to_string(),
    };
    let launch_separate = if config.emit_baseline {
        format!("launch_{name}_baseline(ctx, prepared{syms})")
    } else {
        r#"raise Error("emitted without separate kernels")"#.to_string()
    };
    emit_title(w, "Python Module");
    emit!(
        w,
        r#"
        struct Program(GraphProgram):
            comptime Prepared = LaunchState

            @staticmethod
            def init(params: Buffers, bufs: Buffers, dims: List[Int]) raises:
                {run_init}

            @staticmethod
            def prepare(ctx: DeviceContext, bufs: Buffers, dims: List[Int]) raises -> LaunchState:
                var errors = DeferredError()
                errors.check_count("symbolic dimensions", len(dims), {num_dims})
                errors.raise_if_any()
                return prepare_{name}(ctx, bufs{syms})

            @staticmethod
            def launch(ctx: DeviceContext, mut prepared: LaunchState, dims: List[Int], separate: Bool) raises:
                if separate:
                    {launch_separate}
                else:
                    launch_{name}_megakernel(ctx, prepared{syms})


        @export
        def PyInit_{name}() abi("C") -> PythonObject:
            return python_module[Program]("{name}")


        "#,
        num_dims = plan.sym_dims.len(),
    );
    Ok(())
}

/// Trailing arguments that read the sizes `syms` from `dims`, which holds one size per symbol of
/// the plan, in order.
fn size_args(plan: &MegakernelPlan, syms: &[String]) -> Result<String, CodegenErr> {
    let size = |sym: &String| {
        let at = plan.sym_dims.iter().position(|s| s == sym);
        at.map(|i| format!("dims[{i}]")).ok_or_else(|| {
            CodegenErr::unsupported(format!(
                "only the init graph has the symbolic dimension `{sym}`"
            ))
        })
    };
    let args: Vec<String> = syms.iter().map(size).collect::<Result<_, _>>()?;
    Ok(mojo::trailing(args))
}
