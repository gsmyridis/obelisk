//! The Python module of the graph: a `Program` that tells `runtime.host` how to prepare and
//! launch it, and the entry point that Python calls.

use super::{Emission, emit_title};
use crate::{
    CodegenErr,
    init::InitFn,
    mojo,
    plan::MegakernelPlan,
    source::{SourceWriter, emit},
};

pub fn emit_python_module(
    w: &mut SourceWriter,
    e: &Emission,
    init: Option<&InitFn>,
) -> Result<(), CodegenErr> {
    let plan = e.plan;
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
    let launch_separate = if e.config.emit_baseline {
        format!("launch_{name}_baseline(ctx, prepared{syms})")
    } else {
        r#"raise Error("emitted without separate kernels")"#.to_string()
    };
    let resources = |kernel: String| {
        format!(r#"KernelResources("{kernel}", ctx.compile_function[{kernel}]())"#)
    };
    let megakernel = resources(format!("{name}_megakernel"));
    let separate_kernels = if e.config.emit_baseline {
        let kernels = e
            .families
            .distinct()
            .map(|f| resources(format!("{name}_baseline_k{}", f.id)));
        format!("return [{}]", kernels.collect::<Vec<_>>().join(", "))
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

            @staticmethod
            def kernels(ctx: DeviceContext, separate: Bool) raises -> List[KernelResources]:
                if separate:
                    {separate_kernels}
                return [{megakernel}]
        "#,
        num_dims = plan.sym_dims.len(),
    );
    if e.config.profile {
        w.indented(|w| {
            w.template(
                r#"

                @staticmethod
                def records(prepared: LaunchState) raises -> TaskRecords:
                    return TaskRecords(prepared.records.copy(), prepared.num_ctas)
                "#,
            );
        });
    }
    emit!(
        w,
        r#"


        @export
        def PyInit_{name}() abi("C") -> PythonObject:
            return python_module[Program]("{name}")


        "#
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
