//! The kernels: the megakernel, which runs every Task family, and the baseline kernels, which
//! run one each.

use super::{Emission, emit_title, family::LoweredFamily};
use crate::{
    mojo,
    source::{SourceWriter, emit},
};

/// Emits the kernel that each SM runs once: every Task family in turn, with the cursors into the
/// launch tables moving along.
pub fn emit_megakernel(w: &mut SourceWriter, e: &Emission) {
    let name = &e.plan.graph_name;
    emit_title(
        w,
        &format!("Persistent Warp-Specialized Hopper Megakernel (@{name})"),
    );
    let kernel = format!("{name}_megakernel");
    emit_kernel_head(w, e, &kernel, &[], e.config.profile);
    w.indented(|w| {
        if e.config.profile {
            emit!(w, "recorder.start_kernel(tid)");
        }
        emit!(w, "var desc_at = 0");
        emit!(w, "var address_at = 0");
        for repeat in &e.families.repeats {
            let families = &e.families.all[repeat.start..repeat.start + repeat.period];
            let emit_calls = |w: &mut SourceWriter| {
                for family in families {
                    w.append(&family.call("True"));
                    emit!(w, "desc_at += {}", family.channels.len());
                    emit!(w, "address_at += {}", family.addresses.len());
                    if family.profile {
                        emit!(w, "recorder.end_family()");
                    }
                }
            };
            if repeat.reps > 1 {
                w.block(&format!("for _ in range({}):", repeat.reps), emit_calls);
            } else {
                emit_calls(w);
            }
        }
        if e.config.profile {
            emit!(w, "recorder.end_kernel(tid)");
        }
    });
    w.blank();
}

/// Emits a kernel that runs one Task family on its own. Kernels run one after another, so it
/// needs no Events.
pub fn emit_baseline_kernel(w: &mut SourceWriter, e: &Emission, family: &LoweredFamily) {
    let id = family.id;
    emit_title(
        w,
        &format!("Baseline: Task Family k{id} as a Separate Kernel (no cross-SM events)"),
    );
    let name = format!("{}_baseline_k{id}", e.plan.graph_name);
    emit_kernel_head(w, e, &name, &["desc_at", "address_at"], false);
    w.indented(|w| w.append(&family.call("False")));
    w.blank();
}

/// Emits a kernel's signature, thread coordinates and shared memory. `cursors` are extra
/// parameters after the tables. With `profile`, the kernel also takes the buffer of the Task records
/// and has a `recorder`.
fn emit_kernel_head(
    w: &mut SourceWriter,
    e: &Emission,
    name: &str,
    cursors: &[&str],
    profile: bool,
) {
    let cursors = cursors.iter().map(ToString::to_string);
    // A kernel cannot take an `Int`, so each integer arrives as an `Int64`.
    let ints: Vec<String> = cursors
        .chain(e.plan.sym_dims.iter().map(mojo::sym))
        .collect();
    // `setmaxnreg` draws from the registers that all threads together have at launch.
    emit!(
        w,
        r#"
        @__llvm_metadata(
            MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS_PER_CTA)),
            MAX_REGISTERS_METADATA=__mlir_attr.`{launch_regs} : i32`,
        )
        def {name}(
            desc_table: MutPointer[UInt8, MutAnyOrigin],
            addresses: MutPointer[UInt64, MutAnyOrigin],
        "#,
        launch_regs = e.cta.launch_regs(),
    );
    w.indented(|w| {
        if profile {
            emit!(w, "records: MutPointer[UInt64, MutUntrackedOrigin],");
            emit!(w, "words_per_sm: Int64,");
        }
        for int in &ints {
            emit!(w, "{int}_arg: Int64,");
        }
    });
    emit!(w, "):");
    w.indented(|w| {
        for int in &ints {
            emit!(w, "var {int} = Int({int}_arg)");
        }
        w.template(
            r#"
            var descs = desc_table.unsafe_bitcast[TMADescriptor]()
            var tid = Int(thread_idx.x)
            var sm_id = Int(block_idx.x)
            var num_sms = Int(grid_dim.x)

            # One pool of SMEM pages, shared by every Task family.
            var pages = external_memory[UInt8, address_space=AddressSpace.shared, alignment=128]()
            var mbars = smem_array[MAX_MBARS, SharedMemBarrier, address_space=AddressSpace.shared]()

            # Move registers from the service warpgroup to the consumers, once.
            if Int(warp_id()) < SERVICE_WARPS:
                warpgroup_reg_dealloc[SERVICE_REGS]()
            else:
                warpgroup_reg_alloc[CONSUMER_REGS]()

            "#,
        );
        if profile {
            emit!(
                w,
                "var recorder = TaskRecorder(records, sm_id, Int(words_per_sm))"
            );
        }
    });
}
