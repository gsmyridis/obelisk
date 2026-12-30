//! How kernels are launched: each by a dispatch of its own, or all of a graph by one megakernel.

use super::msl::braces;
use crate::source::{SourceWriter, emit};

/// The name of a kernel in its source, until [`Kernel::named`] replaces it.
pub const NAME: &str = "@kernel@";

/// Source of a kernel. Launches that differ only in their buffers have equal ones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernel {
    /// The functions and types of the kernel.
    pub functions: String,
    /// The types and names of its buffers, such as `device const float* x`.
    pub params: Vec<String>,
    /// The function that computes the part of a thread, and what it takes before its
    /// `Place`. These are names of `params`, `nullptr`, and [`SHARED`].
    pub function: String,
    pub args: Vec<String>,
}

/// The argument that is the threadgroup memory of a kernel, of type `threadgroup float*`.
pub const SHARED: &str = "shared";

impl Kernel {
    /// The same kernel with the name `k<id>`.
    pub fn named(&self, id: usize) -> Self {
        let name = |text: &String| text.replace(NAME, &format!("k{id}"));
        Self {
            functions: name(&self.functions),
            params: self.params.clone(),
            function: name(&self.function),
            args: self.args.clone(),
        }
    }

    /// Writes the functions, and the kernel `k<id>` for a dispatch.
    pub fn emit(&self, w: &mut SourceWriter, id: usize) {
        w.append(&self.functions);
        let mut params: Vec<String> = self.params.clone();
        for (i, param) in params.iter_mut().enumerate() {
            *param = format!("{param} [[buffer({i})]]");
        }
        if self.args.iter().any(|arg| arg == SHARED) {
            params.push(format!("threadgroup float* {SHARED} [[threadgroup(0)]]"));
        }
        let header = format!("kernel void k{id}({}, PLACE_PARAMS)", params.join(", "));
        braces(w, &header, |w| {
            emit!(w, "{}({}, PLACE);", self.function, self.args.join(", "));
        });
        w.blank();
    }
}

/// Writes the function that `obelisk/metal/runtime/megakernel.metal` calls for every stage of a
/// program. It runs one of `kernels`, which come with their numbers.
pub fn emit_run_kernel<'a>(
    w: &mut SourceWriter,
    kernels: impl Iterator<Item = (usize, &'a Kernel)>,
) {
    let header = format!(
        "static void run_kernel(uint id, device const ulong* args, \
         threadgroup float* {SHARED}, Place at)"
    );
    braces(w, &header, |w| {
        braces(w, "switch (id)", |w| {
            for (id, kernel) in kernels {
                braces(w, &format!("case {id}:"), |w| {
                    for (i, param) in kernel.params.iter().enumerate() {
                        let (ty, _) = param.rsplit_once(' ').expect("a type and a name");
                        emit!(w, "{param} = reinterpret_cast<{ty}>(args[{i}]);");
                    }
                    emit!(w, "{}({}, at);", kernel.function, kernel.args.join(", "));
                    emit!(w, "break;");
                });
            }
        });
    });
}
