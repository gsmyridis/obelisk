//! The Python exceptions that this crate raises.

use pliron::{context::Context, printable::Printable, result::Error};
use pyo3::{PyErr, import_exception};

// Python defines them, so that code which catches them does not have to load the compiler.
import_exception!(obelisk.errors, GraphBuildError);
import_exception!(obelisk.errors, VerificationError);
import_exception!(obelisk.errors, CompileError);

pub fn build_error(ctx: &Context, error: Error) -> PyErr {
    GraphBuildError::new_err(error.disp(ctx).to_string())
}

pub fn verification_error(ctx: &Context, error: Error) -> PyErr {
    VerificationError::new_err(error.disp(ctx).to_string())
}

pub fn compile_error(ctx: &Context, error: Error) -> PyErr {
    CompileError::new_err(error.disp(ctx).to_string())
}
