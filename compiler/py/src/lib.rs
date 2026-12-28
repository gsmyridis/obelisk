//! `obelisk._obelisk`: the compiler as a Python extension module.
//!
//! The Python front end builds a graph op by op, and then asks for a stage of it or for Mojo.
//! This crate only converts arguments and results: `mkg` infers types and verifies, and
//! [`mkgen`] owns the pipeline and the code generation. Python sees graphs, values and types as
//! integer handles into the `NativeContext` that made them. `obelisk/_native.pyi` documents
//! the interface, and changes together with it.
//!
//! - `context`: `NativeContext`, the class that Python uses.
//! - `handles`: the tables behind the handles.
//! - `marshal`: the tuples that cross the boundary.
//! - `errors`: the exceptions.

use pyo3::prelude::*;

mod context;
use context::NativeContext;

mod errors;

mod handles;

mod marshal;

#[pymodule]
fn _obelisk(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeContext>()
}
