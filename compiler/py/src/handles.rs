//! Integer handles, by which Python refers to objects of the compiler.

use pyo3::PyResult;

use crate::errors::GraphBuildError;

/// Everything of one kind that Python has a handle to. Handles count from 1, so that 0 is
/// always invalid, and nothing is ever removed.
pub struct Handles<T> {
    /// What the objects are called in errors.
    kind: &'static str,
    objects: Vec<T>,
}

impl<T: Copy> Handles<T> {
    pub fn new(kind: &'static str) -> Self {
        Self {
            kind,
            objects: Vec::new(),
        }
    }

    pub fn add(&mut self, object: T) -> u32 {
        self.objects.push(object);
        self.objects.len() as u32
    }

    pub fn get(&self, handle: u32) -> PyResult<T> {
        let kind = self.kind;
        let index = handle
            .checked_sub(1)
            .ok_or_else(|| GraphBuildError::new_err(format!("invalid null {kind} handle (0)")))?;
        let object = self.objects.get(index as usize).copied();
        object.ok_or_else(|| GraphBuildError::new_err(format!("unknown {kind} handle {handle}")))
    }
}
