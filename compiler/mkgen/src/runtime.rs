//! Mojo runtime modules imported by emitted megakernels.
//!
//! Each target embeds its own module in the crate, so emitted source always ships with the
//! runtime version it was generated against.

/// One Mojo runtime module, written next to the emitted source that imports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeModule {
    /// Mojo module name, as in `from <name> import ...`.
    pub name: &'static str,
    pub source: &'static str,
}

impl RuntimeModule {
    pub fn file_name(&self) -> String {
        format!("{}.mojo", self.name)
    }
}
