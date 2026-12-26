//! Writes indented source text from templates that look like their output.
//!
//! Mojo gives indentation meaning, and what an emitter writes usually sits deeper in the file
//! than the emitter knows. [`SourceWriter`] keeps the current depth, so an emitter writes its
//! code as if it started at column zero. [`emit!`](crate::source::emit) takes a raw string that
//! is indented with the surrounding Rust and removes that common indentation:
//!
//! ```text
//! w.block("while task < num_tasks:", |w| {
//!     emit!(w, r#"
//!         var ti = task // {grid_n}
//!         if ti == 0:
//!             first(ti)
//!     "#);
//! });
//! ```
//!
//! A value placed in a template must fit on one line. Code of several lines goes in a call of
//! its own.

/// Source text under construction.
#[derive(Default)]
pub struct SourceWriter {
    text: String,
    depth: usize,
}

impl SourceWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Writes a template. See the [module docs](self); callers use [`emit!`](emit).
    ///
    /// Text that starts with a newline is a raw-string template: that newline, the last line
    /// if it is blank, and the indentation all lines share are not part of the code.
    pub fn template(&mut self, text: &str) {
        let Some(text) = text.strip_prefix('\n') else {
            return self.append(text);
        };
        let body = match text.rsplit_once('\n') {
            Some((body, last)) if last.trim().is_empty() => body,
            _ => text,
        };
        let is_blank = |line: &&str| line.trim().is_empty();
        let margin = body
            .split('\n')
            .filter(|line| !is_blank(line))
            .map(|line| line.len() - line.trim_start().len())
            .min()
            .unwrap_or(0);
        for line in body.split('\n') {
            self.line(line.get(margin..).unwrap_or(""));
        }
    }

    /// Writes every line of finished code at the current depth.
    pub fn append(&mut self, code: &str) {
        for line in code.lines() {
            self.line(line);
        }
    }

    /// Writes an empty line.
    pub fn blank(&mut self) {
        self.text.push('\n');
    }

    /// Writes `header`, then what `body` writes one level deeper.
    pub fn block(&mut self, header: &str, body: impl FnOnce(&mut Self)) {
        self.append(header);
        self.indented(body);
    }

    /// As [`block`](Self::block), but writes nothing if `body` writes nothing: a header
    /// without a body is a syntax error in Mojo.
    pub fn block_unless_empty(&mut self, header: &str, body: impl FnOnce(&mut Self)) {
        let start = self.text.len();
        self.append(header);
        let body_start = self.text.len();
        self.indented(body);
        if self.text.len() == body_start {
            self.text.truncate(start);
        }
    }

    /// Runs `body` one level deeper.
    pub fn indented(&mut self, body: impl FnOnce(&mut Self)) {
        self.depth += 1;
        body(self);
        self.depth -= 1;
    }

    pub fn finish(self) -> String {
        self.text
    }

    fn line(&mut self, line: &str) {
        if !line.is_empty() {
            for _ in 0..self.depth {
                self.text.push_str("    ");
            }
            self.text.push_str(line);
        }
        self.text.push('\n');
    }
}

/// Formats a template and writes it to a [`SourceWriter`].
macro_rules! emit {
    ($w:expr, $($template:tt)*) => {
        $w.template(&format!($($template)*))
    };
}
pub(crate) use emit;

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches losing or adding indentation, and a header without a body. Mojo rejects the
    /// second, and may read the first as different code.
    #[test]
    fn templates_nest() {
        let mut w = SourceWriter::new();
        w.block("while a:", |w| {
            w.template(
                r#"
                if b:

                    c()
                "#,
            );
            w.block_unless_empty("if d:", |_| {});
            w.block("if e:", |w| w.append("f()"));
        });
        let expected = "while a:\n    if b:\n\n        c()\n    if e:\n        f()\n";
        assert_eq!(w.finish(), expected);
    }
}
