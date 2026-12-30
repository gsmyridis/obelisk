//! How a reduction combines elements.

use crate::keyword_enum;

keyword_enum! {
    /// The operation a reduction folds its elements with, e.g. the `add` in
    /// `mkg.reduce <add>`.
    ///
    /// Every combiner is associative and commutative (up to rounding), so a schedule
    /// may split a reduction into tiles and combine the partial results in any
    /// order. They differ in the value an empty reduction starts from, in the
    /// rewrites that may move an op past them, and in the code they emit. Code that
    /// depends on one of these matches on this enum without a wildcard, so a new
    /// combiner does not compile until each such place handles it.
    pub enum Combiner {
        /// Sum. Starts from 0.
        Add = "add",
    }
    /// The keyword used for this combiner in the textual IR.
    keyword;
    from_keyword;
    parse as "a combiner";
}
