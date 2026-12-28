//! Sharing code between Task families.
//!
//! The layers of a model produce the same Task families over and over, with different buffers.
//! Emitting each would make the source, and Mojo's compile time, grow with depth. Two families
//! are the same if their code is, down to every size, coordinate and trigger count: everything
//! else a family uses comes from the launch tables. Then
//!
//! ```text
//! families    embed  attn mlp  attn mlp  attn mlp  head
//! code        k0     k1   k2   k1   k2   k1   k2   k7
//! megakernel  k0, for _ in range(3): (k1, k2), k7
//! ```

use std::collections::BTreeMap;

use super::{
    emit_title,
    family::{FamilyOptions, LoweredFamily},
};
use crate::{
    CodegenErr, plan::MegakernelPlan, source::SourceWriter, target::nvidia::generation::Generation,
};

/// Every Task family of a megakernel, with the code they share.
pub struct FamilySet<'a> {
    /// In plan order. The `id` of each is the index of the first family with the same code.
    pub all: Vec<LoweredFamily<'a>>,
    /// Emitted code by id.
    code: BTreeMap<usize, String>,
    /// How the megakernel goes through the families.
    pub repeats: Vec<Repeat>,
}

impl<'a> FamilySet<'a> {
    pub fn new(
        generation: &'a dyn Generation,
        plan: &'a MegakernelPlan,
        options: &FamilyOptions,
    ) -> Result<Self, CodegenErr> {
        // Families are compared by the code they would have under the same id.
        let mut firsts: Vec<(String, usize)> = Vec::new();
        let mut all = Vec::with_capacity(plan.tasks.len());
        let mut code = BTreeMap::new();
        for task in &plan.tasks {
            let probe = LoweredFamily::new(generation, plan, task, 0, options).code()?;
            let known = firsts.iter().find(|(first, _)| *first == probe);
            let id = known.map_or(task.index, |&(_, id)| id);
            let family = LoweredFamily::new(generation, plan, task, id, options);
            if id == task.index {
                firsts.push((probe, id));
                code.insert(id, family.code()?);
            }
            all.push(family);
        }
        let ids: Vec<usize> = all.iter().map(|family| family.id).collect();
        Ok(Self {
            all,
            code,
            repeats: find_repeats(&ids),
        })
    }

    /// The families whose code is emitted, in order.
    pub fn distinct(&self) -> impl Iterator<Item = &LoweredFamily<'a>> {
        self.code.keys().map(|&id| &self.all[id])
    }

    /// Emits the code of every distinct family.
    pub fn emit(&self, w: &mut SourceWriter) {
        for (&id, code) in &self.code {
            let users = self.all.iter().filter(|family| family.id == id);
            let names: Vec<String> = users.map(|f| format!("@{}", f.task.name)).collect();
            let shown = match names.as_slice() {
                [first, .., last] if names.len() > 3 => {
                    format!("{first} ... {last} ({} families)", names.len())
                }
                _ => names.join(", "),
            };
            emit_title(w, &format!("Task Family k{id}: {shown}"));
            w.append(code);
        }
    }
}

/// `reps` consecutive runs of the families `start..start + period`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Repeat {
    pub start: usize,
    pub period: usize,
    pub reps: usize,
}

/// Splits `items` into repeats, taking the one that saves the most first. An item outside any
/// repeat is a `Repeat` of one.
fn find_repeats(items: &[usize]) -> Vec<Repeat> {
    fn split(items: &[usize], offset: usize, out: &mut Vec<Repeat>) {
        let Some(best) = best_repeat(items) else {
            out.extend((0..items.len()).map(|i| Repeat {
                start: offset + i,
                period: 1,
                reps: 1,
            }));
            return;
        };
        let end = best.start + best.period * best.reps;
        split(&items[..best.start], offset, out);
        out.push(Repeat {
            start: offset + best.start,
            ..best
        });
        split(&items[end..], offset + end, out);
    }
    let mut out = Vec::new();
    split(items, 0, &mut out);
    out
}

/// The repeat that saves the most calls, or `None` if nothing repeats.
fn best_repeat(items: &[usize]) -> Option<Repeat> {
    let saved = |r: &Repeat| (r.reps - 1) * r.period;
    let mut best: Option<Repeat> = None;
    // Shorter periods first, so that the loop body is as small as it can be.
    for period in 1..=items.len() / 2 {
        let mut start = 0;
        while start + 2 * period <= items.len() {
            let same = items[start..]
                .iter()
                .zip(&items[start + period..])
                .take_while(|(a, b)| a == b)
                .count();
            let found = Repeat {
                start,
                period,
                reps: same / period + 1,
            };
            if found.reps > 1 && best.as_ref().is_none_or(|b| saved(&found) > saved(b)) {
                best = Some(found);
            }
            start += same + 1;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    /// Catches a loop that skips, repeats or reorders Task families, which would run the
    /// model wrong without any error, and a search that misses the loop over layers.
    #[rstest]
    #[case::layers_between_edges(&[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 9], 11)]
    #[case::partial_last_layer(&[1, 2, 3, 1, 2, 3, 1, 2], 5)]
    #[case::two_loops(&[7, 7, 7, 8, 1, 2, 1, 2], 4)]
    fn loops_visit_every_family_in_order(#[case] items: &[usize], #[case] max_calls: usize) {
        let repeats = find_repeats(items);

        let mut visited = Vec::new();
        for run in &repeats {
            for _ in 0..run.reps {
                visited.extend_from_slice(&items[run.start..run.start + run.period]);
            }
        }
        assert_eq!(visited, items);
        let calls: usize = repeats.iter().map(|run| run.period).sum();
        assert!(calls <= max_calls, "{repeats:?}");
    }
}
