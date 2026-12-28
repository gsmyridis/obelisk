---
name: code-comments
description: Decide which code comments are worth writing and write them well, so they record the "why" that code cannot express (correctness arguments, hidden invariants, magic numbers, trade-offs, hard-learned fixes, references, TODOs). Use whenever writing or changing non-trivial code, after a debugging session or design decision whose reasoning should survive in the source, and whenever the user asks to add, review, improve, prune or clean up comments, asks "should this be commented?", or complains that comments are noisy, obvious or stale.
---

# Code comments

Based on Jon Gjengset, "On comments", Helsing blog, 2026-08-07:
https://blog.helsing.ai/posts/on-comments/

Readable code shows *how* it works, and tests check *what* it does. Neither says *why* it is this
way, and a reason nobody wrote down cannot be recovered by reading harder. Comments exist to carry
that reason.

This matters more when agents edit the code. An agent opens a file with no history and cannot tell
a deliberate choice from an arbitrary one. A comment beside the code lands in its context, while a
commit message, ticket or design doc may never be found.

**Scope:** comments, which are written for collaborators on the code. Documentation (`///`,
docstrings) is written for its consumers and follows the project's own rules. The writing advice
below still helps there, but don't move or delete documentation on the strength of this skill.

Explicit project conventions (section banners, TODO format, comment style) win over this skill.

## Should this be a comment?

Ask: **what would a capable reader get wrong, or have to rediscover, without it?** If there is no
answer, leave it out.

Then ask whether the code can carry the information instead. A better name, a smaller function, a
more expressive type or an assertion is preferable where it fully does the job, because people
sometimes don't read comments. Often it does only part of the job: `expect("...")` can state an
invariant, but not why the design relies on it. Use both when both add something.

Leave out comments that:

- restate the code (`// increment the counter`) or state the obvious
- make sense only to someone who was in the conversation: "as discussed", "the new approach",
  "fixed per review"
- will go stale quickly, such as a list of current callers

Don't aim for a number of comments. If commenting starts to feel mechanical, the
comment probably isn't warranted.

## What is worth writing down

| Situation | What to record |
|---|---|
| **Unfinished but shippable** | `TODO` with enough context for a stranger in six months: what is missing, why that is acceptable for now, the likely steps, a ticket link if there is one. Several lines are fine. |
| **Copied code or a published algorithm** | The source: a permalink to a commit for code (not a branch), or title, author and page or chapter for a publication. Also every divergence from it, and why. |
| **Non-trivial correctness** | The argument for why these steps reliably give the right result. It can be informal. Pair it with assertions. |
| **A small, unintuitive fix that took long to find** (over ~30 minutes) | The fix, how it was found, and what happens without it. Worth writing even if nobody knows why it works; say so. |
| **A magic number** | What it represents, how it was chosen, and what changing it affects. Sometimes a good name is enough. "Picked arbitrarily, never tuned" is useful: it tells the reader they may change it. |
| **A load-bearing detail** | An innocent-looking choice that other code depends on, such as a collection that must stay ordered. Name what depends on it and what breaks. Prefer a type or assertion that enforces it. |
| **An algorithm lost in its syntax** | The high-level steps, either at the top or interleaved with the code so readers know which part they are in. |
| **A departure from the obvious way** | Why not the standard helper, type or convention. Otherwise someone will helpfully "fix" it. |
| **A deliberate trade-off** | A Y-statement (below), so the decision isn't re-argued every few years. |

### Y-statements

A one-sentence decision record kept next to the code it governs:

> In the context of \<use case\>, facing \<concern\>, we decided for \<option\> to achieve
> \<quality\>, accepting \<downside\>.

Fill every field with a concise fragment. A decision with no stated downside hasn't been thought
through. Paragraphs of further context can follow the sentence.

Reserve these for real decisions between viable options. If the repo uses `yadr`
(https://github.com/helsing-ai/yadr), which lists and lints these records, read its README for the
exact syntax and run `yadr check`, because it is strict about phrasing and punctuation.

## Where the "why" comes from

Use what this session established: the user's explanations, the alternatives rejected, the
failure that was reproduced, the measurement taken. Before finishing a change, check whether any
of that would be lost when the session ends.

**Never invent a reason.** A plausible but false rationale is worse than none, because later
readers will protect a choice nobody made. If the reason isn't in the session, the code, or the
history (`git log`, `git blame`), ask the user, or write only what is known: "Origin of this value
is unknown; tests pass with 4 to 16."

If the user has to give the same correction more than once, suggest putting it in a comment at the
relevant spot rather than adding another rule to CLAUDE.md or AGENTS.md.

## How to write it

- **Length is not the problem.** Use full sentences and punctuation, and avoid all but the most familiar
  abbreviations. Be generous with context, not with padding.
- **Write for someone new to the code.** "Obviously", "of course", "trivially" and "just" usually mark a skipped
  explanation. Reread the comment as someone who doesn't know the invariants.
- **Be precise.** Check that every function, variable and unit it names is real and current. A
  wrong reference leads the reader to a wrong conclusion.
- **Finish the argument.** If a correctness argument falls apart while you write it, don't leave a
  partial proof. You may have found a bug, so tell the user.

## Examples

**Load-bearing choice**

```rust
// Bad: restates the code.
// Collect the ids into a BTreeSet.
let ids: BTreeSet<Id> = nodes.iter().map(Node::id).collect();

// Good: says what depends on the choice and what breaks.
// This must be an ordered set. `emit` assigns buffer offsets in iteration order, and the
// loader recomputes the same offsets independently. With a HashSet the two would disagree
// between runs and the loader would read the wrong buffer.
let ids: BTreeSet<Id> = nodes.iter().map(Node::id).collect();
```

**Magic number**

```python
# Bad: repeats the name.
# The number of retries.
MAX_RETRIES = 5

# Good: says how it was chosen and what limits it.
# Chosen without tuning. The caller times out after 30 s and backoff doubles from 1 s, so five
# retries (1 + 2 + 4 + 8 + 16 = 31 s) would already exceed it. Four is the largest useful value.
MAX_RETRIES = 4
```

Writing the second comment is what exposed the wrong value. That is common, and a good reason to
write the argument out.

## Reviewing or cleaning up existing comments

1. Read the code before judging its comments. Check that each claim still holds, including names,
   numbers and the reasoning itself.
2. Sort them: **wrong or stale** (fix first, since these mislead), **missing** (a load-bearing
   detail, constant or departure with no reason given), **unclear**, **noise**.
3. Before deleting something that looks like noise, check that it doesn't hint at a real reason.
   If it does, rewrite it. Ask if the reason can't be recovered.
4. Change only comments, unless the user also asked for code changes. If a comment and the code
   disagree, either may be the wrong one, so report it instead of silently editing one to match.

Imperfect comments shouldn't block good code. Suggest improving them separately. Someone other
than the author is often better at it, because they notice what was left unsaid.
