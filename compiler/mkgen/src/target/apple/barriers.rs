//! Which dispatches wait for those before them.
//!
//! Nothing else orders two dispatches. If they are launched one by one, they go into one concurrent
//! encoder with a Metal barrier where one waits. In a megakernel, all cores wait for each other there.
//!
//! **No races:** two dispatches without a wait between them must not touch the same buffer, unless both
//! only read it. That is what [`verify`] checks, for all sizes at once, because it looks at whole
//! buffers.
//!
//! **Progress:** a Metal barrier waits only for dispatches that were already issued, and these wait for
//! nothing, so they all run whatever the GPU's scheduler does. Metal does not promise that two
//! threadgroups run at the same time, so the waits of a megakernel are bounded, and it can fail.
//! `obelisk/metal/runtime/megakernel.metal` has them.

use super::plan::{BufferId, Dispatch};
use crate::CodegenErr;

/// Lets a dispatch wait only if it conflicts with one that no barrier separates it from.
///
/// This is the smallest number of barriers for this order of dispatches: each one is placed as late
/// as possible, so it covers all conflicts that begin before it.
pub fn place(dispatches: &mut [Dispatch], num_buffers: usize) {
    let mut since_barrier = Accesses::new(num_buffers);
    for (time, dispatch) in dispatches.iter_mut().enumerate() {
        dispatch.waits = since_barrier.conflicts(dispatch);
        if dispatch.waits {
            since_barrier.epoch = time;
        }
        since_barrier.record(dispatch, time);
    }
}

/// Checks that no two dispatches race.
///
/// It takes every pair of conflicting accesses that are next to each other in time, which is
/// enough: a barrier between those is also between all pairs around them.
pub fn verify(dispatches: &[Dispatch], num_buffers: usize) -> Result<(), CodegenErr> {
    // `barriers_before[i]` counts the barriers up to and including the one that dispatch `i` waits
    // at. Two dispatches are ordered if their counts differ.
    let barriers_before: Vec<usize> = dispatches
        .iter()
        .scan(0, |count, dispatch| {
            *count += usize::from(dispatch.waits);
            Some(*count)
        })
        .collect();
    let mut last_write: Vec<Option<usize>> = vec![None; num_buffers];
    let mut last_read: Vec<Option<usize>> = vec![None; num_buffers];
    for (i, dispatch) in dispatches.iter().enumerate() {
        for arg in &dispatch.args {
            let earlier_read = last_read[arg.buffer].filter(|_| arg.writes);
            for earlier in last_write[arg.buffer].into_iter().chain(earlier_read) {
                if barriers_before[earlier] == barriers_before[i] {
                    return Err(CodegenErr::VerifyFailed {
                        message: format!(
                            "dispatches {earlier} (`k{}`) and {i} (`k{}`) race on buffer {}",
                            dispatches[earlier].kernel, dispatch.kernel, arg.buffer
                        ),
                    });
                }
            }
        }
        // Only now, so that a dispatch is not compared with itself.
        for arg in &dispatch.args {
            let last = if arg.writes {
                &mut last_write
            } else {
                &mut last_read
            };
            last[arg.buffer] = Some(i);
        }
    }
    Ok(())
}

/// When each buffer was last read and written, and since when no barrier was placed.
struct Accesses {
    epoch: usize,
    last_read: Vec<Option<usize>>,
    last_write: Vec<Option<usize>>,
}

impl Accesses {
    fn new(num_buffers: usize) -> Self {
        Self {
            epoch: 0,
            last_read: vec![None; num_buffers],
            last_write: vec![None; num_buffers],
        }
    }

    fn conflicts(&self, dispatch: &Dispatch) -> bool {
        let is_recent = |time: Option<usize>| time.is_some_and(|time| time >= self.epoch);
        dispatch.args.iter().any(|arg| {
            let id: BufferId = arg.buffer;
            is_recent(self.last_write[id]) || arg.writes && is_recent(self.last_read[id])
        })
    }

    fn record(&mut self, dispatch: &Dispatch, time: usize) {
        for arg in &dispatch.args {
            if arg.writes {
                self.last_write[arg.buffer] = Some(time);
            } else {
                self.last_read[arg.buffer] = Some(time);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan::{Arg, Work};
    use super::*;

    /// A dispatch that accesses buffers: `(0, false)` reads buffer 0, `(1, true)` writes buffer 1.
    fn dispatch(accesses: &[(BufferId, bool)]) -> Dispatch {
        let args = accesses
            .iter()
            .map(|&(buffer, writes)| Arg { buffer, writes });
        Dispatch {
            kernel: 0,
            kind: "elementwise",
            args: args.collect(),
            work: Work::per_core(vec![], 1),
            waits: false,
        }
    }

    /// A barrier that is missing shows only in some runs, and one too many costs time in all.
    #[test]
    fn only_conflicts_wait() {
        let mut dispatches = [
            dispatch(&[(0, false), (1, true)]),
            dispatch(&[(0, false), (2, true)]), // Shares only what both read.
            dispatch(&[(1, false), (3, true)]), // Reads what the first wrote.
            dispatch(&[(2, false), (4, true)]), // The barrier before the last one covers it.
            dispatch(&[(2, true)]),             // Writes what the last one reads.
            dispatch(&[(2, true)]),             // Writes the same.
        ];
        place(&mut dispatches, 5);
        let waits: Vec<bool> = dispatches.iter().map(|d| d.waits).collect();
        assert_eq!(waits, [false, false, true, false, true, true]);
        verify(&dispatches, 5).expect("every conflict has a barrier");

        // Each of the three kinds of conflict is found without its barrier.
        for i in [2, 4, 5] {
            dispatches[i].waits = false;
            assert!(verify(&dispatches, 5).is_err(), "no barrier before {i}");
            dispatches[i].waits = true;
        }
    }
}
