//! The held commits whose open failed for a heap record's buffer
//! (docs/shader-draw-form.md §12.4 step 52). An open that fails is not
//! kept open ([`crate::open_slot::OpenSlot::opened`]), so the next caller
//! tries again, and each try checks every page of the allocation first:
//! milliseconds over a large one. A heap record's walk gives what it can
//! and is never refused, so a commit that failed is skipped for the next
//! [`SKIPPED_TRIES`] tries, then tried again: the cost is bounded, and a
//! commit that later opens (a reserve committed whole since) is given
//! again. One the title committed pages of since is tried at once, so the
//! table of draws has it at the next execute (step 134): a try more for each
//! of the title's commits there. As pure logic: the caller opens.

use std::collections::HashMap;

/// The tries of a commit skipped after its open failed, before one more.
pub const SKIPPED_TRIES: u32 = 1024;

/// The commits whose last open for a heap record failed, each by its base
/// and bytes.
#[derive(Debug, Default)]
pub struct RefusedOpens {
    skips: HashMap<(u64, u64), Skip>,
}

/// A commit's last failed open.
#[derive(Debug)]
struct Skip {
    /// The number of the title's last commit of its pages by then, of all it
    /// made in the run.
    committed: u64,
    /// The tries still to skip.
    left: u32,
}

impl RefusedOpens {
    /// Whether `commit`, its pages last committed by the title's commit
    /// number `committed`, is to be opened on this try: not while a failed
    /// open's skips remain, each call using one.
    pub fn try_now(&mut self, commit: (u64, u64), committed: u64) -> bool {
        match self.skips.get_mut(&commit) {
            Some(skip) if skip.left != 0 && skip.committed == committed => {
                skip.left -= 1;
                false
            }
            _ => {
                self.skips.remove(&commit);
                true
            }
        }
    }

    /// The commit's open failed, as [`RefusedOpens::try_now`] names it: its
    /// next [`SKIPPED_TRIES`] tries are skipped.
    pub fn failed(&mut self, commit: (u64, u64), committed: u64) {
        let left = SKIPPED_TRIES;
        self.skips.insert(commit, Skip { committed, left });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMIT: (u64, u64) = (0x5_0000_0000, 0x1_0000);

    #[test]
    fn a_commit_never_refused_is_always_tried() {
        let mut refused = RefusedOpens::default();
        assert!(refused.try_now(COMMIT, 1));
        assert!(refused.try_now(COMMIT, 1));
    }

    #[test]
    fn a_failed_commit_is_skipped_then_tried_once_more() {
        let mut refused = RefusedOpens::default();
        refused.failed(COMMIT, 1);
        assert!((0..SKIPPED_TRIES).all(|_| !refused.try_now(COMMIT, 1)));
        assert!(refused.try_now(COMMIT, 1), "tried again after the skips");
        assert!(
            refused.try_now(COMMIT, 1),
            "and forgotten until it fails again"
        );
        refused.failed(COMMIT, 1);
        let other = (COMMIT.0, COMMIT.1 * 2);
        assert!(refused.try_now(other, 1), "another commit at the same base");
        assert!(!refused.try_now(COMMIT, 1));
        assert!(refused.try_now(COMMIT, 2), "more of it is committed since");
    }
}
