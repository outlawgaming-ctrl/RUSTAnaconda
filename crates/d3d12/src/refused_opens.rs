//! The held commits whose open failed for a heap record's buffer
//! (docs/shader-draw-form.md §12.4 step 52). An open that fails is not
//! kept open ([`crate::open_slot::OpenSlot::opened`]), so the next caller
//! tries again, and each try checks every page of the allocation first:
//! milliseconds over a large one. A heap record's walk gives what it can
//! and is never refused, so a commit that failed is skipped for the next
//! [`SKIPPED_TRIES`] tries, then tried again: the cost is bounded, and a
//! commit that later opens (a reserve committed whole since) is given
//! again. As pure logic: the caller opens.

use std::collections::HashMap;

/// The tries of a commit skipped after its open failed, before one more.
pub const SKIPPED_TRIES: u32 = 1024;

/// The commits, by base and bytes, whose last open for a heap record
/// failed, with the tries still to skip.
#[derive(Debug, Default)]
pub struct RefusedOpens {
    skips: HashMap<(u64, u64), u32>,
}

impl RefusedOpens {
    /// Whether the commit is to be opened on this try: not while a failed
    /// open's skips remain, each call using one.
    pub fn try_now(&mut self, commit: (u64, u64)) -> bool {
        let Some(left) = self.skips.get_mut(&commit) else {
            return true;
        };
        if *left == 0 {
            self.skips.remove(&commit);
            return true;
        }
        *left -= 1;
        false
    }

    /// The commit's open failed: its next [`SKIPPED_TRIES`] tries are
    /// skipped.
    pub fn failed(&mut self, commit: (u64, u64)) {
        self.skips.insert(commit, SKIPPED_TRIES);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMIT: (u64, u64) = (0x5_0000_0000, 0x1_0000);

    #[test]
    fn a_commit_never_refused_is_always_tried() {
        let mut refused = RefusedOpens::default();
        assert!(refused.try_now(COMMIT));
        assert!(refused.try_now(COMMIT));
    }

    #[test]
    fn a_failed_commit_is_skipped_then_tried_once_more() {
        let mut refused = RefusedOpens::default();
        refused.failed(COMMIT);
        assert!((0..SKIPPED_TRIES).all(|_| !refused.try_now(COMMIT)));
        assert!(refused.try_now(COMMIT), "tried again after the skips");
        assert!(
            refused.try_now(COMMIT),
            "and forgotten until it fails again"
        );
        let other = (COMMIT.0, COMMIT.1 * 2);
        refused.failed(COMMIT);
        assert!(refused.try_now(other), "another commit at the same base");
    }
}
