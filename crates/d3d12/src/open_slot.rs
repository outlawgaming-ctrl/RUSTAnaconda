//! Something opened once, slowly, outside the lock that guards it
//! (§2.5; run 233: a title region opened under the regions' lock held every
//! record thread for 663 ms). The first caller claims the opening and
//! opens with the lock let go; a caller that finds it opening waits for
//! that one, and nothing closes it meanwhile. As pure logic: the waiting
//! is the owner's (a condition variable on the same lock).

/// A thing that is closed, being opened by one caller, or open.
#[derive(Debug, Default)]
pub enum OpenSlot<T> {
    /// Not open: the next caller opens it.
    #[default]
    Closed,
    /// A caller is opening it, with the lock let go.
    Opening,
    /// Open.
    Open(T),
}

/// What a caller is to do with an [`OpenSlot`].
#[derive(Debug, PartialEq, Eq)]
pub enum Claim<'a, T> {
    /// It is open: use it.
    Ready(&'a T),
    /// Another caller is opening it: wait, then ask again.
    Wait,
    /// The caller opens it, with the lock let go, then hands the result to
    /// [`OpenSlot::opened`].
    Mine,
}

impl<T> OpenSlot<T> {
    /// What the caller is to do; a claim to open marks it opening.
    pub fn claim(&mut self) -> Claim<'_, T> {
        match self {
            OpenSlot::Open(made) => Claim::Ready(made),
            OpenSlot::Opening => Claim::Wait,
            OpenSlot::Closed => {
                *self = OpenSlot::Opening;
                Claim::Mine
            }
        }
    }

    /// The claimant's open ended: open with `made`, or closed again when it
    /// failed, so a later caller tries again. Waiters are then to be woken.
    pub fn opened(&mut self, made: Option<T>) {
        debug_assert!(self.is_opening(), "only the claimant hands in its open");
        *self = made.map_or(OpenSlot::Closed, OpenSlot::Open);
    }

    /// The open thing, if open.
    pub fn get(&self) -> Option<&T> {
        match self {
            OpenSlot::Open(made) => Some(made),
            _ => None,
        }
    }

    /// Whether it is neither open nor opening.
    pub fn is_closed(&self) -> bool {
        matches!(self, OpenSlot::Closed)
    }

    /// Whether a caller is opening it: a close must wait for that.
    pub fn is_opening(&self) -> bool {
        matches!(self, OpenSlot::Opening)
    }

    /// Closes it, if open. Not while it is opening: the caller waits for
    /// that first ([`OpenSlot::is_opening`]).
    pub fn close(&mut self) {
        debug_assert!(!self.is_opening(), "a close waits for the open");
        *self = OpenSlot::Closed;
    }
}

/// What a free of title memory waits for before its pages go
/// (docs/shader-draw-form.md §12.4 step 62).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseWait {
    /// The replay lock only, so no execute records meanwhile: a host list
    /// names a region only through its open heap, and a heap closes only
    /// once the GPU is idle, so no list in flight names a closed region.
    LockOnly,
    /// The replay lock and the GPU's last list: a region is open, or being
    /// opened, and a list in flight may read it.
    Idle,
}

/// What a free that touches regions with the heaps `slots` waits for:
/// nothing when it touches none, [`ReleaseWait::Idle`] when one is open
/// or opening or `old_rule` (`ANACONDA_RELEASE_WAITS_FOR_GPU`), else
/// [`ReleaseWait::LockOnly`].
pub fn release_wait<'a, T: 'a>(
    slots: impl IntoIterator<Item = &'a OpenSlot<T>>,
    old_rule: bool,
) -> Option<ReleaseWait> {
    let mut slots = slots.into_iter().peekable();
    slots.peek()?;
    let open = slots.any(|slot| !slot.is_closed());
    Some(if old_rule || open {
        ReleaseWait::Idle
    } else {
        ReleaseWait::LockOnly
    })
}

/// Whether a free that took the locks for `wait` must wait again, as for
/// an open region: `now` is what the regions it touches wait for once the
/// locks are held ([`release_wait`] without the old rule), and one of them
/// opened while no lock was held.
pub fn opened_meanwhile(wait: ReleaseWait, now: Option<ReleaseWait>) -> bool {
    wait == ReleaseWait::LockOnly && now == Some(ReleaseWait::Idle)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slots closed, opening and open.
    fn slots() -> [OpenSlot<u8>; 3] {
        let mut opening = OpenSlot::default();
        opening.claim();
        [OpenSlot::Closed, opening, OpenSlot::Open(1)]
    }

    #[test]
    fn a_free_of_closed_regions_takes_the_lock_only() {
        let closed = [OpenSlot::<u8>::Closed, OpenSlot::Closed];
        assert_eq!(release_wait(&closed, false), Some(ReleaseWait::LockOnly));
    }

    #[test]
    fn a_free_of_an_open_or_opening_region_waits_for_the_gpu() {
        let [closed, opening, open] = slots();
        assert_eq!(
            release_wait([&closed, &open], false),
            Some(ReleaseWait::Idle)
        );
        assert_eq!(
            release_wait([&opening, &closed], false),
            Some(ReleaseWait::Idle)
        );
    }

    #[test]
    fn a_free_of_no_region_waits_for_nothing() {
        let none: [OpenSlot<u8>; 0] = [];
        assert_eq!(release_wait(&none, false), None);
        assert_eq!(release_wait(&none, true), None, "nor under the old rule");
    }

    #[test]
    fn the_old_rule_waits_for_the_gpu_for_closed_regions_too() {
        let closed = [OpenSlot::<u8>::Closed];
        assert_eq!(release_wait(&closed, true), Some(ReleaseWait::Idle));
    }

    #[test]
    fn of_two_callers_one_opens_and_the_other_waits_then_uses_it() {
        let mut slot = OpenSlot::default();
        assert_eq!(slot.claim(), Claim::Mine, "the first opens");
        assert_eq!(slot.claim(), Claim::Wait, "the second waits");
        assert!(slot.is_opening() && !slot.is_closed() && slot.get().is_none());
        slot.opened(Some(7));
        assert_eq!(slot.claim(), Claim::Ready(&7), "then uses it");
        assert_eq!(slot.get(), Some(&7));
    }

    #[test]
    fn a_failed_open_leaves_it_closed_for_the_next_caller() {
        let mut slot = OpenSlot::<u8>::default();
        assert_eq!(slot.claim(), Claim::Mine);
        slot.opened(None);
        assert!(!slot.is_opening());
        assert_eq!(slot.claim(), Claim::Mine, "tried again");
    }

    #[test]
    fn a_closed_slot_opens_again() {
        let mut slot = OpenSlot::default();
        slot.claim();
        slot.opened(Some(1));
        assert!(!slot.is_closed());
        slot.close();
        assert!(slot.is_closed());
        assert_eq!(slot.get(), None);
        assert_eq!(slot.claim(), Claim::Mine);
    }

    #[test]
    fn a_free_waits_again_only_for_a_region_opened_after_its_first_look() {
        use ReleaseWait::{Idle, LockOnly};
        assert!(opened_meanwhile(LockOnly, Some(Idle)), "opened meanwhile");
        assert!(!opened_meanwhile(LockOnly, Some(LockOnly)), "still closed");
        assert!(!opened_meanwhile(LockOnly, None), "freed meanwhile");
        assert!(!opened_meanwhile(Idle, Some(Idle)), "waited for already");
        assert!(
            !opened_meanwhile(Idle, Some(LockOnly)),
            "waited for already"
        );
    }
}
