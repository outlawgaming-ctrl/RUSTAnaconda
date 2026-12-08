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

#[cfg(test)]
mod tests {
    use super::*;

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
}
