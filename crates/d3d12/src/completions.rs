//! The order in which work held for the host GPU is let go
//! (docs/shader-draw-form.md §9.6, §12.4 step 23), as pure logic: each
//! action waits for a fence value of the host queue's timeline, and
//! actions leave in the order they came, each only once the GPU has
//! reached its value. The title's value writes, timestamps and signals
//! are such actions: a value the title can see is never written before
//! the GPU work it covers has run, and never ahead of one queued before
//! it.

use std::collections::VecDeque;

/// Actions held until the GPU reaches a fence value, oldest first.
#[derive(Debug)]
pub struct Completions<A> {
    /// Each held action and the value it waits for. The values never fall
    /// from front to back ([`Completions::push`]).
    held: VecDeque<(u64, A)>,
    /// The value the newest held action waits for, or waited for.
    newest: u64,
    /// Actions pushed so far.
    pushed: u64,
    /// Actions taken so far: the first `taken` pushed.
    taken: u64,
}

impl<A> Default for Completions<A> {
    fn default() -> Self {
        Completions {
            held: VecDeque::new(),
            newest: 0,
            pushed: 0,
            taken: 0,
        }
    }
}

impl<A> Completions<A> {
    /// Holds `action` until the GPU reaches `after`, or the value an
    /// action pushed before it waits for when that is higher, so that no
    /// action leaves ahead of an older one. Returns its ticket: the count
    /// of actions pushed so far, it included ([`Completions::taken_through`]).
    pub fn push(&mut self, after: u64, action: A) -> u64 {
        self.newest = self.newest.max(after);
        self.held.push_back((self.newest, action));
        self.pushed += 1;
        self.pushed
    }

    /// The value the oldest held action waits for; `None` when none is
    /// held.
    pub fn next(&self) -> Option<u64> {
        self.held.front().map(|&(after, _)| after)
    }

    /// The held actions the GPU, at `completed`, has passed the values of,
    /// oldest first. They count as taken.
    pub fn take_passed(&mut self, completed: u64) -> Vec<A> {
        let mut passed = Vec::new();
        while self.next().is_some_and(|after| after <= completed) {
            if let Some((_, action)) = self.held.pop_front() {
                passed.push(action);
            }
        }
        self.taken += passed.len() as u64;
        passed
    }

    /// The ticket of the newest action pushed so far (0 for none).
    pub fn pushed(&self) -> u64 {
        self.pushed
    }

    /// Whether every action up to the one `ticket` names has been taken.
    pub fn taken_through(&self, ticket: u64) -> bool {
        self.taken >= ticket
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_leaves_before_the_gpu_reaches_its_value() {
        let mut held = Completions::default();
        held.push(5, 'a');
        assert_eq!(held.next(), Some(5));
        assert!(held.take_passed(4).is_empty(), "4 is short of 5");
        assert_eq!(held.take_passed(5), ['a']);
        assert_eq!(held.next(), None);
    }

    #[test]
    fn actions_leave_in_the_order_they_came() {
        let mut held = Completions::default();
        held.push(3, 'a');
        held.push(7, 'b');
        held.push(7, 'c');
        assert_eq!(held.take_passed(6), ['a']);
        assert_eq!(held.take_passed(100), ['b', 'c']);
    }

    #[test]
    fn a_lower_value_pushed_later_waits_for_the_one_before_it() {
        // A signal queued when no work was submitted since still follows
        // the writes of the execute before it.
        let mut held = Completions::default();
        held.push(9, 'a');
        held.push(2, 'b');
        assert_eq!(held.next(), Some(9));
        assert!(held.take_passed(8).is_empty(), "b may not pass a");
        assert_eq!(held.take_passed(9), ['a', 'b']);
        // Once all have left, a later action still waits for 9 at least:
        // the timeline never goes back.
        held.push(1, 'c');
        assert_eq!(held.next(), Some(9));
    }

    #[test]
    fn a_ticket_is_taken_once_every_action_up_to_it_left() {
        let mut held = Completions::default();
        assert!(held.taken_through(held.pushed()), "nothing pushed");
        let first = held.push(1, 'a');
        let second = held.push(2, 'b');
        assert_eq!((first, second, held.pushed()), (1, 2, 2));
        assert!(!held.taken_through(first));
        held.take_passed(1);
        assert!(held.taken_through(first) && !held.taken_through(second));
        held.take_passed(2);
        assert!(held.taken_through(second));
    }
}
