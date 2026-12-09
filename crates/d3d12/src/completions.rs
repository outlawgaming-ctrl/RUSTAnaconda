//! The order in which work held for the host GPU is let go
//! (docs/shader-draw-form.md §9.6, §12.4 step 23), as pure logic: each
//! action waits for a fence value of the host queue's timeline, and
//! actions leave in the order they came, each only once the GPU has
//! reached its value. The title's value writes, timestamps and signals
//! are such actions: a value the title can see is never written before
//! the GPU work it covers has run, and never ahead of one queued before
//! it. Each action also names the title bytes it writes, so a free of
//! title memory waits only for the actions that write into it (§12.4 step
//! 62).

use std::collections::VecDeque;

/// Title bytes an action writes, as (address, bytes) each.
pub type Writes = Vec<(u64, u64)>;

/// Actions held until the GPU reaches a fence value, oldest first.
#[derive(Debug)]
pub struct Completions<A> {
    /// Each held action, the value it waits for and the title bytes it
    /// writes, as (address, bytes). The values never fall from front to
    /// back ([`Completions::push`]).
    held: VecDeque<(u64, Writes, A)>,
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
    /// Holds `action`, which writes the title bytes `writes` names as
    /// (address, bytes), until the GPU reaches `after`, or the value an
    /// action pushed before it waits for when that is higher, so that no
    /// action leaves ahead of an older one. Returns its ticket: the count
    /// of actions pushed so far, it included ([`Completions::taken_through`]).
    pub fn push(&mut self, after: u64, writes: Writes, action: A) -> u64 {
        self.newest = self.newest.max(after);
        self.held.push_back((self.newest, writes, action));
        self.pushed += 1;
        self.pushed
    }

    /// The value the oldest held action waits for; `None` when none is
    /// held.
    pub fn next(&self) -> Option<u64> {
        self.held.front().map(|&(after, _, _)| after)
    }

    /// The ticket of the newest held action that writes into a page any of
    /// the `len` bytes at `address` touch; `None` when none does. A free
    /// takes whole pages, so a write next to the freed bytes in one of
    /// them is waited for too. Actions leave in order, so once it is taken
    /// every older one is too. A `len` of 0 (a whole allocation whose size
    /// is not known here) or a span past the end of the address space
    /// names the newest held action: everything.
    pub fn last_over(&self, address: u64, len: u64) -> Option<u64> {
        let pages = freed_pages(address, len);
        let newest = self.held.iter().rposition(|(_, writes, _)| {
            pages.map_or(true, |(start, end)| {
                writes
                    .iter()
                    .any(|&(at, bytes)| at < end && start < at.saturating_add(bytes))
            })
        })?;
        Some(self.taken + newest as u64 + 1)
    }

    /// The held actions the GPU, at `completed`, has passed the values of,
    /// oldest first. They count as taken.
    pub fn take_passed(&mut self, completed: u64) -> Vec<A> {
        let mut passed = Vec::new();
        while self.next().is_some_and(|after| after <= completed) {
            if let Some((_, _, action)) = self.held.pop_front() {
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

/// The bytes of a host page, the least a free of title memory takes.
pub const PAGE_BYTES: u64 = 0x1000;

/// The pages a free of the `len` bytes at `address` takes, as the start
/// and end addresses: the bytes rounded out to whole pages. `None` for a
/// `len` of 0 or a span past the end of the address space.
fn freed_pages(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len).filter(|_| len != 0)?;
    let end = end.checked_next_multiple_of(PAGE_BYTES)?;
    Some((address - address % PAGE_BYTES, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_leaves_before_the_gpu_reaches_its_value() {
        let mut held = Completions::default();
        held.push(5, Vec::new(), 'a');
        assert_eq!(held.next(), Some(5));
        assert!(held.take_passed(4).is_empty(), "4 is short of 5");
        assert_eq!(held.take_passed(5), ['a']);
        assert_eq!(held.next(), None);
    }

    #[test]
    fn actions_leave_in_the_order_they_came() {
        let mut held = Completions::default();
        held.push(3, Vec::new(), 'a');
        held.push(7, Vec::new(), 'b');
        held.push(7, Vec::new(), 'c');
        assert_eq!(held.take_passed(6), ['a']);
        assert_eq!(held.take_passed(100), ['b', 'c']);
    }

    #[test]
    fn a_lower_value_pushed_later_waits_for_the_one_before_it() {
        // A signal queued when no work was submitted since still follows
        // the writes of the execute before it.
        let mut held = Completions::default();
        held.push(9, Vec::new(), 'a');
        held.push(2, Vec::new(), 'b');
        assert_eq!(held.next(), Some(9));
        assert!(held.take_passed(8).is_empty(), "b may not pass a");
        assert_eq!(held.take_passed(9), ['a', 'b']);
        // Once all have left, a later action still waits for 9 at least:
        // the timeline never goes back.
        held.push(1, Vec::new(), 'c');
        assert_eq!(held.next(), Some(9));
    }

    #[test]
    fn a_ticket_is_taken_once_every_action_up_to_it_left() {
        let mut held = Completions::default();
        assert!(held.taken_through(held.pushed()), "nothing pushed");
        let first = held.push(1, Vec::new(), 'a');
        let second = held.push(2, Vec::new(), 'b');
        assert_eq!((first, second, held.pushed()), (1, 2, 2));
        assert!(!held.taken_through(first));
        held.take_passed(1);
        assert!(held.taken_through(first) && !held.taken_through(second));
        held.take_passed(2);
        assert!(held.taken_through(second));
    }

    /// The freed span of the tests: 16 bytes inside the page at 0x1000.
    const FREED: (u64, u64) = (0x1010, 0x10);

    #[test]
    fn no_held_write_in_the_pages_names_no_ticket() {
        let mut held = Completions::default();
        assert_eq!(held.last_over(FREED.0, FREED.1), None, "nothing held");
        held.push(1, vec![(0x2000, 4)], 'a');
        held.push(1, Vec::new(), 'b');
        assert_eq!(held.last_over(FREED.0, FREED.1), None);
    }

    #[test]
    fn a_write_anywhere_in_the_freed_pages_is_found_and_one_byte_out_is_not() {
        let (at, len) = FREED;
        let over = |write: (u64, u64)| {
            let mut held = Completions::default();
            held.push(1, vec![write], 'a');
            held.last_over(at, len)
        };
        assert_eq!(over((at, 1)), Some(1), "the first freed byte");
        assert_eq!(over((at + len - 1, 1)), Some(1), "the last freed byte");
        // A free takes whole pages: a write beside the bytes in their page
        // lands in memory that goes too.
        assert_eq!(over((0x1000, 1)), Some(1), "the page's first byte");
        assert_eq!(over((0x1fff, 1)), Some(1), "the page's last byte");
        assert_eq!(over((0xffc, 5)), Some(1), "ends on the page's first byte");
        assert_eq!(over((0xffc, 4)), None, "ends one byte before the page");
        assert_eq!(over((0x2000, 8)), None, "starts one byte after the page");
    }

    #[test]
    fn a_span_over_a_page_bound_takes_both_pages() {
        let mut held = Completions::default();
        held.push(1, vec![(0x2ff8, 8)], 'a');
        assert_eq!(
            held.last_over(0x1ffc, 8),
            Some(1),
            "pages 0x1000 and 0x2000"
        );
        assert_eq!(held.last_over(0x1ffc, 4), None, "page 0x1000 only");
    }

    #[test]
    fn the_newest_held_write_in_the_span_is_named() {
        let mut held = Completions::default();
        held.push(1, vec![(FREED.0, 4)], 'a');
        held.push(2, vec![(FREED.0 + 8, 8)], 'b');
        held.push(3, vec![(0x9000, 8)], 'c');
        assert_eq!(held.last_over(FREED.0, FREED.1), Some(2));
        // Tickets count from the first pushed, not the first held.
        held.take_passed(1);
        assert_eq!(held.last_over(FREED.0, FREED.1), Some(2));
        held.take_passed(2);
        assert_eq!(held.last_over(FREED.0, FREED.1), None);
    }

    #[test]
    fn a_whole_allocation_or_a_span_that_wraps_names_the_newest_held() {
        let mut held = Completions::default();
        assert_eq!(held.last_over(FREED.0, 0), None, "nothing held");
        held.push(1, vec![(0x9000, 8)], 'a');
        held.push(1, Vec::new(), 'b');
        assert_eq!(held.last_over(FREED.0, 0), Some(2), "len 0: everything");
        assert_eq!(
            held.last_over(u64::MAX - 4, 8),
            Some(2),
            "wraps: everything"
        );
        assert_eq!(
            held.last_over(u64::MAX - 8, 4),
            Some(2),
            "the last page's end wraps: everything"
        );
    }
}
