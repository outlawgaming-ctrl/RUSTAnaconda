//! Frames in flight: a fixed ring of slots (each a command allocator on the
//! GPU side), each reused only once the fence value of the submission that
//! last used it has passed. Pure logic, tested headless.

/// The slots of the frames in flight and the fence value each waits on.
#[derive(Debug)]
pub struct FenceRing {
    /// Per slot: the fence value its last submission signals (0: never
    /// used, passed from the start).
    values: Vec<u64>,
    next: usize,
}

impl FenceRing {
    /// A ring of `slots` slots, at least one.
    pub fn new(slots: usize) -> Result<FenceRing, String> {
        if slots == 0 {
            return Err("a fence ring needs at least one slot".into());
        }
        Ok(FenceRing {
            values: vec![0; slots],
            next: 0,
        })
    }

    /// How many slots the ring has.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Always false: a ring has a slot at least ([`FenceRing::new`]).
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The next slot to record into, and the fence value to wait for before
    /// reusing it. The slot stays next until [`FenceRing::submitted`].
    pub fn next(&self) -> (usize, u64) {
        (self.next, self.values[self.next])
    }

    /// The slot [`FenceRing::next`] gave was submitted, signalling `fence`:
    /// it is busy until then, and the following slot is next.
    pub fn submitted(&mut self, fence: u64) {
        self.values[self.next] = fence;
        self.next = (self.next + 1) % self.values.len();
    }

    /// The highest fence value any slot waits on: all work passed once it
    /// has.
    pub fn last(&self) -> u64 {
        self.values.iter().copied().max().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_cycle_and_wait_for_their_own_last_submission() {
        let mut r = FenceRing::new(2).unwrap();
        assert_eq!(r.len(), 2);
        assert!(!r.is_empty());
        assert_eq!(r.next(), (0, 0));
        r.submitted(5);
        assert_eq!(r.next(), (1, 0));
        r.submitted(6);
        assert_eq!(r.next(), (0, 5));
        // Not submitted: the same slot is still next.
        assert_eq!(r.next(), (0, 5));
        r.submitted(9);
        assert_eq!(r.next(), (1, 6));
        assert_eq!(r.last(), 9);
    }

    #[test]
    fn a_ring_needs_a_slot() {
        assert!(FenceRing::new(0).is_err());
        let mut one = FenceRing::new(1).unwrap();
        one.submitted(3);
        assert_eq!(one.next(), (0, 3));
    }
}
