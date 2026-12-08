//! The order the shader compile workers take queued entries in: the
//! shortest text first, so a small entry is not left behind many large
//! ones for the whole run, and entries of the same length in the order
//! they were queued, so the order is the same every run. Pure logic,
//! tested headless; the workers and their lock are in the D3D12 code.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Queued jobs, each with the length of the text it compiles.
#[derive(Debug)]
pub struct CompileQueue<J> {
    /// The jobs, least (shortest, then earliest) on top.
    queued: BinaryHeap<Reverse<Queued<J>>>,
    /// How many jobs were ever queued: the next job's sequence number.
    pushed: u64,
}

/// One queued job and what orders it.
#[derive(Debug)]
struct Queued<J> {
    /// The length of the job's text, in bytes.
    length: usize,
    /// When it was queued, among all jobs: ties go to the earlier.
    sequence: u64,
    job: J,
}

impl<J> Queued<J> {
    /// What the queue orders by.
    fn rank(&self) -> (usize, u64) {
        (self.length, self.sequence)
    }
}

// Ordered by rank alone: the job itself need not be comparable.
impl<J> PartialEq for Queued<J> {
    fn eq(&self, other: &Self) -> bool {
        self.rank() == other.rank()
    }
}

impl<J> Eq for Queued<J> {}

impl<J> PartialOrd for Queued<J> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<J> Ord for Queued<J> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank().cmp(&other.rank())
    }
}

impl<J> CompileQueue<J> {
    /// An empty queue.
    pub fn new() -> CompileQueue<J> {
        CompileQueue {
            queued: BinaryHeap::new(),
            pushed: 0,
        }
    }

    /// Queues `job`, whose text is `length` bytes long.
    pub fn push(&mut self, length: usize, job: J) {
        let sequence = self.pushed;
        self.pushed += 1;
        self.queued.push(Reverse(Queued {
            length,
            sequence,
            job,
        }));
    }

    /// The shortest queued job, the earliest queued of equal ones, taken
    /// off the queue; None when it is empty.
    pub fn pop(&mut self) -> Option<J> {
        self.queued.pop().map(|Reverse(queued)| queued.job)
    }
}

impl<J> Default for CompileQueue<J> {
    fn default() -> CompileQueue<J> {
        CompileQueue::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every job `queue` holds, in the order the workers take them.
    fn drained(queue: &mut CompileQueue<&'static str>) -> Vec<&'static str> {
        std::iter::from_fn(|| queue.pop()).collect()
    }

    #[test]
    fn a_short_entry_queued_last_is_taken_first() {
        let mut queue = CompileQueue::new();
        queue.push(90_000, "large");
        queue.push(40_000, "middle");
        queue.push(70_000, "larger");
        queue.push(500, "small");
        assert_eq!(drained(&mut queue), ["small", "middle", "larger", "large"]);
        assert_eq!(queue.pop(), None);
    }

    #[test]
    fn entries_of_one_length_are_taken_in_the_order_queued() {
        let mut queue = CompileQueue::new();
        for job in ["first", "second", "third", "fourth"] {
            queue.push(1000, job);
        }
        assert_eq!(drained(&mut queue), ["first", "second", "third", "fourth"]);
    }

    #[test]
    fn an_entry_queued_after_some_were_taken_still_goes_by_its_length() {
        let mut queue = CompileQueue::new();
        queue.push(300, "a");
        queue.push(200, "b");
        assert_eq!(queue.pop(), Some("b"));
        queue.push(300, "c");
        queue.push(100, "d");
        assert_eq!(drained(&mut queue), ["d", "a", "c"]);
    }

    #[test]
    fn an_empty_queue_gives_nothing() {
        let mut queue = CompileQueue::<&str>::default();
        assert_eq!(queue.pop(), None);
    }
}
