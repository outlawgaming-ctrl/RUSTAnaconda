//! The order the shader compile workers take queued entries in: compute
//! entries first ([`Class`]), then the shortest text, so a small entry is
//! not left behind many large ones for the whole run, and entries of the
//! same class and length in the order they were queued, so the order is the same every run; and how a job's
//! answer comes back ([`Reply`]), with whether the job is over
//! ([`JobOver`]). The queue also says how deep it is and the longest a
//! job has waited in it, for the run's measure line; and one job for
//! every asker of the same text while it runs ([`Shared`]). Pure logic,
//! tested headless; the workers and their lock are in the D3D12 code.

use std::cmp::{Ordering, Reverse};
use std::collections::hash_map::Entry;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What a queued entry is for, declared in the order the workers take
/// them. A dispatch refused while its program compiles leaves the buffers
/// it may write stale, so every later read of them is refused; a draw
/// refused while its pipeline compiles costs only that draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Class {
    /// A compute program's entry.
    Compute,
    /// A draw pipeline's entry, a mesh pipeline's waves entry included.
    Draw,
}

/// Queued jobs, each with its class and the length of the text it
/// compiles.
#[derive(Debug)]
pub struct CompileQueue<J> {
    /// The jobs, least (compute, then shortest, then earliest) on top.
    queued: BinaryHeap<Reverse<Queued<J>>>,
    /// How many jobs were ever queued: the next job's sequence number.
    pushed: u64,
    /// The longest a job taken off the queue waited in it.
    longest_wait: Duration,
}

/// One queued job and what orders it.
#[derive(Debug)]
struct Queued<J> {
    /// What the job is for: compute jobs go first.
    class: Class,
    /// The length of the job's text, in bytes.
    length: usize,
    /// When it was queued, among all jobs: ties go to the earlier.
    sequence: u64,
    /// When it was queued, by the clock.
    queued_at: Instant,
    job: J,
}

impl<J> Queued<J> {
    /// What the queue orders by.
    fn rank(&self) -> (Class, usize, u64) {
        (self.class, self.length, self.sequence)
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
            longest_wait: Duration::ZERO,
        }
    }

    /// Queues `job`, of `class`, whose text is `length` bytes long, at
    /// `now`.
    pub fn push(&mut self, class: Class, length: usize, job: J, now: Instant) {
        let sequence = self.pushed;
        self.pushed += 1;
        self.queued.push(Reverse(Queued {
            class,
            length,
            sequence,
            queued_at: now,
            job,
        }));
    }

    /// The first queued compute job, else draw job: the shortest of its
    /// class, the earliest queued of equal ones, taken
    /// off the queue at `now`; None when it is empty.
    pub fn pop(&mut self, now: Instant) -> Option<J> {
        let Reverse(queued) = self.queued.pop()?;
        let waited = now.saturating_duration_since(queued.queued_at);
        self.longest_wait = self.longest_wait.max(waited);
        Some(queued.job)
    }

    /// How many jobs are queued.
    pub fn len(&self) -> usize {
        self.queued.len()
    }

    /// Whether no job is queued.
    pub fn is_empty(&self) -> bool {
        self.queued.is_empty()
    }

    /// The longest a job has waited in the queue as at `now`: taken off
    /// it, or still queued, so a job left behind for ever shows. Walks the
    /// queued jobs: for the run's measure line, not for every frame.
    pub fn longest_wait(&self, now: Instant) -> Duration {
        let queued = self.queued.iter().map(|Reverse(queued)| queued.queued_at);
        queued
            .map(|at| now.saturating_duration_since(at))
            .fold(self.longest_wait, Duration::max)
    }
}

impl<J> Default for CompileQueue<J> {
    fn default() -> CompileQueue<J> {
        CompileQueue::new()
    }
}

/// Whether one queued job is over: answered, or dropped unanswered when
/// its worker stopped. A description waiting on its entries holds theirs,
/// so it is tried again only when one of its own is over, not at every
/// other entry's.
#[derive(Clone, Debug, Default)]
pub struct JobOver(Arc<AtomicBool>);

impl JobOver {
    /// Whether the job is over: its answer, if any, can be received.
    pub fn is_over(&self) -> bool {
        self.0.load(AtomicOrdering::Acquire)
    }
}

/// Whether a description waiting on the jobs `waiting` is tried again
/// now: once one of its own is over, not at another entry's finish. With
/// none held, which no path should leave, it is tried, so it never waits
/// for ever.
pub fn try_again(waiting: &[JobOver]) -> bool {
    waiting.is_empty() || waiting.iter().any(JobOver::is_over)
}

/// Where a worker answers one job: its answer goes on the channel, and the
/// job's [`JobOver`] is set once the answer is sent or, unanswered, when
/// this is dropped.
#[derive(Debug)]
pub struct Reply<T> {
    answer: Sender<T>,
    over: JobOver,
}

impl<T> Reply<T> {
    /// Sends `answer`; nothing waits for it when the receiver is gone.
    pub fn send(self, answer: T) {
        let _ = self.answer.send(answer);
    }
}

impl<T> Drop for Reply<T> {
    fn drop(&mut self) {
        self.over.0.store(true, AtomicOrdering::Release);
    }
}

/// A new job's reply, the receiver its answer comes on, and its
/// [`JobOver`].
pub fn reply<T>() -> (Reply<T>, Receiver<T>, JobOver) {
    let (answer, answered) = mpsc::channel();
    let over = JobOver::default();
    let reply = Reply {
        answer,
        over: over.clone(),
    };
    (reply, answered, over)
}

/// Jobs started once a text, each answer shared by every asker of that
/// text: two compute programs with the same entry queue one compile, and
/// one stalled job holds one worker, not two. A text is a key until its
/// job's answer is first taken, so no text is kept after that; the same
/// text asked for after that starts a new job.
#[derive(Debug)]
pub struct Shared<T> {
    slots: Vec<Slot<T>>,
    /// The slot of each text whose job runs; the key is the job's own
    /// text, so it is not copied.
    by_text: HashMap<Arc<str>, usize>,
    /// The bytes of the texts in `by_text`, kept as they change.
    text_bytes: usize,
}

/// One job: running, with where its answer comes and its text, or done.
#[derive(Debug)]
enum Slot<T> {
    Waiting(Receiver<T>, Arc<str>),
    Done(T),
}

impl<T: Clone> Shared<T> {
    /// No jobs.
    pub fn new() -> Shared<T> {
        Shared {
            slots: Vec::new(),
            by_text: HashMap::new(),
            text_bytes: 0,
        }
    }

    /// The slot of `text`'s job, and whether this call started it:
    /// `start` runs, given the text, only when no job of the same text
    /// runs now. The text is hashed here, once, so asking for a slot's
    /// answer neither copies nor hashes it.
    pub fn slot(
        &mut self,
        text: Arc<str>,
        start: impl FnOnce(Arc<str>) -> Receiver<T>,
    ) -> (usize, bool) {
        match self.by_text.entry(text) {
            Entry::Occupied(running) => (*running.get(), false),
            Entry::Vacant(new) => {
                let slot = self.slots.len();
                let text = new.key().clone();
                self.text_bytes += text.len();
                self.slots.push(Slot::Waiting(start(text.clone()), text));
                new.insert(slot);
                (slot, true)
            }
        }
    }

    /// The answer of the job in `slot`, a number [`slot`](Shared::slot)
    /// gave: None while the job runs, `stopped()` once its sender is gone
    /// unanswered. The first answer is kept for every asker, and the
    /// text's key removed.
    ///
    /// # Panics
    ///
    /// When `slot` was never given.
    pub fn answer(&mut self, slot: usize, stopped: impl FnOnce() -> T) -> Option<T> {
        let answer = match &self.slots[slot] {
            Slot::Done(answer) => return Some(answer.clone()),
            Slot::Waiting(done, _) => match done.try_recv() {
                Ok(answer) => answer,
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => stopped(),
            },
        };
        let done = std::mem::replace(&mut self.slots[slot], Slot::Done(answer.clone()));
        if let Slot::Waiting(_, text) = done {
            self.by_text.remove(&text);
            self.text_bytes -= text.len();
        }
        Some(answer)
    }

    /// The bytes of text held as keys now: those of the jobs running.
    pub fn text_bytes(&self) -> usize {
        self.text_bytes
    }
}

impl<T: Clone> Default for Shared<T> {
    fn default() -> Shared<T> {
        Shared::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every job `queue` holds, in the order the workers take them.
    fn drained(queue: &mut CompileQueue<&'static str>) -> Vec<&'static str> {
        let now = Instant::now();
        std::iter::from_fn(|| queue.pop(now)).collect()
    }

    #[test]
    fn a_short_entry_queued_last_is_taken_first() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(Class::Draw, 90_000, "large", now);
        queue.push(Class::Draw, 40_000, "middle", now);
        queue.push(Class::Draw, 70_000, "larger", now);
        queue.push(Class::Draw, 500, "small", now);
        assert_eq!(drained(&mut queue), ["small", "middle", "larger", "large"]);
        assert_eq!(queue.pop(now), None);
    }

    #[test]
    fn entries_of_one_length_are_taken_in_the_order_queued() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        for job in ["first", "second", "third", "fourth"] {
            queue.push(Class::Draw, 1000, job, now);
        }
        assert_eq!(drained(&mut queue), ["first", "second", "third", "fourth"]);
    }

    #[test]
    fn an_entry_queued_after_some_were_taken_still_goes_by_its_length() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(Class::Draw, 300, "a", now);
        queue.push(Class::Draw, 200, "b", now);
        assert_eq!(queue.pop(now), Some("b"));
        queue.push(Class::Draw, 300, "c", now);
        queue.push(Class::Draw, 100, "d", now);
        assert_eq!(drained(&mut queue), ["d", "a", "c"]);
    }

    #[test]
    fn a_compute_entry_is_taken_before_every_draw_entry() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(Class::Draw, 500, "small draw", now);
        queue.push(Class::Draw, 40_000, "large draw", now);
        queue.push(Class::Compute, 90_000, "compute", now);
        assert_eq!(drained(&mut queue), ["compute", "small draw", "large draw"]);
    }

    #[test]
    fn compute_entries_go_shortest_first_among_themselves() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(Class::Compute, 9000, "large", now);
        queue.push(Class::Draw, 10, "draw", now);
        queue.push(Class::Compute, 300, "first small", now);
        queue.push(Class::Compute, 300, "second small", now);
        assert_eq!(
            drained(&mut queue),
            ["first small", "second small", "large", "draw"]
        );
    }

    #[test]
    fn a_job_is_over_only_once_its_own_reply_is_sent_or_dropped() {
        let (waited_for, answered, over) = reply::<u32>();
        let (other, _, other_over) = reply::<u32>();
        // A description waiting on the first job's entry.
        let waiting = [over.clone()];
        other.send(7);
        assert!(other_over.is_over());
        assert!(
            !try_again(&waiting),
            "another entry's finish is not its own"
        );
        waited_for.send(5);
        assert!(try_again(&waiting));
        assert!(try_again(&[]), "with none held, tried");
        assert_eq!(answered.try_recv(), Ok(5), "sent before it was over");
        // Dropped unanswered, as when the last worker stops.
        let (dropped, never, over) = reply::<u32>();
        drop(dropped);
        assert!(over.is_over());
        assert!(never.try_recv().is_err());
    }

    #[test]
    fn the_queue_says_its_depth_and_the_longest_wait_on_a_fake_clock() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let mut queue = CompileQueue::new();
        queue.push(Class::Draw, 900, "large", at(0));
        queue.push(Class::Draw, 100, "small", at(2));
        assert_eq!(queue.len(), 2);
        assert_eq!(
            queue.longest_wait(at(2)),
            Duration::from_secs(2),
            "still queued"
        );
        // The small one waited 3 s; the large one, still queued, waits on.
        assert_eq!(queue.pop(at(5)), Some("small"));
        assert_eq!(queue.len(), 1);
        assert_eq!(queue.longest_wait(at(5)), Duration::from_secs(5));
        assert_eq!(queue.pop(at(9)), Some("large"));
        assert!(queue.is_empty());
        // Taken, its wait is kept; a later short one does not lower it.
        queue.push(Class::Draw, 10, "tiny", at(20));
        assert_eq!(queue.pop(at(21)), Some("tiny"));
        assert_eq!(queue.longest_wait(at(30)), Duration::from_secs(9));
    }

    #[test]
    fn an_empty_queue_gives_nothing() {
        let mut queue = CompileQueue::<&str>::default();
        let now = Instant::now();
        assert_eq!(queue.pop(now), None);
        assert!(queue.is_empty());
        assert_eq!(queue.longest_wait(now), Duration::ZERO);
    }

    /// A job of `text` started in `shared`, counting starts in `started`,
    /// and the sender its answer goes on.
    fn started(
        shared: &mut Shared<u32>,
        text: &str,
        started: &mut usize,
    ) -> (usize, bool, Option<Sender<u32>>) {
        let mut sender = None;
        let (slot, new) = shared.slot(text.into(), |_| {
            *started += 1;
            let (send, receive) = mpsc::channel();
            sender = Some(send);
            receive
        });
        (slot, new, sender)
    }

    #[test]
    fn the_same_text_asked_twice_starts_one_job_and_shares_its_answer() {
        let mut shared = Shared::new();
        let mut starts = 0;
        let (first, new, sender) = started(&mut shared, "entry", &mut starts);
        assert!(new);
        let (second, new, none) = started(&mut shared, "entry", &mut starts);
        assert!(!new && none.is_none());
        assert_eq!((first, starts), (second, 1));
        assert_eq!(shared.text_bytes(), "entry".len());
        assert_eq!(shared.answer(first, || 0), None, "still running");
        sender.unwrap().send(7).unwrap();
        assert_eq!(shared.answer(first, || 0), Some(7));
        assert_eq!(shared.answer(second, || 0), Some(7), "every asker");
        assert_eq!(shared.text_bytes(), 0, "a done text is not kept");
        let (again, new, _) = started(&mut shared, "entry", &mut starts);
        assert!(new, "done: the same text starts again");
        assert_ne!(again, first);
        assert_eq!(starts, 2);
    }

    #[test]
    fn different_texts_get_different_jobs() {
        let mut shared = Shared::new();
        let mut starts = 0;
        let (a, _, _) = started(&mut shared, "a", &mut starts);
        let (b, new, _) = started(&mut shared, "bb", &mut starts);
        assert!(new);
        assert_ne!(a, b);
        assert_eq!((starts, shared.text_bytes()), (2, 3));
    }

    #[test]
    fn a_job_dropped_unanswered_gives_stopped_once_for_every_asker() {
        let mut shared = Shared::<u32>::default();
        let mut starts = 0;
        let (slot, _, sender) = started(&mut shared, "entry", &mut starts);
        drop(sender);
        assert_eq!(shared.answer(slot, || 9), Some(9));
        assert_eq!(shared.answer(slot, || unreachable!("kept")), Some(9));
        assert_eq!(shared.text_bytes(), 0);
    }
}
