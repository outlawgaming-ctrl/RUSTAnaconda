//! The order the shader compile workers take queued entries in: by
//! [`Tier`] first, held in each job's [`Urgent`] mark: the wide entries
//! of compute programs a made dispatch ran short of regions on (§12.4
//! step 56), then the entries of a pipeline a plain draw is refused for
//! while they compile (step 70), then those of a
//! mesh pipeline a dispatch is refused for while they compile, then the
//! programs that write a refused mesh dispatch's arguments, then the rest
//! of what a mesh draw waits on, then all others
//! (docs/shader-draw-form.md §12.4 steps 39 and 51). Within a tier compute
//! entries go first ([`Class`]), then the shortest text, so a small entry
//! is not left behind many large ones for the whole run, and entries of
//! the same class and length in the order they were queued. Among entries
//! in no tier the order is the same every run; when an entry rises
//! depends on the frame that refused its program, so the place of a
//! raised one may differ between runs.
//!
//! And how a job's answer comes back ([`Reply`]), with whether the job is
//! over ([`JobOver`]). The queue also says how deep it is, split by class
//! and compiler, and the longest a job has waited in it, for the run's
//! measure line; the workers' time by stage ([`WorkerTimes`]); and one job
//! for every asker of the same text while it runs ([`Shared`]). Pure logic,
//! tested headless; the workers and their lock are in the D3D12 code.

use std::collections::hash_map::{Entry, RandomState};
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering as AtomicOrdering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anaconda_memory::StageTime;

use crate::shader_compiler::queue_length;

/// What a queued entry is for, declared in the order the workers take
/// them within a [`Tier`]. A dispatch refused while its program compiles
/// leaves the buffers it may write stale, so every later read of them is
/// refused; a draw refused while its pipeline compiles costs only that
/// draw. A plain draw's entries do not keep this order: the draw that
/// queues them is refused for them, so they rise to
/// [`Tier::DrawRefused`], before compute, or they would wait for as long
/// as compute entries keep coming (docs/shader-draw-form.md §12.4 step
/// 70).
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
    /// The jobs, in no order: each is ranked when one is taken, as an
    /// urgent mark may change a queued job's rank. A few hundred deep and
    /// taken a few times a second, so a walk costs nothing.
    queued: Vec<Queued<J>>,
    /// How many jobs were ever queued: the next job's sequence number.
    pushed: u64,
    /// The longest a job taken off the queue waited in it.
    longest_wait: Duration,
    /// Bytes of text the queued jobs hold, kept as jobs come and go, for
    /// the `[measure] memory` line (§12.4 step 66).
    text_bytes: usize,
}

/// One queued job and what orders it.
#[derive(Debug)]
struct Queued<J> {
    /// What the job is for: compute jobs go first.
    class: Class,
    /// The length of the job's text, in bytes.
    length: usize,
    /// The bytes of text it holds while queued: its length, or 0 for a job
    /// that makes or reads its text when taken.
    held: usize,
    /// Whether DXC compiles it: it then ranks as the shortest
    /// ([`queue_length`]).
    dxc: bool,
    /// Its tier, read when a job is taken.
    urgent: Urgent,
    /// When it was queued, among all jobs: ties go to the earlier.
    sequence: u64,
    /// When it was queued, by the clock.
    queued_at: Instant,
    job: J,
}

impl<J> Queued<J> {
    /// What the queue orders by, least first: the tier, then compute, then
    /// the shortest, then the earliest queued.
    fn rank(&self) -> (Tier, Class, usize, u64) {
        (
            self.urgent.tier(),
            self.class,
            queue_length(self.length, self.dxc),
            self.sequence,
        )
    }
}

/// How pressing a queued job is, declared in the order the workers take
/// them (docs/shader-draw-form.md §12.4 step 51). A job only rises.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Tier {
    /// The wide entry of a compute program a made dispatch ran short of
    /// regions on: each of its dispatches stops or is refused until it is
    /// made (docs/shader-draw-form.md §12.4 step 56). Before the mesh
    /// tiers: such programs write what mesh draws read.
    Wide,
    /// An entry of a pipeline a plain draw was refused for while it
    /// compiles (docs/shader-draw-form.md §12.4 step 70): a short compile
    /// next to most compute entries, and the draw is asked for again each
    /// frame.
    DrawRefused,
    /// An entry of a mesh pipeline a dispatch was refused for while it
    /// compiles: the dispatch would draw now.
    MeshRefused,
    /// The entry of a compute program that first left a refused indirect
    /// mesh dispatch's arguments stale, while it compiles.
    MeshStaler,
    /// Anything else a mesh draw may wait on (step 39).
    Urgent,
    /// Every other job.
    Rest,
}

impl Tier {
    /// The tiers by their number, as [`Urgent`] stores them.
    const ALL: [Tier; 6] = [
        Tier::Wide,
        Tier::DrawRefused,
        Tier::MeshRefused,
        Tier::MeshStaler,
        Tier::Urgent,
        Tier::Rest,
    ];

    /// This tier with the two mesh tiers stored as `Urgent`, as they are
    /// unless `ANACONDA_MESH_TIERS` is on; the others are kept.
    pub fn as_urgent(self) -> Tier {
        match self {
            Tier::MeshRefused | Tier::MeshStaler => Tier::Urgent,
            tier => tier,
        }
    }

    /// Whether this is one of the two mesh tiers of step 51.
    fn is_mesh(self) -> bool {
        matches!(self, Tier::MeshRefused | Tier::MeshStaler)
    }
}

/// A queued job's [`Tier`]: raised by whoever holds a clone, at any time,
/// and read each time the queue picks a job. It never falls.
#[derive(Clone, Debug)]
pub struct Urgent(Arc<AtomicU8>);

impl Default for Urgent {
    fn default() -> Urgent {
        Urgent(Arc::new(AtomicU8::new(Tier::Rest as u8)))
    }
}

impl Urgent {
    /// Raises the job to `tier`, if that is more pressing than its own.
    pub fn raise(&self, tier: Tier) {
        self.0.fetch_min(tier as u8, AtomicOrdering::Relaxed);
    }

    /// The job's tier.
    pub fn tier(&self) -> Tier {
        Tier::ALL[usize::from(self.0.load(AtomicOrdering::Relaxed))]
    }

    /// Whether the job is in any tier above [`Tier::Rest`].
    pub fn get(&self) -> bool {
        self.tier() != Tier::Rest
    }
}

impl<J> CompileQueue<J> {
    /// An empty queue.
    pub fn new() -> CompileQueue<J> {
        CompileQueue {
            queued: Vec::new(),
            pushed: 0,
            longest_wait: Duration::ZERO,
            text_bytes: 0,
        }
    }

    /// Queues `job`, of `class`, whose text is `length` bytes long and
    /// which DXC compiles when `dxc`, at `now`, ranked by the tier
    /// `urgent` holds when a job is taken.
    pub fn push(
        &mut self,
        class: Class,
        length: usize,
        dxc: bool,
        urgent: Urgent,
        job: J,
        now: Instant,
    ) {
        self.queued_holding(class, length, length, dxc, urgent, job, now);
    }

    /// As [`push`](Self::push), for a job that holds no text while queued
    /// (it makes or reads its text when taken): ranked by `length`, not
    /// counted in [`text_bytes`](Self::text_bytes) (step 67.13).
    pub fn push_unheld(
        &mut self,
        class: Class,
        length: usize,
        dxc: bool,
        urgent: Urgent,
        job: J,
        now: Instant,
    ) {
        self.queued_holding(class, length, 0, dxc, urgent, job, now);
    }

    /// Queues `job`, holding `held` bytes of text.
    #[allow(clippy::too_many_arguments)]
    fn queued_holding(
        &mut self,
        class: Class,
        length: usize,
        held: usize,
        dxc: bool,
        urgent: Urgent,
        job: J,
        now: Instant,
    ) {
        let sequence = self.pushed;
        self.pushed += 1;
        self.text_bytes += held;
        self.queued.push(Queued {
            class,
            length,
            held,
            dxc,
            urgent,
            sequence,
            queued_at: now,
            job,
        });
    }

    /// The first queued job of the most pressing [`Tier`]: of those, the
    /// first compute job, else draw job, the shortest of its class, the
    /// earliest queued of equal ones, taken off the queue at `now`; None
    /// when it is empty.
    pub fn pop(&mut self, now: Instant) -> Option<J> {
        let (first, _) = self
            .queued
            .iter()
            .enumerate()
            .min_by_key(|(_, queued)| queued.rank())?;
        // The order is by rank alone, so where the last job moves to does
        // not matter.
        let queued = self.queued.swap_remove(first);
        self.text_bytes -= queued.held;
        let waited = now.saturating_duration_since(queued.queued_at);
        self.longest_wait = self.longest_wait.max(waited);
        Some(queued.job)
    }

    /// Bytes of text the queued jobs hold.
    pub fn text_bytes(&self) -> usize {
        self.text_bytes
    }

    /// How many jobs are queued.
    pub fn len(&self) -> usize {
        self.queued.len()
    }

    /// Whether no job is queued.
    pub fn is_empty(&self) -> bool {
        self.queued.is_empty()
    }

    /// The jobs queued now by class and compiler: compute jobs DXC
    /// compiles, compute jobs FXC compiles, then the same of draw jobs.
    /// Walks the queue: for the run's measure line.
    pub fn counts(&self) -> [usize; 4] {
        let mut counts = [0; 4];
        for queued in &self.queued {
            let class = match queued.class {
                Class::Compute => 0,
                Class::Draw => 2,
            };
            counts[class + usize::from(!queued.dxc)] += 1;
        }
        counts
    }

    /// How many jobs queued now are in any tier above [`Tier::Rest`].
    /// Walks the queue: for the run's measure line.
    pub fn urgent(&self) -> usize {
        self.queued
            .iter()
            .filter(|queued| queued.urgent.get())
            .count()
    }

    /// How many jobs queued now are in one of the two mesh tiers: what a
    /// refused mesh dispatch waits on (step 51). Walks the queue: for the
    /// run's measure line.
    pub fn wanted(&self) -> usize {
        self.queued
            .iter()
            .filter(|queued| queued.urgent.tier().is_mesh())
            .count()
    }

    /// How many jobs queued now are in [`Tier::Wide`] (step 56). Walks the
    /// queue: for the run's measure line.
    pub fn wide(&self) -> usize {
        self.queued
            .iter()
            .filter(|queued| queued.urgent.tier() == Tier::Wide)
            .count()
    }

    /// The longest a job has waited in the queue as at `now`: taken off
    /// it, or still queued, so a job left behind for ever shows. Walks the
    /// queued jobs: for the run's measure line, not for every frame.
    pub fn longest_wait(&self, now: Instant) -> Duration {
        let queued = self.queued.iter().map(|queued| queued.queued_at);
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

/// The most compile workers the rule in code starts: the compiler holds a
/// core each for seconds, and more were not measured.
pub const COMPILE_WORKERS_MAX: usize = 4;

/// How many compile workers to start on `cores` cores when
/// `ANACONDA_COMPILE_WORKERS` is `asked`: 0 keeps the rule, half the cores
/// (the title's own threads keep the rest), from 1 to
/// [`COMPILE_WORKERS_MAX`]; any other count is taken, from 1 to the cores,
/// as more workers than cores only wait on each other.
pub fn workers(cores: usize, asked: u64) -> usize {
    let cores = cores.max(1);
    match asked {
        0 => (cores / 2).clamp(1, COMPILE_WORKERS_MAX),
        asked => usize::try_from(asked).unwrap_or(usize::MAX).min(cores),
    }
}

/// What a compile worker is doing, in the order
/// [`anaconda_memory::CompileCounts::stages`] lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Compiling an entry with FXC.
    Fxc,
    /// Compiling an entry with DXC.
    Dxc,
    /// Making a compute pipeline state in the driver.
    Driver,
    /// Waiting for a job, or between a job's stages.
    Idle,
}

/// How many [`Stage`]s there are.
pub const STAGES: usize = 4;

/// The compile workers' time by [`Stage`]: each stage's count, total and
/// longest once it ended, and the stage each worker is in now and since
/// when, so a stage that never ends shows while it lasts. Kept under the
/// queue's lock; the clock is the caller's, so it is tested on a fake one.
#[derive(Debug, Default)]
pub struct WorkerTimes {
    /// The stages that ended, by [`Stage`].
    ended: [StageTime; STAGES],
    /// Each worker's stage now and since when; `None` once it left.
    now: Vec<Option<(Stage, Instant)>>,
}

/// The workers' time as at one moment ([`WorkerTimes::snapshot`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerSnapshot {
    /// Each stage's time, the time in it now added to its total and
    /// longest, but not counted as ended.
    pub stages: [StageTime; STAGES],
    /// Workers in a stage other than idle now.
    pub busy: usize,
    /// The longest a worker has been in a stage other than idle now.
    pub longest_busy: Duration,
}

impl WorkerTimes {
    /// A new worker, idle from `now`: the number it reports by.
    pub fn join(&mut self, now: Instant) -> usize {
        self.now.push(Some((Stage::Idle, now)));
        self.now.len() - 1
    }

    /// Worker `worker` enters `stage` at `now`; the stage it was in ends.
    /// A worker that left, or was never given, is passed over.
    pub fn enter(&mut self, worker: usize, stage: Stage, now: Instant) {
        if let Some(Some(was)) = self.now.get_mut(worker) {
            let (ended, since) = std::mem::replace(was, (stage, now));
            self.ended[ended as usize].add(now.saturating_duration_since(since));
        }
    }

    /// Worker `worker` leaves at `now` (it stopped): its stage ends, and
    /// it is in none after.
    pub fn leave(&mut self, worker: usize, now: Instant) {
        self.enter(worker, Stage::Idle, now);
        if let Some(left) = self.now.get_mut(worker) {
            *left = None;
        }
    }

    /// The time by stage as at `now`, with the time each worker has spent
    /// in its stage so far.
    pub fn snapshot(&self, now: Instant) -> WorkerSnapshot {
        let mut snapshot = WorkerSnapshot {
            stages: self.ended,
            ..WorkerSnapshot::default()
        };
        for &(stage, since) in self.now.iter().flatten() {
            let so_far = now.saturating_duration_since(since);
            let time = &mut snapshot.stages[stage as usize];
            time.total += so_far;
            time.longest = time.longest.max(so_far);
            if stage != Stage::Idle {
                snapshot.busy += 1;
                snapshot.longest_busy = snapshot.longest_busy.max(so_far);
            }
        }
        snapshot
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

/// The first of at most `cap` entries at the front of `order` that is
/// `ready`, taken out of `order`: each one still `wanted` and not ready
/// looked at before it goes to the back, so the next call looks past it;
/// one no longer wanted is dropped (docs/shader-draw-form.md §12.4 step
/// 59). `None` when none of those looked at is ready.
pub fn next_ready(
    order: &mut VecDeque<usize>,
    cap: usize,
    wanted: impl Fn(usize) -> bool,
    ready: impl Fn(usize) -> bool,
) -> Option<usize> {
    for _ in 0..cap.min(order.len()) {
        let next = order.pop_front()?;
        if !wanted(next) {
            continue;
        }
        if ready(next) {
            return Some(next);
        }
        order.push_back(next);
    }
    None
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
    /// A hash of each text whose job's answer was taken, so a text asked
    /// for again after that is counted ([`Shared::again`]); a hash, so no
    /// text is kept. Two texts of one hash would count one too few.
    done: HashSet<u64>,
    /// What hashes them, one for the run.
    hasher: RandomState,
    /// Jobs started for a text whose earlier job's answer was taken.
    again: u64,
    /// The slots whose job may still run, in the order
    /// [`sweep`](Shared::sweep) looks at them, rotating.
    running: VecDeque<usize>,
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
            done: HashSet::new(),
            hasher: RandomState::new(),
            again: 0,
            running: VecDeque::new(),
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
                if self.done.contains(&self.hasher.hash_one(&text)) {
                    self.again += 1;
                }
                self.slots.push(Slot::Waiting(start(text.clone()), text));
                self.running.push_back(slot);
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
            self.done.insert(self.hasher.hash_one(&text));
        }
        Some(answer)
    }

    /// Takes the answers of up to `looked_at` jobs that are over, so their
    /// texts are let go with no later asker (docs/shader-draw-form.md
    /// §12.4 step 67.13): a program compiled and never dispatched again
    /// would keep its text for the run. A job still running goes to the
    /// back; a job whose sender is gone gets `stopped()`. Returns how many
    /// were taken.
    pub fn sweep(&mut self, looked_at: usize, stopped: impl Fn() -> T) -> usize {
        let mut taken = 0;
        for _ in 0..looked_at.min(self.running.len()) {
            let Some(slot) = self.running.pop_front() else {
                break;
            };
            if !matches!(self.slots[slot], Slot::Waiting(..)) {
                continue;
            }
            match self.answer(slot, &stopped) {
                Some(_) => taken += 1,
                None => self.running.push_back(slot),
            }
        }
        taken
    }

    /// The bytes of text held as keys now: those of the jobs running.
    pub fn text_bytes(&self) -> usize {
        self.text_bytes
    }

    /// How many jobs were started for a text whose earlier job's answer
    /// had been taken: the same entry compiled again.
    pub fn again(&self) -> u64 {
        self.again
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

    #[test]
    fn the_next_ready_entry_is_taken_and_one_that_waits_goes_to_the_back() {
        let mut order = VecDeque::from([1, 2, 3, 4]);
        // 1 waits, 2 is no longer wanted, 3 is ready.
        let wanted = |d| d != 2;
        let ready = |d| d == 3 || d == 4;
        assert_eq!(next_ready(&mut order, 8, wanted, ready), Some(3));
        assert_eq!(order, [4, 1], "3 taken, 2 dropped, 1 moved back");
        assert_eq!(next_ready(&mut order, 8, wanted, ready), Some(4));
        assert_eq!(order, [1]);
        assert_eq!(next_ready(&mut order, 8, wanted, ready), None);
        assert_eq!(order, [1], "still wanted");
    }

    #[test]
    fn at_most_cap_entries_are_looked_at_a_call_and_the_scan_rotates() {
        let mut order = VecDeque::from([1, 2, 3]);
        let looked = std::cell::RefCell::new(Vec::new());
        let ready = |d| {
            looked.borrow_mut().push(d);
            d == 3
        };
        assert_eq!(next_ready(&mut order, 2, |_| true, ready), None);
        assert_eq!(*looked.borrow(), [1, 2], "two looked at");
        assert_eq!(order, [3, 1, 2], "the next call starts past them");
        assert_eq!(next_ready(&mut order, 2, |_| true, ready), Some(3));
        assert_eq!(
            next_ready(&mut VecDeque::new(), 2, |_| true, |_| true),
            None
        );
    }

    /// Every job `queue` holds, in the order the workers take them.
    fn drained(queue: &mut CompileQueue<&'static str>) -> Vec<&'static str> {
        let now = Instant::now();
        std::iter::from_fn(|| queue.pop(now)).collect()
    }

    #[test]
    fn queued_text_bytes_rise_at_a_push_and_fall_when_taken() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(Class::Draw, 300, false, Urgent::default(), "a", now);
        queue.push(Class::Compute, 20, true, Urgent::default(), "b", now);
        assert_eq!(queue.text_bytes(), 320);
        queue.pop(now);
        assert!([300, 20].contains(&queue.text_bytes()));
        queue.pop(now);
        assert_eq!(queue.text_bytes(), 0);
        assert_eq!(queue.pop(now), None);
        assert_eq!(queue.text_bytes(), 0);
    }

    #[test]
    fn a_job_holding_no_text_ranks_by_length_and_counts_no_bytes() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push_unheld(Class::Draw, 300, false, Urgent::default(), "a", now);
        queue.push(Class::Draw, 20, false, Urgent::default(), "b", now);
        assert_eq!(queue.text_bytes(), 20);
        assert_eq!(drained(&mut queue), ["b", "a"]);
        assert_eq!(queue.text_bytes(), 0);
    }

    #[test]
    fn a_short_entry_queued_last_is_taken_first() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(Class::Draw, 90_000, false, Urgent::default(), "large", now);
        queue.push(Class::Draw, 40_000, false, Urgent::default(), "middle", now);
        queue.push(Class::Draw, 70_000, false, Urgent::default(), "larger", now);
        queue.push(Class::Draw, 500, false, Urgent::default(), "small", now);
        assert_eq!(drained(&mut queue), ["small", "middle", "larger", "large"]);
        assert_eq!(queue.pop(now), None);
    }

    #[test]
    fn entries_of_one_length_are_taken_in_the_order_queued() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        for job in ["first", "second", "third", "fourth"] {
            queue.push(Class::Draw, 1000, false, Urgent::default(), job, now);
        }
        assert_eq!(drained(&mut queue), ["first", "second", "third", "fourth"]);
    }

    #[test]
    fn an_entry_queued_after_some_were_taken_still_goes_by_its_length() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(Class::Draw, 300, false, Urgent::default(), "a", now);
        queue.push(Class::Draw, 200, false, Urgent::default(), "b", now);
        assert_eq!(queue.pop(now), Some("b"));
        queue.push(Class::Draw, 300, false, Urgent::default(), "c", now);
        queue.push(Class::Draw, 100, false, Urgent::default(), "d", now);
        assert_eq!(drained(&mut queue), ["d", "a", "c"]);
    }

    #[test]
    fn a_compute_entry_is_taken_before_every_draw_entry() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(
            Class::Draw,
            500,
            false,
            Urgent::default(),
            "small draw",
            now,
        );
        queue.push(
            Class::Draw,
            40_000,
            false,
            Urgent::default(),
            "large draw",
            now,
        );
        queue.push(
            Class::Compute,
            90_000,
            false,
            Urgent::default(),
            "compute",
            now,
        );
        assert_eq!(drained(&mut queue), ["compute", "small draw", "large draw"]);
    }

    #[test]
    fn compute_entries_go_shortest_first_among_themselves() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(Class::Compute, 9000, false, Urgent::default(), "large", now);
        queue.push(Class::Draw, 10, false, Urgent::default(), "draw", now);
        queue.push(
            Class::Compute,
            300,
            false,
            Urgent::default(),
            "first small",
            now,
        );
        queue.push(
            Class::Compute,
            300,
            false,
            Urgent::default(),
            "second small",
            now,
        );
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
        queue.push(Class::Draw, 900, false, Urgent::default(), "large", at(0));
        queue.push(Class::Draw, 100, false, Urgent::default(), "small", at(2));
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
        queue.push(Class::Draw, 10, false, Urgent::default(), "tiny", at(20));
        assert_eq!(queue.pop(at(21)), Some("tiny"));
        assert_eq!(queue.longest_wait(at(30)), Duration::from_secs(9));
    }

    #[test]
    fn an_entry_dxc_compiles_ranks_as_the_shortest_of_its_class() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(Class::Compute, 500, false, Urgent::default(), "small", now);
        queue.push(
            Class::Compute,
            900_000,
            true,
            Urgent::default(),
            "large by DXC",
            now,
        );
        queue.push(
            Class::Draw,
            900_000,
            true,
            Urgent::default(),
            "draw by DXC",
            now,
        );
        assert_eq!(
            drained(&mut queue),
            ["large by DXC", "small", "draw by DXC"]
        );
    }

    #[test]
    fn the_queue_counts_its_jobs_by_class_and_compiler() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(
            Class::Compute,
            900_000,
            true,
            Urgent::default(),
            "compute by DXC",
            now,
        );
        queue.push(
            Class::Compute,
            500,
            false,
            Urgent::default(),
            "compute by FXC",
            now,
        );
        queue.push(
            Class::Compute,
            600,
            false,
            Urgent::default(),
            "compute by FXC",
            now,
        );
        queue.push(
            Class::Draw,
            900_000,
            true,
            Urgent::default(),
            "draw by DXC",
            now,
        );
        for _ in 0..4 {
            queue.push(
                Class::Draw,
                100,
                false,
                Urgent::default(),
                "draw by FXC",
                now,
            );
        }
        assert_eq!(queue.counts(), [1, 2, 1, 4]);
        assert_eq!(queue.pop(now), Some("compute by DXC"));
        assert_eq!(queue.counts(), [0, 2, 1, 4], "taken, not counted");
        assert_eq!(CompileQueue::<()>::new().counts(), [0; 4]);
    }

    #[test]
    fn worker_times_add_each_ended_stage_and_the_time_in_one_now() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let mut times = WorkerTimes::default();
        let first = times.join(at(0));
        let second = times.join(at(0));
        times.enter(first, Stage::Fxc, at(1));
        times.enter(second, Stage::Dxc, at(2));
        times.enter(second, Stage::Driver, at(7));
        times.enter(second, Stage::Idle, at(57));
        let seconds = Duration::from_secs;
        let snapshot = times.snapshot(at(60));
        let [fxc, dxc, driver, idle] = snapshot.stages;
        // The first worker is in FXC from 1 s: 59 s so far, not ended.
        assert_eq!(
            (fxc.count, fxc.total, fxc.longest),
            (0, seconds(59), seconds(59))
        );
        assert_eq!(
            (dxc.count, dxc.total, dxc.longest),
            (1, seconds(5), seconds(5))
        );
        assert_eq!((driver.count, driver.total), (1, seconds(50)));
        // Idle: 1 s and 2 s ended, and 3 s now.
        assert_eq!(
            (idle.count, idle.total, idle.longest),
            (2, seconds(6), seconds(3))
        );
        assert_eq!((snapshot.busy, snapshot.longest_busy), (1, seconds(59)));
        // A stuck stage keeps growing while it lasts.
        assert_eq!(times.snapshot(at(600)).longest_busy, seconds(599));
        times.leave(first, at(100));
        let snapshot = times.snapshot(at(200));
        assert_eq!(snapshot.stages[Stage::Fxc as usize].count, 1);
        assert_eq!(snapshot.busy, 0, "a worker that left is in no stage");
        times.enter(first, Stage::Dxc, at(300));
        assert_eq!(times.snapshot(at(400)).busy, 0, "nor enters one");
    }

    #[test]
    fn an_urgent_entry_queued_last_is_taken_first() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        let urgent = Urgent::default();
        urgent.raise(Tier::Urgent);
        queue.push(
            Class::Compute,
            10,
            true,
            Urgent::default(),
            "compute by DXC",
            now,
        );
        queue.push(Class::Draw, 10, false, Urgent::default(), "small draw", now);
        queue.push(Class::Draw, 90_000, false, urgent, "urgent large draw", now);
        assert_eq!(queue.urgent(), 1);
        assert_eq!(
            drained(&mut queue),
            ["urgent large draw", "compute by DXC", "small draw"]
        );
    }

    #[test]
    fn an_entry_made_urgent_once_queued_is_taken_next() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        let later = Urgent::default();
        queue.push(Class::Compute, 10, false, Urgent::default(), "first", now);
        queue.push(Class::Compute, 20, false, Urgent::default(), "second", now);
        queue.push(Class::Compute, 90_000, false, later.clone(), "large", now);
        assert_eq!(queue.pop(now), Some("first"));
        assert_eq!(queue.urgent(), 0);
        later.raise(Tier::Urgent);
        assert_eq!(queue.urgent(), 1);
        assert_eq!(drained(&mut queue), ["large", "second"]);
    }

    #[test]
    fn urgent_entries_keep_the_old_rank_among_themselves() {
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        let urgent = || {
            let urgent = Urgent::default();
            urgent.raise(Tier::Urgent);
            urgent
        };
        queue.push(Class::Draw, 10, false, Urgent::default(), "draw", now);
        queue.push(Class::Draw, 900, false, urgent(), "large draw", now);
        queue.push(Class::Draw, 90, false, urgent(), "small draw", now);
        queue.push(Class::Compute, 9000, false, urgent(), "compute", now);
        queue.push(Class::Compute, 9000, false, urgent(), "later compute", now);
        queue.push(
            Class::Compute,
            900_000,
            true,
            urgent(),
            "compute by DXC",
            now,
        );
        assert_eq!(
            drained(&mut queue),
            [
                "compute by DXC",
                "compute",
                "later compute",
                "small draw",
                "large draw",
                "draw"
            ]
        );
    }

    /// A mark raised to `tier`.
    fn raised(tier: Tier) -> Urgent {
        let urgent = Urgent::default();
        urgent.raise(tier);
        urgent
    }

    #[test]
    fn a_refused_mesh_pipeline_goes_before_urgent_compute_queued_earlier() {
        // Step 51: within the urgent tier compute went first, so a mesh
        // pipeline's draw entries waited behind every urgent compute job.
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        let urgent = Tier::Urgent;
        queue.push(Class::Compute, 10, true, raised(urgent), "compute", now);
        queue.push(Class::Draw, 10, true, Urgent::default(), "draw", now);
        queue.push(Class::Compute, 10, true, raised(urgent), "compute 2", now);
        queue.push(
            Class::Draw,
            90_000,
            false,
            raised(Tier::MeshRefused),
            "mesh",
            now,
        );
        queue.push(
            Class::Compute,
            10,
            true,
            raised(Tier::MeshStaler),
            "staler",
            now,
        );
        assert_eq!((queue.urgent(), queue.wanted()), (4, 2));
        assert_eq!(
            drained(&mut queue),
            ["mesh", "staler", "compute", "compute 2", "draw"]
        );
        assert_eq!((queue.urgent(), queue.wanted()), (0, 0));
    }

    #[test]
    fn a_refused_draw_s_entry_goes_before_all_compute_but_the_wide_entries() {
        // Step 70: once the scene started the compute queue never emptied,
        // so a draw refused while its entries compiled stayed refused.
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        let jobs = [
            (Class::Compute, Tier::Rest, "compute"),
            (Class::Compute, Tier::Urgent, "urgent compute"),
            (Class::Compute, Tier::MeshStaler, "staler"),
            (Class::Draw, Tier::MeshRefused, "mesh"),
            (Class::Compute, Tier::Wide, "wide"),
            (Class::Draw, Tier::Rest, "draw not refused"),
        ];
        for (class, tier, job) in jobs {
            queue.push(class, 10, false, raised(tier), job, now);
        }
        // Queued last and the longest: only its tier puts it first.
        let refused = raised(Tier::DrawRefused);
        queue.push(Class::Draw, 90_000, false, refused, "refused draw", now);
        assert_eq!((queue.wide(), queue.wanted(), queue.urgent()), (1, 2, 5));
        assert_eq!(
            drained(&mut queue),
            [
                "wide",
                "refused draw",
                "mesh",
                "staler",
                "urgent compute",
                "compute",
                "draw not refused"
            ]
        );
    }

    #[test]
    fn a_tier_only_rises() {
        let mark = Urgent::default();
        assert_eq!((mark.tier(), mark.get()), (Tier::Rest, false));
        mark.raise(Tier::Urgent);
        mark.raise(Tier::Rest);
        assert_eq!(mark.tier(), Tier::Urgent, "never falls to the rest");
        mark.raise(Tier::MeshRefused);
        mark.raise(Tier::MeshStaler);
        assert_eq!(
            mark.tier(),
            Tier::MeshRefused,
            "nor below the most pressing"
        );
        assert!(mark.get());
        mark.raise(Tier::DrawRefused);
        assert_eq!(mark.tier(), Tier::DrawRefused);
        mark.raise(Tier::Wide);
        mark.raise(Tier::MeshRefused);
        assert_eq!(
            mark.tier(),
            Tier::Wide,
            "a wide job never falls to a mesh tier"
        );
    }

    #[test]
    fn a_wide_entry_queued_last_goes_before_mesh_and_urgent_jobs() {
        // Step 56: the wide entry of a program a made dispatch ran short
        // of regions on goes first; among wide jobs the rank is as before.
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        queue.push(
            Class::Compute,
            10,
            true,
            raised(Tier::Urgent),
            "urgent",
            now,
        );
        queue.push(
            Class::Draw,
            10,
            true,
            raised(Tier::MeshRefused),
            "mesh",
            now,
        );
        queue.push(
            Class::Compute,
            500,
            false,
            raised(Tier::Wide),
            "wide long",
            now,
        );
        queue.push(
            Class::Compute,
            50,
            false,
            raised(Tier::Wide),
            "wide short",
            now,
        );
        queue.push(
            Class::Compute,
            50,
            false,
            raised(Tier::Wide),
            "wide short 2",
            now,
        );
        assert_eq!((queue.wide(), queue.wanted(), queue.urgent()), (3, 1, 5));
        assert_eq!(
            drained(&mut queue),
            ["wide short", "wide short 2", "wide long", "mesh", "urgent"]
        );
        assert_eq!(queue.wide(), 0);
    }

    #[test]
    fn as_urgent_stores_the_mesh_tiers_as_urgent_and_keeps_the_others() {
        assert_eq!(Tier::MeshRefused.as_urgent(), Tier::Urgent);
        assert_eq!(Tier::MeshStaler.as_urgent(), Tier::Urgent);
        assert_eq!(Tier::Urgent.as_urgent(), Tier::Urgent);
        assert_eq!(Tier::Rest.as_urgent(), Tier::Rest);
        assert_eq!(Tier::Wide.as_urgent(), Tier::Wide, "not a mesh tier");
        assert_eq!(Tier::DrawRefused.as_urgent(), Tier::DrawRefused, "nor this");
    }

    #[test]
    fn with_nothing_urgent_the_order_is_class_then_length_then_queued() {
        // The rank before urgent marks, over a mix: a many-job check that
        // nothing else moved.
        let mut queue = CompileQueue::new();
        let now = Instant::now();
        let jobs = [
            (Class::Draw, 50, false, "d50"),
            (Class::Compute, 70, false, "c70"),
            (Class::Draw, 900, true, "d-dxc"),
            (Class::Compute, 70, false, "c70b"),
            (Class::Compute, 5, false, "c5"),
            (Class::Draw, 50, false, "d50b"),
            (Class::Compute, 900, true, "c-dxc"),
        ];
        for (class, length, dxc, job) in jobs {
            queue.push(class, length, dxc, Urgent::default(), job, now);
        }
        assert_eq!(
            drained(&mut queue),
            ["c-dxc", "c5", "c70", "c70b", "d-dxc", "d50", "d50b"]
        );
    }

    #[test]
    fn the_worker_count_is_half_the_cores_unless_asked() {
        // The rule: half the cores, at least 1, at most the cap.
        assert_eq!(workers(16, 0), COMPILE_WORKERS_MAX);
        assert_eq!(workers(6, 0), 3);
        assert_eq!(workers(1, 0), 1);
        assert_eq!(workers(0, 0), 1, "cores not known as 0");
        // Asked: taken past the cap, up to the cores.
        assert_eq!(workers(16, 1), 1);
        assert_eq!(workers(16, 8), 8);
        assert_eq!(workers(16, 16), 16);
        assert_eq!(workers(16, 25), 16);
        assert_eq!(workers(16, u64::MAX), 16);
        assert_eq!(workers(0, 3), 1);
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
        assert_eq!(shared.again(), 0);
        let (again, new, _) = started(&mut shared, "entry", &mut starts);
        assert!(new, "done: the same text starts again");
        assert_ne!(again, first);
        assert_eq!(starts, 2);
        assert_eq!(shared.again(), 1, "and is counted");
        started(&mut shared, "entry", &mut starts);
        assert_eq!(shared.again(), 1, "running: shared, not started again");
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
        assert_eq!(shared.again(), 0, "a new text is not one again");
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

    #[test]
    fn a_sweep_lets_go_of_finished_texts_with_no_asker() {
        let mut shared = Shared::new();
        let mut starts = 0;
        let (a, _, a_sender) = started(&mut shared, "a", &mut starts);
        let (_, _, _b_sender) = started(&mut shared, "bb", &mut starts);
        a_sender.unwrap().send(5).unwrap();
        assert_eq!(shared.sweep(8, || 0), 1, "a is over, bb runs");
        assert_eq!(shared.text_bytes(), 2);
        assert_eq!(shared.answer(a, || 0), Some(5), "kept for its asker");
        assert_eq!(shared.sweep(8, || 0), 0, "bb still runs");
        assert_eq!(shared.sweep(0, || 0), 0);
    }
}
