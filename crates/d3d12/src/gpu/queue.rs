//! A command queue and its one submitter thread. Every submission to the
//! queue goes through the thread, in order, so command lists and fence
//! signals reach the driver from one thread (port plan, 60 fps: submit
//! from one thread, merged per queue; a submit racing another thread on a
//! driver lock cost RustXenon 20-230 ms). Submissions sent while the thread
//! was busy are merged into one `ExecuteCommandLists` and one signal, up to
//! the next one a present follows.
//!
//! Presents are not made here: the window's thread makes them itself, once
//! [`Queue::submit_before_present`] says the frame's lists are on the
//! queue. DXGI may send the window messages from inside `Present`, so the
//! window's thread, which runs the message pump, must never wait on a
//! thread that presents; this thread never touches a swapchain, so waiting
//! on it is safe.
//!
//! The thread may block on a GPU fence inside queue work: the pool
//! copier (step 67.15) waits for the GPU to pass its own earlier copies
//! when its staging ring is full. Such a wait ends because each value it
//! waits on was signalled on this queue earlier, behind only GPU work
//! already queued, which runs without the thread. So the queue must never be held by a GPU-side
//! `Wait` on a fence the CPU or another queue signals later (none is
//! today: the title fences' `gpu_wait` runs in tests only); one would
//! let the thread wait on copies queued behind that `Wait`, for ever if
//! its signal must come through this thread. Add one only with the
//! copier's waits moved off this thread.
//!
//! The pattern follows RustXenon's `Submitter` in `crates/draw/src/lib.rs`
//! (see CREDITS.md): a channel of jobs, merged on the thread.

use super::context::Health;
use super::event::Event;
use super::timeline::Timeline;
use crate::watch::SLOW;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_QUEUE_DESC, D3D12_COMMAND_QUEUE_FLAG_NONE,
};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Queue work that is not a command list, such as a tile mapping update:
/// called on the submitter thread, after the lists sent before it are on
/// the queue and before the ones sent after.
pub type InOrder = Box<dyn FnOnce(&ID3D12CommandQueue) + Send>;

/// One submission: queue work, command lists, the fence value it signals,
/// and, when a present follows it, where to say its lists are on the
/// queue.
struct Job {
    work: Option<InOrder>,
    lists: Vec<Option<ID3D12CommandList>>,
    queued: Option<Sender<()>>,
    value: u64,
}

/// A queue's submission handed out by [`Queue::submit`].
pub struct Submitted {
    /// The fence value the submission signals once the GPU is done with it.
    pub value: u64,
}

/// A direct command queue, its timeline fence and its submitter thread.
pub struct Queue {
    queue: ID3D12CommandQueue,
    timeline: Arc<Timeline>,
    /// The sender and the last value handed out, under one lock so values
    /// reach the thread in order.
    send: Mutex<(Option<Sender<Job>>, u64)>,
    thread: Option<JoinHandle<()>>,
}

impl Queue {
    /// A direct queue on `device` and its submitter thread.
    pub fn new(device: &ID3D12Device, health: Arc<Health>) -> Result<Queue, String> {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            ..Default::default()
        };
        // SAFETY: device is live; desc outlives the call.
        let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&desc) }
            .map_err(|e| format!("cannot create the direct queue: {e}"))?;
        let timeline = Arc::new(Timeline::new(device, health, "direct")?);
        let (tx, rx) = mpsc::channel();
        let (q, t) = (queue.clone(), timeline.clone());
        let thread = std::thread::Builder::new()
            .name("d3d12 direct submit".into())
            .spawn(move || submit_thread(&q, &t, &rx))
            .map_err(|e| format!("cannot start the submit thread: {e}"))?;
        Ok(Queue {
            queue,
            timeline,
            send: Mutex::new((Some(tx), 0)),
            thread: Some(thread),
        })
    }

    /// The command queue, for making a swapchain on it. Submit only through
    /// [`Queue::submit`], and put other queue work, such as tile mapping
    /// updates, through [`Queue::in_order`]: a call made here from another
    /// thread is not ordered against lists still in the channel.
    pub fn raw(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// The queue's timeline fence.
    pub fn timeline(&self) -> &Timeline {
        &self.timeline
    }

    /// The timeline, shared, for queue work ([`Queue::in_order`]) that
    /// must end the replay when it cannot do its part.
    pub(crate) fn shared_timeline(&self) -> Arc<Timeline> {
        Arc::clone(&self.timeline)
    }

    /// Sends `lists` (closed command lists) to the submitter thread.
    /// Returns at once with the fence value the submission signals.
    pub fn submit(&self, lists: Vec<ID3D12CommandList>) -> Result<Submitted, String> {
        self.send(None, lists, None)
    }

    /// Sends `work` to the submitter thread, which calls it once every
    /// list sent before it is on the queue, and before any list sent after
    /// it. Returns at once with the fence value signalled after it.
    pub fn in_order(&self, work: InOrder) -> Result<Submitted, String> {
        self.send(Some(work), Vec::new(), None)
    }

    /// Sends `lists` as [`Queue::submit`] does, then blocks until the
    /// submitter thread has put them (and any sent before) on the queue,
    /// so that a present the caller makes next follows them there. The
    /// thread runs them at once rather than merging later ones in.
    pub fn submit_before_present(
        &self,
        lists: Vec<ID3D12CommandList>,
    ) -> Result<Submitted, String> {
        let (tx, rx) = mpsc::channel();
        let submitted = self.send(None, lists, Some(tx))?;
        // The thread never waits on this one, nor presents; its only
        // waits are on GPU work already queued (see the module doc).
        rx.recv()
            .map_err(|_| "the submit thread stopped before running the frame".to_string())?;
        Ok(submitted)
    }

    fn send(
        &self,
        work: Option<InOrder>,
        lists: Vec<ID3D12CommandList>,
        queued: Option<Sender<()>>,
    ) -> Result<Submitted, String> {
        let mut send = lock(&self.send);
        let value = send.1 + 1;
        let job = Job {
            work,
            lists: lists.into_iter().map(Some).collect(),
            queued,
            value,
        };
        let tx = send.0.as_ref().ok_or("the submit thread was stopped")?;
        tx.send(job)
            .map_err(|_| "the submit thread has stopped".to_string())?;
        send.1 = value;
        self.timeline.sending(value);
        Ok(Submitted { value })
    }

    /// Blocks until the GPU has finished every submission sent so far. For
    /// rare waits (a resize, a release): it makes an event of its own, so
    /// callers on several threads never share one.
    pub fn wait_idle(&self) -> Result<(), String> {
        self.timeline.wait(self.timeline.sent(), &mut Event::new()?)
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // Ends the thread's loop once it has sent every job.
        lock(&self.send).0 = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The submitter thread: takes each job and those queued behind it, runs
/// their command lists in one call up to each job a present follows or
/// each job with queue work, says that one is on the queue or does its
/// work, and signals the last value of each run.
fn submit_thread(queue: &ID3D12CommandQueue, timeline: &Timeline, jobs: &Receiver<Job>) {
    while let Ok(first) = jobs.recv() {
        let batch = std::iter::once(first).chain(jobs.try_iter());
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::new();
        let mut last = None;
        for job in batch {
            if let Some(work) = job.work {
                // The lists sent before the work go on the queue first.
                if let Some(value) = last.take() {
                    if let Err(e) = run(queue, timeline, &mut lists, value) {
                        timeline.fail(format!("the submit thread could not signal {value}: {e}"));
                        return;
                    }
                }
                work(queue);
            }
            lists.extend(job.lists);
            last = Some(job.value);
            if let Some(queued) = job.queued {
                // On a failure the sender is dropped unsent: the asker
                // hears the thread stopped.
                if let Err(e) = run(queue, timeline, &mut lists, job.value) {
                    timeline.fail(format!(
                        "the submit thread could not signal {}: {e}",
                        job.value
                    ));
                    return;
                }
                // The asker may have stopped listening: nothing to tell.
                let _ = queued.send(());
                last = None;
            }
        }
        if let Some(value) = last {
            if let Err(e) = run(queue, timeline, &mut lists, value) {
                timeline.fail(format!("the submit thread could not signal {value}: {e}"));
                return;
            }
        }
    }
}

/// Runs `lists` (emptied) and signals `value`. An error only when the
/// signal failed, which a device removal causes (its fence then reads
/// removed, so no waiter is stranded).
fn run(
    queue: &ID3D12CommandQueue,
    timeline: &Timeline,
    lists: &mut Vec<Option<ID3D12CommandList>>,
    value: u64,
) -> windows::core::Result<()> {
    let count = lists.len();
    let started = Instant::now();
    // SAFETY: every list is closed and owned by this job; the queue is
    // live and only this thread submits to it.
    unsafe {
        if count > 0 {
            queue.ExecuteCommandLists(lists);
        }
        lists.clear();
        queue.Signal(timeline.fence(), value)?;
    }
    // The hang watch times a submission from here on: a submit that blocked
    // is said apart (docs/shader-draw-form.md §12.4 step 63).
    let took = started.elapsed();
    if took >= SLOW {
        eprintln!(
            "d3d12: submitting fence value {value} took {} ms",
            took.as_millis()
        );
    }
    // A failed note only loses this submission's hang-watch timing.
    if let Err(e) = timeline.signalled(value, count) {
        eprintln!("d3d12: hang watch: {e}");
    }
    Ok(())
}
