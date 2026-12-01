//! A command queue and its one submitter thread. Every submission to the
//! queue goes through the thread, in order, so command lists, presents and
//! fence signals reach the driver from one thread (port plan, 60 fps:
//! submit from one thread, merged per queue; a submit racing another
//! thread on a driver lock cost RustXenon 20-230 ms). Submissions sent
//! while the thread was busy are merged into one `ExecuteCommandLists`
//! and one signal, up to the next present.
//!
//! The pattern follows RustXenon's `Submitter` in `crates/draw/src/lib.rs`
//! (see CREDITS.md): a channel of jobs, merged on the thread.

use super::context::Health;
use super::event::Event;
use super::timeline::Timeline;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use windows::core::HRESULT;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_QUEUE_DESC, D3D12_COMMAND_QUEUE_FLAG_NONE,
};
use windows::Win32::Graphics::Dxgi::{IDXGISwapChain3, DXGI_PRESENT};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A present to make after a submission's command lists.
pub struct PresentRequest {
    pub swapchain: IDXGISwapChain3,
    /// Vertical blanks to wait: 1 for vsync, 0 to tear.
    pub sync_interval: u32,
    pub flags: DXGI_PRESENT,
}

/// One submission: command lists, an optional present after them, the
/// fence value it signals, and where the present's result goes.
struct Job {
    lists: Vec<Option<ID3D12CommandList>>,
    present: Option<(PresentRequest, Sender<HRESULT>)>,
    value: u64,
}

/// A queue's submission handed out by [`Queue::submit`].
pub struct Submitted {
    /// The fence value the submission signals once the GPU is done with it.
    pub value: u64,
    /// The present's result (`Present`'s `HRESULT`), when one was asked.
    pub presented: Option<Receiver<HRESULT>>,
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
    /// [`Queue::submit`].
    pub fn raw(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// The queue's timeline fence.
    pub fn timeline(&self) -> &Timeline {
        &self.timeline
    }

    /// Sends `lists` (closed command lists) to the submitter thread, and a
    /// present after them when asked. Returns at once with the fence value
    /// the submission signals.
    pub fn submit(
        &self,
        lists: Vec<ID3D12CommandList>,
        present: Option<PresentRequest>,
    ) -> Result<Submitted, String> {
        let mut send = lock(&self.send);
        let value = send.1 + 1;
        let (reply, presented) = match present {
            Some(p) => {
                let (tx, rx) = mpsc::channel();
                (Some((p, tx)), Some(rx))
            }
            None => (None, None),
        };
        let job = Job {
            lists: lists.into_iter().map(Some).collect(),
            present: reply,
            value,
        };
        let tx = send.0.as_ref().ok_or("the submit thread was stopped")?;
        tx.send(job)
            .map_err(|_| "the submit thread has stopped".to_string())?;
        send.1 = value;
        self.timeline.sending(value);
        Ok(Submitted { value, presented })
    }

    /// Blocks until the GPU has finished every submission sent so far. For
    /// rare waits (a resize, a release): it makes an event of its own, so
    /// callers on several threads never share one.
    pub fn wait_idle(&self) -> Result<(), String> {
        self.timeline.wait(self.timeline.sent(), &Event::new()?)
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
/// their command lists in one call up to each present, presents, and
/// signals the last value of each run.
fn submit_thread(queue: &ID3D12CommandQueue, timeline: &Timeline, jobs: &Receiver<Job>) {
    while let Ok(first) = jobs.recv() {
        let batch = std::iter::once(first).chain(jobs.try_iter());
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::new();
        let mut last = None;
        for job in batch {
            lists.extend(job.lists);
            last = Some(job.value);
            if let Some((p, reply)) = job.present {
                let r = run(queue, timeline, &mut lists, job.value, Some(&p));
                // The asker may have stopped listening: nothing to tell.
                let _ = reply.send(r.as_ref().map_or_else(|e| e.code(), |hr| *hr));
                if let Err(e) = r {
                    timeline.fail(format!(
                        "the submit thread could not signal {}: {e}",
                        job.value
                    ));
                    return;
                }
                last = None;
            }
        }
        if let Some(value) = last {
            if let Err(e) = run(queue, timeline, &mut lists, value, None) {
                timeline.fail(format!("the submit thread could not signal {value}: {e}"));
                return;
            }
        }
    }
}

/// Runs `lists` (emptied), presents with `present`, and signals `value`.
/// Returns the present's result (`S_OK` without one); an error only when
/// the signal failed, which a device removal causes (its fence then reads
/// removed, so no waiter is stranded).
fn run(
    queue: &ID3D12CommandQueue,
    timeline: &Timeline,
    lists: &mut Vec<Option<ID3D12CommandList>>,
    value: u64,
    present: Option<&PresentRequest>,
) -> windows::core::Result<HRESULT> {
    let count = lists.len();
    // SAFETY: every list is closed and owned by this job; the queue is
    // live and only this thread submits to it.
    unsafe {
        if count > 0 {
            queue.ExecuteCommandLists(lists);
        }
        lists.clear();
        let shown = present.map_or(HRESULT(0), |p| {
            p.swapchain.Present(p.sync_interval, p.flags)
        });
        queue.Signal(timeline.fence(), value)?;
        // A failed note only loses this submission's hang-watch timing.
        if let Err(e) = timeline.signalled(value, count) {
            eprintln!("d3d12: hang watch: {e}");
        }
        Ok(shown)
    }
}
