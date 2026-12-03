//! The console's async blocks, and the runtime family that runs them (§5
//! step 11). A block's routine runs on a new title thread, after the call
//! returns, as the console's thread pool would. Runs 67 and 70: the title
//! gives a thread-pool queue (or none) and never pumps it, frees the block
//! inside the routine, and takes title locks there that read the thread's
//! TLS (run 69), so the routine runs as a title thread.
//!
//! Run 71: once its provider was open, the save manager ran its first
//! operation through `XAsyncRun`, the runtime refused the family, and the
//! manager gave up. The family's slots follow run 67's map, from
//! `XAsyncGetStatus` at slot 3. Run 73: a save read's routine asks the
//! result's size before reading it. Only the slots the title needs without a
//! queue are served; queues, `XAsyncBegin` and its providers stay refused
//! and counted.

use crate::runtime::{table, Interface, E_INVALIDARG, SLOTS, S_OK};
use crate::sound::guid;
use anaconda_native::with_run;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// The async family's provider and interface: the same GUID.
pub(crate) const ASYNC: ([u8; 16], [u8; 16]) = (
    guid("073B7DCB-1FCF-4030-94BE-E3C9EB623428"),
    guid("073B7DCB-1FCF-4030-94BE-E3C9EB623428"),
);

/// `E_OUTOFMEMORY`: no thread for the routine.
const E_OUTOFMEMORY: i32 = 0x8007_000e_u32 as i32;
/// `E_PENDING`: the block's work has not finished.
const E_PENDING: i32 = 0x8000_000a_u32 as i32;

/// The work `XAsyncRun` runs, on the block, before its routine.
type Work = extern "win64" fn(*mut Block) -> i32;

/// `XAsyncBlock`: the queue, the context, the completion routine, then 32
/// bytes the title zeroes and leaves to the runtime. The first holds the
/// block's status.
#[repr(C)]
#[derive(Default)]
pub(crate) struct Block {
    pub(crate) queue: usize,
    pub(crate) context: usize,
    pub(crate) callback: Option<extern "win64" fn(*mut Block)>,
    pub(crate) status: AtomicI32,
    pub(crate) internal: [u8; 28],
}

/// What a title thread runs: the work, if any, then the routine.
struct Job {
    block: usize,
    work: Option<Work>,
}

/// Runs `block`'s routine, if it has one, about 50 ms from now on a new
/// title thread; `S_OK`, or `E_OUTOFMEMORY` with no thread for it. The
/// block must stay valid until the routine has run, as the title keeps it.
pub(crate) fn complete(block: *mut Block) -> i32 {
    // SAFETY: the title's block, valid until its routine has run.
    if unsafe { (*block).callback }.is_none() {
        return S_OK;
    }
    start(block, None)
}

/// Each completed call's result, by its block, until the title takes it.
static RESULTS: Mutex<Option<HashMap<usize, Vec<u8>>>> = Mutex::new(None);

fn results() -> std::sync::MutexGuard<'static, Option<HashMap<usize, Vec<u8>>>> {
    RESULTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// As [`complete`], with `result` kept for `XAsyncGetResultSize` and
/// [`take_result`].
pub(crate) fn complete_with(block: *mut Block, result: Vec<u8>) -> i32 {
    results()
        .get_or_insert_with(HashMap::new)
        .insert(block as usize, result);
    complete(block)
}

/// The result [`complete_with`] kept for `block`, taken.
pub(crate) fn take_result(block: *mut Block) -> Option<Vec<u8>> {
    results().as_mut()?.remove(&(block as usize))
}

/// Starts `job` for `block` on a new title thread, about 50 ms from now.
fn start(block: *mut Block, work: Option<Work>) -> i32 {
    // SAFETY: the title's block, valid until its routine has run.
    unsafe { (*block).status.store(E_PENDING, Ordering::Release) };
    let job = Box::into_raw(Box::new(Job {
        block: block as usize,
        work,
    })) as usize;
    // SAFETY: `run_job` takes the job's address, as a title thread's start.
    let title = with_run(|r| {
        unsafe { r.title_thread(run_job as *const () as usize as u64, job as u64) }
            .zip(r.default_stack())
    })
    .flatten();
    let delay = || std::thread::sleep(Duration::from_millis(50));
    let spawned = match title {
        Some((body, stack)) => std::thread::Builder::new()
            .stack_size(stack)
            .spawn(move || {
                delay();
                body();
            }),
        // No run (tests): the routine is host code.
        None => std::thread::Builder::new().spawn(move || {
            delay();
            run_job(job as u64);
        }),
    };
    if spawned.is_err() {
        // SAFETY: the job no thread took.
        drop(unsafe { Box::from_raw(job as *mut Job) });
        return E_OUTOFMEMORY;
    }
    S_OK
}

/// A title thread's start: the job's work, its status, then its routine.
/// The routine may free the block, so nothing reads it after.
extern "win64" fn run_job(job: u64) -> u64 {
    // SAFETY: the job `start` leaked for this thread.
    let job = unsafe { Box::from_raw(job as *mut Job) };
    let block = job.block as *mut Block;
    let status = job.work.map_or(S_OK, |work| work(block));
    // SAFETY: the title's block, valid until its routine has run.
    unsafe { (*block).status.store(status, Ordering::Release) };
    if let Some(callback) = unsafe { (*block).callback } {
        callback(block);
    }
    0
}

/// `XAsyncGetStatus(block, wait)` (slot 3): the block's status, after its
/// work when `wait` is set.
extern "win64" fn get_status(_: *const Interface, block: *mut Block, wait: u8) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    loop {
        // SAFETY: the title's block.
        let status = unsafe { (*block).status.load(Ordering::Acquire) };
        if status != E_PENDING || wait == 0 {
            return status;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// `XAsyncGetResultSize(block, size)` (slot 4): the size of the result
/// kept for the block.
extern "win64" fn get_result_size(_: *const Interface, block: *mut Block, out: *mut usize) -> i32 {
    let size = results()
        .as_ref()
        .and_then(|r| r.get(&(block as usize)).map(Vec::len));
    match (size, out.is_null()) {
        (Some(size), false) => {
            // SAFETY: the title's out-pointer.
            unsafe { out.write_unaligned(size) };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// `XAsyncRun(block, work)` (slot 6): the work on a title thread, then the
/// block's routine, as the console's thread pool would.
extern "win64" fn run(_: *const Interface, block: *mut Block, work: Option<Work>) -> i32 {
    if block.is_null() || work.is_none() {
        return E_INVALIDARG;
    }
    start(block, work)
}

/// `XTaskQueueGetCurrentProcessTaskQueue(out)` (slot 25): no process queue,
/// so the title keeps passing none. Counted as a refusal.
extern "win64" fn process_queue(_: *const Interface, out: *mut usize) -> u8 {
    with_run(|r| r.hatches.add(anaconda_measure::Hatch::GameRuntimeNotServed));
    if !out.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { out.write_unaligned(0) };
    }
    0
}

/// Slot 29, called first by 58 runtime wrappers: no arguments, its result
/// ignored (run 67). Nothing to do.
extern "win64" fn nothing(_: *const Interface) {}

/// The async interface.
pub(crate) fn interface() -> &'static Interface {
    static METHODS: OnceLock<[usize; SLOTS]> = OnceLock::new();
    static OBJECT: OnceLock<Interface> = OnceLock::new();
    OBJECT.get_or_init(|| Interface {
        methods: METHODS.get_or_init(|| {
            table(&[
                (3, get_status as *const ()),
                (4, get_result_size as *const ()),
                (6, run as *const ()),
                (25, process_queue as *const ()),
                (29, nothing as *const ()),
            ])
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::sync::Mutex;

    /// Calls slot `i` of the interface as `F`.
    fn method<F: Copy>(i: usize) -> F {
        // SAFETY: the test names the method's own signature.
        unsafe { std::mem::transmute_copy(&interface().methods[i]) }
    }

    static DONE: Mutex<Option<mpsc::Sender<(i32, i32)>>> = Mutex::new(None);

    extern "win64" fn work(block: *mut Block) -> i32 {
        // SAFETY: the test's block.
        let context = unsafe { (*block).context };
        let status: extern "win64" fn(*const Interface, *mut Block, u8) -> i32 = method(3);
        // While the work runs, its own block is still pending.
        assert_eq!(status(interface(), block, 0), E_PENDING);
        context as i32
    }

    extern "win64" fn routine(block: *mut Block) {
        let status: extern "win64" fn(*const Interface, *mut Block, u8) -> i32 = method(3);
        let s = status(interface(), block, 1);
        // SAFETY: the test's block.
        let context = unsafe { (*block).context } as i32;
        DONE.lock()
            .unwrap()
            .clone()
            .unwrap()
            .send((s, context))
            .unwrap();
    }

    #[test]
    fn a_run_does_the_work_then_the_routine_with_its_status() {
        let (send, receive) = mpsc::channel();
        *DONE.lock().unwrap() = Some(send);
        let block = Box::leak(Box::new(Block {
            context: 0x1234,
            callback: Some(routine),
            ..Block::default()
        }));
        let run: extern "win64" fn(*const Interface, *mut Block, Option<Work>) -> i32 = method(6);
        assert_eq!(run(interface(), block, Some(work)), S_OK);
        let status: extern "win64" fn(*const Interface, *mut Block, u8) -> i32 = method(3);
        assert_eq!(status(interface(), block, 1), 0x1234, "waits for the work");
        let got = receive.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(got, (0x1234, 0x1234));
        assert_eq!(run(interface(), block, None), E_INVALIDARG);
    }

    #[test]
    fn there_is_no_process_queue_and_slot_29_does_nothing() {
        let queue: extern "win64" fn(*const Interface, *mut usize) -> u8 = method(25);
        let mut q = 7;
        assert_eq!(queue(interface(), &mut q), 0);
        assert_eq!(q, 0);
        let nothing: extern "win64" fn(*const Interface) = method(29);
        nothing(interface());
    }
}
