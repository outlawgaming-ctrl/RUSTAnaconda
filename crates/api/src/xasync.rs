//! The console's async blocks, as the runtime's async calls complete them:
//! the block's routine runs on a new title thread, after the call returns,
//! as the console's thread pool would. Runs 67 and 70: the title gives a
//! thread-pool queue (or none) and never pumps it, frees the block inside
//! the routine, and takes title locks there that read the thread's TLS
//! (run 69), so the routine runs as a title thread.

use anaconda_native::with_run;
use std::time::Duration;

/// `E_OUTOFMEMORY`: no thread for the routine.
const E_OUTOFMEMORY: i32 = 0x8007_000e_u32 as i32;
const S_OK: i32 = 0;

/// `XAsyncBlock`: the queue, the context, then the completion routine.
#[repr(C)]
pub(crate) struct Block {
    pub(crate) queue: usize,
    pub(crate) context: usize,
    pub(crate) callback: Option<extern "win64" fn(*mut Block)>,
}

/// Runs `block`'s routine, if it has one, about 50 ms from now on a new
/// title thread; `S_OK`, or `E_OUTOFMEMORY` with no thread for it. The
/// block must stay valid until the routine has run, as the title keeps it.
pub(crate) fn complete(block: *mut Block) -> i32 {
    // SAFETY: the title's block, valid until its routine has run.
    let Some(callback) = (unsafe { (*block).callback }) else {
        return S_OK;
    };
    let address = block as usize;
    // SAFETY: the title's own routine, run as a title thread.
    let title = with_run(|r| {
        unsafe { r.title_thread(callback as usize as u64, address as u64) }.zip(r.default_stack())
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
            callback(address as *mut Block);
        }),
    };
    if spawned.is_err() {
        return E_OUTOFMEMORY;
    }
    S_OK
}
