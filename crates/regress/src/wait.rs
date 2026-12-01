//! Waiting for a test's program with a time limit, without polling.
//!
//! A helper thread blocks until the program has exited and says so over a
//! channel; the caller blocks in `recv_timeout` (coding rule 22: block on an
//! event, never sleep-poll). The helper only watches: it never reaps. The
//! caller keeps the `Child`, so the process id stays ours (a zombie at
//! worst) until the caller's own `Child::wait` reaps it. Stopping the program
//! at the limit therefore can never hit an unrelated process that was handed
//! a reused id.

use crate::job::Job;
use std::io;
use std::process::{Child, ExitStatus};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

/// How a waited-for program ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    /// It exited by itself within the limit.
    Exited(ExitStatus),
    /// It was still running at the limit and has been stopped.
    TimedOut,
}

/// Waits up to `limit` for `child`; stops it when the limit passes. Either
/// way the process has been reaped when this returns `Ok`.
///
/// `job` must hold `child` already (see [`Job::add`]): on Windows, dropping
/// it is how the child and anything it started are stopped.
pub fn wait_or_stop(mut child: Child, limit: Duration, job: Job) -> io::Result<Ended> {
    let watch = ExitWatch::new(&child)?;
    let (tx, rx) = mpsc::channel();
    let waiter = std::thread::Builder::new()
        .name(format!("wait-{}", child.id()))
        .spawn(move || {
            // The receiver may be gone if the caller failed; nothing to tell then.
            let _ = tx.send(watch.block());
        })?;
    let lost = || io::Error::other("the wait thread ended without a word");
    let timed_out = match rx.recv_timeout(limit) {
        Ok(seen) => seen.map(|()| false),
        Err(RecvTimeoutError::Timeout) => stop(&mut child, job)
            // The stop makes the helper's watch return.
            .and_then(|()| rx.recv().map_err(|_| lost())?)
            .map(|()| true),
        Err(RecvTimeoutError::Disconnected) => Err(lost()),
    };
    let timed_out = match timed_out {
        Ok(t) => t,
        Err(e) => {
            // Do not leave it running; reap it only if it was surely stopped.
            if child.kill().is_ok() {
                let _ = child.wait();
            }
            return Err(e);
        }
    };
    // It has exited, so this returns at once; it is the reap.
    let status = child.wait()?;
    waiter
        .join()
        .map_err(|_| io::Error::other("the wait thread panicked"))?;
    Ok(if timed_out {
        Ended::TimedOut
    } else {
        Ended::Exited(status)
    })
}

/// What the helper thread needs to see the program exit without reaping it.
#[cfg(unix)]
struct ExitWatch(libc::id_t);

#[cfg(unix)]
impl ExitWatch {
    fn new(child: &Child) -> io::Result<ExitWatch> {
        Ok(ExitWatch(libc::id_t::from(child.id())))
    }

    /// Blocks until the process has exited, leaving it unreaped (`WNOWAIT`).
    fn block(self) -> io::Result<()> {
        loop {
            // SAFETY: a plain C struct that waitid fills in; all zero is valid.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            // SAFETY: `info` outlives the call; the id is our unreaped child.
            let r = unsafe {
                libc::waitid(
                    libc::P_PID,
                    self.0,
                    &mut info,
                    libc::WEXITED | libc::WNOWAIT,
                )
            };
            if r == 0 {
                return Ok(());
            }
            let e = io::Error::last_os_error();
            if e.kind() != io::ErrorKind::Interrupted {
                return Err(e);
            }
        }
    }
}

/// Stops a program that ran too long with `SIGKILL`. Safe by id: the
/// process is not reaped before the caller's `wait`, so the id is still ours.
#[cfg(unix)]
fn stop(child: &mut Child, _job: Job) -> io::Result<()> {
    child.kill()
}

/// The helper's own handle to the process, so it never waits on a handle
/// the caller's `Child` might close.
#[cfg(windows)]
struct ExitWatch(std::os::windows::io::OwnedHandle);

#[cfg(windows)]
impl ExitWatch {
    fn new(child: &Child) -> io::Result<ExitWatch> {
        use std::os::windows::io::AsHandle;
        Ok(ExitWatch(child.as_handle().try_clone_to_owned()?))
    }

    /// Blocks until the process has exited. Waiting on a process handle
    /// reaps nothing; the caller's `Child::wait` reads the status.
    fn block(self) -> io::Result<()> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        use windows_sys::Win32::System::Threading::{WaitForSingleObject, INFINITE};
        // SAFETY: the handle is open and owned by `self` for the whole call.
        if unsafe { WaitForSingleObject(self.0.as_raw_handle(), INFINITE) } == WAIT_OBJECT_0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

/// Stops a program that ran too long: its job closes, which kills it and
/// everything it started.
#[cfg(windows)]
fn stop(_child: &mut Child, job: Job) -> io::Result<()> {
    drop(job);
    Ok(())
}
