//! Waiting for a test's program with a time limit, without polling.
//!
//! A helper thread blocks in `Child::wait` and sends the exit status over a
//! channel; the caller blocks in `recv_timeout` (coding rule 22: block on an
//! event, never sleep-poll). When the limit passes, the program is stopped
//! and the helper's reaped status is awaited, so no process is left behind.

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

/// Waits up to `limit` for `child`; stops it when the limit passes.
///
/// `job` must hold `child` already (see [`Job::add`]): on Windows, dropping
/// it is how the child and anything it started are stopped.
pub fn wait_or_stop(mut child: Child, limit: Duration, job: Job) -> io::Result<Ended> {
    let pid = child.id();
    let (tx, rx) = mpsc::channel();
    let waiter = std::thread::Builder::new()
        .name(format!("wait-{pid}"))
        .spawn(move || {
            // The receiver may be gone if the caller failed; nothing to tell then.
            let _ = tx.send(child.wait());
        })?;
    let ended = match rx.recv_timeout(limit) {
        Ok(status) => Ended::Exited(status?),
        Err(RecvTimeoutError::Timeout) => {
            stop(pid, job)?;
            // The kill makes the helper's wait return; take its status so the
            // process is reaped before this returns.
            rx.recv()
                .map_err(|_| io::Error::other("the wait thread ended without a status"))??;
            Ended::TimedOut
        }
        Err(RecvTimeoutError::Disconnected) => {
            return Err(io::Error::other("the wait thread ended without a status"))
        }
    };
    waiter
        .join()
        .map_err(|_| io::Error::other("the wait thread panicked"))?;
    Ok(ended)
}

/// Stops a program that ran too long: its job closes, which kills it and
/// everything it started.
#[cfg(windows)]
fn stop(_pid: u32, job: Job) -> io::Result<()> {
    drop(job);
    Ok(())
}

/// Stops a program that ran too long with `SIGKILL`.
///
/// The helper thread owns the `Child`, so this goes by process id. The id
/// stays reserved until the helper's `wait` reaps the process; the only
/// window for reuse is a program that exits in the instant between the
/// timeout and this call, which `kill` then finds gone (`ESRCH`, accepted
/// below) unless the kernel handed the same id to a new process in between.
#[cfg(unix)]
fn stop(pid: u32, _job: Job) -> io::Result<()> {
    let pid = libc::pid_t::try_from(pid)
        .map_err(|_| io::Error::other(format!("process id {pid} does not fit pid_t")))?;
    // SAFETY: kill has no memory effects; `pid` is our child's id, not yet reaped.
    if unsafe { libc::kill(pid, libc::SIGKILL) } == 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    if e.raw_os_error() == Some(libc::ESRCH) {
        // It exited by itself just as the limit passed.
        Ok(())
    } else {
        Err(e)
    }
}
