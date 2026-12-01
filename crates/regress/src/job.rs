//! A Windows job object that kills every process in it when its last handle
//! closes. On Windows the runner puts each test's program in one, so a run
//! that times out, or a runner that crashes or is killed, never leaves the
//! program or anything it started holding the GPU or the capture folder.
//!
//! Ported from RustXenon `crates/play/src/job.rs` (see CREDITS.md).
//!
//! Elsewhere [`Job`] is a no-op with the same API, and only the program
//! itself is stopped at the time limit (see `wait.rs`): a process it started
//! outlives a timeout there. Putting the program in its own process group
//! would let the runner kill the group, but would also keep a Ctrl-C at the
//! runner's terminal from reaching the program, which then outlives the
//! runner; not worth it while the program starts no helpers.

#[cfg(windows)]
pub use windows::Job;

#[cfg(not(windows))]
pub use other::Job;

#[cfg(windows)]
mod windows {
    use std::io;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// An unnamed job with kill-on-close set; dropping it kills what is in it.
    #[derive(Debug)]
    pub struct Job(HANDLE);

    // SAFETY: a job handle is a kernel handle, usable from any thread.
    unsafe impl Send for Job {}

    impl Job {
        /// A new empty job.
        pub fn new() -> io::Result<Job> {
            // SAFETY: null attributes and name are allowed: a private job.
            let h = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if h.is_null() {
                return Err(io::Error::last_os_error());
            }
            // Owned from here, so an error below still closes it.
            let job = Job(h);
            // SAFETY: a plain C struct; all zero means no limits.
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let info_size = u32::try_from(std::mem::size_of_val(&info))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            // SAFETY: the pointer and size describe `info`, which outlives the call.
            let ok = unsafe {
                SetInformationJobObject(
                    job.0,
                    JobObjectExtendedLimitInformation,
                    std::ptr::from_ref(&info).cast(),
                    info_size,
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(job)
        }

        /// Puts a started process in the job.
        ///
        /// shortcut: anything the child starts before this call stays outside
        /// the job; starting it suspended would close that gap if a program
        /// ever spawns helpers at once.
        pub fn add(&self, child: &Child) -> io::Result<()> {
            // SAFETY: both handles are open: the job is ours, the child's is held by `child`.
            if unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle()) } == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            // SAFETY: the handle came from CreateJobObjectW and is closed only here.
            unsafe { CloseHandle(self.0) };
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::wait::{wait_or_stop, Ended};
        use std::process::{Command, Stdio};
        use std::time::Duration;

        /// Echo requests a harmless idle child sends, one a second, so it
        /// would run for about that many seconds if nothing killed it.
        const IDLE_PINGS: &str = "30";
        /// How long a killed child may take to end.
        const END_LIMIT: Duration = Duration::from_secs(5);
        /// How long a child outside the job must stay alive.
        const ALIVE_FOR: Duration = Duration::from_millis(500);

        fn idle_child() -> Child {
            Command::new("ping")
                .args(["-n", IDLE_PINGS, "127.0.0.1"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("start ping")
        }

        #[test]
        fn closing_the_job_kills_the_child() {
            let job = Job::new().expect("job");
            let child = idle_child();
            job.add(&child).expect("assign");
            // The wait's own job is separate, so only dropping `job` can end it in time.
            let stopper = Job::new().expect("job");
            stopper.add(&child).expect("assign to a second job");
            drop(job);
            let ended = wait_or_stop(child, END_LIMIT, stopper).expect("wait");
            assert!(
                matches!(ended, Ended::Exited(_)),
                "child still running after the job closed"
            );
        }

        #[test]
        fn a_child_outside_the_job_lives_on() {
            let job = Job::new().expect("job");
            let child = idle_child();
            drop(job);
            let stopper = Job::new().expect("job");
            stopper.add(&child).expect("assign");
            let ended = wait_or_stop(child, ALIVE_FOR, stopper).expect("wait");
            assert_eq!(ended, Ended::TimedOut, "a child never added was killed");
        }
    }
}

#[cfg(not(windows))]
mod other {
    use std::io;
    use std::process::Child;

    /// No job objects here: does nothing.
    #[derive(Debug)]
    pub struct Job;

    impl Job {
        /// Always succeeds.
        pub fn new() -> io::Result<Job> {
            Ok(Job)
        }

        /// Always succeeds; the child is not tied to anything.
        pub fn add(&self, _child: &Child) -> io::Result<()> {
            Ok(())
        }
    }
}
