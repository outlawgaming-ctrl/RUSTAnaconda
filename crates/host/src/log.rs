//! The run log: every line goes to stderr and to `anaconda-host.log`, each
//! stamped with the build id and the seconds since the run started. The
//! last run's log is kept as `anaconda-host.prev.log`: a run that crashed
//! was otherwise overwritten by the next start before anyone read it.
//!
//! A [`Log`] is shared by reference (`Arc<Log>`) between the host and the
//! stub log's sink, so every line, a stub's first call included, reaches the
//! file stamped.

use crate::BUILD;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

/// File name of the current run's log.
pub const LOG_NAME: &str = "anaconda-host.log";
/// File name the previous run's log is moved to.
pub const PREV_LOG_NAME: &str = "anaconda-host.prev.log";

/// The run log. Passed to whoever logs; there is no global logger. Lines
/// from several threads are written whole, one at a time.
pub struct Log {
    start: Instant,
    file: Mutex<Option<File>>,
    path: PathBuf,
}

impl Log {
    /// Opens `dir/anaconda-host.log`, first moving an existing one to
    /// `dir/anaconda-host.prev.log`. A log file that cannot be made is
    /// reported on stderr and the run goes on logging to stderr only: the
    /// log is for reading afterwards, never a reason to stop a run.
    pub fn open(dir: &Path) -> Log {
        let path = dir.join(LOG_NAME);
        // A failed rename leaves the old log to be overwritten; nothing to
        // keep is the common case (first run), so the error is not news.
        let _ = std::fs::rename(&path, dir.join(PREV_LOG_NAME));
        let start = Instant::now();
        match File::create(&path) {
            Ok(file) => Log {
                start,
                file: Mutex::new(Some(file)),
                path,
            },
            Err(e) => {
                let why = format!("{}: {e}; logging to stderr only", path.display());
                let log = Log {
                    start,
                    file: Mutex::new(None),
                    path,
                };
                log.line(&why);
                log
            }
        }
    }

    /// Where the log is written, or would have been.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Writes `text`, one stamped line per line of it.
    pub fn line(&self, text: &str) {
        let secs = self.start.elapsed().as_secs_f64();
        // A thread that panicked mid-line leaves the file usable.
        let mut file = self.file.lock().unwrap_or_else(|p| p.into_inner());
        for line in text.lines() {
            let stamped = format!("[{BUILD} {secs:8.3}] {line}");
            eprintln!("{stamped}");
            if let Some(f) = file.as_mut() {
                // A full disk must not stop the run; stderr still has it.
                let _ = writeln!(f, "{stamped}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("anaconda-log-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn lines_carry_the_build_and_the_last_log_is_kept() {
        let dir = temp_dir("keep");
        let first = Log::open(&dir);
        first.line("first run\nsecond line");
        drop(first);
        let second = Log::open(&dir);
        second.line("second run");
        drop(second);

        let now = std::fs::read_to_string(dir.join(LOG_NAME)).unwrap();
        let prev = std::fs::read_to_string(dir.join(PREV_LOG_NAME)).unwrap();
        assert!(
            now.contains("second run") && !now.contains("first run"),
            "{now}"
        );
        assert!(prev.contains("first run"), "{prev}");
        assert_eq!(prev.lines().count(), 2, "{prev}");
        for line in prev.lines().chain(now.lines()) {
            assert!(line.starts_with(&format!("[{BUILD} ")), "{line}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_log_that_cannot_be_made_still_logs() {
        let dir = temp_dir("missing").join("not-made");
        let log = Log::open(&dir);
        log.line("still here");
        assert!(log.file.lock().unwrap().is_none());
        assert!(!log.path().exists());
    }
}
