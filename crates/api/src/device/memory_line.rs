//! When the periodic `[measure] memory` line is written
//! (docs/shader-draw-form.md §12.4 step 66): every so many present-like
//! calls, by the function the host registers. What the line says is the
//! host's, so this file holds no figures.

use std::sync::OnceLock;

/// Writes one memory line, given the frame it is taken at.
pub type MemoryLineWriter = Box<dyn Fn(u64) + Send + Sync>;

/// The frames between two lines, and what writes one. A global, as the
/// present-like call is the title's and carries no host state (coding
/// rule 16); set once for a run.
static EVERY: OnceLock<(u64, MemoryLineWriter)> = OnceLock::new();

/// Has `write` called every `every` frames of the run (none when `every`
/// is 0). Only the first call counts: a run sets it once.
pub fn memory_line_every(every: u64, write: MemoryLineWriter) {
    if EVERY.set((every, write)).is_err() {
        eprintln!("[measure] memory line: already set, the later one is ignored");
    }
}

/// Called at each present-like call, which ends `frame`: writes the line
/// when it is due.
pub(super) fn presented(frame: u64) {
    if let Some((every, write)) = EVERY.get() {
        if anaconda_measure::memory::due(frame, *every) {
            write(frame);
        }
    }
}
