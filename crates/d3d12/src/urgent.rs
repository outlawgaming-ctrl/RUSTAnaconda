//! Which compute programs and mesh pipelines a mesh draw waits on, marked
//! urgent so their entries jump the compile queue
//! (docs/shader-draw-form.md §12.4 step 39). A mesh draw refused for stale
//! arguments waits on every program that left those arguments stale; a
//! staler is seen in the frame it is refused, so all of a buffer's stalers
//! compile side by side, not one after another as each first staler shows.
//! Each program and description is marked once, so the host's lock is not
//! taken at every refusal. Pure logic, tested headless; the replay hooks
//! that feed it are in the D3D12 code.

use std::collections::HashSet;

use anaconda_memory::list::indirect::{StaledBy, Staler};

/// The mesh arguments buffers watched, and the programs and mesh pipeline
/// descriptions marked urgent so far in the run.
#[derive(Debug, Default)]
pub struct UrgentMarks {
    /// Every mesh arguments buffer a draw was refused stale on.
    watched: HashSet<u64>,
    /// The compute programs marked.
    programs: HashSet<usize>,
    /// The mesh pipeline descriptions marked.
    descriptions: HashSet<usize>,
}

/// What one replay hook newly marks urgent: a compute program and a mesh
/// pipeline description, each `None` when nothing new is marked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Marked {
    /// A compute program to start and mark.
    pub program: Option<usize>,
    /// A mesh pipeline description to start and mark.
    pub description: Option<usize>,
}

impl UrgentMarks {
    /// A mesh draw of `description`'s pipeline was refused for its stale
    /// arguments `buffer`, first left stale by `staler`: the buffer is
    /// watched from now, the pipeline is marked, and so is a refused first
    /// staler, which may have been refused before the buffer was watched.
    pub fn mesh_stale(
        &mut self,
        buffer: u64,
        staler: Option<Staler>,
        description: Option<usize>,
    ) -> Marked {
        self.watched.insert(buffer);
        let program = match staler {
            Some((program, StaledBy::Refused(_))) => self.program(program),
            _ => None,
        };
        let description = description.filter(|&d| self.descriptions.insert(d));
        Marked {
            program,
            description,
        }
    }

    /// `program` left `buffer` stale, `by` a refusal or not: marked when it
    /// was refused and the buffer is watched. A stopped wave's program has
    /// its pipeline already.
    pub fn staled(&mut self, buffer: u64, program: Option<usize>, by: StaledBy) -> Option<usize> {
        match by {
            StaledBy::Refused(_) if self.watched.contains(&buffer) => self.program(program),
            _ => None,
        }
    }

    /// `program` was refused with writes that are not known, so it left
    /// every open buffer stale: marked once any buffer is watched, as a
    /// watched one may be among them. Before then no mesh draw waits on
    /// it; a later refusal of it, which is seen again each frame, marks it.
    pub fn staled_every_open(&mut self, program: Option<usize>) -> Option<usize> {
        if self.watched.is_empty() {
            return None;
        }
        self.program(program)
    }

    /// How many programs and descriptions are marked.
    pub fn len(&self) -> usize {
        self.programs.len() + self.descriptions.len()
    }

    /// Whether none is marked.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `program`, when there is one and it was not marked before.
    fn program(&mut self, program: Option<usize>) -> Option<usize> {
        program.filter(|&p| self.programs.insert(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_memory::list::replay::Unresolved;

    const WATCHED: u64 = 0x1000;
    const OTHER: u64 = 0x2000;
    const REFUSED: StaledBy = StaledBy::Refused(Unresolved::PipelineCompiling);
    const STOPPED: StaledBy = StaledBy::Stopped {
        writes_unknown: false,
    };

    /// Marks with `WATCHED` watched by a draw of description 3 whose
    /// first staler was not kept.
    fn watching() -> UrgentMarks {
        let mut marks = UrgentMarks::default();
        marks.mesh_stale(WATCHED, None, Some(3));
        marks
    }

    #[test]
    fn a_refused_staler_of_a_watched_buffer_is_marked_once() {
        let mut marks = watching();
        assert_eq!(marks.staled(WATCHED, Some(7), REFUSED), Some(7));
        assert_eq!(marks.staled(WATCHED, Some(7), REFUSED), None, "once");
        assert_eq!(marks.staled(WATCHED, Some(8), REFUSED), Some(8));
        assert_eq!(marks.len(), 3, "two programs and the description");
    }

    #[test]
    fn a_staler_of_a_buffer_not_watched_is_not_marked() {
        let mut marks = watching();
        assert_eq!(marks.staled(OTHER, Some(7), REFUSED), None);
        assert_eq!(marks.staled(WATCHED, None, REFUSED), None, "no program");
        assert_eq!(marks.staled(WATCHED, Some(7), STOPPED), None, "not refused");
        let mut none = UrgentMarks::default();
        assert_eq!(none.staled(WATCHED, Some(7), REFUSED), None);
        assert!(none.is_empty());
    }

    #[test]
    fn an_every_open_staler_is_marked_once_a_buffer_is_watched() {
        let mut marks = UrgentMarks::default();
        assert_eq!(marks.staled_every_open(Some(5)), None, "nothing watched");
        marks.mesh_stale(WATCHED, None, None);
        assert_eq!(marks.staled_every_open(Some(5)), Some(5));
        assert_eq!(marks.staled_every_open(Some(5)), None, "once");
        assert_eq!(marks.staled_every_open(None), None);
    }

    #[test]
    fn the_first_staler_of_a_buffer_watched_late_is_marked() {
        let mut marks = UrgentMarks::default();
        // Refused before any draw watched the buffer.
        assert_eq!(marks.staled(WATCHED, Some(9), REFUSED), None);
        let marked = marks.mesh_stale(WATCHED, Some((Some(9), REFUSED)), Some(3));
        assert_eq!(
            marked,
            Marked {
                program: Some(9),
                description: Some(3)
            }
        );
        let again = marks.mesh_stale(WATCHED, Some((Some(9), REFUSED)), Some(3));
        assert_eq!(again, Marked::default(), "each once");
        let stopped = marks.mesh_stale(WATCHED, Some((Some(4), STOPPED)), None);
        assert_eq!(stopped, Marked::default(), "a stop is not a refusal");
    }
}
