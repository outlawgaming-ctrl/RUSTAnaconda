//! Which compute programs and mesh pipelines an indirect dispatch waits
//! on, marked urgent so their entries jump the compile queue
//! (docs/shader-draw-form.md §12.4 step 39). A dispatch refused for stale
//! arguments waits on the program that first left those bytes stale; only
//! that one is marked, as a writer stales only the bytes its views span
//! and most writers of a buffer stale bytes no argument reads (step 47).
//! Each program and description is marked once, so the host's lock is not
//! taken at every refusal. Pure logic, tested headless; the replay hooks
//! that feed it are in the D3D12 code.

use std::collections::HashSet;

use anaconda_memory::list::indirect::{StaledBy, Staler};

/// The arguments buffers watched, and the programs and mesh pipeline
/// descriptions marked urgent so far in the run.
#[derive(Debug, Default)]
pub struct UrgentMarks {
    /// Every arguments buffer an indirect dispatch was refused stale on.
    watched: HashSet<u64>,
    /// The compute programs marked.
    programs: HashSet<usize>,
    /// The mesh pipeline descriptions marked.
    descriptions: HashSet<usize>,
    /// The mesh pipeline descriptions a dispatch was refused for while
    /// they compile (step 51).
    refused: HashSet<usize>,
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
    /// An indirect dispatch was refused for its stale arguments `buffer`,
    /// first left stale by `staler`; a mesh draw with `description`'s
    /// pipeline: the buffer is watched from now, the pipeline is marked,
    /// and so is a refused first staler, which may have been refused
    /// before the buffer was watched.
    pub fn argument_stale(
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

    /// A mesh dispatch of `description` was refused while its pipeline
    /// compiles: true the first time, when its entries are raised to
    /// [`Tier::MeshRefused`](crate::compile_queue::Tier::MeshRefused)
    /// (docs/shader-draw-form.md §12.4 step 51). Once a description, so
    /// the host's lock is not taken at every refusal.
    pub fn mesh_refused(&mut self, description: usize) -> bool {
        self.refused.insert(description)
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
        marks.argument_stale(WATCHED, None, Some(3));
        marks
    }

    #[test]
    fn each_refused_first_staler_is_marked_once_whatever_its_kind() {
        let mut marks = watching();
        let program = |m: Marked| m.program;
        // A compute dispatch's argument: no description.
        assert_eq!(
            program(marks.argument_stale(OTHER, Some((Some(7), REFUSED)), None)),
            Some(7)
        );
        assert_eq!(
            program(marks.argument_stale(WATCHED, Some((Some(7), REFUSED)), None)),
            None,
            "once"
        );
        assert_eq!(
            program(marks.argument_stale(WATCHED, Some((Some(8), REFUSED)), None)),
            Some(8)
        );
        assert_eq!(
            program(marks.argument_stale(WATCHED, Some((None, REFUSED)), None)),
            None,
            "no program"
        );
        assert_eq!(marks.len(), 3, "two programs and the description");
    }

    #[test]
    fn a_refused_mesh_description_is_raised_once() {
        let mut marks = watching();
        assert!(
            marks.mesh_refused(3),
            "marked urgent before: raised all the same"
        );
        assert!(!marks.mesh_refused(3), "once");
        assert!(marks.mesh_refused(4));
        assert_eq!(marks.len(), 1, "a raise is not an urgent mark");
    }

    #[test]
    fn an_every_open_staler_is_marked_once_a_buffer_is_watched() {
        let mut marks = UrgentMarks::default();
        assert_eq!(marks.staled_every_open(Some(5)), None, "nothing watched");
        marks.argument_stale(WATCHED, None, None);
        assert_eq!(marks.staled_every_open(Some(5)), Some(5));
        assert_eq!(marks.staled_every_open(Some(5)), None, "once");
        assert_eq!(marks.staled_every_open(None), None);
    }

    #[test]
    fn a_draw_marks_its_pipeline_and_its_refused_first_staler() {
        let mut marks = UrgentMarks::default();
        let marked = marks.argument_stale(WATCHED, Some((Some(9), REFUSED)), Some(3));
        assert_eq!(
            marked,
            Marked {
                program: Some(9),
                description: Some(3)
            }
        );
        let again = marks.argument_stale(WATCHED, Some((Some(9), REFUSED)), Some(3));
        assert_eq!(again, Marked::default(), "each once");
        let stopped = marks.argument_stale(WATCHED, Some((Some(4), STOPPED)), None);
        assert_eq!(stopped, Marked::default(), "a stop is not a refusal");
    }
}
