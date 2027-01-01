//! Which compute programs and mesh pipelines an indirect dispatch waits
//! on, marked urgent so their entries jump the compile queue
//! (docs/shader-draw-form.md §12.4 step 39). A dispatch refused for stale
//! arguments waits on the program that first left those bytes stale; only
//! that one is marked, as a writer stales only the bytes its views span
//! and most writers of a buffer stale bytes no argument reads (step 47).
//! Each program and description is marked once, so the host's lock is not
//! taken at every refusal; a program is marked again once only, when it
//! rises to a more pressing [`Tier`] (step 51). Also which descriptions a
//! draw or mesh dispatch was refused for while their pipelines compile,
//! raised once each (steps 51 and 70). Pure logic, tested headless; the
//! replay hooks that feed it are in the D3D12 code.

use std::collections::{HashMap, HashSet};

use anaconda_memory::list::indirect::{StaledBy, Staler};
use anaconda_memory::list::replay::{IndirectKind, Unresolved};

use crate::compile_queue::Tier;

/// The arguments buffers watched, and the programs and mesh pipeline
/// descriptions marked urgent so far in the run.
#[derive(Debug, Default)]
pub struct UrgentMarks {
    /// Every arguments buffer an indirect dispatch was refused stale on.
    watched: HashSet<u64>,
    /// The compute programs marked, with the tier each was raised to.
    programs: HashMap<usize, Tier>,
    /// The mesh pipeline descriptions marked.
    descriptions: HashSet<usize>,
    /// The descriptions a draw or mesh dispatch was refused for while
    /// their pipelines compile (steps 51 and 70). One set for both: replay
    /// refuses a plain draw under a mesh pipeline before the host sees it.
    refused: HashSet<usize>,
}

/// What one replay hook newly marks urgent: a compute program with the
/// tier to raise it to, and a mesh pipeline description, each `None` when
/// nothing new is marked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Marked {
    /// A compute program to start and raise, and its tier.
    pub program: Option<(usize, Tier)>,
    /// A mesh pipeline description to start and mark.
    pub description: Option<usize>,
}

impl UrgentMarks {
    /// An indirect dispatch of `kind` was refused for its stale arguments
    /// `buffer`, first left stale by `staler`; a mesh draw with
    /// `description`'s pipeline: the buffer is watched from now, the
    /// pipeline is marked, and so is a refused first staler, which may
    /// have been refused before the buffer was watched. The staler of a
    /// mesh dispatch's arguments gets [`Tier::MeshStaler`], above every
    /// other urgent job; a compute dispatch's, [`Tier::Urgent`].
    pub fn argument_stale(
        &mut self,
        kind: IndirectKind,
        buffer: u64,
        staler: Option<Staler>,
        description: Option<usize>,
    ) -> Marked {
        self.watched.insert(buffer);
        let tier = match kind {
            IndirectKind::Mesh => Tier::MeshStaler,
            IndirectKind::Compute => Tier::Urgent,
        };
        let program = match staler {
            Some((program, StaledBy::Refused(_))) => self.program(program, tier),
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
        self.program(program, Tier::Urgent)
            .map(|(program, _)| program)
    }

    /// A draw or mesh dispatch of `description` was refused for `why`: true
    /// the first time it is refused while its pipeline compiles, when its
    /// entries are raised to [`Tier::DrawRefused`] or [`Tier::MeshRefused`]
    /// (docs/shader-draw-form.md §12.4 steps 70 and 51). Once a
    /// description, so the host's lock is not taken at every refusal.
    pub fn refused_compiling(&mut self, description: usize, why: Unresolved) -> bool {
        why == Unresolved::PipelineCompiling && self.refused.insert(description)
    }

    /// How many programs and descriptions are marked.
    pub fn len(&self) -> usize {
        self.programs.len() + self.descriptions.len()
    }

    /// Whether none is marked.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `program` and `tier`, when there is a program and it was not
    /// marked before at `tier` or a more pressing one.
    fn program(&mut self, program: Option<usize>, tier: Tier) -> Option<(usize, Tier)> {
        let program = program?;
        let kept = self.programs.entry(program).or_insert(Tier::Rest);
        if tier >= *kept {
            return None;
        }
        *kept = tier;
        Some((program, tier))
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
    const MESH: IndirectKind = IndirectKind::Mesh;
    const COMPUTE: IndirectKind = IndirectKind::Compute;

    /// Marks with `WATCHED` watched by a draw of description 3 whose
    /// first staler was not kept.
    fn watching() -> UrgentMarks {
        let mut marks = UrgentMarks::default();
        marks.argument_stale(MESH, WATCHED, None, Some(3));
        marks
    }

    #[test]
    fn each_refused_first_staler_of_compute_arguments_is_marked_once() {
        let mut marks = watching();
        let program = |m: Marked| m.program;
        let urgent = |program| Some((program, Tier::Urgent));
        // A compute dispatch's argument: no description.
        assert_eq!(
            program(marks.argument_stale(COMPUTE, OTHER, Some((Some(7), REFUSED)), None)),
            urgent(7)
        );
        assert_eq!(
            program(marks.argument_stale(COMPUTE, WATCHED, Some((Some(7), REFUSED)), None)),
            None,
            "once"
        );
        assert_eq!(
            program(marks.argument_stale(COMPUTE, WATCHED, Some((Some(8), REFUSED)), None)),
            urgent(8)
        );
        assert_eq!(
            program(marks.argument_stale(COMPUTE, WATCHED, Some((None, REFUSED)), None)),
            None,
            "no program"
        );
        assert_eq!(marks.len(), 3, "two programs and the description");
    }

    #[test]
    fn a_description_refused_while_it_compiles_is_raised_once() {
        let mut marks = watching();
        let compiling = Unresolved::PipelineCompiling;
        assert!(
            !marks.refused_compiling(3, Unresolved::PipelineNotMade),
            "refused for another reason: not raised"
        );
        assert!(
            marks.refused_compiling(3, compiling),
            "marked urgent before: raised all the same"
        );
        assert!(!marks.refused_compiling(3, compiling), "once");
        assert!(marks.refused_compiling(4, compiling));
        assert_eq!(marks.len(), 1, "a raise is not an urgent mark");
    }

    #[test]
    fn an_every_open_staler_is_marked_once_a_buffer_is_watched() {
        let mut marks = UrgentMarks::default();
        assert_eq!(marks.staled_every_open(Some(5)), None, "nothing watched");
        marks.argument_stale(COMPUTE, WATCHED, None, None);
        assert_eq!(marks.staled_every_open(Some(5)), Some(5));
        assert_eq!(marks.staled_every_open(Some(5)), None, "once");
        assert_eq!(marks.staled_every_open(None), None);
    }

    #[test]
    fn a_draw_marks_its_pipeline_and_its_refused_first_staler() {
        let mut marks = UrgentMarks::default();
        let marked = marks.argument_stale(MESH, WATCHED, Some((Some(9), REFUSED)), Some(3));
        assert_eq!(
            marked,
            Marked {
                program: Some((9, Tier::MeshStaler)),
                description: Some(3)
            }
        );
        let again = marks.argument_stale(MESH, WATCHED, Some((Some(9), REFUSED)), Some(3));
        assert_eq!(again, Marked::default(), "each once");
        let stopped = marks.argument_stale(MESH, WATCHED, Some((Some(4), STOPPED)), None);
        assert_eq!(stopped, Marked::default(), "a stop is not a refusal");
    }

    #[test]
    fn an_urgent_program_seen_as_a_mesh_staler_is_raised_once() {
        let mut marks = watching();
        let program = |m: Marked| m.program;
        assert_eq!(marks.staled_every_open(Some(5)), Some(5), "urgent first");
        let staler = Some((Some(5), REFUSED));
        assert_eq!(
            program(marks.argument_stale(MESH, WATCHED, staler, None)),
            Some((5, Tier::MeshStaler)),
            "raised"
        );
        assert_eq!(
            program(marks.argument_stale(MESH, WATCHED, staler, None)),
            None
        );
        assert_eq!(
            program(marks.argument_stale(COMPUTE, WATCHED, staler, None)),
            None,
            "never lowered"
        );
        assert_eq!(marks.staled_every_open(Some(5)), None);
        assert_eq!(marks.len(), 2, "the program and the description");
    }
}
