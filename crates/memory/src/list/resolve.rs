//! What the first real resolver decides without a GPU
//! (docs/shader-draw-form.md §9.6; §9.9 step 11, first-draw PR K): whether
//! a draw's bound targets are the ones its pipeline was made for, whether
//! its targets' earlier contents count, and how many stop reasons a
//! draw's `stops` buffers say were reached.

use super::replay::{Draw, Unresolved};
use super::target::Target;
use crate::DrawPipeline;
use anaconda_pipeline::launch::{Launch, LaunchRefusal};
use anaconda_pipeline::overwrites_all;
use anaconda_texture::{Description, DESCRIPTION_BYTES};

/// DXGI_FORMAT_UNKNOWN: no depth target.
const NO_DEPTH: u32 = 0;

/// What a description's host pipeline says of the draws made with it,
/// kept when the pipeline is first asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrawFacts {
    /// Each render target's DXGI format, in order.
    pub targets: Vec<u32>,
    /// The depth target's DXGI format, 0 for none.
    pub depth: u32,
    /// Samples a pixel.
    pub samples: u32,
    /// Whether the carried state writes every value of each target it
    /// covers without reading the old one
    /// ([`anaconda_pipeline::overwrites_all`]).
    pub overwrites_all: bool,
    /// How the launch SGPRs are filled, or why not.
    pub launch: Result<Launch, LaunchRefusal>,
    /// Dwords of the vertex, pixel and geometry `stops` buffers.
    pub stop_slots: [usize; 3],
}

impl DrawFacts {
    /// The facts of `pipeline`.
    pub fn of(pipeline: &DrawPipeline<'_>) -> DrawFacts {
        DrawFacts {
            targets: pipeline.targets.to_vec(),
            depth: pipeline.depth,
            samples: pipeline.samples,
            overwrites_all: overwrites_all(pipeline.state, pipeline.targets.len(), pipeline.depth),
            launch: pipeline.launch,
            stop_slots: pipeline.stop_slots,
        }
    }
}

/// [`Unresolved::TargetFormat`] when `draw`'s targets are not the ones a
/// pipeline of `facts` draws to: another count, a view format or depth
/// format that differs (a depth target on one side only included), or a
/// target resource of another sample count. D3D12 checks none of this.
pub fn target_refusal(facts: &DrawFacts, draw: &Draw) -> Option<Unresolved> {
    let formats = draw.targets.iter().map(|t| t.view.format);
    let depth = draw.depth.as_ref().map_or(NO_DEPTH, |t| t.view.format);
    // The host pipeline draws with at least one sample.
    let samples = facts.samples.max(1);
    let bound = draw.targets.iter().chain(&draw.depth);
    let same = formats.eq(facts.targets.iter().copied())
        && depth == facts.depth
        && bound.map(resource_samples).all(|n| n == samples);
    (!same).then_some(Unresolved::TargetFormat)
}

/// The samples of `target`'s resource, as its copied description says.
fn resource_samples(target: &Target) -> u32 {
    resource_description(target).samples
}

/// The fields of `target`'s copied resource description, its padding left
/// out.
pub fn resource_description(target: &Target) -> Description {
    let bytes = target.resource[..DESCRIPTION_BYTES]
        .try_into()
        .expect("a resource description holds a texture description");
    Description::from_bytes(bytes)
}

/// Whether `draw` is shown to cover every pixel of its targets.
pub fn coverage_proven(draw: &Draw) -> bool {
    let _ = draw;
    // shortcut: coverage is not proven; prove it by running the vertex
    // entry over the root view bytes (first-draw PR K item 5) when a run
    // logs them.
    false
}

/// Whether `draw`, made with a pipeline of `facts`, counts
/// `Hatch::PlaceholderTexture`: its targets' earlier contents count, as
/// it may not overwrite them all, and the host does not carry them.
pub fn placeholder(facts: &DrawFacts, draw: &Draw) -> bool {
    !(facts.overwrites_all && coverage_proven(draw))
}

/// The stop reasons a draw's `stops` buffers, read back as `counts`,
/// say were reached: one for each slot with lanes counted. The same rule
/// as `anaconda_shader::Lowered::draw_outcome` and `RectStop::outcome`,
/// which count one `Hatch::ShaderStopped` for each reason reached.
pub fn stops_reached(counts: &[u32]) -> u64 {
    counts.iter().filter(|&&count| count != 0).count() as u64
}

#[cfg(test)]
mod tests {
    use super::super::target::fixture::{texture_desc, COLOR_FORMAT, DEPTH_FORMAT};
    use super::super::target::{TargetKind, TargetView, DSV_TEXTURE2D, RTV_TEXTURE2D};
    use super::super::view::in_resource;
    use super::super::Topology;
    use super::*;
    use anaconda_pipeline::launch::SgprSource;
    use anaconda_pipeline::OPAQUE;

    /// A target of `kind` and `format` over a resource of `samples`.
    fn target(kind: TargetKind, format: u32, samples: u32) -> Target {
        let dimension = match kind {
            TargetKind::RenderTarget => RTV_TEXTURE2D,
            TargetKind::Depth => DSV_TEXTURE2D,
        };
        let view = TargetView {
            kind,
            resource: 0x5000,
            format,
            dimension,
            mip: 0,
            first_slice: 0,
            slices: 1,
        };
        let mut resource = texture_desc(format, 1, 1);
        let at = in_resource::SAMPLE_COUNT;
        resource[at..at + 4].copy_from_slice(&samples.to_le_bytes());
        Target {
            handle: 0x100,
            view,
            resource: resource.try_into().unwrap(),
        }
    }

    fn draw(targets: Vec<Target>, depth: Option<Target>) -> Draw {
        Draw {
            description: 3,
            root_signature: 1,
            views: Default::default(),
            vertices: 3,
            instances: 1,
            topology: Topology::TriangleList,
            viewports: Vec::new(),
            scissors: Vec::new(),
            blend_factor: [0.0; 4],
            targets,
            depth,
            indexed: None,
        }
    }

    fn facts(targets: Vec<u32>, depth: u32) -> DrawFacts {
        DrawFacts {
            targets,
            depth,
            samples: 1,
            overwrites_all: true,
            launch: Err(LaunchRefusal::NoRows),
            stop_slots: [2, 2, 0],
        }
    }

    const COLOR: TargetKind = TargetKind::RenderTarget;
    const DEPTH: TargetKind = TargetKind::Depth;
    /// DXGI_FORMAT_R8G8B8A8_UNORM, another colour format.
    const OTHER_COLOR: u32 = 28;
    /// DXGI_FORMAT_D16_UNORM, another depth format.
    const OTHER_DEPTH: u32 = 55;

    #[test]
    fn a_draw_whose_targets_are_its_pipelines_passes_and_each_difference_is_refused() {
        let both = facts(vec![COLOR_FORMAT], DEPTH_FORMAT);
        let colour = || vec![target(COLOR, COLOR_FORMAT, 1)];
        let depth = || Some(target(DEPTH, DEPTH_FORMAT, 1));
        assert_eq!(target_refusal(&both, &draw(colour(), depth())), None);
        let refused = [
            (
                "another target format",
                draw(vec![target(COLOR, OTHER_COLOR, 1)], depth()),
            ),
            (
                "another depth format",
                draw(colour(), Some(target(DEPTH, OTHER_DEPTH, 1))),
            ),
            (
                "one target more",
                draw([colour(), colour()].concat(), depth()),
            ),
            ("no target", draw(Vec::new(), depth())),
            ("no depth bound", draw(colour(), None)),
            (
                "a target of 4 samples",
                draw(vec![target(COLOR, COLOR_FORMAT, 4)], depth()),
            ),
            (
                "a depth of 4 samples",
                draw(colour(), Some(target(DEPTH, DEPTH_FORMAT, 4))),
            ),
        ];
        for (what, d) in refused {
            assert_eq!(
                target_refusal(&both, &d),
                Some(Unresolved::TargetFormat),
                "{what}"
            );
        }
        // A depth bound where the pipeline has none.
        let colour_only = facts(vec![COLOR_FORMAT], NO_DEPTH);
        assert_eq!(target_refusal(&colour_only, &draw(colour(), None)), None);
        assert_eq!(
            target_refusal(&colour_only, &draw(colour(), depth())),
            Some(Unresolved::TargetFormat)
        );
        // A pipeline of 4 samples takes resources of 4.
        let multi = DrawFacts {
            samples: 4,
            ..colour_only.clone()
        };
        assert_eq!(
            target_refusal(&multi, &draw(vec![target(COLOR, COLOR_FORMAT, 4)], None)),
            None
        );
        assert_eq!(
            target_refusal(&multi, &draw(colour(), None)),
            Some(Unresolved::TargetFormat)
        );
    }

    #[test]
    fn every_draw_counts_a_placeholder_while_coverage_is_unproven() {
        let d = draw(Vec::new(), None);
        assert!(!coverage_proven(&d));
        let overwrites = facts(Vec::new(), NO_DEPTH);
        assert!(placeholder(&overwrites, &d));
        let reads = DrawFacts {
            overwrites_all: false,
            ..overwrites
        };
        assert!(placeholder(&reads, &d));
    }

    #[test]
    fn each_slot_with_lanes_is_one_reason_reached() {
        assert_eq!(stops_reached(&[]), 0);
        assert_eq!(stops_reached(&[0, 0, 0]), 0);
        assert_eq!(stops_reached(&[0, 7, 0, 1, 0]), 2);
    }

    #[test]
    fn a_pipelines_facts_are_what_it_was_made_with() {
        let launch = Ok(Launch {
            source: SgprSource {
                root_parameter: 0,
                first: 8,
                user_sgprs: 10,
            },
            prim_mask_sgpr: 10,
        });
        let pipeline = DrawPipeline {
            vertex: "v",
            geometry: None,
            pixel: "p",
            targets: &[COLOR_FORMAT, OTHER_COLOR],
            depth: NO_DEPTH,
            topology: 3,
            samples: 1,
            state: &OPAQUE,
            launch,
            stop_slots: [3, 4, 0],
        };
        assert_eq!(
            DrawFacts::of(&pipeline),
            DrawFacts {
                targets: vec![COLOR_FORMAT, OTHER_COLOR],
                depth: NO_DEPTH,
                samples: 1,
                overwrites_all: true,
                launch,
                stop_slots: [3, 4, 0],
            }
        );
        let mut state = OPAQUE;
        state.blend.targets[1].write_mask = 0;
        let partial = DrawPipeline {
            state: &state,
            ..pipeline
        };
        assert!(!DrawFacts::of(&partial).overwrites_all);
    }
}
