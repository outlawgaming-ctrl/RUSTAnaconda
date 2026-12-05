//! What the first real resolver decides without a GPU
//! (docs/shader-draw-form.md §9.6; §9.9 step 11, first-draw PR K): whether
//! a draw's bound targets are the ones its pipeline was made for, whether
//! its targets' earlier contents count, which values its launch SGPRs
//! take (§9.9 step 8), and how many stop reasons a draw's `stops` buffers
//! say were reached.

use super::replay::{Draw, Unresolved};
use super::target::Target;
use crate::DrawPipeline;
use anaconda_pipeline::launch::{Launch, LaunchRefusal, SourceKind};
use anaconda_pipeline::overwrites_all;
use anaconda_texture::{Description, DESCRIPTION_BYTES};
use std::sync::Arc;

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
    /// How the launch SGPRs are filled, or why not; shared, as every draw
    /// of the description reads it.
    pub launch: Result<Arc<Launch>, LaunchRefusal>,
    /// Dwords of the vertex, pixel and geometry `stops` buffers.
    pub stop_slots: [usize; 3],
    /// What each slot of the vertex and pixel `stops` buffers counts;
    /// shared, as every draw of the description reads it.
    pub stop_names: Arc<[Vec<String>; 2]>,
}

impl DrawFacts {
    /// The facts of `pipeline`.
    pub fn of(pipeline: &DrawPipeline<'_>) -> DrawFacts {
        DrawFacts {
            targets: pipeline.targets.to_vec(),
            depth: pipeline.depth,
            samples: pipeline.samples,
            overwrites_all: overwrites_all(pipeline.state, pipeline.targets.len(), pipeline.depth),
            launch: pipeline.launch.map(|l| Arc::new(l.clone())),
            stop_slots: pipeline.stop_slots,
            stop_names: Arc::new(pipeline.stop_names.map(<[String]>::to_vec)),
        }
    }
}

/// A launch fill: each `(sgpr, value)` and the first root view's address.
pub type Filled = (Vec<(u8, u32)>, Option<u64>);

/// The values `draw`'s launch SGPRs take by `launch`, as `(sgpr, value)`,
/// and the address of its first root view, whose title region the draw
/// reads as memory, or `None` when it names no root view. Refused as [`Unresolved::RootConstants`] when the
/// map names root constants the draw has none of, or fewer than it
/// names, at that parameter; as [`Unresolved::RootTable`] when it names a
/// descriptor table the draw has none bound at; as
/// [`Unresolved::LaunchSgprs`] when a root view it names is not bound. A
/// row kind not known (5 and 6) leaves its SGPR 0, assumed: what it holds
/// is open (static 104), and refusing it refuses 88 % of shaders. A table's SGPR
/// is left unwritten: shaders read it as the low half of a 64-bit base
/// whose high half is 0 (run 108), which no handle above 4 GiB fits, so
/// scalar-load sites will take the handle from [`Draw::tables`] by
/// parameter, never from the SGPR.
// shortcut: kinds 5 and 6 are 0 until a run or a read shows what the
// console's driver puts there (the design note launch-map.md, part C).
pub fn launch_sgprs(launch: &Launch, draw: &Draw) -> Result<Filled, Unresolved> {
    let mut sgprs = Vec::new();
    let mut memory = None;
    for source in &launch.sources {
        match source.kind {
            SourceKind::View { parameter } => {
                let view = draw
                    .views
                    .get(&u32::from(parameter))
                    .ok_or(Unresolved::LaunchSgprs)?;
                sgprs.push((source.first, view.address as u32));
                sgprs.push((source.first + 1, (view.address >> u32::BITS) as u32));
                memory.get_or_insert(view.address);
            }
            SourceKind::Constants { parameter, count } => {
                let values = draw
                    .constants
                    .get(&u32::from(parameter))
                    .and_then(|values| values.get(..usize::from(count)))
                    .ok_or(Unresolved::RootConstants)?;
                sgprs.extend((source.first..).zip(values.iter().copied()));
            }
            SourceKind::Table { parameter } => {
                if !draw.tables.contains_key(&u32::from(parameter)) {
                    return Err(Unresolved::RootTable);
                }
            }
            SourceKind::Unknown { .. } => {}
        }
    }
    Ok((sgprs, memory))
}

/// One line that says what `draw` is drawn on and over, for the log of a
/// description's first made draw (design pixel-inputs-and-calls.md, PR A):
/// each target's resource, format and size, the depth target, the
/// topology, vertex and instance counts, whether indexed, and the first
/// viewport and scissor.
pub fn made_line(draw: &Draw) -> String {
    let target = |t: &Target| {
        let d = resource_description(t);
        format!(
            "{:#x} format {} {}x{}",
            t.view.resource, t.view.format, d.width, d.height
        )
    };
    let targets: Vec<String> = draw.targets.iter().map(target).collect();
    format!(
        "description {}: first made draw: targets [{}], depth {}, {:?}, vertices {}, instances {}, indexed {}, viewport {:?}, scissor {:?}",
        draw.description,
        targets.join(", "),
        draw.depth.as_ref().map_or("none".to_string(), target),
        draw.topology,
        draw.vertices,
        draw.instances,
        if draw.indexed.is_some() { "yes" } else { "no" },
        draw.viewports.first(),
        draw.scissors.first(),
    )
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
    use super::super::RootView;
    use super::super::Topology;
    use super::*;
    use anaconda_pipeline::launch::Source;
    use anaconda_pipeline::root_signature::Descriptor;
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
            constants: Default::default(),
            tables: Default::default(),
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

    #[test]
    fn a_made_draw_is_said_with_its_targets_and_extent() {
        let mut d = draw(
            vec![target(TargetKind::RenderTarget, COLOR_FORMAT, 1)],
            None,
        );
        d.instances = 0;
        d.viewports.push([0.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        assert_eq!(
            made_line(&d),
            format!(
                "description 3: first made draw: targets [0x5000 format {COLOR_FORMAT} 64x64], depth none, TriangleList, vertices 3, instances 0, indexed no, viewport Some([0.0, 0.0, 1.0, 1.0, 0.0, 1.0]), scissor None"
            )
        );
    }

    fn facts(targets: Vec<u32>, depth: u32) -> DrawFacts {
        DrawFacts {
            targets,
            depth,
            samples: 1,
            overwrites_all: true,
            launch: Err(LaunchRefusal::NotRead),
            stop_slots: [2, 2, 0],
            stop_names: Default::default(),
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
        let names = vec!["the step limit".to_string()];
        let launch = Launch {
            sources: vec![view_at(8, 0)],
            prim_mask_sgpr: 10,
        };
        let pipeline = DrawPipeline {
            vertex: "v",
            geometry: None,
            pixel: "p",
            targets: &[COLOR_FORMAT, OTHER_COLOR],
            depth: NO_DEPTH,
            topology: 3,
            samples: 1,
            state: &OPAQUE,
            launch: Ok(&launch),
            stop_slots: [3, 4, 0],
            stop_names: [&names, &[]],
        };
        assert_eq!(
            DrawFacts::of(&pipeline),
            DrawFacts {
                targets: vec![COLOR_FORMAT, OTHER_COLOR],
                depth: NO_DEPTH,
                samples: 1,
                overwrites_all: true,
                launch: Ok(Arc::new(launch.clone())),
                stop_slots: [3, 4, 0],
                stop_names: Arc::new([names.clone(), Vec::new()]),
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

    /// A root view source of `parameter` from `s[first]`.
    fn view_at(first: u8, parameter: u8) -> Source {
        Source {
            first,
            kind: SourceKind::View { parameter },
        }
    }

    #[test]
    fn a_root_view_fills_its_pair_and_names_the_memory() {
        let launch = Launch {
            sources: vec![view_at(8, 0), view_at(11, 2)],
            prim_mask_sgpr: 13,
        };
        let mut d = draw(Vec::new(), None);
        let srv = Some(Descriptor::Srv);
        for (parameter, address) in [(0, 0x12_3456_7890), (2, 0x9_0000_0040)] {
            d.views.insert(parameter, RootView { address, kind: srv });
        }
        assert_eq!(
            launch_sgprs(&launch, &d),
            Ok((
                vec![(8, 0x3456_7890), (9, 0x12), (11, 0x40), (12, 0x9)],
                Some(0x12_3456_7890)
            ))
        );
        // A view the map names is not bound.
        d.views.remove(&2);
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::LaunchSgprs));
    }

    #[test]
    fn a_map_with_no_view_reads_no_memory_and_unknown_kinds_are_0() {
        let mut d = draw(Vec::new(), None);
        let srv = Some(Descriptor::Srv);
        d.views.insert(
            0,
            RootView {
                address: 0x1000,
                kind: srv,
            },
        );
        let none = Launch {
            sources: Vec::new(),
            prim_mask_sgpr: 9,
        };
        assert_eq!(launch_sgprs(&none, &d), Ok((Vec::new(), None)));
        let unknown = Launch {
            sources: vec![
                view_at(8, 0),
                Source {
                    first: 10,
                    kind: SourceKind::Unknown { kind: 5 },
                },
            ],
            prim_mask_sgpr: 11,
        };
        // Kind 5's SGPR is not written, so the block holds 0 there.
        assert_eq!(
            launch_sgprs(&unknown, &d),
            Ok((vec![(8, 0x1000), (9, 0)], Some(0x1000)))
        );
    }

    #[test]
    fn a_table_source_needs_its_table_bound_and_writes_no_sgpr() {
        let table = Source {
            first: 10,
            kind: SourceKind::Table { parameter: 1 },
        };
        let launch = Launch {
            sources: vec![view_at(8, 0), table],
            prim_mask_sgpr: 11,
        };
        let mut d = draw(Vec::new(), None);
        d.views.insert(
            0,
            RootView {
                address: 0x1000,
                kind: Some(Descriptor::Srv),
            },
        );
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::RootTable));
        // A table at another parameter is not this one.
        d.tables.insert(2, 0x1_2e7f_0000);
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::RootTable));
        d.tables.insert(1, 0x1_2e7f_0020);
        assert_eq!(
            launch_sgprs(&launch, &d),
            Ok((vec![(8, 0x1000), (9, 0)], Some(0x1000)))
        );
    }

    #[test]
    fn root_constants_fill_their_run_from_the_values_bound() {
        let constants = Source {
            first: 10,
            kind: SourceKind::Constants {
                parameter: 1,
                count: 2,
            },
        };
        let launch = Launch {
            sources: vec![view_at(8, 0), constants],
            prim_mask_sgpr: 12,
        };
        let mut d = draw(Vec::new(), None);
        let srv = Some(Descriptor::Srv);
        d.views.insert(
            0,
            RootView {
                address: 0x1000,
                kind: srv,
            },
        );
        // None bound at the parameter.
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::RootConstants));
        // Fewer than the run names.
        d.constants.insert(1, vec![5]);
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::RootConstants));
        // More than it names: the first ones.
        d.constants.insert(1, vec![5, 6, 7]);
        assert_eq!(
            launch_sgprs(&launch, &d),
            Ok((vec![(8, 0x1000), (9, 0), (10, 5), (11, 6)], Some(0x1000)))
        );
    }
}
