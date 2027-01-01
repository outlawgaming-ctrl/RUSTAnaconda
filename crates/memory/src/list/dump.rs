//! The bounded draw dump (docs/shader-draw-form.md §9.9 step 6): for the
//! first [`DUMPS_MAX`] distinct pipeline descriptions drawn, the draw's
//! numbers, why it would be refused, and the state bound before it, as
//! log lines. The topology, the root views, the compute root tables, the
//! root constants and the index buffer come last, so the earlier lines keep
//! their places.
//!
//! Root view, vertex buffer and index buffer addresses are logged with the committed
//! region that holds them, as the run's GPU memory names it
//! (`GpuMemory::region`), or as not tracked. The dumped root view
//! addresses are kept, so the caller can log the bytes behind them in
//! later frames.

use super::replay::{topology_refusal, Unresolved};
use super::target::{bound_targets, depth_target, render_targets, Target};
use super::{
    draw_refusal, indexed_draw_refusal, Bound, Command, IndexBuffer, Recording, Refusal,
    RenderTargets, RootView, Span, VertexBuffer, BLEND_FACTOR_BYTES, RECT_BYTES, VIEWPORT_BYTES,
    WORD_BYTES,
};
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

/// The most draws dumped in a run, one for each distinct description.
pub const DUMPS_MAX: usize = 16;

/// The most elements one line prints of a list of them (viewports,
/// rectangles, handles, views, tables); the rest are counted.
pub const ELEMENTS_MAX: usize = 16;

/// The descriptions dumped so far, in order. At most [`DUMPS_MAX`].
#[derive(Debug, Default)]
pub struct Dumps {
    described: Vec<usize>,
    /// The distinct root view addresses dumped, at most [`VIEWS_MAX`].
    views: Vec<u64>,
    /// The frame [`Dumps::unshown_views`] last answered, and how many of
    /// `views` it has given in that frame.
    shown: (u64, usize),
}

/// The most root view addresses kept: every element of every dump.
pub const VIEWS_MAX: usize = DUMPS_MAX * ELEMENTS_MAX;

impl Dumps {
    /// None dumped yet.
    pub const fn new() -> Dumps {
        Dumps {
            described: Vec::new(),
            views: Vec::new(),
            shown: (0, 0),
        }
    }

    /// Keeps the root view `addresses` of a dump not kept already, up to
    /// [`VIEWS_MAX`].
    fn keep_views(&mut self, addresses: impl Iterator<Item = u64>) {
        for address in addresses {
            if self.views.len() < VIEWS_MAX && !self.views.contains(&address) {
                self.views.push(address);
            }
        }
    }

    /// The dumped root view addresses not yet given in `frame`: all of
    /// them at a frame's first ask, then only those dumped since.
    pub fn unshown_views(&mut self, frame: u64) -> Vec<u64> {
        if self.shown.0 != frame {
            self.shown = (frame, 0);
        }
        let unshown = self.views[self.shown.1..].to_vec();
        self.shown.1 = self.views.len();
        unshown
    }

    /// Whether every dump is spent, so no draw needs looking at.
    pub fn full(&self) -> bool {
        self.described.len() >= DUMPS_MAX
    }

    /// The dump's number, from 1, when `description` was not dumped and
    /// the dumps are not spent; it then counts as dumped.
    pub fn admit(&mut self, description: usize) -> Option<usize> {
        if self.full() || self.described.contains(&description) {
            return None;
        }
        self.described.push(description);
        Some(self.described.len())
    }
}

/// The dump of `draw`, a [`Command::Draw`] or [`Command::DrawIndexed`], at
/// the end of `recording`, when
/// `dumps` admits the description of the pipeline bound there; `None` for
/// a draw with no pipeline, an already dumped description, every draw
/// once the dumps are spent, and a command that is no draw. One line for each group of state; `region`
/// names the committed region of an address (`GpuMemory::region`). `dumps`
/// is locked only to check, admit and keep the root views, so draws on
/// other lists do not wait on this one's scan, fold or formatting.
pub fn draw_dump(
    dumps: &Mutex<Dumps>,
    recording: &Recording,
    draw: Command,
    region: impl Fn(u64) -> Option<(u64, u64)>,
) -> Option<Vec<String>> {
    let (vertices, indexed) = match draw {
        Command::DrawIndexed {
            indices,
            start_index,
            ..
        } => (indices, Some((indices, start_index))),
        Command::Draw { vertices, .. } => (vertices, None),
        _ => return None,
    };
    let lock = || dumps.lock().unwrap_or_else(PoisonError::into_inner);
    // Only spares the scan once the dumps are spent; `admit` is the guard.
    if lock().full() {
        return None;
    }
    // The last pipeline command is the fold's pipeline: a bind sets it and
    // an undescribed, mesh or compute bind (`NoPipeline`, `MeshPipeline`,
    // `ComputePipeline`) clears it,
    // in `Bound::apply`; a described mesh pipeline draws no plain draw
    // (replay refuses it as `MeshPipeline`), so it is not dumped either;
    // finding it from the end spares a whole fold for each draw of a
    // dumped description.
    let last = recording.commands().iter().rev().find(|c| {
        matches!(
            c,
            Command::Pipeline(_)
                | Command::NoPipeline
                | Command::MeshPipeline(_)
                | Command::ComputePipeline(_)
        )
    });
    let Some(Command::Pipeline(pipeline)) =
        last.filter(|c| !matches!(c, Command::Pipeline(p) if p.mesh))
    else {
        return None;
    };
    let number = lock().admit(pipeline.description)?;
    let bound = Bound::fold(recording.commands());
    lock().keep_views(bound.graphics_views.values().map(|v| v.address));
    let marked = recording.marked_before(recording.commands().len());
    let (numbers, refused) = numbers(&bound, draw);
    let targets = &bound.render_targets;
    let viewed = bound_targets(recording, targets).is_some();
    let refusal = replay_refusal(
        marked,
        refused,
        &bound,
        viewed,
        pipeline.topology_type,
        vertices,
        indexed,
    );
    let lines = [
        format!("{numbers}; {refusal}"),
        format!(
            "pipeline: description {}, state carried {}",
            pipeline.description, pipeline.state_carried
        ),
        format!(
            "root signatures: graphics {}, compute {}",
            id(bound.graphics_root_signature),
            id(bound.compute_root_signature)
        ),
        format!(
            "descriptor heaps: {}",
            bound.descriptor_heaps.map(id).join(" ")
        ),
        tables(&bound),
        format!(
            "viewports: {}",
            payload(recording, bound.viewports, VIEWPORT_BYTES, f32s)
        ),
        format!(
            "scissors: {}",
            payload(recording, bound.scissors, RECT_BYTES, i32s)
        ),
        format!(
            "blend factor: {}",
            payload(recording, bound.blend_factor, BLEND_FACTOR_BYTES, f32s)
        ),
        vertex_buffers(recording, &bound, &region),
        targets_line(recording, targets),
        format!(
            "topology: {}",
            bound
                .topology
                .map_or_else(|| "not set".to_string(), |t| t.to_string())
        ),
        root_views(&bound.graphics_views, &region),
        format!("compute root tables: {}", by_index(&bound.compute_tables)),
        root_constants(recording, &bound),
        index_buffer(bound.index_buffer, &region),
    ];
    Some(
        lines
            .into_iter()
            .map(|line| format!("draw dump {number} of {DUMPS_MAX}: {line}"))
            .collect(),
    )
}

/// The draw line's numbers for `draw`, and the reason the draw rules
/// refuse it with `bound`, if any.
fn numbers(bound: &Bound, draw: Command) -> (String, Option<Refusal>) {
    match draw {
        Command::DrawIndexed {
            indices,
            instances,
            start_index,
            base_vertex,
            start_instance,
        } => (
            format!(
                "indexed draw: {indices} indices, {instances} instances, start index \
                 {start_index}, base vertex {base_vertex}, start instance {start_instance}"
            ),
            indexed_draw_refusal(bound, base_vertex, start_instance),
        ),
        Command::Draw {
            vertices,
            instances,
            start_vertex,
            start_instance,
        } => (
            format!(
                "draw: {vertices} vertices, {instances} instances, start vertex \
                 {start_vertex}, start instance {start_instance}"
            ),
            draw_refusal(bound, start_instance),
        ),
        _ => (String::new(), None),
    }
}

/// The render targets line: the count, each handle with the view its
/// descriptor held when the list method was recorded, and the depth
/// target's.
fn targets_line(recording: &Recording, targets: &RenderTargets) -> String {
    let handles = match (targets.handles, render_targets(recording, targets)) {
        (None, _) => "none".to_string(),
        (Some(_), None) => "unreadable".to_string(),
        (Some(_), Some(listed)) => {
            let count = listed.len();
            let shown = listed.iter().map(|(handle, t)| target(*handle, t.as_ref()));
            capped(shown, count)
        }
    };
    let depth = targets.depth.map_or_else(
        || "none".to_string(),
        |handle| target(handle, depth_target(recording, targets).as_ref()),
    );
    format!(
        "render targets: {}, handles {handles}{}, depth {depth}",
        targets.count,
        if targets.single_range {
            " (single range)"
        } else {
            ""
        },
    )
}

/// A bound target as logged: `[handle -> resource, format, dimension]`
/// from the view its copied entry held, or `[handle -> no view]`.
fn target(handle: u64, bound: Option<&Target>) -> String {
    match bound {
        Some(t) => format!("[{}]", t.view.line(handle)),
        None => format!("[{handle:#x} -> no view]"),
    }
}

/// An id or handle as logged, `none` for none.
fn id(value: Option<u64>) -> String {
    value.map_or_else(|| "none".to_string(), |v| format!("{v:#x}"))
}

/// The root tables line. Slot 36 is not served yet, so a list binds none.
fn tables(bound: &Bound) -> String {
    if bound.graphics_tables.is_empty() {
        return "root tables: not recorded".to_string();
    }
    format!("root tables: {}", by_index(&bound.graphics_tables))
}

/// What replay makes of a draw, from the state the replay decode refuses
/// whatever the payloads hold (`replay::Unresolved`), in the decode's
/// order: first the slot of a list call before it that was not recorded
/// (`marked`), then `draw_refusal`'s reason (`refused`), then the rest.
/// `viewed` says whether every bound target's descriptor held a view
/// (`target::bound_targets`). `topology_type` is the bound pipeline's and
/// `vertices` the draw's vertices or indices; an indexed draw, `indexed`
/// holding its indices and start index, that passes every other check is
/// refused for no index buffer bound or one too short.
fn replay_refusal(
    marked: Option<usize>,
    refused: Option<Refusal>,
    bound: &Bound,
    viewed: bool,
    topology_type: u32,
    vertices: u32,
    indexed: Option<(u32, u32)>,
) -> String {
    if let Some(slot) = marked {
        return format!("refused: list method {slot} was not recorded before it");
    }
    if let Some(why) = refused {
        return format!("refused: {why}");
    }
    let Some(topology) = bound.topology else {
        return "refused: no topology set".to_string();
    };
    match topology_refusal(topology, topology_type, vertices) {
        Some(Unresolved::RectangleTopologyType) => {
            format!("refused: rectangle list under pipeline topology type {topology_type}")
        }
        Some(Unresolved::RectangleVertices) => {
            format!("refused: rectangle list of {vertices} vertices, not whole rectangles")
        }
        Some(Unresolved::TrianglesUnderRectangles) => {
            "refused: triangle list under a rectangle-list pipeline".to_string()
        }
        Some(Unresolved::TopologyType) => {
            format!("refused: pipeline topology type {topology_type}")
        }
        Some(other) => format!("refused: {other:?}"),
        None if !bound.graphics_views.values().all(RootView::readable) => {
            "refused: root view not a CBV or SRV".to_string()
        }
        None if !viewed => "refused: a target has no view".to_string(),
        None => match (indexed, bound.index_buffer) {
            (None, _) => "not refused".to_string(),
            (Some(_), None) => "refused: no index buffer is bound".to_string(),
            (Some((indices, start)), Some(buffer)) if !buffer.holds(start, indices) => {
                "refused: the indices reach past the index buffer".to_string()
            }
            (Some(_), Some(_)) => "not refused".to_string(),
        },
    }
}

/// The index buffer line: its address, located, size and format.
fn index_buffer(
    buffer: Option<IndexBuffer>,
    region: &impl Fn(u64) -> Option<(u64, u64)>,
) -> String {
    match buffer {
        None => "index buffer: none".to_string(),
        Some(b) => format!(
            "index buffer: {} size {:#x} format {:#x}",
            located(b.address, region),
            b.size,
            b.format.value()
        ),
    }
}

/// Root arguments by root parameter index, each `index=value`; `none`
/// when nothing is bound.
fn by_index(bound: &BTreeMap<u32, u64>) -> String {
    if bound.is_empty() {
        return "none".to_string();
    }
    let shown = bound
        .iter()
        .map(|(index, value)| format!("{index}={value:#x}"));
    capped(shown, bound.len())
}

/// `address` with the committed region that holds it, as `region` names
/// it, or as not tracked.
pub fn located(address: u64, region: &impl Fn(u64) -> Option<(u64, u64)>) -> String {
    match region(address) {
        Some((base, len)) => format!("{address:#x} (region {base:#x} length {len:#x})"),
        None => format!("{address:#x} (not tracked)"),
    }
}

/// The root views line: each view's index, kind (`unknown` when the root
/// signature did not give one) and address, located.
fn root_views(
    views: &BTreeMap<u32, RootView>,
    region: &impl Fn(u64) -> Option<(u64, u64)>,
) -> String {
    if views.is_empty() {
        return "root views: none".to_string();
    }
    let shown = views.iter().map(|(index, view)| {
        let kind = view.kind.map_or("unknown", |k| k.name());
        format!("{index}={kind} {}", located(view.address, region))
    });
    format!("root views: {}", capped(shown, views.len()))
}

/// The root constants line: each index's last set constants as u32s.
fn root_constants(recording: &Recording, bound: &Bound) -> String {
    if bound.graphics_constants.is_empty() {
        return "root constants: none".to_string();
    }
    let shown = bound.graphics_constants.iter().map(|(index, &span)| {
        let values = recording
            .bytes(span)
            .map_or_else(|| "unreadable".to_string(), u32s);
        format!("{index}=[{values}]")
    });
    format!(
        "root constants: {}",
        capped(shown, bound.graphics_constants.len())
    )
}

/// The vertex buffers line: each bound slot's address, located, size and
/// stride.
fn vertex_buffers(
    recording: &Recording,
    bound: &Bound,
    region: &impl Fn(u64) -> Option<(u64, u64)>,
) -> String {
    if bound.vertex_buffers.is_empty() {
        return "vertex buffers: none".to_string();
    }
    let shown = bound.vertex_buffers.iter().map(|(slot, &view)| {
        let view = match recording.bytes(view).and_then(VertexBuffer::of_view) {
            Some(v) => format!(
                "{} size {} stride {}",
                located(v.address, region),
                v.size,
                v.stride
            ),
            None => "unreadable".to_string(),
        };
        format!("slot {slot}: {view}")
    });
    format!(
        "vertex buffers: {}",
        capped(shown, bound.vertex_buffers.len())
    )
}

/// The elements of `size` bytes in `span`, each in brackets as `words`
/// decodes it; `none` with no span.
fn payload(
    recording: &Recording,
    span: Option<Span>,
    size: usize,
    words: fn(&[u8]) -> String,
) -> String {
    match span {
        None => "none".to_string(),
        Some(span) => elements(recording, span, size, |e| format!("[{}]", words(e))),
    }
}

/// The elements of `size` bytes in `span`, each as `show` gives it, at
/// most [`ELEMENTS_MAX`]; `unreadable` when the span is not in the arena.
fn elements(
    recording: &Recording,
    span: Span,
    size: usize,
    show: impl Fn(&[u8]) -> String,
) -> String {
    let Some(bytes) = recording.bytes(span) else {
        return "unreadable".to_string();
    };
    let count = bytes.len() / size;
    capped(bytes.chunks_exact(size).map(show), count)
}

/// The first [`ELEMENTS_MAX`] of `shown`, space separated, then how many
/// of all `count` were left out.
fn capped(shown: impl Iterator<Item = String>, count: usize) -> String {
    let mut line: Vec<String> = shown.take(ELEMENTS_MAX).collect();
    if count > ELEMENTS_MAX {
        line.push(format!("and {} more", count - ELEMENTS_MAX));
    }
    line.join(" ")
}

/// `bytes` as little-endian f32s.
fn f32s(bytes: &[u8]) -> String {
    words(bytes, |w| f32::from_le_bytes(w).to_string())
}

/// `bytes` as little-endian u32s.
fn u32s(bytes: &[u8]) -> String {
    words(bytes, |w| u32::from_le_bytes(w).to_string())
}

/// `bytes` as little-endian i32s.
fn i32s(bytes: &[u8]) -> String {
    words(bytes, |w| i32::from_le_bytes(w).to_string())
}

fn words(bytes: &[u8], show: fn([u8; WORD_BYTES]) -> String) -> String {
    bytes
        .chunks_exact(WORD_BYTES)
        .filter_map(|w| w.try_into().ok().map(show))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::super::fixtures::{indexed, le};
    use super::super::target::fixture::{
        depth_desc, entry, render_target_desc, texture_desc, COLOR_FORMAT, DEPTH_FORMAT,
    };
    use super::super::target::{TargetKind, TargetView, DSV_TEXTURE2D, ENTRY_BYTES};
    use super::super::{MeshGap, Pipeline, RenderTargets, Topology};
    use super::*;
    use anaconda_pipeline::root_signature::Descriptor;
    use anaconda_pipeline::{TOPOLOGY_RECTANGLE, TOPOLOGY_TRIANGLE};

    fn pipeline(description: usize) -> Command {
        Command::Pipeline(Pipeline {
            description,
            state_carried: false,
            topology_type: anaconda_pipeline::TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: false,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        })
    }

    fn dump(dumps: &Mutex<Dumps>, r: &Recording) -> Option<Vec<String>> {
        draw_dump(dumps, r, DRAW, |_| None)
    }

    const DRAW: Command = Command::Draw {
        vertices: 3,
        instances: 1,
        start_vertex: 0,
        start_instance: 0,
    };

    #[test]
    fn each_description_is_dumped_once_and_only_the_first_sixteen() {
        let mut dumps = Dumps::new();
        for description in 0..DUMPS_MAX {
            assert_eq!(dumps.admit(description), Some(description + 1));
            assert_eq!(dumps.admit(description), None, "dumped already");
        }
        assert!(dumps.full());
        assert_eq!(dumps.admit(DUMPS_MAX), None, "past the cap");
    }

    #[test]
    fn a_draw_with_no_pipeline_or_a_dumped_one_logs_nothing() {
        let dumps = Mutex::new(Dumps::new());
        let mut r = Recording::new();
        r.push(Command::GraphicsRootSignature(4));
        assert_eq!(dump(&dumps, &r), None);
        r.push(pipeline(7));
        assert!(dump(&dumps, &r).is_some());
        assert_eq!(dump(&dumps, &r), None);
        r.push(pipeline(8));
        r.push(pipeline(7));
        assert_eq!(dump(&dumps, &r), None, "the last bound counts");
        r.push(pipeline(8));
        let lines = dump(&dumps, &r).expect("the last bound is new");
        assert_eq!(
            lines[1],
            format!("draw dump 2 of {DUMPS_MAX}: pipeline: description 8, state carried false")
        );
        r.push(Command::NoPipeline);
        r.push(Command::GraphicsRootSignature(4));
        let fresh = Mutex::new(Dumps::new());
        assert_eq!(dump(&fresh, &r), None, "an undescribed bind unbinds");
        assert_eq!(
            fresh.lock().unwrap().admit(8),
            Some(1),
            "and admits nothing"
        );
        let mut mesh = Recording::new();
        mesh.push(pipeline(9));
        mesh.push(Command::MeshPipeline(MeshGap::NoPixelShader));
        let fresh = Mutex::new(Dumps::new());
        assert_eq!(dump(&fresh, &mesh), None, "a mesh bind unbinds");
        assert_eq!(
            fresh.lock().unwrap().admit(9),
            Some(1),
            "and admits nothing"
        );
        let mut described = Recording::new();
        let Command::Pipeline(mut made) = pipeline(10) else {
            unreachable!()
        };
        made.mesh = true;
        described.push(Command::Pipeline(made));
        let fresh = Mutex::new(Dumps::new());
        assert_eq!(dump(&fresh, &described), None, "a mesh pipeline draws none");
        assert_eq!(
            fresh.lock().unwrap().admit(10),
            Some(1),
            "and admits nothing"
        );
        let mut full = Dumps::new();
        for description in 0..DUMPS_MAX {
            full.admit(description + 100);
        }
        assert_eq!(dump(&Mutex::new(full), &r), None, "the dumps are spent");
    }

    #[test]
    fn a_dump_names_the_bound_state_one_group_a_line() {
        let mut r = Recording::new();
        r.push(Command::DescriptorHeaps {
            ids: [Some(0x10), None],
            view_heap: None,
        });
        let viewport = r
            .copy(&le(&[0.0f32, 0.0, 64.0, 32.0, 0.0, 1.0], f32::to_le_bytes))
            .unwrap();
        r.push(Command::Viewports(viewport));
        let scissor = r.copy(&le(&[0i32, -1, 64, 32], i32::to_le_bytes)).unwrap();
        r.push(Command::Scissors(scissor));
        let blend = r.copy(&le(&[0.5f32; 4], f32::to_le_bytes)).unwrap();
        r.push(Command::BlendFactor(blend));
        r.push(pipeline(5));
        r.push(Command::GraphicsRootSignature(0x20));
        let mut view = 0x1000u64.to_le_bytes().to_vec();
        view.extend(le(&[96u32, 12], u32::to_le_bytes));
        let views = r.copy(&view).unwrap();
        r.push(Command::VertexBuffers {
            start: 0,
            count: 1,
            views: Some(views),
        });
        let handles = r.copy(&le(&[0x40u64, 0x48], u64::to_le_bytes)).unwrap();
        // 0x40 holds a view of resource 0x7000; 0x48 and the depth handle
        // hold none.
        let desc = texture_desc(COLOR_FORMAT, 1, 1);
        let view = render_target_desc(COLOR_FORMAT, 0);
        let made = TargetView::checked(TargetKind::RenderTarget, 0x7000, &view, &desc).unwrap();
        let mut entries = entry(&made, &desc);
        entries.extend([0; ENTRY_BYTES]);
        let views = r.copy(&entries).unwrap();
        r.push(Command::RenderTargets(RenderTargets {
            count: 2,
            handles: Some(handles),
            single_range: false,
            depth: Some(0x50),
            views: Some(views),
            depth_view: None,
        }));
        r.push(Command::Topology(Topology::RectangleList));
        for (index, address, kind) in [(1, 0x3000, None), (0, 0x1100, Some(Descriptor::Srv))] {
            r.push(Command::GraphicsRootView {
                index,
                address,
                kind,
            });
        }
        let values = r.copy(&le(&[0u32, 7], u32::to_le_bytes)).unwrap();
        r.push(Command::GraphicsRootConstants { index: 2, values });
        r.push(Command::ComputeRootSignature(0x60));
        for (index, handle) in [(1, 0x90), (0, 0x70)] {
            r.push(Command::ComputeRootTable { index, handle });
        }
        // One region, 0x1000 to 0x1200, is tracked.
        let region = |address| {
            (0x1000..0x1200)
                .contains(&address)
                .then_some((0x1000, 0x200))
        };
        let draw = Command::Draw {
            vertices: 6,
            instances: 2,
            start_vertex: 0,
            start_instance: 0,
        };
        let lines = draw_dump(&Mutex::new(Dumps::new()), &r, draw, region).unwrap();
        let prefix = format!("draw dump 1 of {DUMPS_MAX}: ");
        let lines: Vec<&str> = lines
            .iter()
            .map(|l| l.strip_prefix(&prefix).unwrap())
            .collect();
        assert_eq!(
            lines,
            [
                "draw: 6 vertices, 2 instances, start vertex 0, start instance 0; refused: \
                 the pipeline holds state the host does not carry",
                "pipeline: description 5, state carried false",
                "root signatures: graphics 0x20, compute 0x60",
                "descriptor heaps: 0x10 none",
                "root tables: not recorded",
                "viewports: [0 0 64 32 0 1]",
                "scissors: [0 -1 64 32]",
                "blend factor: [0.5 0.5 0.5 0.5]",
                "vertex buffers: slot 0: 0x1000 (region 0x1000 length 0x200) size 96 stride 12",
                "render targets: 2, handles [0x40 -> 0x7000, format 0x18, dimension 4] \
                 [0x48 -> no view], depth [0x50 -> no view]",
                "topology: rectangle list",
                "root views: 0=SRV 0x1100 (region 0x1000 length 0x200) 1=unknown 0x3000 (not tracked)",
                "compute root tables: 0=0x70 1=0x90",
                "root constants: 2=[0 7]",
                "index buffer: none",
            ]
        );
    }

    #[test]
    fn unbound_state_reads_none_and_odd_views_unreadable() {
        let mut r = Recording::new();
        r.push(pipeline(1));
        r.push(Command::GraphicsRootTable {
            index: 2,
            handle: 0x80,
        });
        let far = Span { start: 64, len: 16 };
        r.push(Command::VertexBuffers {
            start: 0,
            count: 1,
            views: Some(far),
        });
        let lines = dump(&Mutex::new(Dumps::new()), &r).unwrap();
        let tail = |n: usize| lines[n].split_once(": ").unwrap().1.to_string();
        assert_eq!(tail(0), "draw: 3 vertices, 1 instances, start vertex 0, start instance 0; refused: no graphics root signature is bound");
        assert_eq!(tail(4), "root tables: 2=0x80");
        assert_eq!(tail(5), "viewports: none");
        assert_eq!(tail(8), "vertex buffers: slot 0: unreadable");
        assert_eq!(tail(9), "render targets: 0, handles none, depth none");
        assert_eq!(tail(10), "topology: not set");
        assert_eq!(tail(11), "root views: none");
        assert_eq!(tail(12), "compute root tables: none");
        assert_eq!(tail(13), "root constants: none");
        assert_eq!(tail(14), "index buffer: none");
    }

    #[test]
    fn dumped_root_views_are_kept_once_and_given_once_a_frame() {
        let dumps = Mutex::new(Dumps::new());
        let mut r = Recording::new();
        r.push(pipeline(1));
        for (index, address) in [(0, 0x100), (1, 0x200)] {
            r.push(Command::GraphicsRootView {
                index,
                address,
                kind: None,
            });
        }
        dump(&dumps, &r).unwrap();
        let mut d = dumps.lock().unwrap();
        assert_eq!(d.unshown_views(1), [0x100, 0x200]);
        assert_eq!(d.unshown_views(1), [], "given once in a frame");
        drop(d);
        // A second dump binding one known and one new address.
        r.push(pipeline(2));
        r.push(Command::GraphicsRootView {
            index: 0,
            address: 0x300,
            kind: None,
        });
        dump(&dumps, &r).unwrap();
        let mut d = dumps.lock().unwrap();
        assert_eq!(d.unshown_views(1), [0x300], "only the new one");
        assert_eq!(
            d.unshown_views(300),
            [0x100, 0x200, 0x300],
            "all in a new frame"
        );
    }

    #[test]
    fn root_views_are_kept_up_to_the_cap() {
        let mut d = Dumps::new();
        d.keep_views(0..VIEWS_MAX as u64 + 5);
        d.keep_views(0..3);
        assert_eq!(d.unshown_views(1).len(), VIEWS_MAX);
    }

    #[test]
    fn a_single_range_of_render_targets_is_marked() {
        let mut r = Recording::new();
        r.push(pipeline(1));
        let handle = r.copy(&0x40u64.to_le_bytes()).unwrap();
        r.push(Command::RenderTargets(RenderTargets {
            count: 2,
            handles: Some(handle),
            single_range: true,
            depth: None,
            views: None,
            depth_view: None,
        }));
        let lines = dump(&Mutex::new(Dumps::new()), &r).unwrap();
        assert!(lines[9]
            .ends_with("render targets: 2, handles [0x40 -> no view] (single range), depth none"));
    }

    #[test]
    fn a_long_list_is_cut_at_the_cap_and_counted() {
        let shown = (0..ELEMENTS_MAX + 3).map(|i| i.to_string());
        let line = capped(shown, ELEMENTS_MAX + 3);
        assert!(line.ends_with(&format!("{} and 3 more", ELEMENTS_MAX - 1)));
        assert_eq!(capped((0..2).map(|i| i.to_string()), 2), "0 1");
    }

    #[test]
    fn a_span_outside_the_arena_is_unreadable() {
        let r = Recording::new();
        let far = Span { start: 8, len: 16 };
        assert_eq!(payload(&r, Some(far), RECT_BYTES, i32s), "unreadable");
        assert_eq!(payload(&r, None, RECT_BYTES, i32s), "none");
    }

    #[test]
    fn a_draw_the_replay_decode_refuses_is_not_called_not_refused() {
        let triangle = TOPOLOGY_TRIANGLE;
        let line = anaconda_pipeline::TOPOLOGY_LINE;
        let mut bound = Bound::default();
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, None),
            "refused: no topology set"
        );
        bound.apply(Command::Topology(Topology::RectangleList));
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, None),
            "refused: rectangle list under pipeline topology type 3"
        );
        // Under a rectangle pipeline, whole rectangles are not refused.
        let rectangle = TOPOLOGY_RECTANGLE;
        assert_eq!(
            replay_refusal(None, None, &bound, true, rectangle, 6, None),
            "not refused"
        );
        assert_eq!(
            replay_refusal(None, None, &bound, true, rectangle, 4, None),
            "refused: rectangle list of 4 vertices, not whole rectangles"
        );
        let mut triangles = bound.clone();
        triangles.apply(Command::Topology(Topology::TriangleList));
        assert_eq!(
            replay_refusal(None, None, &triangles, true, rectangle, 6, None),
            "refused: triangle list under a rectangle-list pipeline"
        );
        bound.apply(Command::Topology(Topology::TriangleList));
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, None),
            "not refused"
        );
        assert_eq!(
            replay_refusal(None, None, &bound, true, line, 6, None),
            "refused: pipeline topology type 2"
        );
        // A CBV or SRV view is not refused; a UAV or unknown one is.
        let mut readable = bound.clone();
        readable.apply(Command::GraphicsRootView {
            index: 1,
            address: 0x2000,
            kind: Some(Descriptor::Cbv),
        });
        assert_eq!(
            replay_refusal(None, None, &readable, true, triangle, 6, None),
            "not refused"
        );
        readable.apply(Command::GraphicsRootView {
            index: 0,
            address: 0x1000,
            kind: Some(Descriptor::Uav),
        });
        assert_eq!(
            replay_refusal(None, None, &readable, true, triangle, 6, None),
            "refused: root view not a CBV or SRV"
        );
        bound.apply(Command::GraphicsRootView {
            index: 0,
            address: 0x1000,
            kind: None,
        });
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, None),
            "refused: root view not a CBV or SRV"
        );
        // The pipeline's type is named over a root view, as the decode does.
        assert_eq!(
            replay_refusal(None, None, &bound, true, line, 6, None),
            "refused: pipeline topology type 2"
        );
        // Root constants are named after a root view.
        let values = Span { start: 0, len: 8 };
        bound.apply(Command::GraphicsRootConstants { index: 1, values });
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, None),
            "refused: root view not a CBV or SRV"
        );
        // A target with no view is named after a root view.
        assert_eq!(
            replay_refusal(None, None, &bound, false, triangle, 6, None),
            "refused: root view not a CBV or SRV"
        );
        bound.apply(Command::GraphicsRootSignature(9));
        bound.apply(Command::GraphicsRootConstants { index: 1, values });
        assert_eq!(
            replay_refusal(None, None, &bound, false, triangle, 6, None),
            "refused: a target has no view"
        );
        // Root constants alone refuse nothing: the host takes them.
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, None),
            "not refused"
        );
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, Some((6, 8))),
            "refused: no index buffer is bound"
        );
        bound.apply(Command::NoTopology);
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, None),
            "refused: no topology set"
        );
        // The draw's line carries it.
        let mut r = Recording::new();
        r.push(Command::Pipeline(Pipeline {
            description: 5,
            state_carried: true,
            topology_type: anaconda_pipeline::TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: false,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        }));
        r.push(Command::GraphicsRootSignature(0x20));
        r.push(Command::RenderTargets(RenderTargets {
            count: 0,
            handles: None,
            single_range: false,
            depth: Some(0x50),
            views: None,
            depth_view: None,
        }));
        r.push(Command::Topology(Topology::RectangleList));
        let lines = draw_dump(&Mutex::new(Dumps::new()), &r, DRAW, |_| None).unwrap();
        let tail = "; refused: rectangle list under pipeline topology type 3";
        assert!(lines[0].ends_with(tail), "{lines:?}");
    }

    #[test]
    fn a_draw_after_a_call_not_recorded_names_its_slot_first() {
        let triangle = TOPOLOGY_TRIANGLE;
        let bound = Bound::default();
        let no_pipeline = Some(Refusal::NoPipeline);
        assert_eq!(
            replay_refusal(Some(146), no_pipeline, &bound, true, triangle, 6, None),
            "refused: list method 146 was not recorded before it",
            "the mark is named over every other reason"
        );
        assert_eq!(
            replay_refusal(None, no_pipeline, &bound, true, triangle, 6, None),
            format!("refused: {}", Refusal::NoPipeline),
            "draw_refusal's reason is named over the decode's"
        );
        // The draw's line carries it, for a mark before the draw only.
        let mut r = Recording::new();
        r.push(pipeline(5));
        let tail = |r: &Recording| dump(&Mutex::new(Dumps::new()), r).unwrap()[0].clone();
        assert!(!tail(&r).contains("not recorded"), "{}", tail(&r));
        r.mark(44);
        r.mark(146);
        assert!(
            tail(&r).ends_with("; refused: list method 44 was not recorded before it"),
            "{}",
            tail(&r)
        );
    }

    #[test]
    fn an_indexed_draw_is_dumped_with_its_numbers_and_index_buffer() {
        let mut r = Recording::new();
        r.push(Command::Pipeline(Pipeline {
            description: 5,
            state_carried: true,
            topology_type: TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: false,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        }));
        r.push(Command::GraphicsRootSignature(0x20));
        let desc = texture_desc(DEPTH_FORMAT, 1, 1);
        let view = depth_desc(DEPTH_FORMAT, DSV_TEXTURE2D, 0, 0, 0);
        let made = TargetView::checked(TargetKind::Depth, 0x7100, &view, &desc).unwrap();
        let depth_view = Some(r.copy(&entry(&made, &desc)).unwrap());
        r.push(Command::RenderTargets(RenderTargets {
            depth: Some(0x50),
            depth_view,
            ..RenderTargets::default()
        }));
        r.push(Command::Topology(Topology::TriangleList));
        let first =
            |draw| draw_dump(&Mutex::new(Dumps::new()), &r, draw, |_| None).unwrap()[0].clone();
        assert_eq!(
            first(indexed(0, 0)),
            format!(
                "draw dump 1 of {DUMPS_MAX}: indexed draw: 6 indices, 1 instances, start index 8, \
                 base vertex 0, start instance 0; refused: no index buffer is bound"
            )
        );
        assert!(
            first(indexed(-2, 0)).ends_with("; refused: base vertex -2, below 0"),
            "the draw rules are named first"
        );
        assert!(first(DRAW).ends_with("; not refused"), "a draw needs none");
        let triangle = TOPOLOGY_TRIANGLE;
        let mut bound = Bound::default();
        bound.apply(Command::Topology(Topology::TriangleList));
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, Some((6, 8))),
            "refused: no index buffer is bound"
        );
        // 6 R16 indices from index 8 need 28 bytes.
        let buffer = |size| IndexBuffer {
            address: 0x1100,
            size,
            format: super::super::IndexFormat::R16,
        };
        bound.apply(Command::IndexBuffer(Some(buffer(27))));
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, Some((6, 8))),
            "refused: the indices reach past the index buffer"
        );
        bound.apply(Command::IndexBuffer(Some(buffer(28))));
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, Some((6, 8))),
            "not refused"
        );
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, None),
            "not refused",
            "a draw of vertices does not read it"
        );
        r.push(Command::IndexBuffer(Some(buffer(28))));
        let lines = draw_dump(&Mutex::new(Dumps::new()), &r, indexed(0, 0), |a| {
            (a == 0x1100).then_some((0x1000, 0x200))
        })
        .unwrap();
        assert!(lines[0].ends_with("; not refused"), "{lines:?}");
        assert!(
            lines[14].ends_with(
                "index buffer: 0x1100 (region 0x1000 length 0x200) size 0x1c format 0x39"
            ),
            "{lines:?}"
        );
        bound.apply(Command::NoTopology);
        assert_eq!(
            replay_refusal(None, None, &bound, true, triangle, 6, Some((6, 8))),
            "refused: no topology set",
            "the topology is named first"
        );
        let dispatch = Command::Dispatch { x: 1, y: 1, z: 1 };
        assert_eq!(
            draw_dump(&Mutex::new(Dumps::new()), &r, dispatch, |_| None),
            None
        );
    }
}
