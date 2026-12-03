//! The bounded draw dump (docs/shader-draw-form.md §9.9 step 6): for the
//! first [`DUMPS_MAX`] distinct pipeline descriptions drawn, the draw's
//! numbers, why it would be refused, and the state bound before it, as
//! log lines.
//!
//! Addresses are logged as numbers: nothing on the recording side names
//! the memory region an address lies in (the title-image offset helper
//! does not cover GPU or descriptor memory).

use super::{
    draw_refusal, Bound, Command, Recording, Span, BLEND_FACTOR_BYTES, CPU_HANDLE_BYTES,
    RECT_BYTES, VERTEX_BUFFER_VIEW_BYTES, VIEWPORT_BYTES,
};
use std::sync::{Mutex, PoisonError};

/// The most draws dumped in a run, one for each distinct description.
pub const DUMPS_MAX: usize = 16;

/// The most elements one line prints of a list of them (viewports,
/// rectangles, handles, views, tables); the rest are counted.
pub const ELEMENTS_MAX: usize = 16;

/// The bytes of one f32 or i32 in a payload.
const WORD_BYTES: usize = 4;

/// The descriptions dumped so far, in order. At most [`DUMPS_MAX`].
#[derive(Debug, Default)]
pub struct Dumps {
    described: Vec<usize>,
}

impl Dumps {
    /// None dumped yet.
    pub const fn new() -> Dumps {
        Dumps {
            described: Vec::new(),
        }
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

/// The dump of a draw of these numbers at the end of `recording`, when
/// `dumps` admits the description of the pipeline bound there; `None` for
/// a draw with no pipeline, an already dumped description, and every draw
/// once the dumps are spent. One line for each group of state. `dumps` is
/// locked only to check and admit, so draws on other lists do not wait on
/// this one's scan, fold or formatting.
pub fn draw_dump(
    dumps: &Mutex<Dumps>,
    recording: &Recording,
    vertices: u32,
    instances: u32,
    start_vertex: u32,
    start_instance: u32,
) -> Option<Vec<String>> {
    let lock = || dumps.lock().unwrap_or_else(PoisonError::into_inner);
    // Only spares the scan once the dumps are spent; `admit` is the guard.
    if lock().full() {
        return None;
    }
    // The last pipeline command is the fold's pipeline, as no command
    // clears it in `Bound::apply`; finding it from the end spares a whole
    // fold for each draw of a dumped description.
    let pipeline = recording.commands().iter().rev().find_map(|c| match c {
        Command::Pipeline(p) => Some(*p),
        _ => None,
    })?;
    let number = lock().admit(pipeline.description)?;
    let bound = Bound::fold(recording.commands());
    let refusal = match draw_refusal(&bound, instances, start_vertex, start_instance) {
        Some(why) => format!("refused: {why}"),
        None => "not refused".to_string(),
    };
    let targets = &bound.render_targets;
    let handles = match targets.handles {
        None => "none".to_string(),
        Some(span) => elements(recording, span, CPU_HANDLE_BYTES, |e| {
            format!("{:#x}", u64_at(e, 0))
        }),
    };
    let lines = [
        format!(
            "draw: {vertices} vertices, {instances} instances, start vertex \
             {start_vertex}, start instance {start_instance}; {refusal}"
        ),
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
        vertex_buffers(recording, &bound),
        format!(
            "render targets: {}, handles {handles}{}, depth {}",
            targets.count,
            if targets.single_range {
                " (single range)"
            } else {
                ""
            },
            id(targets.depth)
        ),
    ];
    Some(
        lines
            .into_iter()
            .map(|line| format!("draw dump {number} of {DUMPS_MAX}: {line}"))
            .collect(),
    )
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
    let shown = bound
        .graphics_tables
        .iter()
        .map(|(index, handle)| format!("{index}={handle:#x}"));
    format!(
        "root tables: {}",
        capped(shown, bound.graphics_tables.len())
    )
}

/// The vertex buffers line: each bound slot's address, size and stride.
fn vertex_buffers(recording: &Recording, bound: &Bound) -> String {
    if bound.vertex_buffers.is_empty() {
        return "vertex buffers: none".to_string();
    }
    let shown = bound.vertex_buffers.iter().map(|(slot, &view)| {
        let view = match recording.bytes(view) {
            Some(b) if b.len() == VERTEX_BUFFER_VIEW_BYTES => format!(
                "{:#x} size {} stride {}",
                u64_at(b, 0),
                u32_at(b, 8),
                u32_at(b, 12)
            ),
            _ => "unreadable".to_string(),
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

/// The little-endian u64 at `at` in `bytes`, which callers size to hold it.
fn u64_at(bytes: &[u8], at: usize) -> u64 {
    bytes
        .get(at..at + 8)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

/// The little-endian u32 at `at` in `bytes`, which callers size to hold it.
fn u32_at(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + WORD_BYTES)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::super::{Pipeline, RenderTargets};
    use super::*;

    fn pipeline(description: usize) -> Command {
        Command::Pipeline(Pipeline {
            description,
            state_carried: false,
        })
    }

    fn le<T: Copy, const N: usize>(values: &[T], bytes: fn(T) -> [u8; N]) -> Vec<u8> {
        values.iter().flat_map(|&v| bytes(v)).collect()
    }

    fn dump(dumps: &Mutex<Dumps>, r: &Recording) -> Option<Vec<String>> {
        draw_dump(dumps, r, 3, 1, 0, 0)
    }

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
        let mut full = Dumps::new();
        for description in 0..DUMPS_MAX {
            full.admit(description + 100);
        }
        assert_eq!(dump(&Mutex::new(full), &r), None, "the dumps are spent");
    }

    #[test]
    fn a_dump_names_the_bound_state_one_group_a_line() {
        let mut r = Recording::new();
        r.push(Command::DescriptorHeaps([Some(0x10), None]));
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
        r.push(Command::RenderTargets(RenderTargets {
            count: 2,
            handles: Some(handles),
            single_range: false,
            depth: Some(0x50),
        }));
        let lines = draw_dump(&Mutex::new(Dumps::new()), &r, 6, 2, 0, 0).unwrap();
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
                "root signatures: graphics 0x20, compute none",
                "descriptor heaps: 0x10 none",
                "root tables: not recorded",
                "viewports: [0 0 64 32 0 1]",
                "scissors: [0 -1 64 32]",
                "blend factor: [0.5 0.5 0.5 0.5]",
                "vertex buffers: slot 0: 0x1000 size 96 stride 12",
                "render targets: 2, handles 0x40 0x48, depth 0x50",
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
        }));
        let lines = dump(&Mutex::new(Dumps::new()), &r).unwrap();
        assert!(lines[9].ends_with("render targets: 2, handles 0x40 (single range), depth none"));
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
}
