//! What the shader translator makes of each shader the title gives
//! pipeline creation (design.md §5 step 5): a line per shader for the run
//! log, so a run shows which instructions the translator still owes the
//! title's own shaders, and a line per graphics pipeline on whether its
//! draw entries are made (docs/shader-draw-form.md §8 step 6) and, where
//! the run's GPU makes draw pipelines (`ANACONDA_DRAW_PIPELINES`), whether
//! it made one from them.

use anaconda_measure::Hatch;
use anaconda_memory::DrawPipeline;
use anaconda_native::with_run;
use anaconda_pipeline::{parse, Blob, Stage, Subobject};
use anaconda_shader::container::{draw_entries, draw_line, report};
use anaconda_shader::ColourFormat;
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

/// Where the console's compute pipeline description keeps its shader's
/// address, after the root signature's; the length follows.
const COMPUTE_CODE_AT: usize = 8;

/// The most title memory copied for one stream or shader; a longer one is
/// a length misread, and is not read.
const MOST_COPIED: usize = 64 << 20;

/// `len` as a length to copy: not zero and not past [`MOST_COPIED`].
fn copied_len(len: u64) -> Option<usize> {
    let len = usize::try_from(len).ok()?;
    (1..=MOST_COPIED).contains(&len).then_some(len)
}

/// A copy of `len` bytes of title memory at `address`, when there are
/// that many readable bytes. The copy is made through the system, so a
/// description that is not laid out as expected costs a line in the log,
/// not the run.
#[cfg(windows)]
pub(crate) fn title_bytes(address: u64, len: u64) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = vec![0u8; copied_len(len)?];
    let mut read = 0;
    // SAFETY: a copy into `bytes`, of its length; an unreadable source is
    // the call's failure.
    let copied = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
            &mut read,
        )
    };
    (copied != 0 && read == bytes.len()).then_some(bytes)
}

/// As on Windows, for the tests elsewhere: they name only their own
/// arrays, so the bytes are read in place.
#[cfg(not(windows))]
pub(crate) fn title_bytes(address: u64, len: u64) -> Option<Vec<u8>> {
    let len = copied_len(len)?;
    let at = address as *const u8;
    // SAFETY: the tests' own arrays.
    (!at.is_null()).then(|| unsafe { std::slice::from_raw_parts(at, len) }.to_vec())
}

/// What [`report`] said of each container already seen, so a shader many
/// pipelines share is lowered once.
static REPORTS: Mutex<BTreeMap<Vec<u8>, String>> = Mutex::new(BTreeMap::new());

/// The line for `stage`'s code in title memory.
fn of_code(stage: Stage, address: u64, len: u64) -> String {
    let code = title_bytes(address, len);
    let outcome = code.map_or("no readable code".to_string(), |code| {
        let mut reports = REPORTS.lock().unwrap_or_else(PoisonError::into_inner);
        let line = reports.entry(code).or_insert_with_key(|code| report(code));
        line.clone()
    });
    format!("{stage:?} shader of {len:#x} bytes at {address:#x}: {outcome}")
}

/// A line per shader of the pipeline stream of `size` bytes at `address`,
/// or the one line that says why the stream gives no pipeline.
pub(crate) fn of_stream(address: u64, size: u64) -> Vec<String> {
    let Some(stream) = title_bytes(address, size) else {
        return vec!["no readable pipeline stream".to_string()];
    };
    let pipeline = match parse(&stream) {
        Ok(pipeline) => pipeline,
        Err(error) => return vec![format!("pipeline stream not parsed: {error}")],
    };
    let mut lines = Vec::new();
    let (mut vertex, mut pixel) = (None, None);
    let mut state = State {
        targets: &[],
        depth: 0,
        topology: TRIANGLE,
        samples: 1,
    };
    for subobject in &pipeline.subobjects {
        match subobject {
            Subobject::Shader {
                stage,
                code: Some(code),
            } => {
                lines.push(of_code(*stage, code.address, code.len));
                match stage {
                    // The console's own record stands where the vertex
                    // shader does (run 53c).
                    Stage::Vertex | Stage::Primitive => vertex = Some(*code),
                    Stage::Pixel => pixel = Some(*code),
                    _ => {}
                }
            }
            Subobject::RenderTargetFormats { formats, count } => {
                state.targets = formats.get(..*count as usize).unwrap_or(formats);
            }
            Subobject::DepthStencilFormat(format) => state.depth = *format,
            Subobject::PrimitiveTopology(topology) => state.topology = *topology,
            Subobject::SampleDesc { count, .. } => state.samples = *count,
            _ => {}
        }
    }
    if let Some((vertex, pixel)) = vertex.zip(pixel) {
        lines.push(of_draw(vertex, pixel, &state));
    }
    lines
}

/// D3D12's triangle topology type, a graphics pipeline's when its stream
/// names none.
const TRIANGLE: u32 = 3;

/// What of a graphics pipeline's stream its host pipeline is made with,
/// besides the shaders; as D3D12 numbers it.
struct State<'a> {
    /// Each render target's DXGI format.
    targets: &'a [u32],
    /// The depth target's DXGI format, 0 for none.
    depth: u32,
    topology: u32,
    samples: u32,
}

/// The entries of each vertex code, pixel code and target formats seen, so
/// a pair of shaders many pipelines share is lowered once.
type Entries = (Result<String, String>, Result<String, String>);
type Draws = BTreeMap<(Vec<u8>, Vec<u8>, Vec<u32>), Entries>;
static DRAWS: Mutex<Draws> = Mutex::new(BTreeMap::new());

/// The draw entries' line (docs/shader-draw-form.md §8 step 6) for a
/// pipeline's vertex and pixel code drawing with `state`, and, when the
/// run's GPU makes draw pipelines, whether it made one from them.
fn of_draw(vertex: Blob, pixel: Blob, state: &State<'_>) -> String {
    let made = entries_of(vertex, pixel, state.targets).and_then(|(vertex, pixel)| {
        let wanted = DrawPipeline {
            vertex: &vertex,
            pixel: &pixel,
            targets: state.targets,
            depth: state.depth,
            topology: state.topology,
            samples: state.samples,
        };
        let line = draw_line(&Ok(String::new()), &Ok(String::new()));
        match with_run(|r| r.gpu()?.draw_pipeline(&wanted)).flatten() {
            Some(Ok(n)) => Ok(format!("{line}; host pipeline {n}")),
            Some(Err(e)) => Err(format!("{line}; host pipeline not made: {e}")),
            None => Ok(line),
        }
    });
    made.unwrap_or_else(|line| {
        // Counted only where the run's GPU makes draw pipelines: elsewhere
        // none is missing, none being asked for.
        with_run(|r| {
            if r.gpu().is_some_and(|gpu| gpu.makes_draw_pipelines()) {
                r.hatches.add(Hatch::PipelineMissing);
            }
        });
        line
    })
}

/// The HLSL of the vertex and pixel entries of a pipeline's code drawing to
/// render targets of the DXGI formats `targets`, or the line on why they are
/// not made.
fn entries_of(vertex: Blob, pixel: Blob, targets: &[u32]) -> Result<(String, String), String> {
    let code = title_bytes(vertex.address, vertex.len).zip(title_bytes(pixel.address, pixel.len));
    let (vertex, pixel) = code.ok_or("draw entries: no readable code")?;
    let formats: Option<Vec<_>> = targets.iter().map(|&f| export_format(f)).collect();
    let formats = formats.ok_or_else(|| {
        format!("draw entries: a target format of {targets:?} has no export format")
    })?;
    let mut draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
    let key = (vertex, pixel, targets.to_vec());
    let (vertex, pixel) = draws
        .entry(key)
        .or_insert_with_key(|(v, p, _)| draw_entries(v, p, &formats));
    match (vertex, pixel) {
        (Ok(v), Ok(p)) => Ok((v.clone(), p.clone())),
        (vertex, pixel) => Err(draw_line(vertex, pixel)),
    }
}

/// The export format a pixel shader writes a render target of the DXGI
/// `format` with: the 32-bit float formats channel for channel, and the
/// float and normalised ones of at most 16 bits a channel as half floats.
/// Integer targets have none until the pixel entry writes integers.
// shortcut: assumed, not read from the console's pipeline state; a wrong
// one is counted as an export with no meaning when the entry runs. Read the
// export formats when a real shader needs them (§8 step 7).
fn export_format(format: u32) -> Option<ColourFormat> {
    Some(match format {
        // R32G32B32A32_FLOAT
        2 => ColourFormat::Abgr32,
        // R32G32_FLOAT
        16 => ColourFormat::Gr32,
        // R32_FLOAT
        41 => ColourFormat::R32,
        // R16G16B16A16_FLOAT, R10G10B10A2_UNORM, R11G11B10_FLOAT,
        // R8G8B8A8_UNORM(_SRGB), R16G16_FLOAT, R8G8_UNORM, R16_FLOAT,
        // R8_UNORM, A8_UNORM, B5G5R5A1_UNORM, B8G8R8A8_UNORM(_SRGB)
        10 | 24 | 26 | 28 | 29 | 34 | 49 | 54 | 61 | 65 | 86 | 87 | 91 => ColourFormat::Abgr16Float,
        _ => return None,
    })
}

/// The line for the shader of a compute pipeline description.
pub(crate) fn of_compute(description: &[u8]) -> String {
    let field = |at: usize| {
        let bytes = description.get(at..at + 8)?;
        Some(u64::from_le_bytes(bytes.try_into().expect("eight bytes")))
    };
    let code = field(COMPUTE_CODE_AT).zip(field(COMPUTE_CODE_AT + 8));
    let (address, len) = code.unwrap_or_default();
    of_code(Stage::Compute, address, len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::PIPELINE_DESC_BYTES;

    /// A stream record's tag for the vertex stage, as `anaconda-pipeline`
    /// numbers it.
    const VERTEX_SHADER: u32 = 1;

    #[test]
    fn each_shader_of_a_stream_gets_a_line_that_names_its_stage() {
        // Not a shader container: the line says why it is not read.
        let code = *b"not a container!";
        let at = code.as_ptr() as u64;
        let mut stream = VERTEX_SHADER.to_le_bytes().to_vec();
        stream.extend([0; 4]);
        stream.extend(at.to_le_bytes());
        stream.extend((code.len() as u64).to_le_bytes());
        let stream_at = stream.as_ptr() as u64;
        let lines = of_stream(stream_at, stream.len() as u64);
        let [line] = lines.as_slice() else {
            panic!("{lines:?}");
        };
        let start = format!("Vertex shader of 0x10 bytes at {at:#x}: not read: ");
        assert!(line.starts_with(&start), "{line}");

        // A null or empty stream is not read, and one cut short names no
        // code.
        assert_eq!(of_stream(0, 8), ["no readable pipeline stream"]);
        assert_eq!(of_stream(stream_at, 0), ["no readable pipeline stream"]);
        let cut = of_stream(stream_at, 12);
        assert!(
            cut[0].starts_with("pipeline stream not parsed: "),
            "{cut:?}"
        );
    }

    #[test]
    fn a_pipeline_with_vertex_and_pixel_code_gets_a_draw_line() {
        const PIXEL_SHADER: u32 = 2;
        const RENDER_TARGET_FORMATS: u32 = 15;
        let code = *b"not a container!";
        let at = code.as_ptr() as u64;
        let mut stream = Vec::new();
        for tag in [VERTEX_SHADER, PIXEL_SHADER] {
            stream.extend(tag.to_le_bytes());
            stream.extend([0; 4]);
            stream.extend(at.to_le_bytes());
            stream.extend((code.len() as u64).to_le_bytes());
        }
        let formats_at = stream.len() + 4;
        stream.extend(RENDER_TARGET_FORMATS.to_le_bytes());
        stream.extend([0; 32]);
        stream.extend(1u32.to_le_bytes());
        // R32G32B32A32_FLOAT
        stream[formats_at..formats_at + 4].copy_from_slice(&2u32.to_le_bytes());
        let lines = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        let [_, _, draw] = lines.as_slice() else {
            panic!("{lines:?}");
        };
        assert!(
            draw.starts_with("draw entries: vertex not read: "),
            "{draw}"
        );
        assert!(draw.contains(", pixel not read: "), "{draw}");

        // A target format with no export format makes no entry.
        stream[formats_at..formats_at + 4].copy_from_slice(&1u32.to_le_bytes());
        let lines = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert_eq!(
            lines[2],
            "draw entries: a target format of [1] has no export format"
        );
        assert_eq!(export_format(87), Some(ColourFormat::Abgr16Float));
    }

    #[test]
    fn a_compute_description_names_its_shader_after_the_root_signature() {
        let code = *b"DXBC";
        let at = code.as_ptr() as u64;
        let mut description = [0u8; PIPELINE_DESC_BYTES];
        let (code_at, len_at) = (COMPUTE_CODE_AT, COMPUTE_CODE_AT + 8);
        description[code_at..len_at].copy_from_slice(&at.to_le_bytes());
        description[len_at..len_at + 8].copy_from_slice(&4u64.to_le_bytes());
        let line = of_compute(&description);
        let start = format!("Compute shader of 0x4 bytes at {at:#x}: not read: ");
        assert!(line.starts_with(&start), "{line}");
        let none = of_compute(&[0; PIPELINE_DESC_BYTES]);
        assert_eq!(none, "Compute shader of 0x0 bytes at 0x0: no readable code");
        // A length no shader has is a misread field: nothing is copied.
        description[len_at..len_at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(of_compute(&description).ends_with(": no readable code"));
        assert_eq!(of_stream(at, u64::MAX), ["no readable pipeline stream"]);
        assert_eq!(copied_len(MOST_COPIED as u64), Some(MOST_COPIED));
        assert_eq!(copied_len(MOST_COPIED as u64 + 1), None);
    }

    #[cfg(windows)]
    #[test]
    fn memory_that_cannot_be_read_gives_no_bytes() {
        // The first page is never mapped.
        assert_eq!(title_bytes(8, 16), None);
        assert_eq!(of_stream(8, 16), ["no readable pipeline stream"]);
    }
}
