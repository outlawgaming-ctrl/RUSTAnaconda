//! What the shader translator makes of each shader the title gives
//! pipeline creation (design.md §5 step 5): a line per shader for the run
//! log, so a run shows which instructions the translator still owes the
//! title's own shaders. No host shader is built from them yet.

use anaconda_pipeline::{parse, Stage, Subobject};
use anaconda_shader::container::report;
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
fn title_bytes(address: u64, len: u64) -> Option<Vec<u8>> {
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
fn title_bytes(address: u64, len: u64) -> Option<Vec<u8>> {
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
    let shaders = pipeline.subobjects.iter().filter_map(|subobject| {
        let Subobject::Shader {
            stage,
            code: Some(code),
        } = subobject
        else {
            return None;
        };
        Some(of_code(*stage, code.address, code.len))
    });
    shaders.collect()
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
