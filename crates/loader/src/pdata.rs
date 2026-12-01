//! The exception table (`.pdata`): one RUNTIME_FUNCTION entry per function
//! that has unwind info. On Windows the host registers the table as it is
//! (`RtlAddFunctionTable`), so the checks here are the ones the system's
//! binary search and unwinder rely on: entries sorted by start, not
//! overlapping, inside code, with unwind info inside the image.

use crate::pe::{dir, malformed as malformed_in, Executable};
use crate::LoadError;

const WHAT: &str = "exception table";

/// Field offsets of a RUNTIME_FUNCTION entry, and its size.
pub(crate) mod field {
    pub const BEGIN: usize = 0;
    pub const END: usize = 4;
    pub const UNWIND_INFO: usize = 8;
    pub const ENTRY_SIZE: usize = 12;
}

/// Bytes of a RUNTIME_FUNCTION entry.
pub const ENTRY_SIZE: u32 = field::ENTRY_SIZE as u32;
/// More entries than this is a corrupt table. Large titles have a few
/// hundred thousand functions; the cap keeps a hostile size from making us
/// hold tens of millions.
pub const MAX_FUNCTIONS: u32 = 1 << 22;
/// UNWIND_INFO is DWORD-aligned (Microsoft's x64 exception-handling
/// documentation).
pub(crate) const UNWIND_INFO_ALIGNMENT: u32 = 4;
/// Bytes of the UNWIND_INFO header that must lie in the image for the entry
/// to be usable at all; the unwind parser checks the rest.
const UNWIND_INFO_HEADER_SIZE: u64 = 4;

/// One function's entry: its code range and where its unwind info is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeFunction {
    /// RVA of the function's first byte.
    pub begin: u32,
    /// RVA just past the function's last byte.
    pub end: u32,
    /// RVA of the function's UNWIND_INFO.
    pub unwind_info: u32,
}

impl RuntimeFunction {
    /// The entry in the first [`ENTRY_SIZE`] bytes of `bytes`.
    pub(crate) fn from_bytes(bytes: &[u8; field::ENTRY_SIZE]) -> Self {
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
        RuntimeFunction {
            begin: u32_at(field::BEGIN),
            end: u32_at(field::END),
            unwind_info: u32_at(field::UNWIND_INFO),
        }
    }
}

/// The entries of the exception directory, at most `max` of them, each
/// checked by [`check_entry`] and all sorted and non-overlapping.
pub(crate) fn read(exe: &Executable, max: u32) -> Result<Vec<RuntimeFunction>, LoadError> {
    let Some(d) = exe.directory(dir::EXCEPTION) else {
        return Ok(Vec::new());
    };
    if d.size % ENTRY_SIZE != 0 {
        return Err(malformed(format!(
            "size {:#x} is not a multiple of the {ENTRY_SIZE}-byte entry",
            d.size
        )));
    }
    let count = d.size / ENTRY_SIZE;
    if count > max {
        return Err(malformed(format!(
            "{count} entries, more than {max} functions"
        )));
    }
    let table = exe.file_slice_at_rva(d.rva, d.size as usize, WHAT)?;
    let mut functions = Vec::with_capacity(count as usize);
    let mut previous: Option<RuntimeFunction> = None;
    for (i, bytes) in table.chunks_exact(field::ENTRY_SIZE).enumerate() {
        let f = RuntimeFunction::from_bytes(bytes.try_into().expect("ENTRY_SIZE bytes"));
        let context = || format!("entry {i} ({:#x}..{:#x})", f.begin, f.end);
        check_entry(exe, &f, WHAT).map_err(|e| e.in_context(context()))?;
        if let Some(p) = previous {
            if f.begin < p.begin {
                return Err(malformed(format!(
                    "{}: unsorted, starts before entry {} at {:#x}",
                    context(),
                    i - 1,
                    p.begin
                )));
            }
            if f.begin < p.end {
                return Err(malformed(format!(
                    "{}: overlaps entry {}, which ends at {:#x}",
                    context(),
                    i - 1,
                    p.end
                )));
            }
        }
        previous = Some(f);
        functions.push(f);
    }
    Ok(functions)
}

/// Checks one entry on its own: a non-empty range inside one executable
/// section, and aligned unwind info whose header lies in the image. Chained
/// unwind info names a parent entry, which is checked the same way.
pub(crate) fn check_entry(
    exe: &Executable,
    f: &RuntimeFunction,
    what: &'static str,
) -> Result<(), LoadError> {
    if f.begin >= f.end {
        return Err(malformed_in(
            what,
            format!("begins at {:#x}, not before its end {:#x}", f.begin, f.end),
        ));
    }
    let in_code = exe
        .section_of(f.begin)
        .filter(|s| s.is_executable())
        .is_some_and(|s| u64::from(f.end) <= s.rva_range().end);
    if !in_code {
        return Err(malformed_in(
            what,
            "range is not inside one executable section".into(),
        ));
    }
    if f.unwind_info % UNWIND_INFO_ALIGNMENT != 0 {
        return Err(malformed_in(
            what,
            format!(
                "unwind info at {:#x} is not {UNWIND_INFO_ALIGNMENT}-byte aligned",
                f.unwind_info
            ),
        ));
    }
    exe.check_span(u64::from(f.unwind_info), UNWIND_INFO_HEADER_SIZE, what)
        .map_err(|e| e.in_context("unwind info"))?;
    Ok(())
}

fn malformed(detail: String) -> LoadError {
    malformed_in(WHAT, detail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testpe::{self, put32, TestPe};

    fn pdata_file(patch: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut f = TestPe::new().with_pdata().build();
        patch(&mut f);
        f
    }

    /// File offset of field `off` of entry `index`.
    fn entry(index: usize, off: usize) -> usize {
        testpe::rdata_file(testpe::PDATA) + index * field::ENTRY_SIZE + off
    }

    fn err(patch: impl FnOnce(&mut Vec<u8>)) -> String {
        Executable::parse(&pdata_file(patch))
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn reads_every_entry() {
        let file = TestPe::new().with_pdata().build();
        let exe = Executable::parse(&file).unwrap();
        assert_eq!(exe.functions, TestPe::functions());
    }

    #[test]
    fn absent_without_directory() {
        let file = TestPe::new().build();
        assert!(Executable::parse(&file).unwrap().functions.is_empty());
    }

    #[test]
    fn size_must_be_whole_entries() {
        let e = err(|f| {
            testpe::set_directory(
                f,
                dir::EXCEPTION,
                testpe::rdata_rva(testpe::PDATA),
                ENTRY_SIZE + 1,
            )
        });
        assert!(e.contains("not a multiple"), "{e}");
    }

    #[test]
    fn entry_count_is_capped() {
        let file = TestPe::new().with_pdata().build();
        let exe = Executable::parse(&file).unwrap();
        let count = TestPe::functions().len() as u32;
        assert_eq!(read(&exe, count).unwrap().len(), count as usize);
        let e = read(&exe, count - 1).unwrap_err().to_string();
        assert!(
            e.contains(&format!("more than {} functions", count - 1)),
            "{e}"
        );
    }

    #[test]
    fn empty_and_inverted_ranges_are_refused() {
        // Entry 0 ends where it begins, then before it.
        for end in [TestPe::TEXT_RVA, TestPe::TEXT_RVA - 1] {
            let e = err(|f| put32(f, entry(0, field::END), end));
            assert!(
                e.contains("entry 0") && e.contains("not before its end"),
                "{e}"
            );
        }
    }

    #[test]
    fn unsorted_entries_are_refused() {
        // Entry 0 moved past entry 1, so entry 1 starts before it.
        let e = err(|f| {
            put32(f, entry(0, field::BEGIN), TestPe::TEXT_RVA + 0x40);
            put32(f, entry(0, field::END), TestPe::TEXT_RVA + 0x50);
        });
        assert!(e.contains("entry 1") && e.contains("unsorted"), "{e}");
    }

    #[test]
    fn overlapping_entries_are_refused() {
        // Entry 0 runs one byte into entry 1.
        let next = TestPe::functions()[1].begin;
        let e = err(|f| put32(f, entry(0, field::END), next + 1));
        assert!(
            e.contains("entry 1") && e.contains("overlaps entry 0"),
            "{e}"
        );
        // Touching is fine: the end is exclusive.
        let f = pdata_file(|f| put32(f, entry(0, field::END), next));
        assert!(Executable::parse(&f).is_ok());
    }

    #[test]
    fn entries_outside_code_are_refused() {
        // Starts in .rdata; starts in .text but ends past it; starts in no section.
        let text_end = TestPe::TEXT_RVA + TestPe::MAX_CODE as u32;
        for (begin, end) in [
            (TestPe::RDATA_RVA, TestPe::RDATA_RVA + 4),
            (text_end - 4, text_end + 4),
            (TestPe::SIZE_OF_IMAGE + 0x10, TestPe::SIZE_OF_IMAGE + 0x20),
        ] {
            // The last entry, so the order checks pass.
            let last = TestPe::functions().len() - 1;
            let e = err(|f| {
                put32(f, entry(last, field::BEGIN), begin);
                put32(f, entry(last, field::END), end);
            });
            assert!(e.contains("not inside one executable section"), "{e}");
        }
        // Ending exactly at the end of .text is fine.
        let last = TestPe::functions().len() - 1;
        let f = pdata_file(|f| put32(f, entry(last, field::END), text_end));
        assert!(Executable::parse(&f).is_ok());
    }

    #[test]
    fn unwind_info_must_be_aligned_and_in_the_image() {
        let info = TestPe::functions()[0].unwind_info;
        let e = err(|f| put32(f, entry(0, field::UNWIND_INFO), info + 2));
        assert!(e.contains("not 4-byte aligned"), "{e}");
        let e = err(|f| put32(f, entry(0, field::UNWIND_INFO), TestPe::SIZE_OF_IMAGE));
        assert!(
            e.contains("unwind info") && e.contains("outside the image"),
            "{e}"
        );
        // The last header that fits.
        let f = pdata_file(|f| {
            put32(
                f,
                entry(0, field::UNWIND_INFO),
                TestPe::SIZE_OF_IMAGE - UNWIND_INFO_HEADER_SIZE as u32,
            )
        });
        assert!(Executable::parse(&f).is_ok());
    }
}
