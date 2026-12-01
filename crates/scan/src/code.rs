//! The executable sections the walk decodes, each with its file data and
//! four bitmaps: which bytes start a decoded instruction, which bytes any
//! decoded instruction covers, which bytes failed to decode, and which
//! bytes code jumps to.

use crate::bits::Bits;
use anaconda_loader::pdata::RuntimeFunction;
use anaconda_loader::{Executable, LoadError};

/// `int3`, the padding byte between functions.
pub(crate) const INT3: u8 = 0xcc;
/// Zero, the padding of a section's file data past its code.
const ZERO: u8 = 0;

/// One executable section.
pub(crate) struct CodeSection<'a> {
    /// RVA of the section's first byte.
    pub rva: u32,
    /// Bytes the section takes in memory.
    pub size: usize,
    /// The section's file data; memory past it is zero and never decoded.
    pub data: &'a [u8],
    /// Bytes that start a decoded instruction.
    pub starts: Bits,
    /// Bytes inside a decoded instruction.
    pub covered: Bits,
    /// Bytes where decoding failed, so each failure is counted once
    /// however many runs reach it.
    pub failed: Bits,
    /// Bytes where a run started or that a branch, jump table, seed or
    /// `lea` names: where control may arrive other than by falling through.
    pub targets: Bits,
}

/// Every executable section of the image, in RVA order.
pub(crate) struct CodeMap<'a> {
    pub sections: Vec<CodeSection<'a>>,
}

impl<'a> CodeMap<'a> {
    /// The executable sections of `exe`, refusing more than `cap` bytes of
    /// them in all: the four bitmaps cost half a byte per byte of code.
    pub fn new(exe: &Executable<'a>, cap: u64) -> Result<CodeMap<'a>, LoadError> {
        let executable: Vec<_> = exe.sections.iter().filter(|s| s.is_executable()).collect();
        let total: u64 = executable.iter().map(|s| u64::from(s.memory_size())).sum();
        if total > cap {
            return Err(LoadError::Unsupported {
                what: "executable sections",
                detail: format!("{total:#x} bytes of code, more than the scan's cap of {cap:#x}"),
            });
        }
        let sections = executable
            .into_iter()
            .map(|s| {
                let size = s.memory_size() as usize;
                CodeSection {
                    rva: s.virtual_address,
                    size,
                    data: exe.section_data(s),
                    starts: Bits::new(size),
                    covered: Bits::new(size),
                    failed: Bits::new(size),
                    targets: Bits::new(size),
                }
            })
            .collect();
        // The loader checked the sections are in RVA order and do not
        // overlap, so `locate` can stop at the first match.
        Ok(CodeMap { sections })
    }

    /// The section holding `rva` and the offset of `rva` in it.
    pub fn locate(&self, rva: u32) -> Option<(usize, usize)> {
        self.sections.iter().enumerate().find_map(|(i, s)| {
            let off = rva.checked_sub(s.rva)? as usize;
            (off < s.size).then_some((i, off))
        })
    }

    /// The targets (see [`CodeSection::targets`]) in `begin..end`, an RVA
    /// range inside one section.
    pub fn targets_in(&self, begin: u32, end: u32) -> Vec<u32> {
        let Some((i, off)) = self.locate(begin) else {
            return Vec::new();
        };
        let s = &self.sections[i];
        let len = (end.saturating_sub(begin) as usize).min(s.size - off);
        (0..len)
            .filter(|&k| s.targets.get(off + k))
            .map(|k| begin + k as u32)
            .collect()
    }

    /// Bytes from `rva`, at most `window`, before the next target after
    /// `rva` itself, and inside its section's file data. 0 when `rva` is
    /// outside the code.
    pub fn target_free(&self, rva: u32, window: u8) -> u8 {
        let Some((i, off)) = self.locate(rva) else {
            return 0;
        };
        let s = &self.sections[i];
        let end = (off + usize::from(window)).min(s.data.len());
        let next = (off + 1..end).find(|&o| s.targets.get(o)).unwrap_or(end);
        // At most `window` bytes, which is a u8.
        (next.saturating_sub(off)) as u8
    }

    /// Bytes of executable memory in all.
    pub fn total_bytes(&self) -> u64 {
        self.sections.iter().map(|s| s.size as u64).sum()
    }

    /// Bytes covered by a decoded instruction in all.
    pub fn covered_bytes(&self) -> u64 {
        self.sections
            .iter()
            .map(|s| s.covered.count(0..s.size))
            .sum()
    }

    /// Bytes covered by a decoded instruction in `begin..end`, an RVA range
    /// inside one section (the exception table's entries are checked to be).
    pub fn covered_in(&self, begin: u32, end: u32) -> u64 {
        let Some((i, off)) = self.locate(begin) else {
            return 0;
        };
        let len = end.saturating_sub(begin) as usize;
        self.sections[i].covered.count(off..off + len)
    }

    /// File-data bytes outside every range of `functions` (sorted, not
    /// overlapping) that no decoded instruction covers and that are neither
    /// `int3` nor zero, and the RVAs where the first `listed` runs of them
    /// start.
    pub fn unexplained(&self, functions: &[RuntimeFunction], listed: usize) -> (u64, Vec<u32>) {
        let mut count = 0u64;
        let mut runs = Vec::new();
        for s in &self.sections {
            let len = s.data.len();
            // The first function that may hold or follow the section start.
            let mut next = functions.partition_point(|f| f.end <= s.rva);
            let mut in_run = false;
            let mut off = 0;
            while off < len {
                let clear = s.covered.next_clear(off, len);
                if clear != off {
                    in_run = false;
                    off = clear;
                    continue;
                }
                // Inside the section, which is inside the image (under 2^30).
                let rva = s.rva + off as u32;
                while functions.get(next).is_some_and(|f| f.end <= rva) {
                    next += 1;
                }
                if let Some(f) = functions.get(next).filter(|f| f.begin <= rva) {
                    in_run = false;
                    off = (f.end - s.rva) as usize;
                    continue;
                }
                let padding = matches!(s.data[off], INT3 | ZERO);
                if !padding {
                    count += 1;
                    if !in_run && runs.len() < listed {
                        runs.push(rva);
                    }
                }
                in_run = !padding;
                off += 1;
            }
        }
        (count, runs)
    }
}
