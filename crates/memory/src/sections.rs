//! What a run does with each 2 MiB section of GPU-visible memory
//! (docs/design.md §2.1, §2.5; step 67.1): the measurement the GPU-first
//! homes are chosen from. Each section keeps which kinds of access the
//! host has seen on it; the sections are counted by class as the bits
//! change, so the `[measure] sections` line reads a few totals and walks
//! nothing.
//!
//! Only accesses the host already handles are counted, at the sites that
//! handle them: the replayer's draw, index and dispatch regions, the
//! title's value writes the GPU makes, the title's `Map` and `Unmap`, and
//! its GPU-visible commits. A title's plain loads and stores reach memory
//! without the host, so a section the title writes only that way shows no
//! CPU write; measuring those needs page protection on sampled frames, a
//! measuring run of its own that this does not build.
//!
//! The counts are process-wide atomics, as the title's calls that feed them
//! carry no host state (coding rule 16); nothing here locks or allocates.

use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Bytes in a section: the grain GPU-first homes are chosen in.
pub const SECTION_BYTES: u64 = 2 << 20;
/// Sections the run's table holds: 128 GiB of GPU-visible memory. An
/// access to a section past them is counted as untracked.
const RUN_SECTIONS: usize = 1 << 16;
/// Slots tried for a section before it is counted as untracked, so a
/// nearly full table never costs more than this at an access site.
const PROBES: usize = 64;
/// A free slot's key; a used one holds the section's number plus one.
const FREE: u64 = 0;
/// Spreads section numbers over the table (Fibonacci hashing).
const SPREAD: u64 = 0x9E37_79B9_7F4A_7C15;

/// A kind of access to a section, one bit of what it has seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Access {
    /// The GPU read it: a draw's memory or second region (the section its
    /// address is in, as how far the draw reads is not known), or an index
    /// buffer (all of it).
    GpuRead = 1,
    /// The GPU wrote it: a dispatch's writable region (the section its
    /// address is in), or a value write.
    GpuWrite = 2,
    /// The CPU wrote it, as an `Unmap` with written bytes said.
    CpuWrite = 4,
    /// The CPU mapped it to read after the GPU had written it.
    CpuReadOfGpuWritten = 8,
}

/// Every [`Access`], in the line's order.
const ACCESSES: [Access; 4] = [
    Access::GpuRead,
    Access::GpuWrite,
    Access::CpuWrite,
    Access::CpuReadOfGpuWritten,
];

/// What a section's accesses make it, by the homes of the GPU-first plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// No access seen: committed, or mapped, and nothing more.
    NotUsed,
    /// Only the GPU read it.
    GpuReadOnly,
    /// The CPU wrote it and the GPU did not: a card copy written through
    /// BAR or a twin.
    CpuWritten,
    /// The GPU wrote it and the CPU read it after: a RAM home with a
    /// tracked readback.
    GpuWrittenCpuRead,
    /// The GPU wrote it and the CPU never read it: card memory only.
    GpuWrittenOnly,
    /// Both wrote it and the CPU read none of the GPU's writes.
    BothWritten,
}

/// Every [`Class`], in the line's order.
const CLASSES: [Class; 6] = [
    Class::NotUsed,
    Class::GpuReadOnly,
    Class::CpuWritten,
    Class::GpuWrittenCpuRead,
    Class::GpuWrittenOnly,
    Class::BothWritten,
];

impl Class {
    /// The class of a section that has seen the [`Access`] bits `seen`.
    pub fn of(seen: u8) -> Class {
        let has = |access: Access| seen & access as u8 != 0;
        match (
            has(Access::GpuWrite),
            has(Access::CpuWrite),
            has(Access::CpuReadOfGpuWritten),
        ) {
            (true, _, true) => Class::GpuWrittenCpuRead,
            (true, true, false) => Class::BothWritten,
            (true, false, false) => Class::GpuWrittenOnly,
            (false, true, _) => Class::CpuWritten,
            (false, false, _) if has(Access::GpuRead) => Class::GpuReadOnly,
            (false, false, _) => Class::NotUsed,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Class::NotUsed => "not used",
            Class::GpuReadOnly => "GPU-read only",
            Class::CpuWritten => "CPU-written",
            Class::GpuWrittenCpuRead => "GPU-written CPU-read",
            Class::GpuWrittenOnly => "GPU-written only",
            Class::BothWritten => "both written",
        }
    }

    fn index(self) -> usize {
        CLASSES.iter().position(|&c| c == self).expect("listed")
    }
}

impl Access {
    fn index(self) -> usize {
        ACCESSES.iter().position(|&a| a == self).expect("listed")
    }

    fn name(self) -> &'static str {
        match self {
            Access::GpuRead => "GPU reads",
            Access::GpuWrite => "GPU writes",
            Access::CpuWrite => "CPU writes",
            Access::CpuReadOfGpuWritten => "CPU reads of GPU-written",
        }
    }
}

/// Who chose the address of a GPU-visible commit: the host can give card
/// memory only where it chooses (the plan's §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placed {
    /// The title passed no address.
    ByHost,
    /// The title passed one.
    ByTitle,
}

/// Committed resources' dimensions as their description gives them, the
/// D3D12 numbers (1 buffer to 4 3D texture); anything else is `other`.
const DIMENSIONS: [&str; 5] = ["other", "buffers", "1D", "2D", "3D"];

/// The sections of one run, `N` slots of them.
pub struct Sections<const N: usize> {
    /// Each slot's section number plus one, or [`FREE`].
    keys: [AtomicU64; N],
    /// Each slot's [`Access`] bits.
    seen: [AtomicU8; N],
    /// Sections by [`Class`].
    classes: [AtomicU64; CLASSES.len()],
    /// Accesses by [`Access`], every one, not only a section's first.
    accesses: [AtomicU64; ACCESSES.len()],
    /// Accesses to sections the table had no slot for.
    untracked: AtomicU64,
    /// GPU-visible commits and their bytes, by [`Placed`].
    commits: [(AtomicU64, AtomicU64); 2],
    /// Committed resources mapped at least once, by [`DIMENSIONS`].
    mapped: [AtomicU64; DIMENSIONS.len()],
}

/// The run's sections.
static RUN: Sections<RUN_SECTIONS> = Sections::new();

/// The run's sections, for the access sites and the line.
pub fn run_sections() -> &'static Sections<RUN_SECTIONS> {
    &RUN
}

impl<const N: usize> Sections<N> {
    /// No section seen.
    #[allow(clippy::declare_interior_mutable_const)]
    pub const fn new() -> Sections<N> {
        const ZERO: AtomicU64 = AtomicU64::new(0);
        const NONE: AtomicU8 = AtomicU8::new(0);
        Sections {
            keys: [ZERO; N],
            seen: [NONE; N],
            classes: [ZERO; CLASSES.len()],
            accesses: [ZERO; ACCESSES.len()],
            untracked: ZERO,
            commits: [(ZERO, ZERO), (ZERO, ZERO)],
            mapped: [ZERO; DIMENSIONS.len()],
        }
    }

    /// The slot of section `section`, taken for it if new; `None` when no
    /// slot within [`PROBES`] is free.
    fn slot(&self, section: u64) -> Option<usize> {
        let key = section + 1;
        let start = (section.wrapping_mul(SPREAD) >> 32) as usize % N;
        for probe in 0..PROBES.min(N) {
            let at = (start + probe) % N;
            match self.keys[at].compare_exchange(FREE, key, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    self.classes[Class::NotUsed.index()].fetch_add(1, Ordering::Relaxed);
                    return Some(at);
                }
                Err(held) if held == key => return Some(at),
                Err(_) => {}
            }
        }
        None
    }

    /// The sections of `len` bytes at `address`, at least the one
    /// `address` is in.
    fn each(address: u64, len: u64) -> std::ops::RangeInclusive<u64> {
        let first = address / SECTION_BYTES;
        let last = address.saturating_add(len.max(1) - 1) / SECTION_BYTES;
        first..=last
    }

    /// Notes that the `len` bytes at `address` saw `access` (one section
    /// for a `len` of 0).
    pub fn access(&self, address: u64, len: u64, access: Access) {
        self.accesses[access.index()].fetch_add(1, Ordering::Relaxed);
        for section in Self::each(address, len) {
            self.mark(section, access as u8);
        }
    }

    /// Sets `bit` on `section`, moving it to its new class the first time.
    fn mark(&self, section: u64, bit: u8) {
        let Some(at) = self.slot(section) else {
            self.untracked.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let old = self.seen[at].fetch_or(bit, Ordering::Relaxed);
        let (was, now) = (Class::of(old), Class::of(old | bit));
        if was != now {
            self.classes[was.index()].fetch_sub(1, Ordering::Relaxed);
            self.classes[now.index()].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Whether the GPU has written the section `address` is in.
    pub fn gpu_written(&self, address: u64) -> bool {
        let section = address / SECTION_BYTES;
        let start = (section.wrapping_mul(SPREAD) >> 32) as usize % N;
        (0..PROBES.min(N))
            .map(|probe| (start + probe) % N)
            .take_while(|&at| self.keys[at].load(Ordering::Relaxed) != FREE)
            .find(|&at| self.keys[at].load(Ordering::Relaxed) == section + 1)
            .is_some_and(|at| self.seen[at].load(Ordering::Relaxed) & Access::GpuWrite as u8 != 0)
    }

    /// Notes a CPU map of `address` to read: counted only when the GPU
    /// wrote the section first.
    pub fn cpu_read(&self, address: u64) {
        if self.gpu_written(address) {
            self.access(address, 0, Access::CpuReadOfGpuWritten);
        }
    }

    /// Notes a GPU-visible commit of `len` bytes at `address`, placed as
    /// `placed`: its sections enter the table as not used.
    pub fn committed(&self, address: u64, len: u64, placed: Placed) {
        let (count, bytes) = &self.commits[placed as usize];
        count.fetch_add(1, Ordering::Relaxed);
        bytes.fetch_add(len, Ordering::Relaxed);
        for section in Self::each(address, len) {
            if self.slot(section).is_none() {
                self.untracked.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Notes the first map of a committed resource of D3D12 dimension
    /// `dimension`.
    pub fn first_map(&self, dimension: u32) {
        let at = usize::try_from(dimension)
            .ok()
            .filter(|&d| d < DIMENSIONS.len())
            .unwrap_or(0);
        self.mapped[at].fetch_add(1, Ordering::Relaxed);
    }

    /// The `[measure] sections` line at `frame` (`None` at the end).
    pub fn line(&self, frame: Option<u64>) -> SectionsLine {
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        SectionsLine {
            frame,
            classes: self.classes.each_ref().map(load),
            accesses: self.accesses.each_ref().map(load),
            untracked: load(&self.untracked),
            commits: self.commits.each_ref().map(|(n, b)| (load(n), load(b))),
            mapped: self.mapped.each_ref().map(load),
        }
    }
}

impl<const N: usize> Default for Sections<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// One `[measure] sections` line: the sections by class, the accesses by
/// kind, the commits by who placed them and the committed resources ever
/// mapped by dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionsLine {
    /// The frame it was taken at; `None` for the line at the end of a run.
    pub frame: Option<u64>,
    classes: [u64; CLASSES.len()],
    accesses: [u64; ACCESSES.len()],
    untracked: u64,
    commits: [(u64, u64); 2],
    mapped: [u64; DIMENSIONS.len()],
}

impl SectionsLine {
    /// The sections of `class`.
    pub fn class(&self, class: Class) -> u64 {
        self.classes[class.index()]
    }

    /// The accesses of `access`.
    pub fn accesses(&self, access: Access) -> u64 {
        self.accesses[access.index()]
    }
}

impl fmt::Display for SectionsLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[measure] sections: ")?;
        match self.frame {
            Some(frame) => write!(f, "frame {frame}")?,
            None => write!(f, "end")?,
        }
        let total: u64 = self.classes.iter().sum();
        write!(f, ", {total} sections of {} MiB", SECTION_BYTES >> 20)?;
        for (class, n) in CLASSES.iter().zip(self.classes) {
            write!(f, ", {} {n}", class.name())?;
        }
        for (access, n) in ACCESSES.iter().zip(self.accesses) {
            write!(f, ", {} {n}", access.name())?;
        }
        write!(f, ", untracked {}", self.untracked)?;
        for (placed, (count, bytes)) in [Placed::ByHost, Placed::ByTitle].iter().zip(self.commits) {
            let who = match placed {
                Placed::ByHost => "host-placed",
                Placed::ByTitle => "title-placed",
            };
            write!(f, ", {who} commits {count} of {bytes:#x} bytes")?;
        }
        write!(f, ", committed resources mapped")?;
        for (name, n) in DIMENSIONS.iter().zip(self.mapped) {
            write!(f, " {name} {n}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn classes_follow_the_bits_seen() {
        let gr = Access::GpuRead as u8;
        let gw = Access::GpuWrite as u8;
        let cw = Access::CpuWrite as u8;
        let cr = Access::CpuReadOfGpuWritten as u8;
        assert_eq!(Class::of(0), Class::NotUsed);
        assert_eq!(Class::of(gr), Class::GpuReadOnly);
        assert_eq!(Class::of(gr | cw), Class::CpuWritten);
        assert_eq!(Class::of(gw | gr), Class::GpuWrittenOnly);
        assert_eq!(Class::of(gw | cr), Class::GpuWrittenCpuRead);
        assert_eq!(Class::of(gw | cw | cr), Class::GpuWrittenCpuRead);
        assert_eq!(Class::of(gw | cw), Class::BothWritten);
    }

    #[test]
    fn a_section_moves_class_once_per_new_kind_of_access() {
        let sections = Sections::<64>::new();
        sections.committed(0, 2 * SECTION_BYTES, Placed::ByTitle);
        let line = sections.line(None);
        assert_eq!(line.class(Class::NotUsed), 2);
        sections.access(MIB, 0, Access::GpuRead);
        sections.access(MIB, 4, Access::GpuRead);
        sections.access(SECTION_BYTES + MIB, 0, Access::CpuWrite);
        let line = sections.line(Some(1));
        assert_eq!(line.class(Class::NotUsed), 0);
        assert_eq!(line.class(Class::GpuReadOnly), 1);
        assert_eq!(line.class(Class::CpuWritten), 1);
        assert_eq!(line.accesses(Access::GpuRead), 2);
        sections.access(MIB, 0, Access::GpuWrite);
        let line = sections.line(Some(2));
        assert_eq!(line.class(Class::GpuReadOnly), 0);
        assert_eq!(line.class(Class::GpuWrittenOnly), 1);
    }

    #[test]
    fn a_cpu_read_counts_only_after_a_gpu_write() {
        let sections = Sections::<64>::new();
        sections.cpu_read(MIB);
        assert_eq!(sections.line(None).accesses(Access::CpuReadOfGpuWritten), 0);
        sections.access(MIB, 0, Access::GpuWrite);
        sections.cpu_read(MIB + 8);
        let line = sections.line(None);
        assert_eq!(line.accesses(Access::CpuReadOfGpuWritten), 1);
        assert_eq!(line.class(Class::GpuWrittenCpuRead), 1);
        // Another section the GPU never wrote stays unread.
        sections.cpu_read(5 * SECTION_BYTES);
        assert_eq!(sections.line(None).accesses(Access::CpuReadOfGpuWritten), 1);
    }

    #[test]
    fn an_access_spans_every_section_it_touches() {
        let sections = Sections::<64>::new();
        // The last byte of one section and the first of the next.
        sections.access(SECTION_BYTES - 1, 2, Access::GpuWrite);
        assert_eq!(sections.line(None).class(Class::GpuWrittenOnly), 2);
        // A range that ends at the top of the address space does not wrap.
        sections.access(u64::MAX, u64::MAX, Access::GpuRead);
        assert_eq!(sections.line(None).class(Class::GpuReadOnly), 1);
    }

    #[test]
    fn a_full_table_counts_the_rest_as_untracked() {
        let sections = Sections::<2>::new();
        sections.committed(0, 3 * SECTION_BYTES, Placed::ByHost);
        let line = sections.line(None);
        assert_eq!(line.class(Class::NotUsed), 2);
        assert_eq!(line.untracked, 1);
        sections.access(7 * SECTION_BYTES, 0, Access::GpuRead);
        assert_eq!(sections.line(None).untracked, 2);
        // Tracked sections still move.
        sections.access(0, 0, Access::GpuRead);
        assert_eq!(sections.line(None).class(Class::GpuReadOnly), 1);
    }

    #[test]
    fn the_line_names_classes_accesses_commits_and_maps() {
        let sections = Sections::<64>::new();
        sections.committed(0, 0x1000, Placed::ByHost);
        sections.committed(SECTION_BYTES, 0x2000, Placed::ByTitle);
        sections.access(0, 0, Access::GpuRead);
        sections.first_map(1);
        sections.first_map(3);
        sections.first_map(9);
        assert_eq!(
            sections.line(Some(600)).to_string(),
            "[measure] sections: frame 600, 2 sections of 2 MiB, not used 1, GPU-read only 1, \
             CPU-written 0, GPU-written CPU-read 0, GPU-written only 0, both written 0, \
             GPU reads 1, GPU writes 0, CPU writes 0, CPU reads of GPU-written 0, untracked 0, \
             host-placed commits 1 of 0x1000 bytes, title-placed commits 1 of 0x2000 bytes, \
             committed resources mapped other 1 buffers 1 1D 0 2D 1 3D 0"
        );
    }
}
