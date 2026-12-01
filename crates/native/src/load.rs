//! Loading an executable into this process (map, bind, protect) and running
//! its entry point.

use crate::entry::{self, Bridge, Site};
use crate::plan::{SlotPlan, Target};
use crate::run_end::{Outcome, RunEnd, StopReason};
use crate::space::{Placement, Space};
use crate::table::HostTable;
use crate::thunk::{self, encode_trampoline, TRAMPOLINE_SIZE};
use crate::PAGE_SIZE;
use anaconda_loader::{Executable, LoadError, Protection};
use anaconda_measure::HatchTally;
use anaconda_stub::StubLog;
use std::fmt;
use std::io;
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;

/// Bytes of one import address slot: a 64-bit address.
const SLOT_SIZE: usize = 8;

/// Why an image could not be loaded or run.
#[derive(Debug)]
pub enum Error {
    /// The executable cannot be laid out or bound as it is.
    Image(LoadError),
    /// The OS refused a step.
    Os {
        /// The step.
        what: &'static str,
        /// The OS error.
        source: io::Error,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Image(e) => write!(f, "{e}"),
            Error::Os { what, source } => write!(f, "{what}: {source}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<LoadError> for Error {
    fn from(e: LoadError) -> Error {
        Error::Image(e)
    }
}

/// An `Error::Os` for the step `what`.
fn os(what: &'static str) -> impl FnOnce(io::Error) -> Error {
    move |source| Error::Os { what, source }
}

/// An executable mapped, bound and protected in this process.
pub struct Loaded {
    space: Space,
    /// The stubs' sites: their trampolines hold their addresses.
    _sites: Box<[Site]>,
    entry: u64,
}

impl fmt::Debug for Loaded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Loaded")
            .field("base", &format_args!("{:#x}", self.base()))
            .field("entry", &format_args!("{:#x}", self.entry))
            .field("stubs", &self._sites.len())
            .finish()
    }
}

impl Loaded {
    /// Where the image was placed.
    pub fn base(&self) -> u64 {
        self.space.base()
    }

    /// The address of the entry point.
    pub fn entry(&self) -> u64 {
        self.entry
    }

    /// Runs the entry point on a title thread and blocks until the run ends.
    ///
    /// shortcut: the title thread is a plain host thread with the default
    /// stack until title threads arrive (step 1, TLS and threads), which
    /// size it from the executable's stack reserve and run its TLS callbacks.
    ///
    /// # Safety
    ///
    /// The image is trusted to follow the Win64 ABI: title code runs with
    /// full access to this process.
    pub unsafe fn run(&self) -> Result<Outcome, Error> {
        let end = RunEnd::new();
        let entry = self.entry;
        std::thread::scope(|s| {
            std::thread::Builder::new()
                .name("title-main".into())
                .spawn_scoped(s, || {
                    // SAFETY: the caller's contract; `self` outlives the scope.
                    let ran = panic::catch_unwind(AssertUnwindSafe(|| unsafe {
                        entry::enter(entry, [0; 3])
                    }));
                    let outcome = match ran {
                        // The entry point's int exit code is in eax.
                        Ok(Ok(rax)) => Outcome::Exited(rax as u32),
                        Ok(Err(stop)) => stop.into(),
                        Err(_) => Outcome::Stopped(StopReason::HostPanic(
                            "the title thread panicked outside title code".into(),
                        )),
                    };
                    end.signal(outcome);
                })
                .map_err(os("starting the title thread"))?;
            Ok(end.wait())
        })
    }
}

/// Loads `exe` into this process: reserves its space (with the trampoline
/// arena right after the image), lays it out, binds every import and
/// delay-import slot to its host function or a stub trampoline, and sets
/// each range's protection.
///
/// Stubs log to `stubs` and count `Hatch::StubReturned` in `hatches`.
pub fn load(
    exe: &Executable,
    table: &HostTable,
    placement: Placement,
    stubs: Arc<StubLog>,
    hatches: Arc<HatchTally>,
) -> Result<Loaded, Error> {
    let plan = SlotPlan::new(exe, table)?;
    // Before anything is reserved, so a W+X section costs nothing.
    let regions = image_protection(exe)?;
    let image_len = exe.size_of_image as usize;
    let arena_at = whole_pages(image_len);
    let arena_len = thunk::arena_size(plan.stub_count());
    let mut space = Space::reserve(exe.image_base, arena_at + arena_len, placement)
        .map_err(os("reserving the title's address space"))?;
    let base = space.base();

    let bridge = Arc::new(Bridge { stubs, hatches });
    let sites: Box<[Site]> = plan
        .slots()
        .iter()
        .filter_map(|s| match s.target {
            Target::Stub { failure } => {
                Some(Site::new(s.name.clone(), failure, Arc::clone(&bridge)))
            }
            Target::Host(_) => None,
        })
        .collect();

    let (image, arena) = space.bytes_mut().split_at_mut(arena_at);
    exe.map_into(&mut image[..image_len], base)?;
    bind(
        &mut image[..image_len],
        arena,
        base + arena_at as u64,
        &plan,
        &sites,
    )?;

    for (range, protection) in regions {
        space
            .protect(range, protection)
            .map_err(os("protecting the image"))?;
    }
    space
        .protect(arena_at..arena_at + arena_len, Protection::ReadExecute)
        .map_err(os("protecting the trampoline arena"))?;
    space
        .flush_code()
        .map_err(os("flushing the instruction cache"))?;
    Ok(Loaded {
        entry: base + u64::from(exe.entry_rva),
        space,
        _sites: sites,
    })
}

/// Writes every slot of `plan` into `image`: a host function's address, or
/// the address of a new trampoline in `arena` (at `arena_base`) that enters
/// the stub entry with its site. `sites` holds one site per stub slot, in
/// plan order.
fn bind(
    image: &mut [u8],
    arena: &mut [u8],
    arena_base: u64,
    plan: &SlotPlan,
    sites: &[Site],
) -> Result<(), LoadError> {
    let stub_entry = entry::stub_entry_address();
    let mut sites = sites.iter().enumerate();
    for slot in plan.slots() {
        let target = match slot.target {
            Target::Host(function) => function.address(),
            Target::Stub { .. } => {
                let (index, site) = sites.next().expect("one site per stub slot");
                let at = thunk::trampoline_offset(index);
                let trampoline = encode_trampoline(site as *const Site as u64, stub_entry);
                arena[at..at + TRAMPOLINE_SIZE].copy_from_slice(&trampoline);
                arena_base + at as u64
            }
        };
        let rva = slot.slot_rva as usize;
        // The loader checked each slot lies inside a section, but the
        // executable's fields are public: check again rather than panic.
        let dst = image
            .get_mut(rva..rva + SLOT_SIZE)
            .ok_or_else(|| LoadError::Malformed {
                what: "import slots",
                detail: format!("{}'s slot {rva:#x} is outside the image", slot.name),
            })?;
        dst.copy_from_slice(&target.to_le_bytes());
    }
    Ok(())
}

/// The protection of every range of the image, in the order to apply it:
/// the whole image no-access (gaps between sections stay so), then the
/// headers read-only, then each section from its flags. Sections must start
/// on a page, or their protection would spill onto a neighbour.
pub fn image_protection(exe: &Executable) -> Result<Vec<(Range<usize>, Protection)>, LoadError> {
    let mut regions = vec![
        (
            0..whole_pages(exe.size_of_image as usize),
            Protection::NoAccess,
        ),
        (
            0..whole_pages(exe.size_of_headers as usize),
            Protection::ReadOnly,
        ),
    ];
    for s in &exe.sections {
        let protection = s.protection()?;
        let start = s.virtual_address as usize;
        if start % PAGE_SIZE != 0 {
            return Err(LoadError::Unsupported {
                what: "section table",
                detail: format!(
                    "{} starts at {start:#x}, not on a {PAGE_SIZE:#x}-byte page",
                    s.name
                ),
            });
        }
        regions.push((
            start..start + whole_pages(s.memory_size() as usize),
            protection,
        ));
    }
    Ok(regions)
}

/// `len` rounded up to whole pages. Images are capped at 1 GiB, so this
/// cannot overflow.
fn whole_pages(len: usize) -> usize {
    len.next_multiple_of(PAGE_SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_loader::pe::scn;
    use anaconda_loader::testpe::{TestPe, DATA_SECTION};

    const PAGE: usize = PAGE_SIZE;

    #[test]
    fn image_protection_covers_headers_and_sections_in_order() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let rva = |r: u32| r as usize;
        assert_eq!(
            image_protection(&exe).unwrap(),
            [
                (0..TestPe::SIZE_OF_IMAGE as usize, Protection::NoAccess),
                (0..PAGE, Protection::ReadOnly),
                (
                    rva(TestPe::TEXT_RVA)..rva(TestPe::TEXT_RVA) + PAGE,
                    Protection::ReadExecute
                ),
                (
                    rva(TestPe::RDATA_RVA)..rva(TestPe::RDATA_RVA) + PAGE,
                    Protection::ReadOnly
                ),
                (
                    rva(TestPe::DATA_RVA)..rva(TestPe::DATA_RVA) + PAGE,
                    Protection::ReadWrite
                ),
                (
                    rva(TestPe::RELOC_RVA)..rva(TestPe::RELOC_RVA) + PAGE,
                    Protection::ReadOnly
                ),
            ]
        );
    }

    #[test]
    fn image_protection_refuses_wx_and_unaligned_sections() {
        let file = TestPe::new().build();
        let mut exe = Executable::parse(&file).unwrap();
        exe.sections[DATA_SECTION].characteristics |= scn::MEM_EXECUTE;
        assert!(image_protection(&exe)
            .unwrap_err()
            .to_string()
            .contains("W+X"));

        let mut exe = Executable::parse(&file).unwrap();
        exe.sections[DATA_SECTION].virtual_address += 0x200;
        let e = image_protection(&exe).unwrap_err();
        assert!(e.to_string().contains("not on a"), "{e}");
    }

    #[test]
    fn a_slot_outside_the_image_is_refused_not_written() {
        let file = TestPe::new().with_imports().build();
        let mut exe = Executable::parse(&file).unwrap();
        // The loader checked every slot, but these fields are public.
        const LAST_WORD: u32 = 4;
        exe.imports[0].functions[0].slot_rva = exe.size_of_image - LAST_WORD;
        let e = load(
            &exe,
            &HostTable::new(),
            Placement::Moved,
            Arc::new(StubLog::new(anaconda_stub::Policy::Log)),
            Arc::new(HatchTally::new()),
        )
        .unwrap_err();
        assert!(
            matches!(e, Error::Image(LoadError::Malformed { .. })),
            "{e}"
        );
        assert!(e.to_string().contains("outside the image"), "{e}");
    }

    #[test]
    fn a_wx_section_is_refused_before_anything_is_reserved() {
        let file = TestPe::new().build();
        let mut exe = Executable::parse(&file).unwrap();
        exe.sections[DATA_SECTION].characteristics |= scn::MEM_EXECUTE;
        let e = load(
            &exe,
            &HostTable::new(),
            Placement::Moved,
            Arc::new(StubLog::new(anaconda_stub::Policy::Log)),
            Arc::new(HatchTally::new()),
        )
        .unwrap_err();
        assert!(
            matches!(e, Error::Image(LoadError::Unsupported { .. })),
            "{e}"
        );
    }
}
