//! Loading an executable into this process (map, bind, protect) and running
//! its entry point.

use crate::context::{Current, RunContext, Threads};
use crate::entry::{self, Bridge, Site};
use crate::fault::Faults;
use crate::patch::{self, Applied, PatchError, Patching};
use crate::plan::{PlannedSlot, SlotPlan, Target};
use crate::run_end::{Outcome, RunEnd, Stop, StopReason};
use crate::seh;
use crate::space::{Placement, Space};
use crate::table::HostTable;
use crate::thunk::{self, encode_trampoline, TRAMPOLINE_SIZE};
use crate::tls::{self, RunSlot, ThreadTls};
use crate::PAGE_SIZE;
use anaconda_loader::tls::Tls;
use anaconda_loader::{Executable, LoadError, Protection};
use anaconda_measure::HatchTally;
use anaconda_memory::GpuMemory;
use anaconda_scan::plan::{SlotOutOfRange, TlsSlot};
use anaconda_stub::{Policy, StubLog};
use std::fmt;
use std::io;
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::sync::Arc;

/// The least stack a title thread reserves: the Windows linker default.
/// Host stub and panic code runs on it too, and more than the title asks
/// for is not an approximation.
const MIN_TITLE_STACK: usize = 1 << 20;

/// Bytes of one import address slot: a 64-bit address.
const SLOT_SIZE: usize = 8;

/// Why an image could not be loaded or run.
#[derive(Debug)]
pub enum Error {
    /// The executable cannot be laid out or bound as it is.
    Image(LoadError),
    /// The patch plan cannot be applied to it.
    Patch(PatchError),
    /// The OS gave the run a TLS slot the rewrite cannot name.
    TlsSlot(SlotOutOfRange),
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
            Error::Patch(e) => write!(f, "{e}"),
            Error::TlsSlot(e) => write!(f, "{e}"),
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

impl From<PatchError> for Error {
    fn from(e: PatchError) -> Error {
        Error::Patch(e)
    }
}

/// An `Error::Os` for the step `what`.
fn os(what: &'static str) -> impl FnOnce(io::Error) -> Error {
    move |source| Error::Os { what, source }
}

/// Bytes of the arena after the image, by use. Each part is whole pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaSize {
    /// Stub trampolines.
    pub trampolines: usize,
    /// The patch island.
    pub island: usize,
}

/// An executable mapped, bound, patched and protected in this process.
///
/// Fields drop in order: the patch-site handler is removed before its
/// state and code are freed.
///
/// shortcut: removing a vectored handler does not wait for a call of it
/// already running on another thread, which could then read freed state;
/// safe while images are not dropped as other threads raise exceptions
/// (one image per run). `RtlDeleteFunctionTable` likewise does not wait
/// for an unwind already walking the table. Revisit before any image is
/// unloaded while other threads of the run still execute.
pub struct Loaded {
    #[cfg(windows)]
    _handler: crate::fault::veh::Registration,
    /// The title's exception table, known to the system.
    #[cfg(windows)]
    _functions: Option<seh::os::Registration>,
    /// The patch-site handler's state: its trampoline holds the address.
    _faults: Box<Faults>,
    /// The run's TLS slot, when the plan rewrites TLS sites; freed after
    /// the handler is removed.
    slot: Option<RunSlot>,
    tls: Option<Tls>,
    /// Where the TLS callbacks count their hatch.
    hatches: Arc<HatchTally>,
    /// Where the title's GPU-visible commits go; none until set.
    gpu: Option<Arc<dyn GpuMemory>>,
    /// Where the title's package drive is served from; none until set.
    game_dir: Option<Arc<Path>>,
    /// Bytes of stack each title thread reserves.
    stack: usize,
    space: Space,
    /// The stubs' sites: their trampolines hold their addresses.
    _sites: Box<[Site]>,
    entry: u64,
    /// Whether the image is away from its preferred base.
    moved: bool,
    applied: Applied,
    arena: ArenaSize,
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
    /// Sends the title's GPU-visible commits to `gpu` in the runs to come.
    pub fn set_gpu(&mut self, gpu: Arc<dyn GpuMemory>) {
        self.gpu = Some(gpu);
    }

    /// Serves the title's package drive from `dir` in the runs to come.
    pub fn set_game_dir(&mut self, dir: &Path) {
        self.game_dir = Some(Arc::from(dir));
    }

    /// Where the image was placed.
    pub fn base(&self) -> u64 {
        self.space.base()
    }

    /// The address of the entry point.
    pub fn entry(&self) -> u64 {
        self.entry
    }

    /// The run's TLS slot, when the plan rewrites TLS sites.
    pub fn tls_slot(&self) -> Option<TlsSlot> {
        self.slot.as_ref().map(RunSlot::slot)
    }

    /// What the patch plan changed.
    pub fn applied(&self) -> &Applied {
        &self.applied
    }

    /// The arena's size, by use.
    pub fn arena(&self) -> ArenaSize {
        self.arena
    }

    /// The line the host prints at start: where the image is, how many
    /// patches the plan applied by kind, and the arena's size.
    pub fn banner(&self) -> String {
        let c = &self.applied.counts;
        format!(
            "[native] image at {:#x} ({}); {} patches (TLS {}, in place {}, island {}, trap {}; sweep-only {}); arena {:#x} bytes (trampolines {:#x}, island {:#x})\n",
            self.base(),
            if self.moved { "moved" } else { "preferred base" },
            c.tls + c.in_place + c.island + c.trap,
            c.tls,
            c.in_place,
            c.island,
            c.trap,
            c.sweep_only,
            self.arena.trampolines + self.arena.island,
            self.arena.trampolines,
            self.arena.island,
        )
    }

    /// Runs the entry point on a title thread and blocks until the run ends.
    ///
    /// The thread reserves the executable's stack, gets its TLS block in
    /// the run's slot, and runs the TLS callbacks with `DLL_PROCESS_ATTACH`
    /// before the entry point and `DLL_PROCESS_DETACH` after it returns. A
    /// stop skips what is left, as a process ending at once would.
    ///
    /// # Safety
    ///
    /// The image is trusted to follow the Win64 ABI: title code runs with
    /// full access to this process.
    pub unsafe fn run(&self) -> Result<Outcome, Error> {
        let end = Arc::new(RunEnd::new());
        let (entry, base) = (self.entry, self.base());
        let (tls, slot) = (self.tls.as_ref(), self.tls_slot());
        let hatches = &*self.hatches;
        let shared_hatches = Arc::clone(&self.hatches);
        let gpu = self.gpu.clone();
        let game_dir = self.game_dir.clone();
        let threads = Arc::new(Threads {
            tls: self.tls.clone(),
            slot,
            stack: self.stack,
            end: Arc::clone(&end),
        });
        std::thread::scope(|s| {
            std::thread::Builder::new()
                .name("title-main".into())
                .stack_size(self.stack)
                .spawn_scoped(s, || {
                    // SAFETY: the caller's contract; `self` outlives the scope.
                    let context = RunContext {
                        base,
                        hatches: shared_hatches,
                        threads: Some(threads),
                        gpu,
                        game_dir,
                    };
                    let _current = Current::set(&context);
                    let ran = panic::catch_unwind(AssertUnwindSafe(|| unsafe {
                        let _thread = slot.map(|s| ThreadTls::install(base, tls, s));
                        if let Some(t) = tls {
                            tls::run_callbacks(base, t, tls::DLL_PROCESS_ATTACH, hatches)?;
                        }
                        let rax = entry::enter(entry, [0; 3])?;
                        if let Some(t) = tls {
                            tls::run_callbacks(base, t, tls::DLL_PROCESS_DETACH, hatches)?;
                        }
                        Ok::<u64, Stop>(rax)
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

/// Loads `exe` into this process: reserves its space (with the arena of
/// stub trampolines and the patch island right after the image), lays it
/// out, binds every import and delay-import slot to its host function or a
/// stub trampoline, applies `patching`'s plan, and sets each range's
/// protection.
///
/// Stubs log to `stubs` and count `Hatch::StubReturned` in `hatches`;
/// each sweep-only patch applied counts `Hatch::SweepOnlyPatch` there,
/// and a TLS callback that changes its list `Hatch::TlsCallbackListChanged`.
pub fn load(
    exe: &Executable,
    table: &HostTable,
    placement: Placement,
    patching: &Patching,
    stubs: Arc<StubLog>,
    hatches: Arc<HatchTally>,
) -> Result<Loaded, Error> {
    let plan = SlotPlan::new(exe, table)?;
    // Before anything is reserved, so a W+X section or a plan for another
    // file costs nothing.
    let regions = image_protection(exe)?;
    let functions = seh::function_table(exe)?;
    patch::check(exe, patching)?;
    let slot = (patching.plan.counts().tls > 0)
        .then(RunSlot::alloc)
        .transpose()?;
    let image_len = exe.size_of_image as usize;
    let arena_at = whole_pages(image_len);
    let arena = ArenaSize {
        // One per slot, then the patch-site handler's trampoline.
        trampolines: thunk::arena_size(plan.slots().len() + 1),
        island: patching.plan.island_size(),
    };
    let arena_len = arena.trampolines + arena.island;
    let mut space = Space::reserve(exe.image_base, arena_at + arena_len, placement)
        .map_err(os("reserving the title's address space"))?;
    let base = space.base();

    let bridge = Arc::new(Bridge {
        stubs,
        hatches: Arc::clone(&hatches),
    });
    let sites: Box<[Site]> = plan
        .slots()
        .iter()
        .filter_map(|s| match s.target {
            Target::Stub { failure } => {
                Some(Site::new(s.name.clone(), failure, Arc::clone(&bridge)))
            }
            Target::Host(_) | Target::Data(_) => None,
        })
        .collect();

    let (image, rest) = space.bytes_mut().split_at_mut(arena_at);
    let (trampolines, island) = rest.split_at_mut(arena.trampolines);
    let image = &mut image[..image_len];
    exe.map_into(image, base)?;
    if let Some(t) = &exe.tls {
        tls::write_index(image, t)?;
    }
    bind(image, trampolines, base + arena_at as u64, &plan, &sites)?;
    let island_base = base + (arena_at + arena.trampolines) as u64;
    let applied = patch::apply(
        image,
        base,
        island,
        island_base,
        patching,
        slot.as_ref().map(RunSlot::slot),
        &bridge.hatches,
    )?;
    let faults = Box::new(Faults::new(
        patching.plan,
        base..base + image_len as u64,
        island_base,
        (bridge.stubs.policy() == Policy::Log).then(|| Arc::clone(&hatches)),
    ));
    // Off Windows the slot stays empty: nothing is registered there.
    #[cfg(windows)]
    let handler_at = thunk::trampoline_offset(plan.slots().len());
    #[cfg(windows)]
    trampolines[handler_at..handler_at + TRAMPOLINE_SIZE].copy_from_slice(
        &thunk::encode_handler_trampoline(
            &*faults as *const Faults as u64,
            crate::fault::veh::fault_hit as *const () as u64,
        ),
    );
    #[cfg(windows)]
    let handler_va = base + (arena_at + handler_at) as u64;

    for (range, protection) in regions {
        space
            .protect(range, protection)
            .map_err(os("protecting the image"))?;
    }
    space
        .protect(arena_at..arena_at + arena_len, Protection::ReadExecute)
        .map_err(os("protecting the trampoline arena and patch island"))?;
    space
        .flush_code()
        .map_err(os("flushing the instruction cache"))?;
    // SAFETY: the table lies in the mapped image, which the Loaded keeps
    // until the registration drops.
    #[cfg(windows)]
    let functions = functions
        .map(|t| unsafe { seh::os::Registration::register(base, t) })
        .transpose()
        .map_err(os("registering the title's exception table"))?;
    #[cfg(not(windows))]
    let _ = functions;
    // SAFETY: the trampoline was written above and is now executable; the
    // Loaded keeps `faults` and the space until the registration drops.
    #[cfg(windows)]
    let handler = unsafe { crate::fault::veh::Registration::register(handler_va) }
        .map_err(os("registering the patch-site handler"))?;
    Ok(Loaded {
        #[cfg(windows)]
        _handler: handler,
        #[cfg(windows)]
        _functions: functions,
        _faults: faults,
        slot,
        tls: exe.tls.clone(),
        hatches,
        gpu: None,
        game_dir: None,
        stack: usize::try_from(exe.stack_reserve)
            .unwrap_or(usize::MAX)
            .max(MIN_TITLE_STACK),
        entry: base + u64::from(exe.entry_rva),
        moved: base != exe.image_base,
        space,
        _sites: sites,
        applied,
        arena,
    })
}

/// Writes every slot of `plan` into `image`: the address of a new
/// trampoline in `arena` (at `arena_base`), one per slot in plan order,
/// that enters the host call with its host function or the stub entry with
/// its site; a data slot holds its host object's address instead. `sites`
/// holds one site per stub slot, in plan order.
fn bind(
    image: &mut [u8],
    arena: &mut [u8],
    arena_base: u64,
    plan: &SlotPlan,
    sites: &[Site],
) -> Result<(), LoadError> {
    let mut sites = sites.iter();
    for (index, slot) in plan.slots().iter().enumerate() {
        let trampoline = match slot.target {
            Target::Host(function) => {
                encode_trampoline(function.address(), entry::host_call_address())
            }
            Target::Stub { .. } => {
                let site = sites.next().expect("one site per stub slot");
                encode_trampoline(site as *const Site as u64, entry::stub_entry_address())
            }
            // The slot's trampoline space stays unused.
            Target::Data(address) => {
                write_slot(image, slot, address)?;
                continue;
            }
        };
        let at = thunk::trampoline_offset(index);
        arena[at..at + TRAMPOLINE_SIZE].copy_from_slice(&trampoline);
        write_slot(image, slot, arena_base + at as u64)?;
    }
    Ok(())
}

/// Writes `value` into `slot`'s 8 bytes in `image`.
fn write_slot(image: &mut [u8], slot: &PlannedSlot, value: u64) -> Result<(), LoadError> {
    let rva = slot.slot_rva as usize;
    // The loader checked each slot lies inside a section, but the
    // executable's fields are public: check again rather than panic.
    let dst = image
        .get_mut(rva..rva + SLOT_SIZE)
        .ok_or_else(|| LoadError::Malformed {
            what: "import slots",
            detail: format!("{}'s slot {rva:#x} is outside the image", slot.name),
        })?;
    dst.copy_from_slice(&value.to_le_bytes());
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
    use anaconda_scan::isa::HostIsa;
    use anaconda_scan::plan::{self, PatchPlan};
    use anaconda_scan::{scan, Caps};

    const PAGE: usize = PAGE_SIZE;

    /// The plan for `exe` on a host with no extensions.
    fn plan_for(exe: &Executable) -> PatchPlan {
        let scanned = scan(exe, &Caps::default()).unwrap();
        plan::build(exe, &scanned, &HostIsa::default()).unwrap()
    }

    fn load_unpatched(exe: &Executable) -> Result<Loaded, Error> {
        let plan = plan_for(exe);
        let host = HostIsa::default();
        let patching = Patching {
            plan: &plan,
            host: &host,
        };
        load(
            exe,
            &HostTable::new(),
            Placement::Moved,
            &patching,
            Arc::new(StubLog::new(anaconda_stub::Policy::Log)),
            Arc::new(HatchTally::new()),
        )
    }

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
        let e = load_unpatched(&exe).unwrap_err();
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
        let e = load_unpatched(&exe).unwrap_err();
        assert!(
            matches!(e, Error::Image(LoadError::Unsupported { .. })),
            "{e}"
        );
    }

    #[test]
    fn a_plan_for_another_file_is_refused_before_anything_is_reserved() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let mut plan = plan_for(&exe);
        plan.exe_sha256 = "ab".repeat(32);
        let host = HostIsa::default();
        let patching = Patching {
            plan: &plan,
            host: &host,
        };
        let e = load(
            &exe,
            &HostTable::new(),
            Placement::Moved,
            &patching,
            Arc::new(StubLog::new(anaconda_stub::Policy::Log)),
            Arc::new(HatchTally::new()),
        )
        .unwrap_err();
        assert!(matches!(e, Error::Patch(PatchError::Plan(_))), "{e}");
        assert!(e.to_string().contains("is for executable abab"), "{e}");
    }

    #[test]
    fn the_banner_names_the_placement_patches_and_arena() {
        let file = TestPe::new().with_imports().build();
        let exe = Executable::parse(&file).unwrap();
        let loaded = load_unpatched(&exe).unwrap();
        let banner = loaded.banner();
        assert!(
            banner.contains("(moved); 0 patches (TLS 0, in place 0, island 0, trap 0; sweep-only 0); arena 0x1000 bytes (trampolines 0x1000, island 0x0)"),
            "{banner}"
        );
    }
}
