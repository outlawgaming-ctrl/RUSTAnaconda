//! What the shader translator makes of each shader the title gives
//! pipeline creation (design.md §5 step 5): a line per shader for the run
//! log, which with `ANACONDA_SHADER_SURVEY` says which instructions the
//! translator still owes it, and a line per graphics pipeline on whether its
//! draw entries are made (docs/shader-draw-form.md §8 step 6) and, where
//! the run's GPU makes draw pipelines (`ANACONDA_DRAW_PIPELINES`), whether
//! it made one from them. Each graphics pipeline whose draw entries are
//! made is given the number of its description (docs/shader-draw-form.md
//! §9.5), shared by every pipeline described the same, and whether the host
//! carries its blend, rasteriser and depth-stencil state (§9.9 step 9).
//! The first time a shader's code is seen it also gets a line of what its
//! container says besides the code, as hex dwords (shader-resources.md
//! PR 3, Q7); with `ANACONDA_SHADER_SURVEY`, a survey line before it too:
//! what it holds behind its first stops, in counts (§10).
//! Each distinct input layout is copied at creation, logged once with a
//! number, and named by number on the draw line (docs/shader-draw-form.md
//! §9.9, vertex fetch 1); nothing is keyed on it. A fetching vertex
//! shader's line adds its inputs joined to that layout, or the refusal
//! (`anaconda_shader::input::plan`, vertex fetch 2b). The entries of a
//! code pair are made with the first layout seen with it, and lowered with
//! that plan's fetch, which goes to the GPU side with their descriptions
//! (vertex fetch 4, 7a). A pipeline whose own plan is another keeps its
//! description number and says both layouts
//! (`recorded::Pipeline::plan_changed`), so its draws are dropped
//! (design vertex-fetch.md F3). A mesh pipeline, whose stream holds the
//! primitive shader record (docs/shader-draw-form.md §12), is described
//! the same way from its mesh entry and its pixel entry
//! (`recorded::Pipeline::mesh`, §12.4 step 4). Each distinct compute
//! program is given a number when a pipeline is made of it, logged with
//! its code's address, which its binds record and replay's dispatch log
//! names (§12.4 step 7).

use crate::title_time::{timed, Work};
use anaconda_measure::Hatch;
use anaconda_memory::list as recorded;
use anaconda_memory::list::resolve::{FetchFacts, FetchInput};
use anaconda_memory::list::table::SLOTS_READ_MOST;
use anaconda_memory::list::{MeshGap, PlanChanged};
use anaconda_memory::{
    ComputeProgram, Descriptions, DrawPipeline, KeptCode, MeshPipeline, ShaderText,
};
use anaconda_native::with_run;
use anaconda_pipeline::launch::{
    combined, Launch, LaunchRefusal, SlotMask, SlotsNamed, WriteSlots,
};
use anaconda_pipeline::{
    carried, depth_unnamed, dual_source, host_topology, input_layout_bytes, parse,
    rectangle_cull_ignored, Blob, Carried, InputElement, Rasterizer, Stage, Subobject,
    APPEND_ALIGNED, INPUT_ELEMENT_BYTES, MAX_RENDER_TARGETS, MOST_SEMANTIC_BYTES,
    TOPOLOGY_RECTANGLE, TOPOLOGY_TRIANGLE,
};
use anaconda_shader::container::{
    compute_entry, compute_launch_line, compute_line, compute_rows_line, compute_writes, draw_line,
    mesh_entry, pixel_entry, report, vertex_entry, ComputeEntry, ComputeNotMade, DrawEntry,
    InputLayout, StepLimits, VertexInputs,
};
use anaconda_shader::input::{
    format_shape, highest_component, plan, Fetch, InputRecord, InputRefusal,
};
use anaconda_shader::{rectangle, triangle, ColourFormat, DrawError, GeometryStop};
use sha2::{Digest, Sha256};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Where the console's compute pipeline description keeps its shader's
/// address, after the root signature's; the length follows.
const COMPUTE_CODE_AT: usize = 8;

/// The most title memory copied for one stream or shader; a longer one is
/// a length misread, and is not read.
const MOST_COPIED: usize = 64 << 20;

/// The bytes of a page of title memory: the unit in which it is readable
/// or not.
pub(crate) const PAGE_BYTES: u64 = 0x1000;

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

/// Whether all `len` bytes at `address` are committed title memory that is
/// writable as it stands: not code, not read-only data, not a guard page.
/// `WriteProcessMemory` would lift a read-only protection to write, so a
/// misread address could patch code; this check refuses it first.
#[cfg(windows)]
pub(crate) fn title_writable(address: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    const WRITABLE: u32 =
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    committed_pages_pass(address, len, |p| p & WRITABLE != 0 && p & PAGE_GUARD == 0)
}

/// Whether all `len` bytes at `address` are committed title memory the
/// CPU may read: not `PAGE_NOACCESS`, not a guard page.
#[cfg(windows)]
pub(crate) fn title_readable(address: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_NOACCESS};
    committed_pages_pass(address, len, |p| p & (PAGE_NOACCESS | PAGE_GUARD) == 0)
}

/// Whether every page of the `len` bytes at `address` is committed and its
/// protection passes `ok`: asked of the working set first
/// ([`resident_pages`]), then region by region.
#[cfg(windows)]
fn committed_pages_pass(address: u64, len: u64, ok: impl Fn(u32) -> bool) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    if let Some(passes) = resident_pages(address, end, &ok) {
        return passes;
    }
    let mut at = address;
    while at < end {
        // SAFETY: zeroes are a valid MEMORY_BASIC_INFORMATION.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of_val(&info);
        // SAFETY: a query only, into a buffer of `size` bytes.
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size) };
        if got == 0 || info.State != MEM_COMMIT || !ok(info.Protect) {
            return false;
        }
        let region_end = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64);
        if region_end <= at {
            return false;
        }
        at = region_end;
    }
    true
}

/// As on Windows, for the tests elsewhere: they name only their own
/// arrays, so any address but null is writable.
#[cfg(not(windows))]
pub(crate) fn title_writable(address: u64, _len: u64) -> bool {
    address != 0
}

/// As on Windows, for the tests elsewhere: they name only their own
/// arrays, so any address past the first page, which no system maps, is
/// readable.
#[cfg(not(windows))]
pub(crate) fn title_readable(address: u64, _len: u64) -> bool {
    address >= PAGE_BYTES
}

/// Pages of title memory found readable or not, each asked once while
/// this is kept: the tables an execute reads lie side by side in a ring,
/// so most share a page, and a check costs a system call where a copy
/// through the system costs one per read and a buffer.
#[derive(Debug, Default)]
pub(crate) struct TitlePages {
    /// What each page asked about, by page number, was found to be.
    pages: HashMap<u64, Page>,
}

/// One page of title memory as [`TitlePages`] found it.
#[derive(Clone, Copy, Debug)]
struct Page {
    readable: bool,
    /// In an upload home: the host's CPU reads there are uncached, so
    /// slow, and counted (design §2.1).
    home: bool,
}

impl TitlePages {
    /// The page numbered `page`, asked of the run's GPU and the OS once.
    fn page(&mut self, page: u64) -> Page {
        *self.pages.entry(page).or_insert_with(|| {
            let at = page * PAGE_BYTES;
            let home = with_run(|r| r.gpu().is_some_and(|g| g.homed(at))).unwrap_or(false);
            // A home is committed for its life: no query needed.
            Page {
                readable: home || title_readable(at, PAGE_BYTES),
                home,
            }
        })
    }

    /// Counts, to the run's GPU, the bytes of the `len` read at `address`
    /// that lie on home pages, all of them asked already.
    fn count_home_reads(&self, address: u64, len: u64) {
        let end = address + len;
        let bytes: u64 = (address / PAGE_BYTES..end.div_ceil(PAGE_BYTES))
            .filter(|p| self.pages.get(p).is_some_and(|p| p.home))
            .map(|p| end.min((p + 1) * PAGE_BYTES) - address.max(p * PAGE_BYTES))
            .sum();
        if bytes != 0 {
            with_run(|r| r.gpu().map(|g| g.read_home(bytes)));
        }
    }

    /// The `N` bytes of title memory at `address`, copied once out of
    /// place, when every page of them is readable; None, and nothing read,
    /// when one is not or `N` is 0. One copy: the title may write the
    /// bytes meanwhile, and a decode of them must see each byte once.
    // shortcut: a page found readable is taken as readable while this is
    // kept, and the bytes are read unordered with the title's writes; keep
    // one only for the reads of one execute, which the title does not free
    // under it.
    pub(crate) fn read<const N: usize>(&mut self, address: u64) -> Option<[u8; N]> {
        let last = address.checked_add(N.checked_sub(1)? as u64)? / PAGE_BYTES;
        for page in address / PAGE_BYTES..=last {
            if !self.page(page).readable {
                return None;
            }
        }
        self.count_home_reads(address, N as u64);
        // SAFETY: every page of the bytes is committed and readable, found
        // so while this is kept (the shortcut above); a byte array has no
        // alignment, and a volatile read is not assumed to see memory no
        // one else writes.
        Some(unsafe { std::ptr::read_volatile(address as *const [u8; N]) })
    }

    /// The longest readable prefix of the `len` bytes of title memory at
    /// `address` that is a whole number of `unit`s, copied once out of
    /// place as [`Self::read`] copies; `None` when not one unit is
    /// readable. A root table near the end of its commit is read up to the
    /// end, not lost whole because the read reaches past it
    /// (docs/shader-draw-form.md §12.4 step 41).
    pub(crate) fn read_prefix(&mut self, address: u64, len: u64, unit: u64) -> Option<Vec<u8>> {
        let end = address.checked_add(len)?;
        let mut readable_end = address;
        while readable_end < end {
            let page = readable_end / PAGE_BYTES;
            if !self.page(page).readable {
                break;
            }
            readable_end = (page + 1).saturating_mul(PAGE_BYTES).min(end);
        }
        let len = readable_end - address;
        let len = len - len % unit.max(1);
        if len == 0 {
            return None;
        }
        self.count_home_reads(address, len);
        let at = address as *const u8;
        // SAFETY: every page of the `len` bytes is committed and readable,
        // found so while this is kept (`read`'s shortcut); each byte is read
        // once, as `read` reads them.
        let bytes = (0..len as usize).map(|i| unsafe { std::ptr::read_volatile(at.add(i)) });
        Some(bytes.collect())
    }
}

/// Writes `bytes` into title memory at `address`, and says whether all of
/// them were written. The write is made through the system, so a
/// destination that is not writable costs the call its effect, not the
/// run; a destination that is not writable as it stands
/// ([`title_writable`]) is refused, never made writable.
#[cfg(windows)]
pub(crate) fn title_write(address: u64, bytes: &[u8]) -> bool {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // `WriteProcessMemory` without its region query, which costs
    // milliseconds over a title's large views (run 192: most of the
    // execute thread). It refuses a page it cannot write: it never lifts a
    // protection as `WriteProcessMemory` does.
    #[link(name = "ntdll")]
    extern "system" {
        fn NtWriteVirtualMemory(
            process: HANDLE,
            at: *mut core::ffi::c_void,
            from: *const core::ffi::c_void,
            len: usize,
            written: *mut usize,
        ) -> i32;
    }
    // shortcut: the protection can change between this query and the
    // write; hold the title's threads if a run shows a write racing one.
    // The check also keeps a guard page untouched.
    if !title_writable(address, bytes.len() as u64) {
        return false;
    }
    let mut written = 0;
    // SAFETY: a copy out of `bytes`, of its length; an unwritable
    // destination is the call's failure.
    let status = unsafe {
        NtWriteVirtualMemory(
            GetCurrentProcess(),
            address as *mut _,
            bytes.as_ptr().cast(),
            bytes.len(),
            &mut written,
        )
    };
    status >= 0 && written == bytes.len()
}

/// The most pages [`resident_pages`] asks about; a longer range is
/// queried by region. A served buffer view of the most bytes, 64 KiB, not
/// page aligned spans 17 pages (run 233: 16 sent those to the region
/// query).
pub(crate) const RESIDENT_PAGES_MAX: usize = 17;

/// Whether every page from `address` to `end` passes `ok` on its
/// protection, read from the working set: a page there is committed. None
/// when a page is not in the working set or the range is long; the caller
/// then queries by region. `VirtualQuery` sizes the region it answers for,
/// which costs milliseconds over a title's large views (run 189: most of
/// the execute thread, at a check per value write).
#[cfg(windows)]
fn resident_pages(address: u64, end: u64, ok: &impl Fn(u32) -> bool) -> Option<bool> {
    use anaconda_watch::{query_working_set, WorkingSetPage};
    let first = address / PAGE_BYTES;
    let last = end.checked_sub(1)? / PAGE_BYTES;
    let count = usize::try_from(last.checked_sub(first)? + 1).ok()?;
    if count > RESIDENT_PAGES_MAX {
        return None;
    }
    // On the stack: this runs for every view made and every title write.
    let mut all_pages = [WorkingSetPage::default(); RESIDENT_PAGES_MAX];
    let pages = &mut all_pages[..count];
    for (page, number) in pages.iter_mut().zip(first..) {
        *page = WorkingSetPage::at(number * PAGE_BYTES);
    }
    if !query_working_set(pages) {
        return None;
    }
    let mut all = true;
    for page in pages.iter() {
        if !page.present() {
            return None;
        }
        all &= ok(page.protection());
    }
    Some(all)
}

/// As on Windows, for the tests elsewhere: they name only their own
/// arrays, so the bytes are written in place.
#[cfg(not(windows))]
pub(crate) fn title_write(address: u64, bytes: &[u8]) -> bool {
    let at = address as *mut u8;
    if !title_writable(address, bytes.len() as u64) {
        return false;
    }
    // SAFETY: the tests' own arrays.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len()) };
    true
}

/// The SHA-256 of a shader's code, which keys the caches of what was made
/// from it (docs/design.md §2.5, step 66), so a cache holds 32 bytes for
/// each code and not a copy of the code. Only a draw half whose text may
/// be dropped keeps a copy, once for every half of it ([`kept_code`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CodeHash([u8; 32]);

impl CodeHash {
    /// The hash of `code`.
    fn of(code: &[u8]) -> CodeHash {
        CodeHash(Sha256::digest(code).into())
    }
}

/// What [`report`] said of each container already seen, so a shader many
/// pipelines share is reported on once.
static REPORTS: Mutex<BTreeMap<CodeHash, String>> = Mutex::new(BTreeMap::new());

/// The line `reports` holds for `code`, made by `report` when it holds
/// none; and `report`'s other lines, the survey and the evidence, only
/// then. So a run's log has them once for each distinct shader, however
/// many pipelines share it.
fn first_seen<K: Ord, V: Clone>(
    reports: &mut BTreeMap<K, V>,
    code: K,
    report: impl FnOnce(&K) -> (V, Vec<String>),
) -> (V, Vec<String>) {
    match reports.entry(code) {
        Entry::Occupied(seen) => (seen.get().clone(), Vec::new()),
        Entry::Vacant(new) => {
            let (line, first) = report(new.key());
            (new.insert(line).clone(), first)
        }
    }
}

/// As [`first_seen`], with `report` run outside the lock: the title's job
/// workers create pipelines in parallel, and lowering a new shader under
/// the lock held every other create call (run 117b: most of the long
/// tick's builder wait). Two threads that meet the same new code both
/// lower it; the first to insert keeps its lines, so the log still has
/// them once.
fn first_seen_unlocked<K: Ord, V: Clone>(
    reports: &Mutex<BTreeMap<K, V>>,
    code: K,
    report: impl FnOnce(&K) -> (V, Vec<String>),
) -> (V, Vec<String>) {
    let lock = || reports.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(seen) = lock().get(&code) {
        return (seen.clone(), Vec::new());
    }
    let made = report(&code);
    first_seen(&mut lock(), code, |_| made)
}

/// The input layouts seen, each with its number, so each is logged once.
struct Layouts {
    numbers: BTreeMap<InputLayout, usize>,
    /// Elements with an append-aligned offset, over the distinct layouts
    /// seen: a layout used by many pipelines counts once.
    append_aligned: usize,
}

static LAYOUTS: Mutex<Layouts> = Mutex::new(Layouts {
    numbers: BTreeMap::new(),
    append_aligned: 0,
});

/// The input layout of `count` elements at `elements` in title memory.
/// Copied here, inside the title's create call, as the title's array need
/// not outlive it. A refusal names no address, so refusals at many
/// addresses are one layout and logged once.
fn input_layout(elements: u64, count: u32) -> InputLayout {
    let len = input_layout_bytes(count).map_err(|e| e.to_string())?;
    if len == 0 {
        return Ok(Vec::new());
    }
    let descs = title_bytes(elements, len as u64).ok_or("no readable element array")?;
    descs
        .chunks_exact(INPUT_ELEMENT_BYTES)
        .map(|desc| {
            let desc = desc.try_into().expect("an exact chunk");
            let at = InputElement::name_address(desc);
            let name = semantic_name(at).ok_or("no readable name")?;
            InputElement::parse(desc, &name).map_err(|e| e.to_string())
        })
        .collect()
}

/// The bytes of a semantic name at `address`: to the end of its page, and
/// into the next only when no end was found there, to at most
/// [`MOST_SEMANTIC_BYTES`]. A fixed-length read could reach into an
/// unreadable page and fail whole.
fn semantic_name(address: u64) -> Option<Vec<u8>> {
    let most = MOST_SEMANTIC_BYTES as u64;
    let in_page = (PAGE_BYTES - address % PAGE_BYTES).min(most);
    let mut name = title_bytes(address, in_page)?;
    if !name.contains(&0) && in_page < most {
        // An unreadable next page leaves the name without an end, which
        // the parse refuses.
        let next = address.checked_add(in_page);
        name.extend(
            next.and_then(|at| title_bytes(at, most - in_page))
                .unwrap_or_default(),
        );
    }
    Some(name)
}

/// The number of the input layout of `count` elements at `elements`, with
/// the layout; and, the first time that layout is seen, its line.
fn of_layout(elements: u64, count: u32) -> ((usize, InputLayout), Vec<String>) {
    let layout = input_layout(elements, count);
    let kept = layout.clone();
    let mut layouts = LAYOUTS.lock().unwrap_or_else(PoisonError::into_inner);
    let Layouts {
        numbers,
        append_aligned,
    } = &mut *layouts;
    let next = numbers.len();
    let (number, first) = first_seen(numbers, layout, |layout| {
        let line = match layout {
            Ok(elements) => {
                let aligned = elements
                    .iter()
                    .filter(|e| e.offset == APPEND_ALIGNED)
                    .count();
                *append_aligned += aligned;
                let said: Vec<_> = elements.iter().map(element_said).collect();
                format!(
                    "input layout {next} of {} elements: [{}]; append-aligned offsets {aligned}, \
                     {append_aligned} over distinct layouts",
                    elements.len(),
                    said.join(", ")
                )
            }
            Err(why) => format!("input layout {next} not read: {why}, first at {elements:#x}"),
        };
        (next, vec![line])
    });
    ((number, kept), first)
}

/// `element` as a layout's line says it; the name escaped, as title bytes
/// with a line break in them would otherwise split the log line.
fn element_said(element: &InputElement) -> String {
    let offset = match element.offset {
        APPEND_ALIGNED => "append-aligned".to_string(),
        offset => offset.to_string(),
    };
    format!(
        "{}{} format {} slot {} offset {offset} class {} step {}",
        element.semantic.escape_debug(),
        element.index,
        element.format,
        element.slot,
        element.class,
        element.step
    )
}

/// A layout's number as the draw line says it.
fn layout_named(layout: Option<usize>) -> String {
    layout.map_or("no input layout".to_string(), |n| {
        format!("input layout {n}")
    })
}

/// Whether this run surveys its shaders (`ANACONDA_SHADER_SURVEY`), read
/// once. Switches that do not read leave it off: the host has refused
/// them at its start.
fn surveyed() -> bool {
    static SURVEYED: OnceLock<bool> = OnceLock::new();
    *SURVEYED.get_or_init(|| {
        anaconda_switch::Switches::from_env()
            .is_ok_and(|switches| switches.flag("ANACONDA_SHADER_SURVEY"))
    })
}

/// Switch setting the GPU entries' step limits (docs/shader-draw-form.md
/// §12.4 step 61).
const STEP_LIMIT_SWITCH: &str = "ANACONDA_GPU_STEP_LIMIT";

/// The step limits every GPU entry of this run is lowered with, as
/// [`STEP_LIMIT_SWITCH`] gives them, read once. Switches that do not read
/// keep the built-in limits: the host has refused them at its start.
fn step_limits() -> StepLimits {
    static LIMITS: OnceLock<StepLimits> = OnceLock::new();
    *LIMITS.get_or_init(|| {
        anaconda_switch::Switches::from_env().map_or(StepLimits::BUILT_IN, |switches| {
            StepLimits::from_switch(switches.count(STEP_LIMIT_SWITCH))
        })
    })
}

/// The line for `stage`'s code in title memory; and, the first time that
/// code is seen, the lines that go before it: in a run that surveys its
/// shaders, its survey (docs/shader-draw-form.md §10), then its evidence.
/// The code is read and hashed here, once: what is read is given back
/// with its hash, for the pipeline's entries, `None` when unreadable.
fn of_code(stage: Stage, at: Blob) -> (String, Vec<String>, Shader) {
    let read = title_bytes(at.address, at.len).map(|code| {
        let hash = CodeHash::of(&code);
        (code, hash)
    });
    let code = read.as_ref().map(|(code, hash)| (code.as_slice(), *hash));
    let (line, first) = of_read(stage, at.address, at.len, code);
    (line, first, (at, read))
}

/// A shader as a pipeline's stream names it: where its code is, and the
/// code read there with its hash, `None` when unreadable.
type Shader = (Blob, Option<(Vec<u8>, CodeHash)>);

/// As [`of_code`], for the `code` already read from `address`, with its
/// hash.
fn of_read(
    stage: Stage,
    address: u64,
    len: u64,
    code: Option<(&[u8], CodeHash)>,
) -> (String, Vec<String>) {
    let (outcome, first) = code.map_or(
        ("no readable code".to_string(), Vec::new()),
        |(code, hash)| {
            first_seen_unlocked(&REPORTS, hash, |_| {
                timed(Work::ShaderReport, || report(code, surveyed()))
            })
        },
    );
    let first = first.into_iter();
    (
        format!("{stage:?} shader of {len:#x} bytes at {address:#x}: {outcome}"),
        first
            .map(|line| format!("{stage:?} shader of {len:#x} bytes: {line}"))
            .collect(),
    )
}

/// A line per shader of the pipeline stream of `size` bytes at `address`,
/// or the one line that says why the stream gives no pipeline; when its
/// draw entries are made, the number of its description and whether the
/// host carries its state; and, for a mesh pipeline with no description,
/// why ([`MeshGap`], §12.4 step 25). A mesh pipeline is one whose stream
/// holds the console's primitive shader record (§12), whose entries are
/// its mesh entry (`anaconda_shader::container::mesh_entry`) in place of a
/// vertex entry, and the pixel entry linked to it; a described one says so
/// in its description ([`recorded::Pipeline::mesh`]). A pipeline with no
/// pixel shader that names a depth format is described from its vertex or
/// mesh entry alone, drawing depth and stencil only (§12.4 step 27).
pub(crate) fn of_stream(
    address: u64,
    size: u64,
) -> (Vec<String>, Option<recorded::Pipeline>, Option<MeshGap>) {
    let Some(stream) = title_bytes(address, size) else {
        return (vec!["no readable pipeline stream".to_string()], None, None);
    };
    let pipeline = match parse(&stream) {
        Ok(pipeline) => pipeline,
        Err(error) => {
            let line = format!("pipeline stream not parsed: {error}");
            return (vec![line], None, None);
        }
    };
    let mut lines = Vec::new();
    let (mut vertex, mut primitive, mut pixel, mut layout) = (None, None, None, None);
    let mut state = State {
        targets: Vec::new(),
        depth: 0,
        // D3D12's default when the stream names no topology type.
        topology: TOPOLOGY_TRIANGLE,
        samples: 1,
        carried: carried(&pipeline),
    };
    for subobject in &pipeline.subobjects {
        match subobject {
            Subobject::Shader {
                stage,
                code: Some(code),
            } => {
                let (line, first, shader) = of_code(*stage, *code);
                // The first-seen lines first: they open the shader's mention
                // in the log.
                lines.extend(first);
                lines.push(line);
                match stage {
                    Stage::Vertex => vertex = Some(shader),
                    // The console's own record stands where the vertex
                    // shader does (run 53c). Its code is a mesh shader: a
                    // group of two whole waves, each lane a vertex and a
                    // primitive, which one lane alone cannot run (§12).
                    Stage::Primitive => primitive = Some(shader),
                    Stage::Pixel => pixel = Some(shader),
                    _ => {}
                }
            }
            Subobject::RenderTargetFormats { formats, count } => {
                let named = formats.get(..*count as usize).unwrap_or(formats);
                state.targets = named.to_vec();
            }
            Subobject::InputLayout { elements, count } => {
                let (numbered, first) = of_layout(*elements, *count);
                lines.extend(first);
                layout = Some(numbered);
            }
            Subobject::DepthStencilFormat(format) => state.depth = *format,
            Subobject::PrimitiveTopology(topology) => state.topology = *topology,
            Subobject::SampleDesc { count, .. } => state.samples = *count,
            _ => {}
        }
    }
    let mesh = primitive.is_some();
    // A mesh shader has no inputs: it reads its vertices itself.
    let (vertex, layout) = match primitive {
        Some(primitive) => (Some(primitive), None),
        None => (vertex, layout),
    };
    let (mut bound, mut gap) = (None, None);
    match vertex {
        // With no pixel shader only a depth target is drawn to.
        Some(vertex) if pixel.is_some() || state.depth != 0 => {
            let (line, described) = of_draw(vertex, pixel, layout.as_ref(), &state, mesh);
            // Of a carried state only: a refused one draws nothing.
            let ignored = rectangle_cull_ignored(&pipeline).filter(|_| state.carried.is_ok());
            let line = match &ignored {
                Some(asked) => format!("{line}; {}", cull_ignored_said(asked)),
                None => line,
            };
            lines.push(if mesh {
                format!("{MESH_PREFIX}{line}")
            } else {
                line
            });
            lines.extend(lowerings_said());
            bound = described.map(|(description, plan_changed)| recorded::Pipeline {
                description,
                state_carried: state.carried.is_ok(),
                topology_type: state.topology,
                plan_changed,
                mesh,
                depth_unnamed: depth_unnamed(&pipeline),
                rectangle_cull_ignored: ignored.is_some(),
            });
            if mesh && bound.is_none() {
                gap = Some(MeshGap::EntriesRefused);
            }
        }
        _ if mesh => {
            lines.push(MESH_LINE.to_string());
            gap = Some(MeshGap::NoPixelShader);
        }
        _ => {}
    }
    (lines, bound, gap)
}

/// What a mesh pipeline's draw line starts with.
const MESH_PREFIX: &str = "mesh pipeline: ";

/// The line for a mesh pipeline with no pixel shader and no depth format,
/// in place of the draw line: it draws nothing.
const MESH_LINE: &str = "mesh pipeline: no pixel shader and no depth format, so nothing to draw; \
     its mesh dispatches are refused";

/// What the draw line says for the pixel entry of a pipeline with no
/// pixel shader.
const NO_PIXEL: &str = "none, depth only";

/// What of a graphics pipeline's stream its host pipeline is made with,
/// besides the shaders; as D3D12 numbers it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct State {
    /// Each render target's DXGI format.
    targets: Vec<u32>,
    /// The depth target's DXGI format, 0 for none.
    depth: u32,
    /// The stream's topology type, as D3D12 numbers it, or the console's
    /// rectangle list ([`TOPOLOGY_RECTANGLE`]), which is drawn with a
    /// geometry entry ([`geometry`]).
    topology: u32,
    samples: u32,
    /// The blend, rasteriser and depth-stencil state, or why the host
    /// does not carry it.
    carried: Result<Carried, String>,
}

/// A graphics pipeline's vertex and pixel entries (no pixel entry for a
/// pipeline with no pixel shader), and how a draw of them fills their
/// launch SGPRs (`anaconda_pipeline::launch::combined`), or why it cannot:
/// worked out once for every description that shares them. Each entry is
/// shared with every pair of the same half ([`VERTICES`], [`PIXELS`]).
type Entries = (Arc<Held>, Option<Arc<Held>>, Result<Launch, LaunchRefusal>);

/// A draw entry as api keeps it: its HLSL, and a mesh entry's waves HLSL,
/// apart, each held once and shared with the host, which drops it once it
/// is compiled (docs/shader-draw-form.md §12.4 step 66). Read as the
/// entry for everything else.
#[derive(Debug)]
struct Held {
    /// The entry, its texts moved out.
    entry: DrawEntry,
    /// Its HLSL.
    text: Arc<ShaderText>,
    /// A mesh entry's waves HLSL.
    waves: Option<Arc<ShaderText>>,
}

impl Held {
    /// `entry` held, its texts moved out of it, never dropped for the
    /// bound.
    #[cfg(test)]
    fn new(entry: DrawEntry) -> Arc<Held> {
        Held::kept(entry, None)
    }

    /// `entry` held, its texts moved out of it; with `again`, kept under
    /// [`draw_text_bound`] and lowered again when dropped for it.
    fn kept(mut entry: DrawEntry, again: Option<Relower>) -> Arc<Held> {
        let hlsl = std::mem::take(&mut entry.hlsl);
        let waves = entry
            .mesh
            .as_mut()
            .map(|mesh| std::mem::take(&mut mesh.waves_hlsl));
        let text = |text: String, pick: fn(DrawEntry) -> Option<String>| match &again {
            Some(again) => {
                let again = Arc::clone(again);
                let rebuild = Arc::new(move || again().and_then(pick));
                ShaderText::rebuildable(text, rebuild, draw_text_bound())
            }
            None => Arc::new(ShaderText::new(text)),
        };
        let text_of = text(hlsl, |entry| Some(entry.hlsl));
        let waves = waves.map(|waves| text(waves, |entry| entry.mesh.map(|m| m.waves_hlsl)));
        Arc::new(Held {
            entry,
            text: text_of,
            waves,
        })
    }
}

impl std::ops::Deref for Held {
    type Target = DrawEntry;

    fn deref(&self) -> &DrawEntry {
        &self.entry
    }
}
/// A graphics pipeline's vertex code (or a mesh pipeline's primitive
/// code), pixel code if any, target formats (none with no pixel code: its
/// entries are shared by every state), and whether it is a mesh pipeline.
type Code = (CodeHash, Option<CodeHash>, Vec<u32>, bool);

/// What a graphics pipeline is drawn with (docs/shader-draw-form.md §9.5):
/// its entries, with their stop tables, and the rest of its state.
#[derive(Debug)]
struct Description {
    /// Shared with every description of the same code and target formats.
    entries: Arc<Entries>,
    state: State,
}

/// The draw entries made, and the descriptions given numbers.
struct Draws {
    /// The entries of each vertex code, pixel code and target formats seen,
    /// or the line on why they are not made, so a pair of shaders many
    /// pipelines share is lowered once.
    entries: BTreeMap<Code, Result<Arc<Entries>, String>>,
    /// Each description once; a description's number is its place here.
    descriptions: Vec<Description>,
    /// Each description's number, by the address of its entries and its
    /// state; the `Arc` in `descriptions` keeps the address taken.
    numbers: BTreeMap<(usize, State), usize>,
    /// The input layout each entries were first drawn with, by the
    /// address of the entries.
    layouts: BTreeMap<usize, Option<usize>>,
    /// The fetch plan each entries were made with, from the first input
    /// layout they were drawn with, by the address of the entries; `None`
    /// for entries with no fetch. A pipeline of other plan is dropped at
    /// its draws (design vertex-fetch.md F3).
    plans: BTreeMap<usize, Option<Result<Fetch, InputRefusal>>>,
    /// The entries seen with a second input layout, by address: what
    /// keying descriptions on the layout would split (docs/shader-draw-form.md
    /// §9.9). Entries are keyed by vertex code, pixel code and target
    /// formats, so the same code with other formats is other entries.
    two_layouts: BTreeSet<usize>,
    /// The halves lowered for the pairs lowered, logged now and then.
    lowerings: Lowerings,
}

/// How many pairs' entries were lowered, and how many of their vertex and
/// pixel halves were lowered rather than shared ([`lowered_entries`]). A
/// pipeline with no pixel shader counts as a pair whose pixel half was not
/// lowered.
struct Lowerings {
    pairs: usize,
    vertices: usize,
    pixels: usize,
    /// `pairs` when they were last logged.
    logged: usize,
}

/// Pairs lowered between two lines on how many halves were shared: about
/// one line over a first frame of ~4,100 to 5,150 new pairs (run 137; its
/// ~50,000 entries lines are one a pipeline stream, not one a pair).
const LOWERINGS_LOGGED_EVERY: usize = 4096;

impl Lowerings {
    /// None lowered yet.
    const NONE: Lowerings = Lowerings {
        pairs: 0,
        vertices: 0,
        pixels: 0,
        logged: 0,
    };

    /// The line on the halves lowered and shared, once every
    /// [`LOWERINGS_LOGGED_EVERY`] pairs.
    fn said(&mut self) -> Option<String> {
        let due = self.pairs / LOWERINGS_LOGGED_EVERY > self.logged / LOWERINGS_LOGGED_EVERY;
        due.then(|| {
            self.logged = self.pairs;
            let Lowerings {
                pairs,
                vertices,
                pixels,
                ..
            } = *self;
            format!(
                "draw entry halves after {pairs} pairs: vertex lowered {vertices}, \
                 shared {}; pixel lowered {pixels}, shared {}",
                pairs - vertices,
                pairs - pixels
            )
        })
    }
}

static DRAWS: Mutex<Draws> = Mutex::new(Draws {
    entries: BTreeMap::new(),
    descriptions: Vec::new(),
    numbers: BTreeMap::new(),
    layouts: BTreeMap::new(),
    plans: BTreeMap::new(),
    two_layouts: BTreeSet::new(),
    lowerings: Lowerings::NONE,
});

/// A draw entry, shared by every pair that has its half, or why it is not
/// made.
type Half = Result<Arc<Held>, String>;

/// A vertex half as [`vertex_entry`] makes it, and what it hands on to the
/// pixel.
type VertexHalf = (Half, Option<Vec<u8>>);

/// What a vertex half is lowered from: its code and the number of its
/// input layout, one number per distinct layout ([`of_layout`]), so the
/// number stands for its elements.
type VertexCode = (CodeHash, Option<usize>);

/// The vertex halves made ([`vertex_entry`]), by what they are lowered
/// from.
static VERTICES: Mutex<BTreeMap<VertexCode, VertexHalf>> = Mutex::new(BTreeMap::new());

/// What a pixel half is lowered from: its code, export formats, which
/// targets are integer ([`integer_targets`]), and what the vertex hands on.
type PixelCode = (CodeHash, Vec<ColourFormat>, u8, Option<Vec<u8>>);

/// The pixel halves made ([`pixel_entry`]), by what they are lowered from.
static PIXELS: Mutex<BTreeMap<PixelCode, Half>> = Mutex::new(BTreeMap::new());

/// The mesh halves made ([`mesh_entry`]), by their primitive code: a mesh
/// shader has no input layout. Apart from [`VERTICES`], so the same bytes
/// as a vertex shader's are never taken for a mesh shader's.
static MESHES: Mutex<BTreeMap<CodeHash, VertexHalf>> = Mutex::new(BTreeMap::new());

impl Draws {
    /// The number of the description of `entries` drawing with `state`,
    /// given now if it has none.
    fn number(&mut self, entries: &Arc<Entries>, state: &State) -> usize {
        let key = (Arc::as_ptr(entries) as usize, state.clone());
        *self.numbers.entry(key).or_insert_with(|| {
            self.descriptions.push(Description {
                entries: Arc::clone(entries),
                state: state.clone(),
            });
            self.descriptions.len() - 1
        })
    }

    /// The input layout of a draw of `entries` with `layout`, as its line
    /// says it; with the layout the entries were first seen with when that
    /// was another, and how many entries have been seen with two.
    fn layout_said(&mut self, entries: &Arc<Entries>, layout: Option<usize>) -> String {
        let key = Arc::as_ptr(entries) as usize;
        let first = *self.layouts.entry(key).or_insert(layout);
        let said = layout_named(layout);
        if first == layout {
            return said;
        }
        self.two_layouts.insert(key);
        format!(
            "{said}, its entries first seen with {}; entries seen with two layouts {}",
            layout_named(first),
            self.two_layouts.len()
        )
    }
}

/// The draw entries' line (docs/shader-draw-form.md §8 step 6) for a
/// pipeline's vertex and pixel code drawing with `state`, and, when the
/// run's GPU makes draw pipelines, whether it made one from them; and the
/// number of the pipeline's description, when its entries are made, with
/// its input layouts when its fetch plan is not its entries'. For a
/// `mesh` pipeline the vertex code is its primitive shader's; with no
/// `pixel` code, the pipeline draws depth and stencil only.
fn of_draw(
    vertex: Shader,
    pixel: Option<Shader>,
    layout: Option<&(usize, InputLayout)>,
    state: &State,
    mesh: bool,
) -> (String, Option<(usize, Option<PlanChanged>)>) {
    let mut number = None;
    let made = entries_of(vertex, pixel, layout, state, mesh).and_then(|(entries, described)| {
        // Planned once, for the line and to compare with the entries'.
        let planned = planned(&entries.0.inputs, layout);
        let inputs =
            inputs_said(planned.as_ref(), layout).map_or(String::new(), |said| format!("; {said}"));
        let numbered = layout.map(|(n, _)| *n);
        let (layout, plan_changed) = {
            let mut draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
            let key = Arc::as_ptr(&entries) as usize;
            let own = planned.map(|planned| planned.map(|(_, fetch)| fetch));
            // Plans, not layouts: an element the shader does not read
            // changes nothing.
            // The entries' plan is recorded where they are made
            // (`entries_of`); only entries a test seeds take this one's.
            let same = *draws.plans.entry(key).or_insert_with(|| own.clone()) == own;
            let said = draws.layout_said(&entries, numbered);
            let plan_changed = (!same).then(|| PlanChanged {
                entries: draws.layouts.get(&key).copied().flatten(),
                pipeline: numbered,
            });
            (said, plan_changed)
        };
        number = Some((described, plan_changed));
        let fetch = fetch_facts(entries.0.fetch.as_ref());
        let line = entries_line(
            Ok(&entries.0.entry),
            entries.1.as_ref().map(|p| Ok(&p.entry)),
        );
        let geometry =
            geometry(&entries, state).map_err(|e| format!("{line}, geometry not made: {e}"))?;
        let line = match (&geometry, state.topology) {
            (Some(_), TOPOLOGY_RECTANGLE) => format!("{line}, geometry made for a rectangle list"),
            (Some(_), _) => format!("{line}, setup geometry made for a triangle list"),
            (None, _) => line,
        };
        // The pixel's I/J and differences rest on assumptions, counted per
        // made draw (`Hatch::InterpolationAssumed`).
        let line = if entries.1.as_ref().is_some_and(|p| p.setup.is_some()) {
            format!("{line}, interpolation assumed")
        } else {
            line
        };
        let line = format!(
            "{line}; description {described}; {layout}{inputs}; targets {:?}, depth {}; {}",
            state.targets,
            state.depth,
            launch_said(&entries.2)
        );
        let carried = state
            .carried
            .as_ref()
            .map_err(|e| format!("{line}; state not carried: {e}"))?;
        let line = format!("{line}; {}", carried_said(carried));
        let geometry = geometry.map(|g| Arc::new(ShaderText::new(g)));
        // No stop names: only the facts a draw logs by hold them, and
        // `Described::make` gives those.
        let no_names = Default::default();
        let wanted = draw_pipeline(
            &entries,
            geometry.as_ref(),
            state,
            carried,
            fetch.as_ref(),
            &no_names,
        );
        match with_run(|r| r.gpu()?.draw_pipeline(&wanted)).flatten() {
            Some(Ok(n)) => Ok(format!("{line}; host pipeline {n}")),
            Some(Err(e)) => Err(format!("{line}; host pipeline not made: {e}")),
            None => Ok(line),
        }
    });
    let line = made.unwrap_or_else(|line| {
        // Counted only where the run's GPU makes draw pipelines: elsewhere
        // none is missing, none being asked for.
        with_run(|r| {
            if r.gpu().is_some_and(|gpu| gpu.makes_draw_pipelines()) {
                r.hatches.add(Hatch::PipelineMissing);
            }
        });
        line
    });
    (line, number)
}

/// A planned fetch: the record and its plan, or why there is none.
type Planned<'a> = Result<(&'a InputRecord, Fetch), InputRefusal>;

/// The join of a vertex entry's `inputs` with the draw's numbered input
/// `layout` ([`plan`], vertex fetch 2b), or the refusal; none for a shader
/// with no fetch.
fn planned<'a>(
    inputs: &'a Result<Option<VertexInputs>, InputRefusal>,
    layout: Option<&(usize, InputLayout)>,
) -> Option<Planned<'a>> {
    match inputs {
        Ok(None) => None,
        Err(why) => Some(Err(why.clone())),
        Ok(Some((record, signature))) => {
            Some(plan(record, signature, elements(layout)).map(|fetch| (record, fetch)))
        }
    }
}

/// The `planned` join with the draw's numbered input `layout`, as the
/// draw line says it: each input's semantic, register and VGPRs and the
/// bytes of a vertex read, or the refusal. None for a shader with no
/// fetch. Log only: nothing is keyed or lowered on it.
fn inputs_said(
    planned: Option<&Planned<'_>>,
    layout: Option<&(usize, InputLayout)>,
) -> Option<String> {
    let named = layout.map_or("no layout".to_string(), |(n, _)| format!("layout {n}"));
    let joined = match planned? {
        Err(why) => Err(why.clone()),
        Ok((record, fetch)) => Ok(fetch_said(record, fetch)),
    };
    // Escaped: a semantic name is title bytes.
    let joined =
        joined.unwrap_or_else(|why| format!("refused: {}", why.to_string().escape_debug()));
    Some(format!("vertex inputs: {named}; {joined}"))
}

/// The elements of the draw's numbered input `layout`, as [`plan`] takes
/// them: no layout is no elements, and a layout not read is none.
fn elements(layout: Option<&(usize, InputLayout)>) -> Option<&[InputElement]> {
    match layout {
        None => Some(&[]),
        Some((_, layout)) => layout.as_deref().ok(),
    }
}

/// What the vertex entry's `fetch` reads, for the GPU side; none for an
/// entry that does not fetch: no fetch, or its plan or scan refused.
fn fetch_facts(fetch: Option<&Result<Fetch, InputRefusal>>) -> Option<FetchFacts> {
    let Some(Ok(fetch)) = fetch else {
        return None;
    };
    let inputs = fetch.inputs.iter().map(|input| {
        let (components, bytes) = format_shape(input.format).expect("a planned format reads");
        FetchInput {
            semantic: input.semantic.clone(),
            offset: input.offset,
            components,
            component_bytes: bytes / components,
        }
    });
    Some(FetchFacts {
        // The plan reads one slot (F7).
        slot: fetch.inputs.first().map_or(0, |input| input.slot),
        reads: fetch.reads,
        inputs: inputs.collect(),
    })
}

/// `fetch`, planned from `record`, as the draw line says it.
fn fetch_said(record: &InputRecord, fetch: &Fetch) -> String {
    // The plan has one input for each entry, in order.
    let mut said: Vec<_> = record
        .entries
        .iter()
        .zip(&fetch.inputs)
        .map(|(entry, input)| {
            let register = entry.register;
            // The index is digits, which escape as themselves.
            let semantic = input.semantic.escape_debug();
            let first = input.first_vgpr;
            let last = first + highest_component(input.used);
            format!("{semantic} -> register {register} -> v{first}-v{last}")
        })
        .collect();
    if let Some(first) = fetch.inputs.first() {
        said.push(format!("slot {} reads {} bytes", first.slot, fetch.reads));
    }
    said.join("; ")
}

/// The geometry entry of `entries` drawing with `state`: [`rectangle`] for
/// a rectangle list (design/rect-list.md §5), [`triangle`] for a triangle
/// topology whose pixel interpolates (docs/shader-draw-form.md §11.5),
/// none for any other. A pixel that interpolates under another topology
/// has no setup entry ([`DrawError::NoSetupStage`]). It depends on what
/// the vertex entry hands on and the pixel takes only, so it is made when
/// asked for rather than kept with the entries.
// shortcut: the pipeline names a topology type, not list or strip; a
// strip drawn under the triangle setup entry would take D3D's vertex
// order for its odd triangles. The replay draws triangle lists only;
// refuse strips by name when it draws them (§11.8 step 7).
fn geometry(entries: &Entries, state: &State) -> Result<Option<String>, DrawError> {
    let (vertex, pixel, _) = entries;
    let setup = pixel.as_ref().and_then(|p| p.setup.as_ref());
    match (state.topology, setup) {
        (TOPOLOGY_RECTANGLE, setup) => Ok(Some(rectangle(&vertex.handed_on, setup))),
        (TOPOLOGY_TRIANGLE, Some(setup)) => Ok(Some(triangle(&vertex.handed_on, setup))),
        (_, Some(_)) => Err(DrawError::NoSetupStage),
        (_, None) => Ok(None),
    }
}

/// The entries of `vertex` and `pixel`, if any, with how a draw of them
/// fills their launch SGPRs.
fn entries(vertex: Arc<Held>, pixel: Option<Arc<Held>>) -> Entries {
    let launch = combined(&vertex.user_sgprs, pixel.as_ref().map(|p| &p.user_sgprs));
    (vertex, pixel, launch)
}

/// The draw entries' line ([`draw_line`]), with no `pixel` said as
/// [`NO_PIXEL`].
fn entries_line(
    vertex: Result<&DrawEntry, &String>,
    pixel: Option<Result<&DrawEntry, &String>>,
) -> String {
    let no_pixel = NO_PIXEL.to_string();
    draw_line(vertex, pixel.unwrap_or(Err(&no_pixel)))
}

/// `launch` as the draw line says it.
fn launch_said(launch: &Result<Launch, LaunchRefusal>) -> String {
    match launch {
        Ok(l) => format!("launch {l}"),
        Err(why) => format!("launch not taken: {why}"),
    }
}

/// What of `carried` decides which pixels a draw writes, as the draw line
/// says it, in D3D12's numbers: the depth and stencil tests, the cull
/// mode, and the first target's blend and write mask.
fn carried_said(carried: &Carried) -> String {
    let d = &carried.depth_stencil;
    let t = &carried.blend.targets[0];
    format!(
        "depth test {} function {} write {}, stencil {}, cull {}, blend {} write mask {:#x}",
        d.depth,
        d.depth_function,
        d.depth_write_mask,
        d.stencil,
        carried.rasterizer.cull_mode,
        t.blend,
        t.write_mask
    )
}

/// What the draw line of a rectangle pipeline ends with when its stream
/// asks for the culling of `asked`: the title's own values, in D3D12's
/// numbers, as [`carried_said`] says what the host draws with.
fn cull_ignored_said(asked: &Rasterizer) -> String {
    format!(
        "rectangle list drawn with no culling, asked for cull {}, front counter-clockwise {}",
        asked.cull_mode, asked.front_counter_clockwise
    )
}

/// The host pipeline of `entries` and the `geometry` entry drawing with
/// `state`, whose blend, rasteriser and depth-stencil state the host
/// carries as `carried`, and whose vertex entry's plan reads `fetch`.
/// `stop_names` are its vertex and pixel entries'
/// ([`DrawEntry::stop_names`]), for the log.
fn draw_pipeline<'a>(
    entries: &'a Entries,
    geometry: Option<&'a Arc<ShaderText>>,
    state: &'a State,
    carried: &'a Carried,
    fetch: Option<&'a FetchFacts>,
    stop_names: &'a [Vec<String>; 2],
) -> DrawPipeline<'a> {
    let (vertex, pixel, launch) = entries;
    let geometry_slots = if geometry.is_some() {
        GeometryStop::ALL.len()
    } else {
        0
    };
    DrawPipeline {
        vertex: &vertex.text,
        geometry,
        pixel: pixel.as_ref().map(|p| &p.text),
        targets: &state.targets,
        depth: state.depth,
        topology: host_topology(state.topology),
        samples: state.samples,
        state: carried,
        launch: launch.as_ref().map_err(|&why| why),
        stop_slots: [
            vertex.stop_slots(),
            pixel.as_ref().map_or(0, |p| p.stop_slots()),
            geometry_slots,
        ],
        stop_names: [&stop_names[0], &stop_names[1]],
        fetch,
        interpolates: pixel.as_ref().is_some_and(|p| p.setup.is_some()),
        image: pixel.as_ref().and_then(|p| p.image),
        mesh: vertex
            .mesh
            .as_ref()
            .zip(vertex.waves.as_ref())
            .map(|(mesh, waves)| MeshPipeline {
                waves,
                wave_dwords: mesh.wave_dwords,
            }),
    }
}

/// The run's descriptions, by number, for the GPU side that makes a
/// description's host pipeline at its first use (first-draw PR I, §9.9
/// step 11). No run resolver asks yet: `Unproven` answers no pipeline.
pub struct Described;

impl Descriptions for Described {
    fn make(
        &self,
        description: usize,
        make: &mut dyn FnMut(&DrawPipeline<'_>) -> Result<usize, String>,
    ) -> Result<usize, String> {
        // Copied out, so the host compiles with the lock free.
        let (entries, state) = {
            let draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
            let described = draws
                .descriptions
                .get(description)
                .ok_or_else(|| format!("no description {description}"))?;
            (Arc::clone(&described.entries), described.state.clone())
        };
        let fetch = fetch_facts(entries.0.fetch.as_ref());
        let carried = state
            .carried
            .as_ref()
            .map_err(|e| format!("state not carried: {e}"))?;
        let unwritten = unwritten(&entries, &state);
        if entries.1.is_some() && dual_source(&carried.blend) && unwritten.contains(&1) {
            return Err("state not carried: dual-source blend with no second colour".into());
        }
        let carried = unwritten_masked(carried, &unwritten);
        let geometry = geometry(&entries, &state).map_err(|e| format!("geometry not made: {e}"))?;
        let geometry = geometry.map(|g| Arc::new(ShaderText::new(g)));
        let stop_names = [
            entries.0.stop_names(),
            entries.1.as_ref().map_or_else(Vec::new, |p| p.stop_names()),
        ];
        make(&draw_pipeline(
            &entries,
            geometry.as_ref(),
            &state,
            &carried,
            fetch.as_ref(),
            &stop_names,
        ))
    }

    /// Hands the host compute program `program`'s made entry once: the
    /// host keeps what it makes of it, so the entry's text is not kept
    /// twice (rule 19).
    fn compute(&self, program: usize) -> Result<ComputeProgram, String> {
        let taken = COMPUTE_ENTRIES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take(program)
            .ok_or_else(|| format!("no compute entry for program {program}, or taken before"))?;
        taken_program(program, taken)
    }
}

/// The host's form of compute program `program`'s `taken` entry; an entry
/// dropped for the bound is lowered again here, on the caller's thread.
fn taken_program(program: usize, taken: Taken) -> Result<ComputeProgram, String> {
    let entry = match taken {
        Taken::Made(entry) => *entry,
        // Dropped for the bound: lowered again here, with the lock
        // free. The lowering is deterministic, so a failure is a bug,
        // said and not panicked on.
        Taken::Evicted(code) => {
            with_run(|r| r.hatches.add(Hatch::ComputeEntryRebuilt));
            compute_entry(&code, step_limits()).map_err(|e| {
                let line = compute_line(&Err(e));
                format!("compute program {program}: second lowering failed: {line}")
            })?
        }
    };
    Ok(ComputeProgram {
        hlsl: entry.hlsl,
        launch: entry.launch,
        table_slots: entry.table_slots,
        program: entry.program,
        wave_dwords: entry.wave_dwords,
        waves_a_group: entry.waves_a_group,
        stop_names: entry.stop_names,
        not_given_stops: anaconda_shader::not_given_stop_slots(&entry.stops),
        shape_image: entry.shape_image,
        shape_rows: entry.shape_rows,
        threads: entry.threads,
        step_limit: entry.step_limit,
        dumped: dumped_programs().0.contains(&program),
    })
}

/// The render targets `entries` drawing with `state` leave unwritten: the
/// pixel entry's, or every target with no pixel entry (§12.4 step 27).
fn unwritten(entries: &Entries, state: &State) -> Vec<u8> {
    match &entries.1 {
        Some(pixel) => pixel.unwritten.clone(),
        // At most eight targets, so each index fits a byte.
        None => (0..state.targets.len()).map(|t| t as u8).collect(),
    }
}

/// `carried` with no write to the render targets the pixel entry leaves
/// `unwritten`: the console's pixel exports nothing to them, so they keep
/// what they hold. Masking one needs each target's own blend state.
fn unwritten_masked(carried: &Carried, unwritten: &[u8]) -> Carried {
    let mut masked = *carried;
    if unwritten.is_empty() {
        return masked;
    }
    let blend = &mut masked.blend;
    if !blend.independent {
        blend.targets = [blend.targets[0]; MAX_RENDER_TARGETS];
        blend.independent = true;
    }
    for &target in unwritten {
        if let Some(t) = blend.targets.get_mut(usize::from(target)) {
            t.write_mask = 0;
        }
    }
    masked
}

/// The vertex (for a `mesh` pipeline, mesh) and pixel entries of a
/// pipeline's code drawing with `state` and the number of its
/// description, or the line on why they are not made. With no `pixel`
/// code the entries are lowered for no target, so every state shares
/// them. Entries are made with the numbered input `layout` of the first
/// pipeline of their code to be inserted, and its plan and number are kept
/// with them under the same lock, so a pipeline made at once on another
/// thread cannot claim them. They are lowered with the lock free.
fn entries_of(
    vertex: Shader,
    pixel: Option<Shader>,
    layout: Option<&(usize, InputLayout)>,
    state: &State,
    mesh: bool,
) -> Result<(Arc<Entries>, usize), String> {
    // Dual-source blending reads a second colour from the pixel's target 1
    // export into the one bound target, so the pixel is lowered as if a
    // second target of its format were bound.
    let dual = state.carried.as_ref().is_ok_and(|c| dual_source(&c.blend));
    let doubled;
    let no_targets = Vec::new();
    let targets = if pixel.is_none() {
        &no_targets
    } else if dual {
        let [first] = state.targets[..] else {
            return Err(format!(
                "draw entries: dual-source blend with {} targets",
                state.targets.len()
            ));
        };
        doubled = vec![first, first];
        &doubled
    } else {
        &state.targets
    };
    let no_code = "draw entries: no readable code";
    let read = |(at, read): Shader| read.map(|(bytes, hash)| (at, bytes, hash)).ok_or(no_code);
    let vertex = read(vertex)?;
    let pixel = pixel.map(read).transpose()?;
    let formats: Option<Vec<_>> = targets.iter().map(|&f| export_format(f)).collect();
    let formats = formats.ok_or_else(|| {
        format!("draw entries: a target format of {targets:?} has no export format")
    })?;
    let lock = || DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
    let key = (vertex.2, pixel.as_ref().map(|p| p.2), targets.clone(), mesh);
    let seen = lock().entries.get(&key).cloned();
    // Lowered with the lock free, so other threads' pipelines are not held
    // behind it (run 119: up to 16,466 new pairs in the long tick).
    let mut lowerings = None;
    let made = seen.is_none().then(|| {
        let integer = integer_targets(targets);
        fn code((_, bytes, hash): &(Blob, Vec<u8>, CodeHash)) -> ReadCode<'_> {
            ReadCode { bytes, hash: *hash }
        }
        let (made, lowered) = timed(Work::DrawEntries, || {
            lowered_entries(
                code(&vertex),
                pixel.as_ref().map(code),
                &formats,
                integer,
                layout,
                mesh,
            )
        });
        lowerings = Some(lowered);
        made
    });
    let mut draws = lock();
    if let Some((vertex, pixel)) = lowerings {
        let counted = &mut draws.lowerings;
        counted.pairs += 1;
        counted.vertices += usize::from(vertex);
        counted.pixels += usize::from(pixel);
    }
    let fresh = !draws.entries.contains_key(&key);
    // Not keyed on the layout (design vertex-fetch.md F3): the entries are
    // made with the first one inserted, and no description renumbers. A
    // pair lowered by two threads at once keeps the first thread's.
    let entries = draws
        .entries
        .entry(key)
        .or_insert_with(|| made.or(seen).expect("made when not seen"));
    let entries = entries.clone()?;
    if fresh {
        let at = Arc::as_ptr(&entries) as usize;
        let plan = planned(&entries.0.inputs, layout).map(|planned| planned.map(|(_, f)| f));
        draws.plans.insert(at, plan);
        draws.layouts.insert(at, layout.map(|(n, _)| *n));
    }
    let number = draws.number(&entries, state);
    Ok((entries, number))
}

/// The entries of `vertex` and `pixel` code (none for a pipeline with no
/// pixel shader, whose pixel half is not lowered) drawing to export `formats`
/// with the numbered input `layout`, as [`draw_entries`] makes them, or the
/// line on why not; and whether its vertex and pixel halves were lowered
/// here rather than shared. For a `mesh` pipeline the vertex half is the
/// mesh entry of its primitive code ([`mesh_entry`]), cached apart
/// ([`MESHES`]), and `layout` is not read. Each half is lowered once and shared by every
/// pair with the same code (run 137: 43% fewer lowerings), with the lock
/// free; of two threads lowering the same half at once, the first to
/// insert wins.
///
/// [`draw_entries`]: anaconda_shader::container::draw_entries
fn lowered_entries(
    vertex: ReadCode<'_>,
    pixel: Option<ReadCode<'_>>,
    formats: &[ColourFormat],
    integer: u8,
    layout: Option<&(usize, InputLayout)>,
    mesh: bool,
) -> (Result<Arc<Entries>, String>, (bool, bool)) {
    let mut lowered = (false, false);
    let ((vertex, handed_on), _) = if mesh {
        first_seen_unlocked(&MESHES, vertex.hash, |_| {
            lowered.0 = true;
            let lower = |code: &[u8]| mesh_entry(code, step_limits());
            let (entry, handed_on) = lower(vertex.bytes);
            let again = relower(vertex, move |code| lower(code).0.ok());
            (
                (entry.map(|e| Held::kept(e, Some(again))), handed_on),
                Vec::new(),
            )
        })
    } else {
        let key = (vertex.hash, layout.map(|(n, _)| *n));
        first_seen_unlocked(&VERTICES, key, |_| {
            lowered.0 = true;
            let layout = layout.map(|(_, layout)| layout.clone());
            let (entry, handed_on) = vertex_entry(vertex.bytes, layout.as_ref(), step_limits());
            let again = relower(vertex, move |code| {
                vertex_entry(code, layout.as_ref(), step_limits()).0.ok()
            });
            (
                (entry.map(|e| Held::kept(e, Some(again))), handed_on),
                Vec::new(),
            )
        })
    };
    let pixel = pixel.map(|pixel| {
        let key = (pixel.hash, formats.to_vec(), integer, handed_on);
        let (made, _) = first_seen_unlocked(&PIXELS, key, |(_, formats, integer, handed_on)| {
            lowered.1 = true;
            let (formats, integer, handed_on) = (formats.clone(), *integer, handed_on.clone());
            let lower = move |code: &[u8]| {
                pixel_entry(code, &formats, integer, handed_on.clone(), step_limits())
            };
            let entry = lower(pixel.bytes);
            let again = relower(pixel, move |code| lower(code).ok());
            (entry.map(|e| Held::kept(e, Some(again))), Vec::new())
        });
        made
    });
    let made = match (vertex, pixel) {
        (Ok(vertex), None) => Ok(Arc::new(entries(vertex, None))),
        (Ok(vertex), Some(Ok(pixel))) => Ok(Arc::new(entries(vertex, Some(pixel)))),
        (vertex, pixel) => Err(entries_line(
            vertex.as_ref().map(|v| &v.entry),
            pixel.as_ref().map(|p| p.as_ref().map(|p| &p.entry)),
        )),
    };
    (made, lowered)
}

/// Shader code read from the title for a pipeline: the bytes and their
/// hash.
#[derive(Clone, Copy)]
struct ReadCode<'a> {
    bytes: &'a [u8],
    hash: CodeHash,
}

/// Lowers a half again from a copy of its code kept when it was first
/// lowered ([`kept_code`]), as the title may since have freed or reused its
/// own: for a text dropped for [`draw_text_bound`] that the host asks for.
/// Counted `Hatch::DrawTextRebuilt`, or `Hatch::DrawTextLost` when the
/// lowering fails, in the run it was made in: a compile worker, in no run,
/// may lower it (step 67.13). The lowering is deterministic, so the same
/// code gives the same text.
type Relower = Arc<dyn Fn() -> Option<DrawEntry> + Send + Sync>;

/// The [`Relower`] of `code` by `lower`.
fn relower(
    code: ReadCode<'_>,
    lower: impl Fn(&[u8]) -> Option<DrawEntry> + Send + Sync + 'static,
) -> Relower {
    let kept = kept_code(code);
    let made_in = with_run(|r| Arc::clone(&r.hatches));
    Arc::new(move || {
        let entry = lower(kept.bytes());
        let hatch = if entry.is_some() {
            Hatch::DrawTextRebuilt
        } else {
            Hatch::DrawTextLost
        };
        match &made_in {
            Some(hatches) => hatches.add(hatch),
            None => {
                with_run(|r| r.hatches.add(hatch));
            }
        }
        entry
    })
}

/// The code kept for lowering again, by hash, shared by every half lowered
/// from it; an entry whose code is gone is pruned once the map has grown to
/// [`KeptCodes::prune_at`].
#[derive(Default)]
struct KeptCodes {
    codes: HashMap<CodeHash, std::sync::Weak<KeptCode>>,
    prune_at: usize,
}

/// Entries [`KeptCodes`] holds before its first pruning.
const KEPT_CODES_PRUNED_FROM: usize = 1024;

/// The kept copy of `code`: the one another half of it keeps, or a new
/// one. Not bounded by [`draw_text_bound`]: a bound would drop code that a
/// text needs again, which is the loss this keeps from happening; the code
/// is dropped with the last text made from it to be released, and is
/// counted on the `[measure] memory` line (§12.4 step 66).
fn kept_code(code: ReadCode<'_>) -> Arc<KeptCode> {
    static KEPT: OnceLock<Mutex<KeptCodes>> = OnceLock::new();
    let mut kept = KEPT
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(live) = kept
        .codes
        .get(&code.hash)
        .and_then(std::sync::Weak::upgrade)
    {
        return live;
    }
    if kept.codes.len() >= kept.prune_at {
        kept.codes.retain(|_, code| code.strong_count() > 0);
        kept.prune_at = (2 * kept.codes.len()).max(KEPT_CODES_PRUNED_FROM);
    }
    let made = Arc::new(KeptCode::new(code.bytes));
    kept.codes.insert(code.hash, Arc::downgrade(&made));
    made
}

/// Switch bounding the MiB of draw entry text kept (docs/shader-draw-form.md
/// §12.4 step 66).
const DRAW_TEXT_SWITCH: &str = "ANACONDA_DRAW_TEXT_MIB";

/// The MiB [`DRAW_TEXT_SWITCH`] keeps by default, also read for 0.
const DRAW_TEXT_MIB_DEFAULT: u64 = 192;

/// The bytes of draw entry text this run keeps ([`ShaderText::rebuildable`])
/// as [`DRAW_TEXT_SWITCH`] gives them, read once.
fn draw_text_bound() -> usize {
    static BOUND: OnceLock<usize> = OnceLock::new();
    *BOUND.get_or_init(|| mib_bound(DRAW_TEXT_SWITCH, DRAW_TEXT_MIB_DEFAULT))
}

/// Bytes of HLSL the draw entries made so far hold until the host has
/// compiled them, and what the bound on them did, for the `[measure]
/// memory` line (§12.4 step 66).
pub fn draw_text_counts() -> anaconda_memory::TextCounts {
    anaconda_memory::text_counts()
}

/// The line on the draw entry halves lowered and shared so far, once every
/// [`LOWERINGS_LOGGED_EVERY`] pairs lowered.
fn lowerings_said() -> Option<String> {
    let mut draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
    draws.lowerings.said()
}

/// The export format a pixel shader writes a render target of the DXGI
/// `format` with: the 32-bit float formats channel for channel, and the
/// float and normalised ones of at most 16 bits a channel as half floats.
/// Of the integer formats, the 32-bit ones are written as their export's
/// dwords ([`integer_targets`]); the narrower ones have none yet.
// shortcut: assumed, not read from the console's pipeline state; a wrong
// one is counted as an export with no meaning when the entry runs. Read the
// export formats when a real shader needs them (§8 step 7).
fn export_format(format: u32) -> Option<ColourFormat> {
    Some(match format {
        // R32G32B32A32_FLOAT, R32G32B32A32_UINT
        2 | INTEGER_ABGR32 => ColourFormat::Abgr32,
        // R32G32_FLOAT
        16 => ColourFormat::Gr32,
        // R32_FLOAT, R32_UINT
        41 | INTEGER_R32 => ColourFormat::R32,
        // R16G16B16A16_FLOAT, R10G10B10A2_UNORM, R11G11B10_FLOAT,
        // R8G8B8A8_UNORM(_SRGB), R16G16_FLOAT, R8G8_UNORM, R16_FLOAT,
        // R8_UNORM, A8_UNORM, B5G5R5A1_UNORM, B8G8R8A8_UNORM(_SRGB)
        10 | 24 | 26 | 28 | 29 | 34 | 49 | 54 | 61 | 65 | 86 | 87 | 91 => ColourFormat::Abgr16Float,
        // R16_UNORM, unblended as AMD's drivers export it.
        56 => ColourFormat::Abgr16Unorm,
        // R16_UINT, R8_UINT: 8-bit integers too are exported as 16-bit.
        INTEGER_R16 | INTEGER_R8 => ColourFormat::Abgr16Uint,
        _ => return None,
    })
}

/// DXGI's R32G32B32A32_UINT (run 204: 474 pipelines bind one).
const INTEGER_ABGR32: u32 = 3;
/// DXGI's R32_UINT (run 204: 300 pipelines).
const INTEGER_R32: u32 = 42;
/// DXGI's R16_UINT and R8_UINT.
const INTEGER_R16: u32 = 57;
const INTEGER_R8: u32 = 62;

/// Bit `n` set for each target `n` of the DXGI `targets` that is an
/// integer format: its pixel entry hands it the export's bits.
fn integer_targets(targets: &[u32]) -> u8 {
    (0u8..8)
        .zip(targets)
        .filter(|(_, f)| [INTEGER_ABGR32, INTEGER_R32, INTEGER_R16, INTEGER_R8].contains(f))
        .fold(0, |mask, (n, _)| mask | 1 << n)
}

/// Each distinct compute program's number, how many were seen before it,
/// by the hash of its code.
static COMPUTE_PROGRAMS: Mutex<BTreeMap<CodeHash, usize>> = Mutex::new(BTreeMap::new());

/// The number of the code of `hash` in `programs`, given it now when it
/// is new, and whether it is.
fn program_number(programs: &mut BTreeMap<CodeHash, usize>, hash: CodeHash) -> (usize, bool) {
    if let Some(&number) = programs.get(&hash) {
        return (number, false);
    }
    let number = programs.len();
    programs.insert(hash, number);
    (number, true)
}

/// What each compute program's entry is, whether its writes are named by
/// its tables, and what the queue and replay read of its tables
/// ([`compute_form`]), by its number.
static COMPUTE_FORMS: Mutex<BTreeMap<usize, ComputeForm>> = Mutex::new(BTreeMap::new());

/// A compute program's bind, and what its list keeps for it
/// ([`recorded::Recording::set_program_slots`]).
pub(crate) type ComputeForm = (recorded::ComputePipeline, recorded::ProgramSlots);

/// Each made compute entry ([`compute_form`]) the host has not taken yet
/// ([`Described::compute`]), by its program's number.
static COMPUTE_ENTRIES: Mutex<ComputeEntries> = Mutex::new(ComputeEntries::new());

/// Switch bounding the MiB of untaken compute entries kept
/// (docs/shader-draw-form.md §12.4 step 66).
const COMPUTE_ENTRIES_SWITCH: &str = "ANACONDA_COMPUTE_ENTRIES_MIB";

/// The MiB [`COMPUTE_ENTRIES_SWITCH`] keeps by default, also read for a
/// value of 0: there is no unbounded setting, so no old path to keep.
const COMPUTE_ENTRIES_MIB_DEFAULT: u64 = 96;

/// Bytes in a MiB.
const BYTES_PER_MIB: u64 = 1 << 20;

/// The bytes kept for a switch value of `mib`, `default` MiB for 0.
fn bound_of(mib: u64, default: u64) -> usize {
    let mib = if mib == 0 { default } else { mib };
    usize::try_from(mib.saturating_mul(BYTES_PER_MIB)).unwrap_or(usize::MAX)
}

/// The bytes the MiB switch `name` keeps, `default` MiB for 0. Switches
/// that do not read keep the default: the host has refused them at its
/// start.
fn mib_bound(name: &str, default: u64) -> usize {
    let mib = anaconda_switch::Switches::from_env().map_or(default, |s| s.count(name));
    bound_of(mib, default)
}

/// The bytes of untaken compute entries this run keeps, as
/// [`COMPUTE_ENTRIES_SWITCH`] gives them, read once.
fn entries_bound() -> usize {
    static BOUND: OnceLock<usize> = OnceLock::new();
    *BOUND.get_or_init(|| mib_bound(COMPUTE_ENTRIES_SWITCH, COMPUTE_ENTRIES_MIB_DEFAULT))
}

/// An untaken compute program's entry, or its code alone once the entry
/// was dropped for the bound, to lower it again when the host asks.
#[derive(Debug)]
enum Untaken {
    Made(Box<ComputeEntry>, Arc<[u8]>),
    Evicted(Arc<[u8]>),
}

/// What [`ComputeEntries::take`] gives: the made entry, or the code of an
/// entry dropped for the bound, to be lowered again.
#[derive(Debug)]
enum Taken {
    Made(Box<ComputeEntry>),
    Evicted(Arc<[u8]>),
}

/// How many made compute entries the host has not taken and what they
/// hold, for the run's measure lines ([`compute_entries_left`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeEntriesLeft {
    /// Made entries kept.
    pub entries: usize,
    /// Bytes of HLSL they hold.
    pub hlsl: usize,
    /// Bytes of program dwords they hold, kept for replay's slot survey.
    pub program: usize,
    /// Bytes of shape tables the host uploads to buffers (§12.4 step 36).
    pub tables: usize,
    /// Bytes of title code kept to lower an entry again, made or dropped.
    pub code: usize,
    /// Entries dropped for the bound so far.
    pub evicted: u64,
    /// Dropped entries the host asked for, lowered a second time.
    pub rebuilt: u64,
}

/// Untaken compute entries by program number, kept under a bound of bytes
/// (docs/shader-draw-form.md §12.4 step 66), with the bytes they hold kept
/// as they change, so the run's measure line walks no map.
#[derive(Debug)]
struct ComputeEntries {
    by_program: BTreeMap<usize, Untaken>,
    /// The programs whose entry is made, oldest insert first.
    order: VecDeque<usize>,
    left: ComputeEntriesLeft,
}

/// The bytes of HLSL, program dwords and shape tables `entry` holds.
fn entry_bytes(entry: &ComputeEntry) -> (usize, usize, usize) {
    (
        entry.hlsl.capacity(),
        std::mem::size_of_val(entry.program.as_slice()),
        std::mem::size_of_val(entry.shape_image.as_slice()),
    )
}

impl ComputeEntries {
    /// None yet.
    const fn new() -> ComputeEntries {
        ComputeEntries {
            by_program: BTreeMap::new(),
            order: VecDeque::new(),
            left: ComputeEntriesLeft {
                entries: 0,
                hlsl: 0,
                program: 0,
                tables: 0,
                code: 0,
                evicted: 0,
                rebuilt: 0,
            },
        }
    }

    /// The bytes the made entries hold.
    fn made_bytes(&self) -> usize {
        self.left.hlsl + self.left.program + self.left.tables
    }

    /// Counts `entry`'s bytes in (`sign` true) or out.
    fn count(&mut self, entry: &ComputeEntry, sign: bool) {
        let (hlsl, program, tables) = entry_bytes(entry);
        let left = &mut self.left;
        if sign {
            (left.hlsl, left.program, left.tables) = (
                left.hlsl + hlsl,
                left.program + program,
                left.tables + tables,
            );
            left.entries += 1;
        } else {
            (left.hlsl, left.program, left.tables) = (
                left.hlsl - hlsl,
                left.program - program,
                left.tables - tables,
            );
            left.entries -= 1;
        }
    }

    /// Takes compute program `program`'s entry or code out, with its
    /// bytes; None when none is kept.
    fn remove(&mut self, program: usize) -> Option<Taken> {
        let untaken = self.by_program.remove(&program)?;
        Some(match untaken {
            Untaken::Made(entry, code) => {
                self.count(&entry, false);
                self.left.code -= code.len();
                // shortcut: a linear scan of the made programs, a few
                // thousand at most and on a take, not a create; keep a
                // position map if a run shows takes in the profile.
                if let Some(at) = self.order.iter().position(|&p| p == program) {
                    self.order.remove(at);
                }
                Taken::Made(entry)
            }
            Untaken::Evicted(code) => {
                self.left.code -= code.len();
                Taken::Evicted(code)
            }
        })
    }

    /// Keeps `entry`, lowered from `code`, as compute program `program`'s,
    /// in place of any before; then drops the oldest made entries, keeping
    /// their code, until those left hold at most `bound` bytes. The entry
    /// just kept is never dropped, so one larger than the bound stays.
    fn insert(&mut self, program: usize, entry: ComputeEntry, code: Arc<[u8]>, bound: usize) {
        self.remove(program);
        self.count(&entry, true);
        self.left.code += code.len();
        self.by_program
            .insert(program, Untaken::Made(Box::new(entry), code));
        self.order.push_back(program);
        self.trim(bound, 1);
    }

    /// Drops the oldest made entries, keeping their code, until those left
    /// hold at most `bound` bytes or only the newest `keep` are left.
    fn trim(&mut self, bound: usize, keep: usize) {
        while self.made_bytes() > bound && self.order.len() > keep {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            let Some(Untaken::Made(entry, code)) = self.by_program.remove(&oldest) else {
                unreachable!("the order holds only made programs");
            };
            self.count(&entry, false);
            self.by_program.insert(oldest, Untaken::Evicted(code));
            self.left.evicted += 1;
        }
    }

    /// Compute program `program`'s entry, or the code of an entry dropped
    /// for the bound (counted rebuilt: the caller lowers it again), taken
    /// out; None when none is kept.
    fn take(&mut self, program: usize) -> Option<Taken> {
        let taken = self.remove(program)?;
        if matches!(taken, Taken::Evicted(_)) {
            self.left.rebuilt += 1;
        }
        Some(taken)
    }
}

/// How many made compute entries the host has not taken and what they
/// hold, for the run's measure line: entries of programs the host never
/// asks for stay held for the run, up to [`COMPUTE_ENTRIES_SWITCH`].
pub fn compute_entries_left() -> ComputeEntriesLeft {
    COMPUTE_ENTRIES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .left
}

/// Drops every made compute entry the host has not taken, keeping its
/// code to lower it again if asked for (counted rebuilt, as past the
/// bound): what the RAM cap sheds (§12.4 step 67.8). Returns the bytes of
/// entries dropped.
pub fn shed_compute_entries() -> usize {
    let mut entries = COMPUTE_ENTRIES
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let before = entries.made_bytes();
    entries.trim(0, 0);
    before - entries.made_bytes()
}

/// The bytes the untaken compute entries hold, their HLSL, program dwords,
/// shape tables and kept code together, for the `[measure] memory` line;
/// `None`, without waiting, while another thread holds them.
pub fn compute_entries_bytes() -> Option<usize> {
    anaconda_memory::if_free(&COMPUTE_ENTRIES, |entries| {
        entries.made_bytes() + entries.left.code
    })
}

/// Compute programs whose entry and launch lines are logged whatever they
/// are; after them only a made program's, or one the dump switch names.
const COMPUTE_PROGRAMS_LOGGED: u64 = 64;

/// Compute programs seen so far, by what their entry came to: a run of
/// thousands of programs logs a tally instead of two lines each (compute
/// replay plan D).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ComputeTally {
    programs: u64,
    made: u64,
    group_shared: u64,
    undescribed: u64,
}

impl ComputeTally {
    /// None seen.
    const fn new() -> ComputeTally {
        ComputeTally {
            programs: 0,
            made: 0,
            group_shared: 0,
            undescribed: 0,
        }
    }

    /// Counts a program of `form`, and says whether its lines are logged:
    /// for the first [`COMPUTE_PROGRAMS_LOGGED`], a made one, or one the
    /// dump switch `named`. With it the tally line, when the count reaches
    /// [`COMPUTE_PROGRAMS_LOGGED`] and each time it doubles after.
    fn count(&mut self, form: recorded::ComputeForm, named: bool) -> (bool, Option<String>) {
        use recorded::ComputeForm::{GroupShared, Undescribed, Waves};
        self.programs += 1;
        match form {
            Waves => self.made += 1,
            GroupShared => self.group_shared += 1,
            Undescribed => self.undescribed += 1,
        }
        let n = self.programs;
        let logged = n <= COMPUTE_PROGRAMS_LOGGED || form == Waves || named;
        let tally = (n >= COMPUTE_PROGRAMS_LOGGED && n.is_power_of_two()).then(|| {
            format!(
                "compute programs so far {n}: made {}, group shared {}, undescribed {}",
                self.made, self.group_shared, self.undescribed
            )
        });
        (logged, tally)
    }
}

/// The compute programs seen in this process ([`ComputeTally`]).
static COMPUTE_TALLY: Mutex<ComputeTally> = Mutex::new(ComputeTally::new());

/// The form of compute program `program`, whose code is `code`: its entry
/// is lowered once a program (`anaconda_shader::container::compute_entry`,
/// compute replay plan C3), with the lock free, and a made one is kept in
/// [`COMPUTE_ENTRIES`] for the host (plan step C4); with it, at that first
/// time, the line on it: what stops its waves, or why it is not made; and
/// a short line on its launch (threads a group, user-SGPR rows by kind,
/// the launch map), made or not, so a run shows them without
/// `ANACONDA_SHADER_SURVEY` (compute replay plan E). Past the first
/// programs both lines are kept to the made ones and the dumped ones, and
/// a tally is logged instead ([`ComputeTally`]); a dumped program's raw
/// rows are logged too (plan D). The pipeline returned says too what a
/// refused dispatch of it may write ([`program_writes`],
/// docs/shader-draw-form.md §12.4 step 18), and whether its entry
/// gathers from an assumed depth pyramid (§12.4 step 24), reads 0 for a
/// scalar dword past its bound (§12.4 step 32) or runs on an LDS of the
/// assumed size (§12.4 step 35).
fn compute_form(program: usize, code: &[u8]) -> (ComputeForm, Vec<String>) {
    first_seen_unlocked(&COMPUTE_FORMS, program, |&program| {
        let entry = timed(Work::ComputeEntry, || compute_entry(code, step_limits()));
        let line = format!("compute program {program}: {}", compute_line(&entry));
        // Read before the entry moves into the host's keeping.
        let depth_assumed = entry.as_ref().is_ok_and(|entry| entry.depth_assumed);
        let past_bound_zero = entry.as_ref().is_ok_and(|entry| entry.past_bound_zero);
        let lds_assumed = entry.as_ref().is_ok_and(|entry| entry.lds_assumed);
        let form = match entry {
            Ok(mut entry) => {
                // Lowered into twice its length: kept for long, so only
                // what it holds (§12.4 step 66).
                entry.hlsl.shrink_to_fit();
                COMPUTE_ENTRIES
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(program, entry, Arc::from(code), entries_bound());
                recorded::ComputeForm::Waves
            }
            Err(ComputeNotMade::Undescribed(_)) => recorded::ComputeForm::Undescribed,
            Err(ComputeNotMade::GroupShared(_)) => recorded::ComputeForm::GroupShared,
        };
        let named = dumped_programs().0.contains(&program);
        let (logged, tally) = COMPUTE_TALLY
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .count(form, named);
        // Stores are named through every slot a mask has a bit for: the
        // queue reads as many as the rows name, and a bit past those read
        // is unknown (§12.4 step 41).
        let code_writes = timed(Work::ComputeWrites, || {
            compute_writes(code, SlotMask::BYTES)
        });
        let mut lines = Vec::new();
        lines.extend(
            slots_past_read(&code_writes.slots_named)
                .map(|past| format!("compute program {program}: {past}")),
        );
        if logged {
            let launch = compute_launch_line(code);
            let launch = format!("compute program {program}: {launch}, {code_writes}");
            lines.extend([line, launch]);
        }
        if named {
            lines.push(format!(
                "compute program {program}: {}",
                compute_rows_line(code)
            ));
        }
        lines.extend(tally);
        let (writes, write_slots) =
            program_writes(code_writes.slots.ok(), partial_writers().contains(&program));
        let pipeline = recorded::ComputePipeline {
            program,
            form,
            writes,
            view_heap: code_writes.view_heap,
            depth_assumed,
            past_bound_zero,
            lds_assumed,
        };
        let slots = recorded::ProgramSlots {
            write_slots,
            slots_named: code_writes.slots_named,
        };
        ((pipeline, slots), lines)
    })
}

/// The line on the tables whose rows name a slot past the most the queue
/// reads of a table ([`SLOTS_READ_MOST`]), each by its highest slot
/// named, or `None` when none does: those slots stay unread.
fn slots_past_read(named: &SlotsNamed) -> Option<String> {
    let past: Vec<_> = named
        .iter()
        .enumerate()
        .filter(|&(_, &count)| usize::from(count) > SLOTS_READ_MOST)
        .map(|(parameter, count)| format!("table {parameter} slot {}", count - 1))
        .collect();
    (!past.is_empty()).then(|| {
        format!(
            "rows name {}, past the {SLOTS_READ_MOST} slots read of a table: those stay unread",
            past.join(", ")
        )
    })
}

/// What a refused dispatch of a program may write: what its tables name
/// when `named`, in part when the owner `accepted` it as a partial writer
/// (`ANACONDA_PARTIAL_WRITERS`); else not known, an accepted one's marked
/// so, since replay skips its dispatches refused for their group-shared
/// form (docs/shader-draw-form.md §12.4 step 28). With it the masks of
/// the table slots it stores through, `slots`, a table each, or all 0
/// when not named (steps 33 and 34).
fn program_writes(
    slots: Option<WriteSlots>,
    accepted: bool,
) -> (recorded::ProgramWrites, WriteSlots) {
    let writes = match (slots.is_some(), accepted) {
        (false, false) => recorded::ProgramWrites::Unknown,
        (false, true) => recorded::ProgramWrites::PartlyUnknown,
        (true, false) => recorded::ProgramWrites::Named,
        (true, true) => recorded::ProgramWrites::Partly,
    };
    (writes, slots.unwrap_or_default())
}

/// Switch naming the compute programs the owner accepts as partial
/// writers: their group-shared dispatches leave what they name fresh, or
/// stale nothing when their writes are not named.
const PARTIAL_WRITERS_SWITCH: &str = "ANACONDA_PARTIAL_WRITERS";

/// The compute programs [`PARTIAL_WRITERS_SWITCH`] names, read once. A
/// value that does not parse is logged and names none.
fn partial_writers() -> &'static BTreeSet<usize> {
    static PARTIAL: OnceLock<BTreeSet<usize>> = OnceLock::new();
    PARTIAL.get_or_init(|| {
        let Ok(switches) = anaconda_switch::Switches::from_env() else {
            return BTreeSet::new();
        };
        let text = switches.text(PARTIAL_WRITERS_SWITCH).unwrap_or("");
        anaconda_switch::numbers(PARTIAL_WRITERS_SWITCH, text).unwrap_or_else(|e| {
            eprintln!("[shader] {e}; no compute program is a partial writer");
            BTreeSet::new()
        })
    })
}

/// Switch naming the compute programs whose code is written to the log
/// folder.
const DUMP_COMPUTE_SWITCH: &str = "ANACONDA_DUMP_COMPUTE";

/// The compute programs [`DUMP_COMPUTE_SWITCH`] names and the folder they
/// go to, read once. A value that does not parse is logged and names none.
fn dumped_programs() -> &'static (BTreeSet<usize>, std::path::PathBuf) {
    static DUMPED: OnceLock<(BTreeSet<usize>, std::path::PathBuf)> = OnceLock::new();
    DUMPED.get_or_init(|| {
        let Ok(switches) = anaconda_switch::Switches::from_env() else {
            return Default::default();
        };
        let text = switches.text(DUMP_COMPUTE_SWITCH).unwrap_or("");
        let programs = anaconda_switch::numbers(DUMP_COMPUTE_SWITCH, text).unwrap_or_else(|e| {
            eprintln!("[shader] {e}; no compute program is written");
            BTreeSet::new()
        });
        let program = std::env::current_exe().unwrap_or_default();
        (programs, anaconda_switch::log_dir(&switches, &program))
    })
}

/// Writes compute program `number`'s `code` to the log folder as
/// `compute-program-N.bin` when [`DUMP_COMPUTE_SWITCH`] names it, and logs
/// where; a failure is logged and nothing else changes. The title's own
/// bytes: the folder is local, never git (DATA-RULES.md).
fn dump_compute(number: usize, code: &[u8]) {
    let (programs, dir) = dumped_programs();
    if !programs.contains(&number) {
        return;
    }
    let path = dir.join(format!("compute-program-{number}.bin"));
    match std::fs::write(&path, code) {
        Ok(()) => eprintln!(
            "[shader] compute program {number}: code written to {}",
            path.display()
        ),
        Err(e) => eprintln!(
            "[shader] compute program {number}: cannot write {}: {e}",
            path.display()
        ),
    }
}

/// The line for the shader of a compute pipeline description, and its
/// program's number and form ([`compute_form`]), `None` when its code
/// cannot be read.
pub(crate) fn of_compute(description: &[u8]) -> (String, Option<ComputeForm>) {
    let field = |at: usize| {
        let bytes = description.get(at..at + 8)?;
        Some(u64::from_le_bytes(bytes.try_into().expect("eight bytes")))
    };
    let code = field(COMPUTE_CODE_AT).zip(field(COMPUTE_CODE_AT + 8));
    let (address, len) = code.unwrap_or_default();
    let code = title_bytes(address, len);
    // Hashed once, for the program's number and the report.
    let hash = code.as_deref().map(CodeHash::of);
    let program = code.as_deref().zip(hash).map(|(code, hash)| {
        let mut programs = COMPUTE_PROGRAMS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (number, new) = program_number(&mut programs, hash);
        if new {
            dump_compute(number, code);
        }
        number
    });
    let form = program.zip(code.as_deref());
    let form = form.map(|(program, code)| compute_form(program, code));
    let (line, first) = of_read(Stage::Compute, address, len, code.as_deref().zip(hash));
    // shortcut: the caller logs the one line it is given, so the first-seen
    // lines go out here under the caller's tag; return them all and print
    // them at the caller when the device module is next changed.
    for first in first {
        eprintln!("[shader] {first}");
    }
    // A line of its own, as the line above is the same for every stage.
    if let Some(program) = program {
        eprintln!("[shader] compute program {program}: {len:#x} bytes at {address:#x}");
    }
    let compute = form.map(|((pipeline, slots), first)| {
        for line in first {
            eprintln!("[shader] {line}");
        }
        if pipeline.form != recorded::ComputeForm::Waves {
            // As a draw pipeline whose entries are not made: counted only
            // where the run's GPU makes pipelines.
            with_run(|r| {
                if r.gpu().is_some_and(|gpu| gpu.makes_draw_pipelines()) {
                    r.hatches.add(Hatch::PipelineMissing);
                }
            });
        }
        (pipeline, slots)
    });
    (line, compute)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A held text's content, for a test to compare.
    fn text_of(text: &ShaderText) -> String {
        text.text().expect("not released").to_string()
    }

    /// An unwritten target's writes are masked, its blend made its own
    /// first; the others keep theirs.
    #[test]
    fn unwritten_targets_are_masked_and_the_rest_kept() {
        let mut shared = anaconda_pipeline::OPAQUE;
        shared.blend.independent = false;
        shared.blend.targets[0].write_mask = 0xf;
        assert_eq!(unwritten_masked(&shared, &[]), shared);
        let masked = unwritten_masked(&shared, &[1, 9]);
        assert!(masked.blend.independent);
        let masks: Vec<u8> = masked.blend.targets.iter().map(|t| t.write_mask).collect();
        assert_eq!(masks, [0xf, 0, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf]);
    }

    /// An unaligned range of the most pages, as a served view of 64 KiB
    /// spans, answers from the working set once its pages are touched; one
    /// page more goes to the region query.
    #[cfg(windows)]
    #[test]
    fn the_most_resident_pages_answer_from_the_working_set() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        let pages = RESIDENT_PAGES_MAX + 1;
        let page = PAGE_BYTES as usize;
        // SAFETY: a fresh allocation, released below.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * page,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as u64;
        assert_ne!(at, 0);
        // SAFETY: inside the allocation above.
        unsafe { std::ptr::write_bytes(at as *mut u8, 1, pages * page) };
        let readable = |p: u32| p != 0;
        let start = at + 8;
        let most = start + (RESIDENT_PAGES_MAX as u64 - 1) * PAGE_BYTES;
        assert_eq!(resident_pages(start, most, &readable), Some(true));
        let past = start + RESIDENT_PAGES_MAX as u64 * PAGE_BYTES;
        assert_eq!(
            resident_pages(start, past, &readable),
            None,
            "one page more"
        );
        assert!(title_readable(start, past - start), "by region");
        // SAFETY: the allocation above, no longer used.
        assert_ne!(unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) }, 0);
    }

    /// A resident page and one not yet touched are checked alike: by the
    /// working set and by region. A read-only or guard page is refused
    /// either way.
    #[cfg(windows)]
    #[test]
    fn writable_is_the_same_for_resident_and_untouched_pages() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
        };
        const PAGES: usize = 3;
        let page = PAGE_BYTES as usize;
        // SAFETY: a fresh allocation, released below.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGES * page,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as u64;
        assert_ne!(at, 0);
        let all = (PAGES * page) as u64;
        for touched in [false, true] {
            assert!(title_writable(at, all), "touched {touched}");
            assert!(title_writable(at + 8, 8), "touched {touched}");
            // SAFETY: inside the allocation above.
            unsafe { std::ptr::write_bytes(at as *mut u8, 1, PAGES * page) };
        }
        let last = at + 2 * PAGE_BYTES;
        for protection in [PAGE_READONLY, PAGE_READWRITE | PAGE_GUARD] {
            let mut old = 0;
            // SAFETY: the last page of the allocation above.
            assert_ne!(
                unsafe { VirtualProtect(last as *const _, page, protection, &mut old) },
                0
            );
            assert!(!title_writable(at, all), "{protection:#x}");
            assert!(!title_writable(last, 8), "{protection:#x}");
            assert!(title_writable(at, 2 * PAGE_BYTES), "{protection:#x}");
        }
        // A write lands where the page is writable and is refused where
        // it is read-only, the protection left as it was.
        assert!(title_write(at + 8, &7u64.to_le_bytes()));
        // SAFETY: inside the allocation above, just written.
        assert_eq!(unsafe { ((at + 8) as *const u64).read_volatile() }, 7);
        let mut old = 0;
        // SAFETY: the last page of the allocation above.
        assert_ne!(
            unsafe { VirtualProtect(last as *const _, page, PAGE_READONLY, &mut old) },
            0
        );
        assert!(!title_write(last, &7u64.to_le_bytes()));
        // SAFETY: the read-only page above.
        assert_eq!(
            unsafe { (last as *const u64).read_volatile() },
            0x0101_0101_0101_0101
        );
        // A range past the top of the address space.
        assert!(!title_writable(u64::MAX - 1, 4));
        // SAFETY: the allocation above, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Bytes are read in place where every page is readable; the first
    /// page, an empty read and one past the address space read nothing.
    #[test]
    fn title_pages_read_in_place_only_where_readable() {
        let held: [u8; 40] = std::array::from_fn(|i| i as u8);
        let at = held.as_ptr() as u64;
        let mut pages = TitlePages::default();
        assert_eq!(pages.read::<40>(at), Some(held));
        assert_eq!(pages.read::<2>(at + 8), Some([8, 9]));
        assert_eq!(pages.read::<8>(0x10), None, "the first page");
        assert_eq!(pages.read::<0>(at), None, "no bytes");
        assert_eq!(pages.read::<4>(u64::MAX - 1), None, "past the top");
    }

    /// Homes the pages from `at` up to `end` and adds up the reads told.
    #[derive(Debug, Default)]
    struct HomePages {
        at: u64,
        end: u64,
        read: std::sync::atomic::AtomicU64,
    }

    impl anaconda_memory::GpuMemory for HomePages {
        fn commit(&self, _: u64, _: u64) -> Result<(), String> {
            Ok(())
        }

        fn homed(&self, address: u64) -> bool {
            (self.at..self.end).contains(&address)
        }

        fn read_home(&self, bytes: u64) {
            self.read
                .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Only the bytes read on home pages are told to the run's GPU.
    #[test]
    fn title_page_reads_count_only_the_bytes_on_home_pages() {
        use anaconda_measure::HatchTally;
        use anaconda_native::{with_current, RunContext};
        use std::sync::atomic::Ordering;
        use std::sync::Arc;
        const PAGE: usize = PAGE_BYTES as usize;
        let held: Vec<u8> = vec![7; 3 * PAGE];
        let first = (held.as_ptr() as usize).next_multiple_of(PAGE) as u64;
        // The second page of the two is a home.
        let gpu = Arc::new(HomePages {
            at: first + PAGE_BYTES,
            end: first + 2 * PAGE_BYTES,
            ..Default::default()
        });
        let run = RunContext::new(0, Arc::new(HatchTally::new()), Some(gpu.clone()));
        with_current(&run, || {
            let mut pages = TitlePages::default();
            assert_eq!(pages.read::<8>(first), Some([7; 8]));
            assert_eq!(gpu.read.load(Ordering::Relaxed), 0, "not a home");
            // 16 bytes before the home's page and 16 on it.
            assert!(pages.read::<32>(first + PAGE_BYTES - 16).is_some());
            assert_eq!(gpu.read.load(Ordering::Relaxed), 16);
            let read = pages.read_prefix(first + PAGE_BYTES, 64, 32).unwrap();
            assert_eq!(read.len(), 64);
            assert_eq!(gpu.read.load(Ordering::Relaxed), 80);
        });
    }

    /// A read whose length crosses a page found unreadable is read up to
    /// that page, in whole units; one that starts there reads nothing.
    #[test]
    fn a_prefix_read_stops_at_the_first_unreadable_page_in_whole_units() {
        const PAGE: usize = PAGE_BYTES as usize;
        const UNIT: u64 = 32;
        // Two pages, the second taken as not readable.
        let held: Vec<u8> = (0..3 * PAGE).map(|i| i as u8).collect();
        let first = (held.as_ptr() as usize).next_multiple_of(PAGE);
        let page = first as u64 / PAGE_BYTES;
        let mut pages = TitlePages::default();
        pages.pages.insert(
            page + 1,
            Page {
                readable: false,
                home: false,
            },
        );
        let from = |at: usize| held[at - held.as_ptr() as usize..].to_vec();
        // Ten units ending past the first page: the first page's last
        // three units, as a table near the end of its commit.
        let at = first + PAGE - 3 * UNIT as usize;
        let read = pages.read_prefix(at as u64, 10 * UNIT, UNIT).unwrap();
        assert_eq!(read, from(at)[..3 * UNIT as usize]);
        // A start not on a unit's line keeps whole units only.
        let at = first + PAGE - 3 * UNIT as usize + 8;
        let read = pages.read_prefix(at as u64, 10 * UNIT, UNIT).unwrap();
        assert_eq!(read.len(), 2 * UNIT as usize);
        // Within the readable page, all of it.
        let read = pages.read_prefix(first as u64, 4 * UNIT, UNIT).unwrap();
        assert_eq!(read, from(first)[..4 * UNIT as usize]);
        // Starting on the unreadable page, or no bytes: nothing.
        let unreadable = (first + PAGE) as u64;
        assert_eq!(pages.read_prefix(unreadable, UNIT, UNIT), None);
        assert_eq!(pages.read_prefix(first as u64, 0, UNIT), None);
        assert_eq!(pages.read_prefix(u64::MAX - 1, UNIT, UNIT), None);
    }

    use crate::device::PIPELINE_DESC_BYTES;
    use anaconda_pipeline::TOPOLOGY_LINE;
    use anaconda_shader::input::SignatureElement;

    /// A stream record's tag for the vertex stage, as `anaconda-pipeline`
    /// numbers it.
    const VERTEX_SHADER: u32 = 1;

    /// A record of type `tag` holding `words`, padded to the record
    /// alignment.
    fn record(tag: u32, words: &[u32]) -> Vec<u8> {
        let mut record: Vec<u8> = [tag]
            .iter()
            .chain(words)
            .flat_map(|w| w.to_le_bytes())
            .collect();
        record.resize(record.len().next_multiple_of(8), 0);
        record
    }

    /// A shader record of type `tag` naming `code`: a pad word, so the
    /// pointer is aligned, then the pointer and length as two words each.
    fn shader_record(tag: u32, code: &[u8]) -> Vec<u8> {
        let [at, len] = [code.as_ptr() as u64, code.len() as u64];
        let halves = |v: u64| [v as u32, (v >> 32) as u32];
        let [at_low, at_high] = halves(at);
        let [len_low, len_high] = halves(len);
        record(tag, &[0, at_low, at_high, len_low, len_high])
    }

    #[test]
    fn each_shader_of_a_stream_gets_a_line_that_names_its_stage() {
        // Not a shader container: the line says why it is not read.
        let code = *b"not a container!";
        let at = code.as_ptr() as u64;
        let stream = shader_record(VERTEX_SHADER, &code);
        let stream_at = stream.as_ptr() as u64;
        let (lines, bound, _) = of_stream(stream_at, stream.len() as u64);
        assert_eq!(bound, None);
        let [line] = lines.as_slice() else {
            panic!("{lines:?}");
        };
        let start = format!("Vertex shader of 0x10 bytes at {at:#x}: not read: ");
        assert!(line.starts_with(&start), "{line}");

        // A null or empty stream is not read, and one cut short names no
        // code.
        let unread = (vec!["no readable pipeline stream".to_string()], None, None);
        assert_eq!(of_stream(0, 8), unread);
        assert_eq!(of_stream(stream_at, 0), unread);
        let (cut, _, _) = of_stream(stream_at, 12);
        assert!(
            cut[0].starts_with("pipeline stream not parsed: "),
            "{cut:?}"
        );
    }

    #[test]
    fn a_shader_is_surveyed_the_first_time_its_code_is_seen() {
        let mut reports = BTreeMap::new();
        let mut made = 0;
        let mut report = |code: &Vec<u8>| {
            made += 1;
            (format!("line {code:?}"), vec!["survey".to_string()])
        };
        let first = first_seen(&mut reports, vec![1], &mut report);
        assert_eq!(first, ("line [1]".to_string(), vec!["survey".to_string()]));
        // Seen again: the same line, no second survey, nothing lowered.
        let again = first_seen(&mut reports, vec![1], &mut report);
        assert_eq!(again, ("line [1]".to_string(), vec![]));
        let other = first_seen(&mut reports, vec![2], &mut report);
        assert_eq!(other.1, ["survey"]);
        assert_eq!(made, 2);
    }

    #[test]
    fn a_shader_lowered_by_two_threads_at_once_is_logged_once() {
        let reports = Mutex::new(BTreeMap::new());
        // Another thread inserts the same code while this one lowers it.
        let (line, first) = first_seen_unlocked(&reports, vec![1], |_| {
            let other =
                first_seen_unlocked(&reports, vec![1], |_| ("theirs".into(), vec!["e".into()]));
            assert_eq!(other, ("theirs".to_string(), vec!["e".to_string()]));
            ("mine".to_string(), vec!["e".to_string()])
        });
        assert_eq!((line.as_str(), first.len()), ("theirs", 0));
        let again = first_seen_unlocked(&reports, vec![1], |_| unreachable!());
        assert_eq!(again, ("theirs".to_string(), vec![]));
    }

    /// DXGI's R32G32B32A32_FLOAT.
    const FLOAT4: u32 = 2;
    /// DXGI's R32G32B32A32_TYPELESS, which has no export format.
    const TYPELESS4: u32 = 1;
    /// The stream's target format slots.
    const MAX_TARGETS: usize = 8;

    /// A graphics stream whose vertex and pixel code are both `code`,
    /// drawing to one target of DXGI format `target` with the depth format
    /// `depth`.
    fn graphics_stream(code: &[u8], target: u32, depth: u32) -> Vec<u8> {
        const PIXEL_SHADER: u32 = 2;
        let mut stream = shader_record(VERTEX_SHADER, code);
        stream.extend(shader_record(PIXEL_SHADER, code));
        stream.extend(target_record(target));
        stream.extend(record(DEPTH_STENCIL_FORMAT, &[depth]));
        stream
    }

    /// The stream's render target formats and depth-stencil format
    /// records, as `anaconda-pipeline` numbers them.
    const RENDER_TARGET_FORMATS: u32 = 15;
    const DEPTH_STENCIL_FORMAT: u32 = 16;
    /// DXGI's D32_FLOAT.
    const DEPTH_D32: u32 = 40;

    /// The render target formats record of one target of DXGI format
    /// `target`.
    fn target_record(target: u32) -> Vec<u8> {
        let mut formats = [0; MAX_TARGETS + 1];
        formats[0] = target;
        // The count of targets in use follows the slots.
        formats[MAX_TARGETS] = 1;
        record(RENDER_TARGET_FORMATS, &formats)
    }

    /// Code no other test names, whose entries [`described_stream`] makes
    /// without lowering.
    static DESCRIBED_CODE: [u8; 8] = *b"entries!";
    /// The one parameter [`described_stream`]'s entries hand on.
    const HANDED_ON: u8 = 3;

    /// A graphics stream with the depth format `depth` whose draw entries
    /// are already made, so it is described without real shaders.
    pub(crate) fn described_stream(depth: u32) -> Vec<u8> {
        described_with(&DESCRIBED_CODE, depth)
    }

    /// [`described_stream`] with its own `code`, so a test whose streams
    /// change what is said of the entries shares them with no other.
    fn described_with(code: &'static [u8], depth: u32) -> Vec<u8> {
        described_reading(code, Ok(None), depth)
    }

    /// [`described_with`] whose vertex entry reads `inputs`.
    fn described_reading(
        code: &'static [u8],
        inputs: Result<Option<VertexInputs>, InputRefusal>,
        depth: u32,
    ) -> Vec<u8> {
        let entry = DrawEntry {
            hlsl: "entry".to_string(),
            stops: Vec::new(),
            handed_on: vec![HANDED_ON],
            user_sgprs: Err(LaunchRefusal::NotRead),
            inputs,
            setup: None,
            fetch: None,
            image: None,
            unwritten: Vec::new(),
            mesh: None,
        };
        let mut draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
        draws
            .entries
            .entry((
                CodeHash::of(code),
                Some(CodeHash::of(code)),
                vec![FLOAT4],
                false,
            ))
            .or_insert_with(|| {
                Ok(Arc::new(entries(
                    Held::new(entry.clone()),
                    Some(Held::new(entry)),
                )))
            });
        graphics_stream(code, FLOAT4, depth)
    }

    #[test]
    fn a_pipeline_with_vertex_and_pixel_code_gets_a_draw_line() {
        let code = *b"not a container!";
        let stream = graphics_stream(&code, FLOAT4, 0);
        let (lines, bound, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        let [_, _, draw] = lines.as_slice() else {
            panic!("{lines:?}");
        };
        assert!(
            draw.starts_with("draw entries: vertex not read: "),
            "{draw}"
        );
        assert!(draw.contains(", pixel not read: "), "{draw}");
        // Entries not made give no description.
        assert_eq!(bound, None);

        // A target format with no export format makes no entry.
        let stream = graphics_stream(&code, TYPELESS4, 0);
        let (lines, _, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert_eq!(
            lines[2],
            "draw entries: a target format of [1] has no export format"
        );
        assert_eq!(export_format(87), Some(ColourFormat::Abgr16Float));
        assert_eq!(export_format(56), Some(ColourFormat::Abgr16Unorm));
        assert_eq!(export_format(62), Some(ColourFormat::Abgr16Uint));
        assert_eq!(integer_targets(&[57, 56, 62]), 0b101);
        assert_eq!(export_format(INTEGER_R32), Some(ColourFormat::R32));
        assert_eq!(
            integer_targets(&[28, INTEGER_R32, 2, INTEGER_ABGR32]),
            0b1010
        );
    }

    #[test]
    fn what_a_create_call_lowers_is_timed_under_its_own_name() {
        use crate::title_time::timed_here;
        // Code no other test reads, so each is lowered here.
        let (draw, compute) = (*b"timed draw code.", *b"timed compute...");
        timed_here();
        let stream = graphics_stream(&draw, FLOAT4, 0);
        of_stream(stream.as_ptr() as u64, stream.len() as u64);
        // Both stages name the same code, reported once.
        assert_eq!(timed_here(), [Work::ShaderReport, Work::DrawEntries]);
        of_compute(&compute_description(&compute));
        assert_eq!(
            timed_here(),
            [Work::ComputeEntry, Work::ComputeWrites, Work::ShaderReport]
        );
    }

    /// The console's primitive shader record, as `anaconda-pipeline`
    /// numbers it.
    const PRIMITIVE_SHADER: u32 = 0x18;

    /// `stream` with its first record, the vertex shader's, retagged as
    /// the primitive shader's.
    fn as_mesh(mut stream: Vec<u8>) -> Vec<u8> {
        assert_eq!(stream[..4], VERTEX_SHADER.to_le_bytes(), "the first tag");
        stream[..4].copy_from_slice(&PRIMITIVE_SHADER.to_le_bytes());
        stream
    }

    #[test]
    fn a_stream_with_the_primitive_record_is_lowered_as_a_mesh_shader() {
        // The described stream with its vertex record retagged: read as a
        // vertex shader it is described from the seeded entries, but a
        // mesh shader is lowered from its own key, and the code is no
        // container.
        let described = described_stream(0);
        assert!(of_stream(described.as_ptr() as u64, described.len() as u64)
            .1
            .is_some());
        let stream = as_mesh(described.clone());
        let (lines, bound, gap) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert_eq!(gap, Some(MeshGap::EntriesRefused), "its entries failed");
        assert_eq!(bound, None, "no description");
        assert!(
            lines[0].starts_with("Primitive shader of 0x8 bytes"),
            "{lines:?}"
        );
        let draw = lines.last().unwrap();
        assert!(
            draw.starts_with("mesh pipeline: draw entries: vertex not read: "),
            "{lines:?}"
        );
        // With no pixel shader and no depth format it is a mesh pipeline
        // with nothing to draw.
        let alone = shader_record(PRIMITIVE_SHADER, &DESCRIBED_CODE);
        let (lines, bound, gap) = of_stream(alone.as_ptr() as u64, alone.len() as u64);
        assert_eq!(gap, Some(MeshGap::NoPixelShader));
        assert!(bound.is_none());
        assert_eq!(lines.last().map(String::as_str), Some(MESH_LINE));
        // With a depth format its mesh entry alone is lowered, and code
        // that is no container refuses it as any mesh pipeline's.
        let mut deep = alone.clone();
        deep.extend(record(DEPTH_STENCIL_FORMAT, &[DEPTH_D32]));
        let (lines, bound, gap) = of_stream(deep.as_ptr() as u64, deep.len() as u64);
        assert_eq!(gap, Some(MeshGap::EntriesRefused), "{lines:?}");
        assert!(bound.is_none());
        let draw = lines.last().unwrap();
        assert!(
            draw.starts_with("mesh pipeline: draw entries: vertex not read: "),
            "{draw}"
        );
        assert!(draw.ends_with(", pixel none, depth only"), "{draw}");
        let (_, _, gap) = of_stream(described.as_ptr() as u64, described.len() as u64);
        assert_eq!(gap, None, "a vertex shader's pipeline is not a mesh one");
        // A vertex shader with no pixel shader is no mesh pipeline either.
        let vertex = shader_record(VERTEX_SHADER, &DESCRIBED_CODE);
        let (_, bound, gap) = of_stream(vertex.as_ptr() as u64, vertex.len() as u64);
        assert_eq!((bound, gap), (None, None));
    }

    /// Code no other test names, whose mesh entries [`described_mesh`]
    /// makes without lowering.
    static MESH_CODE: [u8; 8] = *b"meshlet!";

    /// A mesh stream whose entries are already made: an assembly entry
    /// with its compute pass, and a pixel entry.
    fn described_mesh() -> Vec<u8> {
        use anaconda_shader::container::MeshEntry;
        let pixel = DrawEntry {
            hlsl: "pixel".to_string(),
            stops: Vec::new(),
            handed_on: Vec::new(),
            user_sgprs: Err(LaunchRefusal::NotRead),
            inputs: Ok(None),
            setup: None,
            fetch: None,
            image: None,
            unwritten: Vec::new(),
            mesh: None,
        };
        let mesh = DrawEntry {
            hlsl: "assembly".to_string(),
            stops: vec![anaconda_shader::Stop::NotRun],
            handed_on: vec![HANDED_ON],
            mesh: Some(MeshEntry {
                waves_hlsl: "waves".to_string(),
                wave_dwords: 77,
            }),
            ..pixel.clone()
        };
        let code = CodeHash::of(&MESH_CODE);
        let mut draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
        draws
            .entries
            .entry((code, Some(code), vec![FLOAT4], true))
            .or_insert_with(|| Ok(Arc::new(entries(Held::new(mesh), Some(Held::new(pixel))))));
        as_mesh(graphics_stream(&MESH_CODE, FLOAT4, 0))
    }

    /// D3D12's cull mode none.
    const CULL_NONE: u32 = 1;

    #[test]
    fn a_mesh_pipeline_whose_entries_are_made_is_described_as_mesh() {
        let mut stream = described_mesh();
        stream.extend(state_records(CULL_NONE));
        let (lines, bound, gap) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert_eq!(gap, None, "described, so no gap");
        let bound = bound.expect("a description");
        assert!(bound.mesh, "its bind is a mesh pipeline's");
        assert!(
            lines
                .last()
                .unwrap()
                .starts_with("mesh pipeline: draw entries: vertex made"),
            "{lines:?}"
        );
        // Its description hands the GPU side the compute pass with the
        // assembly and pixel entries.
        let mut made = None;
        let n = Described.make(bound.description, &mut |p| {
            let mesh = p.mesh.map(|m| (text_of(m.waves), m.wave_dwords));
            // Its stop slots are named as a mesh entry's.
            let stops = [anaconda_shader::Stop::NotRun];
            assert_eq!(p.stop_names[0], anaconda_shader::mesh_stop_names(&stops));
            assert_eq!(p.stop_names.map(<[String]>::len), p.stop_slots[..2]);
            made = Some((text_of(p.vertex), p.pixel.map(|p| text_of(p)), mesh));
            Ok(5)
        });
        assert_eq!(n, Ok(5));
        assert_eq!(
            made,
            Some((
                "assembly".to_string(),
                Some("pixel".to_string()),
                Some(("waves".to_string(), 77))
            ))
        );
        // The same code as a vertex shader is other entries: not described
        // from the mesh ones.
        let graphics = graphics_stream(&MESH_CODE, FLOAT4, 0);
        let (_, bound, gap) = of_stream(graphics.as_ptr() as u64, graphics.len() as u64);
        assert!(gap.is_none() && bound.is_none(), "{bound:?}");
    }

    /// A stream of `code` as a mesh (primitive) or vertex shader with no
    /// pixel shader, drawing to the depth format [`DEPTH_D32`] and the
    /// render targets of `targets`, whose entries are already made: the
    /// vertex or mesh entry of `code` alone, launched from no SGPR.
    fn described_depth_only(code: &'static [u8], mesh: bool, targets: &[u32]) -> Vec<u8> {
        use anaconda_pipeline::launch::StageMap;
        use anaconda_shader::container::MeshEntry;
        let entry = DrawEntry {
            hlsl: "depth".to_string(),
            stops: Vec::new(),
            handed_on: vec![HANDED_ON],
            user_sgprs: Ok(StageMap {
                user_sgprs: 9,
                sources: Vec::new(),
            }),
            inputs: Ok(None),
            setup: None,
            fetch: None,
            image: None,
            unwritten: Vec::new(),
            mesh: mesh.then(|| MeshEntry {
                waves_hlsl: "waves".to_string(),
                wave_dwords: 77,
            }),
        };
        let mut draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
        // No pixel: keyed on no target formats.
        draws
            .entries
            .entry((CodeHash::of(code), None, Vec::new(), mesh))
            .or_insert_with(|| Ok(Arc::new(entries(Held::new(entry), None))));
        drop(draws);
        let tag = if mesh {
            PRIMITIVE_SHADER
        } else {
            VERTEX_SHADER
        };
        let mut stream = shader_record(tag, code);
        for &target in targets {
            stream.extend(target_record(target));
        }
        stream.extend(record(DEPTH_STENCIL_FORMAT, &[DEPTH_D32]));
        stream.extend(state_records(CULL_NONE));
        stream
    }

    /// What `stream`'s description hands the GPU side: the pixel entry,
    /// its stop slots, whether it is a mesh pipeline, the launch's mask
    /// SGPR, the targets and the write mask of each.
    type Handed = (Option<String>, usize, bool, Option<u8>, Vec<u32>, Vec<u8>);

    /// `stream` described, its line, and what its description hands the
    /// GPU side.
    fn depth_only_described(stream: &[u8]) -> (recorded::Pipeline, String, Handed) {
        let (lines, bound, gap) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert_eq!(gap, None, "{lines:?}");
        let bound = bound.unwrap_or_else(|| panic!("{lines:?}"));
        let mut handed = None;
        let n = Described.make(bound.description, &mut |p| {
            assert_eq!(p.stop_names.map(<[String]>::len), p.stop_slots[..2]);
            let masks = p.state.blend.targets[..p.targets.len()]
                .iter()
                .map(|t| t.write_mask)
                .collect();
            handed = Some((
                p.pixel.map(|p| text_of(p)),
                p.stop_slots[1],
                p.mesh.is_some(),
                p.launch.unwrap().prim_mask_sgpr,
                p.targets.to_vec(),
                masks,
            ));
            Ok(3)
        });
        assert_eq!(n, Ok(3));
        (bound, lines.last().unwrap().clone(), handed.unwrap())
    }

    #[test]
    fn a_mesh_pipeline_with_no_pixel_shader_is_described_as_depth_only() {
        static CODE: [u8; 8] = *b"deepmesh";
        let stream = described_depth_only(&CODE, true, &[]);
        let (bound, line, handed) = depth_only_described(&stream);
        assert!(bound.mesh, "its bind is a mesh pipeline's");
        assert!(
            line.starts_with("mesh pipeline: draw entries: vertex made"),
            "{line}"
        );
        assert!(line.contains(", pixel none, depth only"), "{line}");
        assert!(line.contains("no primitive mask"), "{line}");
        assert_eq!(handed, (None, 0, true, None, Vec::new(), Vec::new()));
    }

    #[test]
    fn a_depth_only_pipelines_bound_targets_are_written_by_none() {
        static CODE: [u8; 8] = *b"deeptarg";
        let stream = described_depth_only(&CODE, true, &[FLOAT4]);
        let (_, _, (pixel, _, _, _, targets, masks)) = depth_only_described(&stream);
        assert_eq!(pixel, None);
        assert_eq!(targets, [FLOAT4], "the stream's targets");
        assert_eq!(masks, [0], "render target writes none");
    }

    #[test]
    fn a_vertex_pipeline_with_no_pixel_shader_is_described_as_depth_only() {
        static CODE: [u8; 8] = *b"deepvert";
        let stream = described_depth_only(&CODE, false, &[]);
        let (bound, line, handed) = depth_only_described(&stream);
        assert!(!bound.mesh);
        assert!(line.starts_with("draw entries: vertex made"), "{line}");
        assert!(line.contains(", pixel none, depth only"), "{line}");
        assert_eq!(handed, (None, 0, false, None, Vec::new(), Vec::new()));
        // With no depth format either it draws nothing: not described.
        let vertex = shader_record(VERTEX_SHADER, &CODE);
        let (_, bound, gap) = of_stream(vertex.as_ptr() as u64, vertex.len() as u64);
        assert_eq!((bound, gap), (None, None));
    }

    /// The stream's primitive topology type record, as D3D12 numbers it.
    const PRIMITIVE_TOPOLOGY: u32 = 14;

    /// The blend, sample mask, rasteriser, depth-stencil and topology
    /// records of a pipeline that draws opaque triangles with no depth
    /// test, culling by the D3D12 cull mode `cull`. The values are D3D12's.
    fn state_records(cull: u32) -> Vec<u8> {
        const BLEND: u32 = 8;
        const SAMPLE_MASK: u32 = 9;
        const RASTERIZER: u32 = 10;
        const DEPTH_STENCIL: u32 = 11;
        const OFF: u32 = 0;
        const ON: u32 = 1;
        const BLEND_ZERO: u32 = 1;
        const BLEND_ONE: u32 = 2;
        const BLEND_OP_ADD: u32 = 1;
        const LOGIC_OP_NOOP: u32 = 4;
        const WRITE_ALL: u32 = 0xf;
        const FILL_SOLID: u32 = 3;
        const NO_BIAS: u32 = 0;
        const DEPTH_WRITE_ZERO: u32 = 0;
        const COMPARISON_LESS: u32 = 2;
        const COMPARISON_ALWAYS: u32 = 8;
        const STENCIL_KEEP: u32 = 1;
        // The read and write masks, a byte each, all bits.
        const STENCIL_MASKS: u32 = 0xffff;
        const SAMPLE_MASK_ALL: u32 = u32::MAX;
        // Blending, then the logic op, off.
        let target = [
            OFF,
            OFF,
            BLEND_ONE,
            BLEND_ZERO,
            BLEND_OP_ADD,
            BLEND_ONE,
            BLEND_ZERO,
            BLEND_OP_ADD,
            LOGIC_OP_NOOP,
            WRITE_ALL,
        ];
        // Neither alpha to coverage nor independent blending.
        let mut blend = vec![OFF, OFF];
        blend.extend(target.iter().cycle().take(target.len() * MAX_TARGETS));
        // Clockwise front faces, depth clip on; no multisampling, line
        // antialiasing, forced samples or conservative rasterisation.
        let rasterizer = [
            FILL_SOLID, cull, OFF, NO_BIAS, NO_BIAS, NO_BIAS, ON, OFF, OFF, OFF, OFF,
        ];
        let face = [STENCIL_KEEP, STENCIL_KEEP, STENCIL_KEEP, COMPARISON_ALWAYS];
        let mut depth_stencil = vec![OFF, DEPTH_WRITE_ZERO, COMPARISON_LESS, OFF, STENCIL_MASKS];
        depth_stencil.extend(face.iter().chain(&face));
        let mut records = record(BLEND, &blend);
        records.extend(record(SAMPLE_MASK, &[SAMPLE_MASK_ALL]));
        records.extend(record(RASTERIZER, &rasterizer));
        records.extend(record(DEPTH_STENCIL, &depth_stencil));
        records.extend(record(PRIMITIVE_TOPOLOGY, &[TOPOLOGY_TRIANGLE]));
        records
    }

    #[test]
    fn an_interpolating_pixel_gets_a_setup_geometry_entry_on_triangles_only() {
        use anaconda_pipeline::TOPOLOGY_LINE;
        use anaconda_shader::Setup;
        let entry = |setup: Option<Setup>| DrawEntry {
            hlsl: String::new(),
            stops: Vec::new(),
            handed_on: vec![HANDED_ON],
            user_sgprs: Err(LaunchRefusal::NotRead),
            inputs: Ok(None),
            setup,
            fetch: None,
            image: None,
            unwritten: Vec::new(),
            mesh: None,
        };
        let setup = Setup {
            read: vec![HANDED_ON],
            diff10: vec![(HANDED_ON, 1)],
            diff20: Vec::new(),
        };
        let interpolating = entries(
            Held::new(entry(None)),
            Some(Held::new(entry(Some(setup.clone())))),
        );
        let flat = entries(Held::new(entry(None)), Some(Held::new(entry(None))));
        let state = |topology| State {
            targets: Vec::new(),
            depth: 0,
            topology,
            samples: 1,
            carried: Err("not carried".to_string()),
        };
        let triangles = state(TOPOLOGY_TRIANGLE);
        assert_eq!(
            geometry(&interpolating, &triangles),
            Ok(Some(triangle(&[HANDED_ON], &setup)))
        );
        assert_eq!(geometry(&flat, &triangles), Ok(None));
        assert_eq!(
            geometry(&interpolating, &state(TOPOLOGY_RECTANGLE)),
            Ok(Some(rectangle(&[HANDED_ON], Some(&setup))))
        );
        let lines = state(TOPOLOGY_LINE);
        assert_eq!(
            geometry(&interpolating, &lines),
            Err(DrawError::NoSetupStage)
        );
        assert_eq!(geometry(&flat, &lines), Ok(None));
        // With no pixel entry: a rectangle list still gets its geometry
        // entry, with no setup; a triangle list none.
        let depth_only = entries(Held::new(entry(None)), None);
        assert_eq!(
            geometry(&depth_only, &state(TOPOLOGY_RECTANGLE)),
            Ok(Some(rectangle(&[HANDED_ON], None)))
        );
        assert_eq!(geometry(&depth_only, &triangles), Ok(None));
        // The host pipeline carries the count's reason and the entry's
        // stop slots.
        let carried = anaconda_pipeline::OPAQUE;
        let geometry = geometry(&interpolating, &triangles).unwrap();
        let geometry = geometry.map(|g| Arc::new(ShaderText::new(g)));
        let no_names = Default::default();
        let pipeline = draw_pipeline(
            &interpolating,
            geometry.as_ref(),
            &triangles,
            &carried,
            None,
            &no_names,
        );
        assert!(pipeline.interpolates);
        assert_eq!(pipeline.stop_slots[2], GeometryStop::ALL.len());
        let pipeline = draw_pipeline(&flat, None, &triangles, &carried, None, &no_names);
        assert!(!pipeline.interpolates);
        assert_eq!(pipeline.image, None);
        // It carries where the pixel entry loads its sampled image.
        let site = anaconda_shader::ImageSite {
            sgpr: 0,
            paired: false,
            offset: 0x20,
        };
        let mut sampling = entry(None);
        sampling.image = Some(site);
        let sampling = entries(Held::new(entry(None)), Some(Held::new(sampling)));
        let pipeline = draw_pipeline(&sampling, None, &triangles, &carried, None, &no_names);
        assert_eq!(pipeline.image, Some(site));
    }

    /// [`described_stream`] of the depth format `depth` under a rectangle
    /// list, asking for cull mode `cull`.
    fn rectangle_stream(cull: u32, depth: u32) -> Vec<u8> {
        // The state records with the rectangle list's topology record in
        // place of the triangle's, their last.
        let triangle = record(PRIMITIVE_TOPOLOGY, &[TOPOLOGY_TRIANGLE]);
        let mut state = state_records(cull);
        state.truncate(state.len() - triangle.len());
        state.extend(record(PRIMITIVE_TOPOLOGY, &[TOPOLOGY_RECTANGLE]));
        let mut stream = described_stream(depth);
        stream.extend(state);
        stream
    }

    #[test]
    fn a_rectangle_list_that_asks_for_culling_is_drawn_with_none_and_says_so() {
        // D3D12's cull mode back.
        const CULL_BACK: u32 = 3;
        // A DXGI format that is no depth format, which refuses the state.
        const NO_DEPTH: u32 = 1;
        let [unculled, culled, refused] = [(CULL_NONE, 0), (CULL_BACK, 0), (CULL_BACK, NO_DEPTH)]
            .map(|(cull, depth)| {
                let stream = rectangle_stream(cull, depth);
                let (lines, bound, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
                let bound = bound.unwrap_or_else(|| panic!("{lines:?}"));
                (lines.last().unwrap().clone(), bound)
            });
        assert!(culled.1.state_carried && culled.1.rectangle_cull_ignored);
        assert!(
            culled.0.contains(", cull 1, ")
                && culled.0.ends_with(
                    "; rectangle list drawn with no culling, \
                     asked for cull 3, front counter-clockwise false"
                ),
            "{}",
            culled.0
        );
        let counter_clockwise = Rasterizer {
            cull_mode: CULL_BACK,
            front_counter_clockwise: true,
            ..anaconda_pipeline::OPAQUE.rasterizer
        };
        assert!(cull_ignored_said(&counter_clockwise).ends_with("front counter-clockwise true"));
        assert!(!unculled.1.rectangle_cull_ignored);
        assert!(!unculled.0.contains("asked for cull"), "{}", unculled.0);
        // A refused state draws nothing, so nothing is left out of it.
        assert!(!refused.1.state_carried && !refused.1.rectangle_cull_ignored);
        assert!(!refused.0.contains("asked for cull"), "{}", refused.0);
        // Both draw the same, so one description and host pipeline serves.
        assert_eq!(culled.1.description, unculled.1.description);
    }

    #[test]
    fn a_rectangle_list_is_drawn_with_a_geometry_entry_as_triangles() {
        // D3D12's cull mode none.
        const NONE: u32 = 1;
        let stream = rectangle_stream(NONE, 0);
        let (lines, rectangles, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        let rectangles = rectangles.unwrap_or_else(|| panic!("{lines:?}"));
        assert!(rectangles.state_carried);
        assert_eq!(rectangles.topology_type, TOPOLOGY_RECTANGLE);
        let line = lines.last().unwrap();
        assert!(
            line.contains(", geometry made for a rectangle list; "),
            "{line}"
        );
        let mut seen = Vec::new();
        let mut make = |p: &DrawPipeline<'_>| {
            seen.push((p.geometry.map(|g| text_of(g)), p.topology, p.stop_slots));
            // Each slot of its vertex and pixel entries is named.
            assert_eq!(p.stop_names.map(<[String]>::len), p.stop_slots[..2]);
            Ok(0)
        };
        assert_eq!(Described.make(rectangles.description, &mut make), Ok(0));
        let geometry = rectangle(&[HANDED_ON], None);
        // Entries with no stop reasons have the two slots each, and the
        // geometry entry one for each of its reasons.
        let slots = [2, 2, GeometryStop::ALL.len()];
        assert_eq!(seen, [(Some(geometry), TOPOLOGY_TRIANGLE, slots)]);

        // A triangle list of the same entries has none.
        let mut stream = described_stream(0);
        stream.extend(state_records(NONE));
        let triangles = bound(stream).expect("entries made");
        assert_ne!(triangles.description, rectangles.description);
        seen.clear();
        let mut make = |p: &DrawPipeline<'_>| {
            seen.push((p.geometry.map(|g| text_of(g)), p.topology, p.stop_slots));
            assert_eq!(p.launch, Err(LaunchRefusal::NotRead));
            Ok(0)
        };
        assert_eq!(Described.make(triangles.description, &mut make), Ok(0));
        assert_eq!(seen, [(None, TOPOLOGY_TRIANGLE, [2, 2, 0])]);
    }

    #[test]
    fn the_draw_line_says_how_the_launch_sgprs_are_filled_or_why_not() {
        use anaconda_pipeline::launch::{Source, SourceKind};
        let taken = Ok(Launch {
            sources: vec![Source {
                first: 8,
                kind: SourceKind::View { parameter: 0 },
            }],
            prim_mask_sgpr: Some(10),
        });
        assert_eq!(
            launch_said(&taken),
            "launch s[8:9] from root view 0, primitive mask s10"
        );
        assert_eq!(
            launch_said(&Err(LaunchRefusal::StagesDiffer)),
            "launch not taken: the vertex and pixel stages fill an SGPR differently"
        );
    }

    /// The description number and whether the state is carried, of the
    /// stream `stream`.
    fn bound(stream: Vec<u8>) -> Option<recorded::Pipeline> {
        of_stream(stream.as_ptr() as u64, stream.len() as u64).1
    }

    #[test]
    fn a_pipeline_whose_state_is_carried_is_told_apart_by_that_state() {
        // D3D12's cull modes none and back.
        const NONE: u32 = 1;
        const BACK: u32 = 3;
        let with_state = |cull| {
            let mut stream = described_stream(0);
            stream.extend(state_records(cull));
            bound(stream).expect("entries made")
        };
        let flat = with_state(NONE);
        assert!(flat.state_carried);
        assert_eq!(with_state(NONE), flat);
        let culled = with_state(BACK);
        assert!(culled.state_carried);
        assert_ne!(culled.description, flat.description);
        // The same entries without state records: described, not carried,
        // and the line says why.
        let stream = described_stream(0);
        let (lines, bare, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        let line = lines.last().unwrap();
        let bare = bare.expect("entries made");
        let said = format!(
            "; description {}; no input layout; targets [{FLOAT4}], depth 0; launch not taken: \
             the user-SGPR table was not read; state not carried: no blend record",
            bare.description
        );
        assert!(line.ends_with(&said), "{line}");
        assert!(!bare.state_carried);
        assert_ne!(bare.description, flat.description);
        // The description's topology type is carried to the bind, the
        // triangle default when the stream names none.
        assert_eq!(flat.topology_type, TOPOLOGY_TRIANGLE);
        assert_eq!(bare.topology_type, TOPOLOGY_TRIANGLE);
        let mut lines = described_stream(0);
        lines.extend(record(PRIMITIVE_TOPOLOGY, &[TOPOLOGY_LINE]));
        let lines = bound(lines).expect("entries made");
        assert_eq!(lines.topology_type, TOPOLOGY_LINE);
        assert_ne!(lines.description, bare.description);
        // A cull mode the host has no meaning for is not carried.
        let unknown = with_state(0);
        assert!(!unknown.state_carried);

        let draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
        let state = |n: recorded::Pipeline| &draws.descriptions[n.description].state.carried;
        let cull = |n| state(n).as_ref().unwrap().rasterizer.cull_mode;
        assert_eq!((cull(flat), cull(culled)), (NONE, BACK));
        assert_eq!(state(bare), &Err("no blend record".to_string()));
        assert_eq!(state(unknown), &Err("cull mode 0".to_string()));
    }

    #[test]
    fn pipelines_described_the_same_share_a_number_and_their_entries() {
        // DXGI's D32_FLOAT.
        const DEPTH: u32 = 40;
        let number = |stream| bound(stream).map(|b| b.description);
        let first = number(described_stream(0)).expect("entries made");
        assert_eq!(number(described_stream(0)), Some(first));
        let deep = number(described_stream(DEPTH)).expect("entries made");
        assert_ne!(deep, first);
        assert_eq!(number(described_stream(DEPTH)), Some(deep));

        let draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
        let (first, deep) = (&draws.descriptions[first], &draws.descriptions[deep]);
        assert!(Arc::ptr_eq(&first.entries, &deep.entries));
        assert_eq!((first.state.depth, deep.state.depth), (0, DEPTH));
        assert_eq!(first.state.targets, [FLOAT4]);
    }

    #[test]
    fn a_description_is_handed_over_by_its_number_only_when_carried() {
        // D3D12's cull mode none.
        const NONE: u32 = 1;
        // What the fake maker answers.
        const MADE: usize = 7;
        let mut stream = described_stream(0);
        stream.extend(state_records(NONE));
        let carried = bound(stream).expect("entries made");
        let mut seen = Vec::new();
        let mut make = |p: &DrawPipeline<'_>| {
            seen.push((text_of(p.vertex), p.targets.to_vec(), p.depth));
            assert_eq!(p.state.rasterizer.cull_mode, NONE);
            Ok(MADE)
        };
        assert_eq!(Described.make(carried.description, &mut make), Ok(MADE));
        assert_eq!(seen, [("entry".to_string(), vec![FLOAT4], 0)]);
        // The maker's refusal is the answer.
        let refused = Described.make(carried.description, &mut |_| Err("no".to_string()));
        assert_eq!(refused, Err("no".to_string()));

        // A description whose state is not carried is never handed over.
        let bare = bound(described_stream(0)).expect("entries made");
        let mut handed = false;
        let mut never = |_: &DrawPipeline<'_>| {
            handed = true;
            Ok(MADE)
        };
        let not_carried = Described.make(bare.description, &mut never);
        assert_eq!(
            not_carried,
            Err("state not carried: no blend record".to_string())
        );
        let unknown = Described.make(usize::MAX, &mut never);
        assert_eq!(unknown, Err(format!("no description {}", usize::MAX)));
        assert!(!handed);
    }

    /// A compute pipeline description naming `code` as its shader.
    fn compute_description(code: &[u8]) -> [u8; PIPELINE_DESC_BYTES] {
        let mut description = [0u8; PIPELINE_DESC_BYTES];
        let (code_at, len_at) = (COMPUTE_CODE_AT, COMPUTE_CODE_AT + 8);
        let at = code.as_ptr() as u64;
        description[code_at..len_at].copy_from_slice(&at.to_le_bytes());
        description[len_at..len_at + 8].copy_from_slice(&(code.len() as u64).to_le_bytes());
        description
    }

    #[test]
    fn each_distinct_compute_program_has_one_number() {
        let mut programs = BTreeMap::new();
        assert_eq!(
            program_number(&mut programs, CodeHash::of(b"one")),
            (0, true)
        );
        assert_eq!(
            program_number(&mut programs, CodeHash::of(b"two")),
            (1, true)
        );
        assert_eq!(
            program_number(&mut programs, CodeHash::of(b"one")),
            (0, false)
        );
        assert_eq!(
            program_number(&mut programs, CodeHash::of(b"three")),
            (2, true)
        );
        // Codes alike but for their last byte are two programs: the key is
        // a hash of all the code, not of a prefix.
        assert_eq!(
            program_number(&mut programs, CodeHash::of(b"thref")),
            (3, true)
        );
        assert_eq!(
            program_number(&mut programs, CodeHash::of(b"three")),
            (2, false)
        );
        // Through the descriptions: the same code at two addresses is one
        // program, other code another. Other tests number programs too, so
        // only sameness is asserted.
        let (code, copy, other) = (*b"CODE-A01", *b"CODE-A01", *b"CODE-B02");
        let number = |code: &[u8]| of_compute(&compute_description(code)).1.map(|(p, _)| p);
        assert_ne!(code.as_ptr(), copy.as_ptr());
        assert_eq!(number(&code), number(&copy));
        assert_ne!(number(&code), number(&other));
    }

    #[test]
    fn a_compute_entry_is_handed_to_the_host_once() {
        // A number no test's program reaches.
        const PROGRAM: usize = usize::MAX;
        let launch = anaconda_pipeline::launch::StageMap {
            user_sgprs: 4,
            sources: Vec::new(),
        };
        let entry = ComputeEntry {
            hlsl: "entry".to_string(),
            stops: Vec::new(),
            stop_names: vec!["the step limit".to_string()],
            launch: launch.clone(),
            table_slots: Vec::new(),
            program: vec![1, 2],
            wave_dwords: 9,
            waves_a_group: 1,
            depth_assumed: false,
            past_bound_zero: false,
            lds_assumed: false,
            shape_image: vec![3, 0, 0, 0, 7],
            shape_rows: 2,
            threads: 64,
            step_limit: 7,
        };
        let mut entries = COMPUTE_ENTRIES.lock().unwrap();
        entries.insert(PROGRAM, entry, code_of(1), usize::MAX);
        drop(entries);
        let program = ComputeProgram {
            hlsl: "entry".to_string(),
            launch,
            table_slots: Vec::new(),
            program: vec![1, 2],
            wave_dwords: 9,
            waves_a_group: 1,
            stop_names: vec!["the step limit".to_string()],
            not_given_stops: Vec::new(),
            shape_image: vec![3, 0, 0, 0, 7],
            shape_rows: 2,
            threads: 64,
            step_limit: 7,
            dumped: false,
        };
        assert_eq!(Described.compute(PROGRAM), Ok(program));
        assert!(Described.compute(PROGRAM).is_err(), "taken");
    }

    /// A synthetic compute entry of `hlsl`, `dwords` program dwords and
    /// `tables` shape table dwords.
    fn sized_entry(hlsl: &str, dwords: usize, tables: usize) -> ComputeEntry {
        ComputeEntry {
            hlsl: hlsl.to_string(),
            stops: Vec::new(),
            stop_names: Vec::new(),
            launch: anaconda_pipeline::launch::StageMap {
                user_sgprs: 0,
                sources: Vec::new(),
            },
            table_slots: Vec::new(),
            program: vec![0; dwords],
            wave_dwords: 1,
            waves_a_group: 1,
            depth_assumed: false,
            past_bound_zero: false,
            lds_assumed: false,
            shape_image: vec![0; tables],
            shape_rows: tables / 2,
            threads: 64,
            step_limit: 7,
        }
    }

    /// Synthetic code of `len` bytes.
    fn code_of(len: usize) -> Arc<[u8]> {
        vec![0xA5; len].into()
    }

    /// `left` as (entries, hlsl, program, tables, code).
    fn sums(left: ComputeEntriesLeft) -> (usize, usize, usize, usize, usize) {
        (
            left.entries,
            left.hlsl,
            left.program,
            left.tables,
            left.code,
        )
    }

    #[test]
    fn compute_entries_keep_the_bytes_of_hlsl_and_program_they_hold() {
        let all = usize::MAX;
        let mut entries = ComputeEntries::new();
        assert_eq!(entries.left, ComputeEntriesLeft::default());
        entries.insert(1, sized_entry("abcd", 3, 4), code_of(5), all);
        entries.insert(2, sized_entry("ef", 2, 0), code_of(1), all);
        assert_eq!(sums(entries.left), (2, 6, 20, 16, 6));
        entries.insert(1, sized_entry("g", 1, 2), code_of(3), all);
        assert_eq!(sums(entries.left), (2, 3, 12, 8, 4), "replaced");
        assert_eq!(entries.order, [2, 1], "no program twice");
        let Some(Taken::Made(taken)) = entries.take(2) else {
            panic!("made");
        };
        assert_eq!(taken.hlsl, "ef");
        assert!(entries.take(2).is_none(), "taken");
        assert_eq!(sums(entries.left), (1, 1, 4, 8, 3));
        assert!(entries.take(1).is_some());
        assert_eq!(entries.left, ComputeEntriesLeft::default(), "all released");
        assert!(entries.order.is_empty());
    }

    #[test]
    fn past_the_bound_the_oldest_compute_entries_are_dropped_for_their_code() {
        // Each entry holds 4 HLSL + 4 program + 0 table bytes.
        const EACH: usize = 8;
        let mut entries = ComputeEntries::new();
        for program in 0..3 {
            entries.insert(program, sized_entry("abcd", 1, 0), code_of(2), 2 * EACH);
        }
        assert_eq!(entries.left.evicted, 1, "the oldest went");
        assert_eq!(sums(entries.left), (2, 8, 8, 0, 6), "its code is kept");
        assert!(entries.made_bytes() <= 2 * EACH);
        assert_eq!(entries.order, [1, 2]);
        let Some(Taken::Evicted(code)) = entries.take(0) else {
            panic!("dropped for the bound");
        };
        assert_eq!(code.len(), 2);
        assert_eq!(entries.left.rebuilt, 1);
        assert!(entries.take(0).is_none(), "taken");
        assert!(matches!(entries.take(1), Some(Taken::Made(_))));
        assert_eq!(entries.left.rebuilt, 1, "a made take is no rebuild");
    }

    #[test]
    fn the_newest_compute_entry_is_kept_even_alone_above_the_bound() {
        let mut entries = ComputeEntries::new();
        entries.insert(7, sized_entry("abcd", 1, 0), code_of(1), 1);
        assert_eq!(entries.left.entries, 1);
        entries.insert(8, sized_entry("abcd", 1, 0), code_of(1), 1);
        assert_eq!((entries.left.entries, entries.left.evicted), (1, 1));
        assert_eq!(entries.order, [8]);
    }

    #[test]
    fn a_trim_to_nothing_drops_every_made_entry_and_keeps_its_code() {
        let mut entries = ComputeEntries::new();
        for program in 0..3 {
            entries.insert(program, sized_entry("abcd", 1, 0), code_of(2), usize::MAX);
        }
        entries.trim(0, 0);
        assert_eq!(entries.made_bytes(), 0);
        assert_eq!((entries.left.entries, entries.left.evicted), (0, 3));
        assert_eq!(entries.left.code, 6, "the code is kept");
        assert!(entries.order.is_empty());
        assert!(matches!(entries.take(2), Some(Taken::Evicted(_))));
        assert_eq!(entries.left.rebuilt, 1);
    }

    #[test]
    fn a_bound_of_no_mib_is_the_default() {
        let bound = |mib| bound_of(mib, COMPUTE_ENTRIES_MIB_DEFAULT);
        let default = bound(COMPUTE_ENTRIES_MIB_DEFAULT);
        assert_eq!(bound(0), default);
        assert_eq!(bound(1), 1 << 20);
        assert_eq!(bound(u64::MAX), usize::MAX, "saturated");
    }

    #[test]
    fn an_evicted_compute_entry_is_lowered_again_when_the_host_takes_it() {
        // Not a container: the second lowering is refused, and said.
        let hatches = Arc::new(anaconda_measure::HatchTally::new());
        let run = anaconda_native::RunContext::new(0, Arc::clone(&hatches), None);
        let refused = anaconda_native::with_current(&run, || {
            taken_program(3, Taken::Evicted(code_of(4))).unwrap_err()
        });
        assert!(refused.contains("second lowering failed"), "{refused}");
        assert_eq!(hatches.get(Hatch::ComputeEntryRebuilt), 1, "counted");
        let made = anaconda_native::with_current(&run, || {
            taken_program(3, Taken::Made(Box::new(sized_entry("x", 1, 0))))
        });
        assert_eq!(made.map(|p| p.hlsl), Ok("x".to_string()));
        assert_eq!(
            hatches.get(Hatch::ComputeEntryRebuilt),
            1,
            "a made one is not"
        );
    }

    /// A draw entry of `text`, a mesh entry's with `waves` when given.
    fn text_entry(text: &str, waves: Option<&str>) -> DrawEntry {
        DrawEntry {
            hlsl: text.to_string(),
            stops: Vec::new(),
            handed_on: Vec::new(),
            user_sgprs: Err(LaunchRefusal::NotRead),
            inputs: Ok(None),
            setup: None,
            fetch: None,
            image: None,
            unwritten: Vec::new(),
            mesh: waves.map(|waves| anaconda_shader::container::MeshEntry {
                waves_hlsl: waves.to_string(),
                wave_dwords: 4,
            }),
        }
    }

    /// A lowering of synthetic code: its text names every byte, so other
    /// code gives other text; code starting with 0 does not lower.
    fn lowered_from(code: &[u8]) -> Option<DrawEntry> {
        let text = format!("{code:02x?}");
        (code.first() != Some(&0)).then(|| text_entry(&text, Some(&text)))
    }

    #[test]
    fn a_dropped_text_is_lowered_again_the_same_after_the_title_s_code_is_overwritten() {
        let hatches = Arc::new(anaconda_measure::HatchTally::new());
        let run = anaconda_native::RunContext::new(0, Arc::clone(&hatches), None);
        let mut title = *b"dropped text code";
        let first = lowered_from(&title).unwrap();
        let again = relower(read_code(&title), lowered_from);
        let held = Held::kept(lowered_from(&title).unwrap(), Some(again));
        // The title frees and reuses its code, then a newer text over a
        // bound of 0 drops this one.
        title.fill(0);
        let newer = ShaderText::rebuildable("newest", Arc::new(|| None), 0);
        let text = anaconda_native::with_current(&run, || held.text.text());
        assert_eq!(text.as_deref(), Some(first.hlsl.as_str()));
        assert_eq!(hatches.get(Hatch::DrawTextRebuilt), 1);
        assert_eq!(hatches.get(Hatch::DrawTextLost), 0);
        drop(newer);
    }

    #[test]
    fn a_text_lowered_again_off_any_run_counts_in_the_run_it_was_made_in() {
        let hatches = Arc::new(anaconda_measure::HatchTally::new());
        let run = anaconda_native::RunContext::new(0, Arc::clone(&hatches), None);
        let code = *b"\0 lowered on a worker";
        let lost = anaconda_native::with_current(&run, || relower(read_code(&code), lowered_from));
        assert!(std::thread::spawn(move || lost()).join().unwrap().is_none());
        assert_eq!(hatches.get(Hatch::DrawTextLost), 1);
    }

    #[test]
    fn a_half_is_lost_only_when_its_lowering_fails_and_halves_share_its_code() {
        let hatches = Arc::new(anaconda_measure::HatchTally::new());
        let run = anaconda_native::RunContext::new(0, Arc::clone(&hatches), None);
        let code = *b"\0 does not lower";
        let lost = relower(read_code(&code), lowered_from);
        assert!(anaconda_native::with_current(&run, || lost()).is_none());
        assert_eq!(hatches.get(Hatch::DrawTextLost), 1);
        // Two halves of the same code keep one copy of it.
        let shared = *b"code of two halves";
        let one = kept_code(read_code(&shared));
        let two = kept_code(read_code(&shared));
        assert!(Arc::ptr_eq(&one, &two));
        assert_eq!(one.bytes(), shared);
    }

    #[test]
    fn a_held_entry_s_texts_are_each_made_again_from_their_own_part() {
        static CODE: [u8; 8] = *b"heldtext";
        let again = relower(read_code(&CODE), |_| Some(text_entry("v2", Some("w2"))));
        let held = Held::kept(text_entry("v2", Some("w2")), Some(again));
        let before = anaconda_memory::text_counts();
        // A newer text over a bound of 0 drops both of these.
        let newer = ShaderText::rebuildable("newest", Arc::new(|| None), 0);
        assert_eq!(text_of(&held.text), "v2");
        assert_eq!(text_of(held.waves.as_ref().unwrap()), "w2");
        let after = anaconda_memory::text_counts();
        assert!(after.evicted >= before.evicted + 2, "{after:?}");
        assert!(after.rebuilt >= before.rebuilt + 2, "{after:?}");
        drop(newer);
    }

    #[test]
    fn a_program_is_a_partial_writer_only_when_accepted_named_or_not() {
        use recorded::ProgramWrites::{Named, Partly, PartlyUnknown, Unknown};
        const SLOTS: WriteSlots = {
            let mut slots = [SlotMask::NONE; 8];
            slots[0] = SlotMask(0b1_0010);
            slots[2] = SlotMask(0b1);
            slots[7] = SlotMask(0b100);
            slots
        };
        const NONE: WriteSlots = [SlotMask::NONE; 8];
        assert_eq!(program_writes(None, false), (Unknown, NONE));
        assert_eq!(
            program_writes(None, true),
            (PartlyUnknown, NONE),
            "not named"
        );
        assert_eq!(program_writes(Some(SLOTS), false), (Named, SLOTS));
        assert_eq!(program_writes(Some(SLOTS), true), (Partly, SLOTS));
        assert_eq!(program_writes(Some(NONE), false), (Named, NONE), "no write");
    }

    #[test]
    fn a_slot_named_past_the_most_read_is_said_by_its_table() {
        let mut named = anaconda_pipeline::launch::NO_SLOTS_NAMED;
        named[0] = 26;
        named[2] = SLOTS_READ_MOST as u16;
        assert_eq!(slots_past_read(&named), None, "the last slot read");
        named[2] = SLOTS_READ_MOST as u16 + 1;
        named[5] = 300;
        assert_eq!(
            slots_past_read(&named).unwrap(),
            "rows name table 2 slot 256, table 5 slot 299, past the 256 slots read of a table: those stay unread"
        );
    }

    #[test]
    fn a_compute_program_s_first_lines_say_its_entry_and_its_launch() {
        // A number no other test gives, so this test sees the first lines.
        let program = usize::MAX - 0xe;
        let ((pipeline, _), lines) = compute_form(program, b"DXBC");
        assert_eq!(pipeline.form, recorded::ComputeForm::Undescribed);
        assert_eq!(
            pipeline.writes,
            recorded::ProgramWrites::Unknown,
            "its rows were not read"
        );
        assert_eq!(lines.len(), 2, "{lines:?}");
        let entry = format!("compute program {program}: compute entry undescribed: not read: ");
        assert!(lines[0].starts_with(&entry), "{lines:?}");
        let launch = format!("compute program {program}: launch not read: ");
        assert!(lines[1].starts_with(&launch), "{lines:?}");
        let why = ", write slots not known: launch rows not read";
        assert!(lines[1].ends_with(why), "{lines:?}");
        assert!(
            compute_form(program, b"DXBC").1.is_empty(),
            "once a program"
        );
    }

    #[test]
    fn compute_programs_past_the_first_log_a_tally_and_the_made_ones() {
        use recorded::ComputeForm::{GroupShared, Undescribed, Waves};
        let mut tally = ComputeTally::new();
        let first = COMPUTE_PROGRAMS_LOGGED - 1;
        for n in 0..first {
            let form = if n % 2 == 0 { Undescribed } else { GroupShared };
            assert_eq!(tally.count(form, false), (true, None), "program {n}");
        }
        let (logged, line) = tally.count(Waves, false);
        assert!(logged);
        assert_eq!(
            line.as_deref(),
            Some("compute programs so far 64: made 1, group shared 31, undescribed 32")
        );
        // The 65th undescribed one logs nothing; a made or named one does.
        assert_eq!(tally.count(Undescribed, false), (false, None));
        assert_eq!(tally.count(Waves, false), (true, None));
        assert_eq!(tally.count(GroupShared, true), (true, None));
        while tally.programs < 2 * COMPUTE_PROGRAMS_LOGGED - 1 {
            assert_eq!(tally.count(Undescribed, false), (false, None));
        }
        let (logged, line) = tally.count(Undescribed, false);
        assert!(!logged);
        assert!(line
            .unwrap()
            .starts_with("compute programs so far 128: made 2, "));
        assert_eq!(tally.count(Undescribed, false), (false, None));
    }

    #[test]
    fn a_compute_description_names_its_shader_after_the_root_signature() {
        let code = *b"DXBC";
        let at = code.as_ptr() as u64;
        let mut description = [0u8; PIPELINE_DESC_BYTES];
        let (code_at, len_at) = (COMPUTE_CODE_AT, COMPUTE_CODE_AT + 8);
        description[code_at..len_at].copy_from_slice(&at.to_le_bytes());
        description[len_at..len_at + 8].copy_from_slice(&4u64.to_le_bytes());
        let (line, program) = of_compute(&description);
        let start = format!("Compute shader of 0x4 bytes at {at:#x}: not read: ");
        assert!(line.starts_with(&start), "{line}");
        assert!(program.is_some(), "read code has a program number");
        assert_eq!(
            program.map(|(p, _)| p.form),
            Some(recorded::ComputeForm::Undescribed),
            "a container that is not read makes no compute entry"
        );
        let none = of_compute(&[0; PIPELINE_DESC_BYTES]);
        let unread = "Compute shader of 0x0 bytes at 0x0: no readable code";
        assert_eq!(none, (unread.to_string(), None));
        // A length no shader has is a misread field: nothing is copied.
        description[len_at..len_at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        let (line, program) = of_compute(&description);
        assert!(line.ends_with(": no readable code"));
        assert_eq!(program, None);
        assert_eq!(of_stream(at, u64::MAX).0, ["no readable pipeline stream"]);
        assert_eq!(copied_len(MOST_COPIED as u64), Some(MOST_COPIED));
        assert_eq!(copied_len(MOST_COPIED as u64 + 1), None);
    }

    #[cfg(windows)]
    #[test]
    fn memory_that_cannot_be_read_gives_no_bytes() {
        // The first page is never mapped.
        assert_eq!(title_bytes(8, 16), None);
        assert_eq!(of_stream(8, 16).0, ["no readable pipeline stream"]);
    }

    /// Code only the input layout tests name: their layouts are seen with
    /// its entries, and with no other test's.
    static LAYOUT_CODE: [u8; 8] = *b"layouts!";

    /// An input layout record naming `count` elements at `elements`: a pad
    /// word, so the pointer is aligned, then the pointer and the count.
    fn layout_record(elements: u64, count: u32) -> Vec<u8> {
        const INPUT_LAYOUT: u32 = 12;
        record(
            INPUT_LAYOUT,
            &[0, elements as u32, (elements >> 32) as u32, count],
        )
    }

    /// A semantic name in a buffer of the most bytes read, so a read of it
    /// stays in the buffer.
    fn name_buffer(name: &[u8]) -> [u8; MOST_SEMANTIC_BYTES] {
        let mut buffer = [0; MOST_SEMANTIC_BYTES];
        buffer[..name.len()].copy_from_slice(name);
        buffer
    }

    /// An element desc: name pointer, index, format, slot, offset, class
    /// and step rate, as D3D12 lays them out.
    fn element_desc(name: &[u8], index: u32, format: u32, offset: u32) -> Vec<u8> {
        let name = name.as_ptr() as u64;
        let dwords = [index, format, 0, offset, 0, 0];
        let mut desc = name.to_le_bytes().to_vec();
        desc.extend(dwords.iter().flat_map(|d| d.to_le_bytes()));
        assert_eq!(desc.len(), INPUT_ELEMENT_BYTES);
        desc
    }

    /// The first line of `lines` that starts with `start`.
    fn line_starting<'a>(lines: &'a [String], start: &str) -> &'a str {
        let found = lines.iter().find(|l| l.starts_with(start));
        found.unwrap_or_else(|| panic!("no {start:?} in {lines:?}"))
    }

    #[test]
    fn each_input_layout_is_logged_once_and_named_on_the_draw_line() {
        use anaconda_shader::input::{R32G32B32_FLOAT, R8G8B8A8_UNORM};
        let name = name_buffer(b"LOGGEDONCE");
        let mut descs = element_desc(&name, 0, R32G32B32_FLOAT, 0);
        descs.extend(element_desc(&name, 1, R8G8B8A8_UNORM, APPEND_ALIGNED));
        let mut stream = described_with(&LAYOUT_CODE, 0);
        stream.extend(layout_record(descs.as_ptr() as u64, 2));
        let (lines, bound, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        let logged = line_starting(&lines, "input layout ");
        let number: usize = logged["input layout ".len()..]
            .split(' ')
            .next()
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("{logged}"));
        let said = format!(
            "input layout {number} of 2 elements: [LOGGEDONCE0 format 6 slot 0 offset 0 class 0 \
             step 0, LOGGEDONCE1 format 28 slot 0 offset append-aligned class 0 step 0]; \
             append-aligned offsets 1, "
        );
        assert!(logged.starts_with(&said), "{logged}");
        let named = format!("; input layout {number}");
        assert!(lines.last().unwrap().contains(&named), "{lines:?}");
        assert!(bound.is_some());
        // Seen again: named, not logged.
        let (lines, _, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert!(!lines.iter().any(|l| l.starts_with("input layout ")));
        assert!(lines.last().unwrap().contains(&named), "{lines:?}");
    }

    #[test]
    fn a_layout_not_read_is_logged_and_the_pipeline_still_described() {
        let unterminated = [b'A'; MOST_SEMANTIC_BYTES];
        let unterminated = element_desc(&unterminated, 0, 0, 0);
        let refused = [
            (layout_record(0, 1), "no readable element array"),
            (layout_record(0, 33), "33 input elements, over 32"),
            (
                layout_record(unterminated.as_ptr() as u64, 1),
                "a semantic name with no end within 64 bytes",
            ),
        ];
        for (record, why) in refused {
            let mut stream = described_with(&LAYOUT_CODE, 0);
            stream.extend(record);
            let (lines, bound, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
            let logged = line_starting(&lines, "input layout ");
            assert!(
                logged.contains(&format!(" not read: {why}, first at ")),
                "{logged}"
            );
            assert!(bound.is_some(), "{lines:?}");
        }
        // The same refusal at another address is the same layout: not
        // logged again.
        let elsewhere = [b'A'; MOST_SEMANTIC_BYTES];
        let elsewhere = element_desc(&elsewhere, 0, 0, 0);
        let mut stream = described_with(&LAYOUT_CODE, 0);
        stream.extend(layout_record(elsewhere.as_ptr() as u64, 1));
        let (lines, _, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert!(
            !lines.iter().any(|l| l.starts_with("input layout ")),
            "{lines:?}"
        );
    }

    #[test]
    fn a_semantic_name_is_logged_escaped() {
        let name = name_buffer(b"A\nB");
        let desc = element_desc(&name, 0, 0, 0);
        let element = InputElement::parse(desc[..].try_into().unwrap(), &name).unwrap();
        assert!(element_said(&element).starts_with("A\\nB0 format"));
    }

    #[test]
    fn a_semantic_name_is_read_into_the_next_page_only_without_an_end() {
        let pages = vec![0u8; 3 * PAGE_BYTES as usize];
        let base = pages.as_ptr() as u64;
        // Three bytes before a page end.
        let at = (base / PAGE_BYTES + 2) * PAGE_BYTES - 3;
        let mut pages = pages;
        let put = |pages: &mut Vec<u8>, name: &[u8]| {
            let from = (at - base) as usize;
            pages[from..from + name.len()].copy_from_slice(name);
        };
        put(&mut pages, b"AB\0");
        assert_eq!(semantic_name(at), Some(b"AB\0".to_vec()));
        put(&mut pages, b"ABCDE\0");
        let name = semantic_name(at).unwrap();
        assert_eq!(name.len(), MOST_SEMANTIC_BYTES);
        assert!(name.starts_with(b"ABCDE\0"));
    }

    #[test]
    fn a_held_entry_keeps_its_texts_apart_and_shares_them() {
        let entry = DrawEntry {
            hlsl: "vertex text".to_string(),
            stops: Vec::new(),
            handed_on: Vec::new(),
            user_sgprs: Err(LaunchRefusal::NotRead),
            inputs: Ok(None),
            setup: None,
            fetch: None,
            image: None,
            unwritten: Vec::new(),
            mesh: Some(anaconda_shader::container::MeshEntry {
                waves_hlsl: "waves text".to_string(),
                wave_dwords: 4,
            }),
        };
        let held = Held::new(entry);
        assert!(held.hlsl.is_empty() && held.mesh.as_ref().unwrap().waves_hlsl.is_empty());
        assert_eq!(text_of(&held.text), "vertex text");
        assert_eq!(text_of(held.waves.as_ref().unwrap()), "waves text");
        // Two descriptions of the same half hand the host the same text.
        let entries = entries(Arc::clone(&held), None);
        let carried = anaconda_pipeline::OPAQUE;
        let state = State {
            targets: Vec::new(),
            depth: 0,
            topology: 0,
            samples: 1,
            carried: Ok(carried),
        };
        let no_names = Default::default();
        let a = draw_pipeline(&entries, None, &state, &carried, None, &no_names);
        let b = draw_pipeline(&entries, None, &state, &carried, None, &no_names);
        assert!(Arc::ptr_eq(a.vertex, b.vertex) && Arc::ptr_eq(a.vertex, &held.text));
        assert!(Arc::ptr_eq(
            a.mesh.unwrap().waves,
            held.waves.as_ref().unwrap()
        ));
    }

    #[test]
    fn code_seen_with_a_second_layout_is_counted() {
        let entry = DrawEntry {
            hlsl: String::new(),
            stops: Vec::new(),
            handed_on: Vec::new(),
            user_sgprs: Err(LaunchRefusal::NotRead),
            inputs: Ok(None),
            setup: None,
            fetch: None,
            image: None,
            unwritten: Vec::new(),
            mesh: None,
        };
        let mut draws = Draws {
            entries: BTreeMap::new(),
            descriptions: Vec::new(),
            numbers: BTreeMap::new(),
            layouts: BTreeMap::new(),
            plans: BTreeMap::new(),
            two_layouts: BTreeSet::new(),
            lowerings: Lowerings::NONE,
        };
        let entry = Held::new(entry);
        let (a, b) = (
            Arc::new(entries(entry.clone(), Some(entry.clone()))),
            Arc::new(entries(entry.clone(), Some(entry))),
        );
        assert_eq!(draws.layout_said(&a, Some(1)), "input layout 1");
        assert_eq!(draws.layout_said(&a, Some(1)), "input layout 1");
        assert_eq!(
            draws.layout_said(&a, None),
            "no input layout, its entries first seen with input layout 1; \
             entries seen with two layouts 1"
        );
        assert_eq!(draws.layout_said(&b, None), "no input layout");
        let second = draws.layout_said(&b, Some(2));
        assert!(
            second.ends_with("entries seen with two layouts 2"),
            "{second}"
        );
        // The same code again counts once.
        let again = draws.layout_said(&a, Some(3));
        assert!(
            again.ends_with("entries seen with two layouts 2"),
            "{again}"
        );
    }

    /// `code`, as a pipeline's stream would have it read.
    fn read_code(code: &[u8]) -> ReadCode<'_> {
        ReadCode {
            bytes: code,
            hash: CodeHash::of(code),
        }
    }

    #[test]
    fn a_half_is_lowered_once_for_every_pair_that_shares_it() {
        // Code no other test names, so no other test lowers its halves.
        let (vertex, pixel, other) = (b"halves v", b"halves p", b"halves o");
        let (vertex, pixel, other) = (read_code(vertex), read_code(pixel), read_code(other));
        let one = [ColourFormat::Abgr32];
        let (made, lowered) = lowered_entries(vertex, Some(pixel), &one, 0, None, false);
        let line = made.expect_err("not containers");
        assert!(
            line.starts_with("draw entries: vertex not read: "),
            "{line}"
        );
        assert_eq!(lowered, (true, true));
        // Another pixel shares the vertex half; the same pair shares both.
        assert_eq!(
            lowered_entries(vertex, Some(other), &one, 0, None, false).1,
            (false, true)
        );
        let (again, lowered) = lowered_entries(vertex, Some(pixel), &one, 0, None, false);
        assert_eq!(lowered, (false, false));
        assert_eq!(again.expect_err("not containers"), line);
        // Other formats or another layout are other halves.
        let two = [ColourFormat::R32; 2];
        assert_eq!(
            lowered_entries(vertex, Some(pixel), &two, 0, None, false).1,
            (false, true)
        );
        let layout = (usize::MAX, Ok(Vec::new()));
        let lowered = lowered_entries(vertex, Some(pixel), &one, 0, Some(&layout), false).1;
        assert_eq!(lowered, (true, false));
    }

    #[test]
    fn the_halves_shared_are_said_once_every_so_many_pairs() {
        let mut lowerings = Lowerings::NONE;
        lowerings.pairs = LOWERINGS_LOGGED_EVERY - 1;
        assert_eq!(lowerings.said(), None);
        lowerings.pairs += 1;
        lowerings.vertices = 3;
        lowerings.pixels = 5;
        let said = lowerings.said().expect("due");
        assert_eq!(
            said,
            format!(
                "draw entry halves after {LOWERINGS_LOGGED_EVERY} pairs: vertex lowered 3, \
                 shared {}; pixel lowered 5, shared {}",
                LOWERINGS_LOGGED_EVERY - 3,
                LOWERINGS_LOGGED_EVERY - 5
            )
        );
        assert_eq!(lowerings.said(), None, "said once");
        lowerings.pairs = 2 * LOWERINGS_LOGGED_EVERY + 1;
        assert!(lowerings.said().is_some());
    }

    static PLANNED_CODE: [u8; 8] = *b"planned!";

    #[test]
    fn a_pipeline_of_another_plan_keeps_its_number_and_says_its_layouts() {
        use anaconda_shader::input::{InputEntry, FIRST_INPUT_VGPR, R32G32B32_FLOAT};
        const XYZ: u8 = 0x7;
        const LATER: u32 = 16;
        let record = InputRecord {
            entries: vec![InputEntry {
                register: 0,
                used: XYZ,
                first_vgpr: FIRST_INPUT_VGPR,
            }],
            vertex_id: false,
            instance_id: false,
        };
        let signature = vec![SignatureElement {
            name: "PLANNED".to_string(),
            index: 0,
            system_value: 0,
            register: 0,
            mask: XYZ,
            used: XYZ,
        }];
        let name = name_buffer(b"PLANNED");
        let unused = name_buffer(b"UNUSED");
        let first = element_desc(&name, 0, R32G32B32_FLOAT, 0);
        let mut more = first.clone();
        more.extend(element_desc(&unused, 0, R32G32B32_FLOAT, LATER));
        let moved = element_desc(&name, 0, R32G32B32_FLOAT, LATER);
        let pipeline = |descs: &[u8]| {
            let inputs = Ok(Some((record.clone(), signature.clone())));
            let mut stream = described_reading(&PLANNED_CODE, inputs, 0);
            let count = (descs.len() / INPUT_ELEMENT_BYTES) as u32;
            stream.extend(layout_record(descs.as_ptr() as u64, count));
            bound(stream).expect("described")
        };
        let planned = pipeline(&first);
        assert_eq!(planned.plan_changed, None);
        // An element the shader does not read changes no plan.
        let unread = pipeline(&more);
        assert_eq!(unread.plan_changed, None);
        // Another offset is another plan: the same number, both layouts.
        let other = pipeline(&moved);
        assert_eq!(other.description, planned.description);
        assert_eq!(unread.description, planned.description);
        let changed = other.plan_changed.expect("another plan");
        assert!(changed.entries.is_some() && changed.pipeline.is_some());
        assert_ne!(changed.entries, changed.pipeline);
        // The first plan's pipelines are still not changed.
        assert_eq!(pipeline(&first).plan_changed, None);
    }

    #[test]
    fn the_draw_line_joins_a_fetching_shaders_inputs_to_its_layout() {
        use anaconda_shader::input::{
            InputEntry, FIRST_INPUT_VGPR, INPUT_VGPR_STEP, PER_VERTEX, R32G32B32_FLOAT,
            R32G32_FLOAT, R8G8B8A8_UNORM,
        };
        const UNREAD_FORMAT: u32 = 11;
        // The used masks of three, four and two components.
        const XYZ: u8 = 0x7;
        const XYZW: u8 = 0xf;
        const XY: u8 = 0x3;
        let entry = |register: u8, used| InputEntry {
            register,
            used,
            first_vgpr: FIRST_INPUT_VGPR + INPUT_VGPR_STEP * register,
        };
        let record = InputRecord {
            entries: vec![entry(0, XYZ), entry(1, XYZW), entry(2, XY)],
            vertex_id: false,
            instance_id: false,
        };
        let signed = |name: &str, register| SignatureElement {
            name: name.to_string(),
            index: 0,
            system_value: 0,
            register,
            mask: XYZW,
            used: XYZW,
        };
        let signature = vec![
            signed("POSITION", 0),
            signed("COLOR", 1),
            signed("TEXCOORD", 2),
        ];
        let element = |semantic: &str, format, offset| InputElement {
            semantic: semantic.to_string(),
            index: 0,
            format,
            slot: 0,
            offset,
            class: PER_VERTEX,
            step: 0,
        };
        let elements = vec![
            element("POSITION", R32G32B32_FLOAT, 0),
            element("COLOR", R8G8B8A8_UNORM, 12),
            element("TEXCOORD", R32G32_FLOAT, 16),
        ];
        let inputs = Ok(Some((record, signature)));
        type Inputs = Result<Option<VertexInputs>, InputRefusal>;
        fn said(inputs: &Inputs, layout: Option<&(usize, InputLayout)>) -> Option<String> {
            inputs_said(planned(inputs, layout).as_ref(), layout)
        }
        fn facts(inputs: &Inputs, layout: Option<&(usize, InputLayout)>) -> Option<FetchFacts> {
            let fetch = planned(inputs, layout).map(|p| p.map(|(_, fetch)| fetch));
            fetch_facts(fetch.as_ref())
        }
        assert_eq!(
            said(&inputs, Some(&(3, Ok(elements.clone())))).unwrap(),
            "vertex inputs: layout 3; POSITION0 -> register 0 -> v4-v6; \
             COLOR0 -> register 1 -> v8-v11; TEXCOORD0 -> register 2 -> v12-v13; \
             slot 0 reads 24 bytes"
        );
        // The GPU side gets the plan as the vertex-0 line decodes it.
        let input = |semantic: &str, offset, components, component_bytes| FetchInput {
            semantic: semantic.to_string(),
            offset,
            components,
            component_bytes,
        };
        assert_eq!(
            facts(&inputs, Some(&(3, Ok(elements.clone())))),
            Some(FetchFacts {
                slot: 0,
                reads: 24,
                inputs: vec![
                    input("POSITION0", 0, 3, 4),
                    input("COLOR0", 12, 4, 1),
                    input("TEXCOORD0", 16, 2, 4),
                ],
            })
        );
        assert_eq!(facts(&inputs, None), None, "a refused plan");
        assert_eq!(facts(&Ok(None), None), None, "no fetch");
        let mut unread = elements;
        unread[1].format = UNREAD_FORMAT;
        assert_eq!(
            said(&inputs, Some(&(3, Ok(unread)))).unwrap(),
            "vertex inputs: layout 3; refused: Format 11"
        );
        assert_eq!(
            said(&inputs, Some(&(4, Err("not read".to_string())))).unwrap(),
            "vertex inputs: layout 4; refused: Layout: the input layout was not read"
        );
        assert_eq!(
            said(&inputs, None).unwrap(),
            "vertex inputs: no layout; refused: Unfed: POSITION0 (input register 0) \
             has no layout element"
        );
        // A record refusal is said by name; a shader with no fetch says nothing.
        let refused = Err(InputRefusal::Count(9));
        assert_eq!(
            said(&refused, None).unwrap(),
            "vertex inputs: no layout; refused: Count: 9 entries, above 7"
        );
        assert_eq!(said(&Ok(None), None), None);
    }
}
