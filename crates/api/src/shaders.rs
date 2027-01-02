//! What the shader translator makes of each shader the title gives
//! pipeline creation (design.md §5 step 5): a line per shader for the run
//! log, which with `ANACONDA_SHADER_SURVEY` says which instructions the
//! translator still owes it. Each graphics pipeline is given the number of
//! its description (docs/shader-draw-form.md §9.5), shared by every pipeline
//! described the same, and whether the host carries its blend, rasteriser
//! and depth-stencil state (§9.9 step 9), unless its shaders have no
//! readable code or draw to targets no entry is made for. Its draw entries
//! (§8 step 6) are lowered from a copy of its code when the first draw asks
//! for them, which gives the description's draw line (§12.4 step 75); a run
//! that surveys its shaders, or whose GPU makes draw pipelines
//! (`ANACONDA_DRAW_PIPELINES`), makes them in the create call.
//! The first time a shader's code is seen it also gets a line of what its
//! container says besides the code, as hex dwords (shader-resources.md
//! PR 3, Q7); with `ANACONDA_SHADER_SURVEY`, a survey line before it too:
//! what it holds behind its first stops, in counts (§10).
//! Each distinct input layout is copied at creation, logged once with a
//! number, and named by number on the draw line (docs/shader-draw-form.md
//! §9.9, vertex fetch 1); nothing is keyed on it. A fetching vertex
//! shader's line adds its inputs joined to that layout, or the refusal
//! (`anaconda_shader::input::plan`, vertex fetch 2b). The entries of a
//! code pair are lowered with the first layout created with it, by that
//! plan's fetch, which goes to the GPU side with their descriptions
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
use anaconda_memory::list::replay::MadeDispatch;
use anaconda_memory::list::resolve::{FetchFacts, FetchInput};
use anaconda_memory::list::table::SLOTS_READ_MOST;
use anaconda_memory::list::{MeshGap, PlanChanged};
use anaconda_memory::{
    ComputeLowering, ComputeProgram, Descriptions, DrawPipeline, KeptCode, MeshPipeline, ShaderText,
};
use anaconda_native::with_run;
use anaconda_pipeline::launch::{
    combined, Launch, LaunchRefusal, SlotMask, SlotsNamed, WriteSlots,
};
use anaconda_pipeline::{
    carried, depth_unnamed, dual_source, host_topology, input_layout_bytes, parse,
    rectangle_cull_ignored, Blend, Blob, Carried, InputElement, Rasterizer, Stage, Subobject,
    APPEND_ALIGNED, INPUT_ELEMENT_BYTES, MAX_RENDER_TARGETS, MOST_SEMANTIC_BYTES, OPAQUE,
    TOPOLOGY_RECTANGLE, TOPOLOGY_TRIANGLE,
};
use anaconda_shader::container::{
    compute_entry, compute_launch_line, compute_line, compute_refusal, compute_rows_line,
    compute_writes, draw_line, mesh_entry, pixel_entry, report, vertex_entry, vertex_inputs,
    ComputeEntry, ComputeNotMade, DrawEntry, InputLayout, StepLimits, VertexInputs,
};
use anaconda_shader::input::{
    format_shape, highest_component, plan, Fetch, FetchedSlot, InputRecord, InputRefusal,
};
use anaconda_shader::{rectangle, triangle, ColourFormat, DrawError, GeometryStop};
use sha2::{Digest, Sha256};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};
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
    let mut bytes = vec![0u8; copied_len(len)?];
    anaconda_watch::read_memory(address, &mut bytes).then_some(bytes)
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
/// each code and not a copy of the code. The code of a described pipeline
/// is kept once for the run beside them ([`kept_code`]).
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
/// or the one line that says why the stream gives no pipeline, and lines on
/// what keeps its draws from being made as it asks ([`of_draw`]); the number
/// of its description and whether the host carries its state; and, for a
/// mesh pipeline with no description, why ([`MeshGap`], §12.4 step 25). A
/// mesh pipeline is one whose stream holds the console's primitive shader
/// record (§12), whose entries are its mesh entry
/// (`anaconda_shader::container::mesh_entry`) in place of a vertex entry,
/// and the pixel entry linked to it; a described one says so in its
/// description ([`recorded::Pipeline::mesh`]). A pipeline with no pixel
/// shader that names a depth format is described from its vertex or mesh
/// entry alone, drawing depth and stencil only (§12.4 step 27).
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
            let layout = layout.as_ref();
            let (said, described) = of_draw(vertex, pixel, layout, &state, mesh, surveyed());
            lines.extend(said);
            // Of a carried state only: a refused one draws nothing.
            let ignored = rectangle_cull_ignored(&pipeline).filter(|_| state.carried.is_ok());
            if let Some((asked, (description, _))) = ignored.as_ref().zip(described) {
                lines.push(format!(
                    "description {description}: {}",
                    cull_ignored_said(asked)
                ));
            }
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
/// worked out once for every description that shares them ([`Pair`]). Each
/// entry is shared with every pair of the same half ([`VERTICES`],
/// [`PIXELS`]).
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

/// A shader of a [`Pair`]: where the title's code was when the pair was
/// made, which the shader's own line names too; a copy of it, as the title
/// may free or reuse its own before a draw needs it ([`kept_code`]); and its
/// hash.
type Kept = (Blob, Arc<KeptCode>, CodeHash);

/// A graphics pipeline's shaders, as the first create call of its [`Code`]
/// gave them, and their entries once a draw asks for them. The title makes
/// some 80,000 pipelines while it loads and draws with a few hundred, and
/// each create call waits for what the host does inside it, so nothing is
/// lowered there (docs/shader-draw-form.md §12.4 step 75).
#[derive(Debug)]
struct Pair {
    /// The vertex code, or a mesh pipeline's primitive code.
    vertex: Kept,
    pixel: Option<Kept>,
    /// Each target's export format, and which targets are integer
    /// ([`integer_targets`]).
    formats: Vec<ColourFormat>,
    integer: u8,
    mesh: bool,
    /// The numbered input layout of the first pipeline, which the vertex
    /// entry is lowered with.
    layout: Option<(usize, InputLayout)>,
    /// What the vertex shader reads, or why that is not taken
    /// ([`vertex_inputs`]).
    inputs: Result<Option<VertexInputs>, InputRefusal>,
    /// The fetch plan of `inputs` from `layout`; none with no fetch. A
    /// pipeline of other plan is dropped at its draws (design
    /// vertex-fetch.md F3).
    plan: Option<Result<Fetch, InputRefusal>>,
    /// The entries, or the line on why they are not made and of which
    /// codes, once asked for.
    entries: OnceLock<Result<Entries, String>>,
}

impl Pair {
    /// The pair's entries, lowered by the first call: another meanwhile
    /// waits for it. Called with [`DRAWS`] free.
    fn entries(&self) -> Result<&Entries, &String> {
        fn code((_, code, hash): &Kept) -> ReadCode<'_> {
            ReadCode {
                bytes: code.bytes(),
                hash: *hash,
            }
        }
        let made = self.entries.get_or_init(|| {
            timed(Work::DrawEntries, || {
                lowered_entries(
                    code(&self.vertex),
                    self.pixel.as_ref().map(code),
                    &self.formats,
                    self.integer,
                    self.layout.as_ref(),
                    self.mesh,
                )
                .map_err(|why| format!("{why}; {}", self.codes()))
            })
        });
        made.as_ref()
    }

    /// Both codes by length and address, as their own lines name them.
    fn codes(&self) -> String {
        let code = |(at, ..): &Kept| format!("{:#x} bytes at {:#x}", at.len, at.address);
        let pixel = self.pixel.as_ref().map_or(NO_PIXEL.to_string(), code);
        format!("vertex code {}, pixel code {pixel}", code(&self.vertex))
    }
}

/// What a graphics pipeline is drawn with (docs/shader-draw-form.md §9.5):
/// its shaders, whose entries hold their stop tables, and the rest of its
/// state.
#[derive(Debug)]
struct Description {
    /// Shared with every description of the same code and target formats.
    pair: Arc<Pair>,
    state: State,
    /// Whether its entries were asked for ([`asked`]).
    asked: bool,
}

/// The pairs of shaders seen, and the descriptions given numbers.
struct Draws {
    /// The pair of each vertex code, pixel code and target formats seen, so
    /// a pair many pipelines share is lowered once. Not keyed on the input
    /// layout (design vertex-fetch.md F3).
    pairs: BTreeMap<Code, Arc<Pair>>,
    /// Each description once; a description's number is its place here.
    descriptions: Vec<Description>,
    /// Each description's number, by the address of its pair and its
    /// state; the `Arc` in `descriptions` keeps the address taken.
    numbers: BTreeMap<(usize, State), usize>,
}

static DRAWS: Mutex<Draws> = Mutex::new(Draws {
    pairs: BTreeMap::new(),
    descriptions: Vec::new(),
    numbers: BTreeMap::new(),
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
    /// The number of the description of `pair` drawing with `state`, given
    /// now if it has none.
    fn number(&mut self, pair: &Arc<Pair>, state: &State) -> usize {
        let key = (Arc::as_ptr(pair) as usize, state.clone());
        *self.numbers.entry(key).or_insert_with(|| {
            self.descriptions.push(Description {
                pair: Arc::clone(pair),
                state: state.clone(),
                asked: false,
            });
            self.descriptions.len() - 1
        })
    }
}

/// Whether the run's GPU makes a host pipeline of each pipeline in its
/// create call.
fn pipelines_at_creation() -> bool {
    with_run(|r| r.gpu().is_some_and(|g| g.makes_draw_pipelines())) == Some(true)
}

/// Describes the pipeline of a vertex and pixel code drawing with `state`:
/// the number of its description, with its input layouts when its fetch plan
/// is not its pair's; none when its shaders are refused ([`pair_of`]). For a
/// `mesh` pipeline the vertex code is its primitive shader's; with no
/// `pixel` code, the pipeline draws depth and stencil only. With it, the
/// lines of its create call: why it has no description, what its own fetch
/// plan is when not its pair's, why its state is not carried, or what
/// [`at_creation`] says in a run that makes its entries now: one that is
/// `surveyed`, or whose GPU makes draw pipelines. Its draw line comes as
/// they are made ([`Described::make`]), in any other run at its first draw.
fn of_draw(
    vertex: Shader,
    pixel: Option<Shader>,
    layout: Option<&(usize, InputLayout)>,
    state: &State,
    mesh: bool,
    surveyed: bool,
) -> (Vec<String>, Option<(usize, Option<PlanChanged>)>) {
    let (pair, number) = match pair_of(vertex, pixel, layout, state, mesh) {
        Ok(described) => described,
        Err(why) => {
            count_missing();
            return (vec![said_of(mesh, &why)], None);
        }
    };
    // Plans, not layouts: an element the shader does not read changes
    // nothing.
    let own = fetch_planned(&pair.inputs, layout);
    let numbered = |layout: Option<&(usize, InputLayout)>| layout.map(|(n, _)| *n);
    let plan_changed = (own != pair.plan).then(|| PlanChanged {
        entries: numbered(pair.layout.as_ref()),
        pipeline: numbered(layout),
    });
    let mut lines = Vec::new();
    if plan_changed.is_some() {
        let said = inputs_said(planned(&pair.inputs, layout).as_ref(), layout);
        lines.extend(said.map(|said| format!("description {number}: another plan: {said}")));
    }
    match &state.carried {
        Err(why) => {
            count_missing();
            let mut line = format!("description {number}: state not carried: {why}");
            if surveyed {
                // Its draws are refused before they ask for the entries.
                let entries = pair.entries().map_or_else(String::clone, made_line);
                line = format!("{line}; {entries}");
            }
            lines.push(said_of(mesh, &line));
        }
        Ok(_) if surveyed || pipelines_at_creation() => lines.extend(at_creation(number)),
        Ok(_) => {}
    }
    (lines, Some((number, plan_changed)))
}

/// What [`at_creation`] answers for a run whose GPU makes no draw pipelines.
const NOT_ASKED: &str = "no host pipeline asked for";

/// Makes the entries of description `number` in its pipeline's create call,
/// and, where the run's GPU makes draw pipelines, its host pipeline: the
/// line with its number, or on why either is not made.
fn at_creation(number: usize) -> Option<String> {
    let made = Described.make(number, &mut |pipeline| {
        let made = with_run(|r| r.gpu()?.draw_pipeline(pipeline));
        made.flatten().unwrap_or_else(|| Err(NOT_ASKED.to_string()))
    });
    match made {
        Ok(n) => Some(format!("description {number}: host pipeline {n}")),
        Err(why) if why == NOT_ASKED => None,
        Err(why) => {
            count_missing();
            Some(format!("description {number}: no host pipeline: {why}"))
        }
    }
}

/// Counts a graphics or compute pipeline with no host pipeline, only where
/// the run's GPU makes them at creation: elsewhere none is missing, none
/// being asked for.
fn count_missing() {
    if pipelines_at_creation() {
        with_run(|r| r.hatches.add(Hatch::PipelineMissing));
    }
}

/// `line` on a pipeline's draws, said of a mesh pipeline when it is a
/// `mesh` one's.
fn said_of(mesh: bool, line: &str) -> String {
    let prefix = if mesh { MESH_PREFIX } else { "" };
    format!("{prefix}{line}")
}

/// The draw line (docs/shader-draw-form.md §8 step 6) of description
/// `number`: what `entries`, made of `pair`, hold and how a draw of them
/// with `state` is set up, its blend, rasteriser and depth-stencil state
/// carried as `carried`.
fn draw_said(
    pair: &Pair,
    entries: &Entries,
    number: usize,
    state: &State,
    carried: &Carried,
) -> String {
    let (_, pixel, launch) = entries;
    let line = made_line(entries);
    let geometry = match (geometry(entries, state), state.topology) {
        (Err(why), _) => format!(", geometry not made: {why}"),
        (Ok(None), _) => String::new(),
        (Ok(Some(_)), TOPOLOGY_RECTANGLE) => ", geometry made for a rectangle list".to_string(),
        (Ok(Some(_)), _) => ", setup geometry made for a triangle list".to_string(),
    };
    // What the pixel's wave is launched with rests on assumptions, counted per
    // made draw (`Hatch::InterpolationAssumed`).
    let assumed = if pixel.as_ref().is_some_and(|p| p.launch_assumed()) {
        ", interpolation assumed"
    } else {
        ""
    };
    let layout = pair.layout.as_ref();
    let named = layout_named(layout.map(|(n, _)| *n));
    let inputs = inputs_said(planned(&pair.inputs, layout).as_ref(), layout);
    let inputs = inputs.map_or(String::new(), |said| format!("; {said}"));
    said_of(
        pair.mesh,
        &format!(
            "{line}{geometry}{assumed}; description {number}; {}; {named}{inputs}; \
             targets {:?}, depth {}; {}; {}",
            pair.codes(),
            state.targets,
            state.depth,
            launch_said(launch),
            carried_said(carried)
        ),
    )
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

/// The fetch of [`planned`], without its record.
fn fetch_planned(
    inputs: &Result<Option<VertexInputs>, InputRefusal>,
    layout: Option<&(usize, InputLayout)>,
) -> Option<Result<Fetch, InputRefusal>> {
    planned(inputs, layout).map(|planned| planned.map(|(_, fetch)| fetch))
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

/// What the vertex entry's `fetch` reads of each slot, for the GPU side;
/// none for an entry that does not fetch: no fetch, or its plan or scan
/// refused.
fn fetch_facts(fetch: Option<&Result<Fetch, InputRefusal>>) -> Vec<FetchFacts> {
    let Some(Ok(fetch)) = fetch else {
        return Vec::new();
    };
    let facts = fetch.slots.iter().map(|&FetchedSlot { slot, reads }| {
        let inputs = fetch.inputs.iter().filter(|input| input.slot == slot);
        let inputs = inputs.map(|input| {
            let (components, bytes) = format_shape(input.format).expect("a planned format reads");
            FetchInput {
                semantic: input.semantic.clone(),
                offset: input.offset,
                components,
                component_bytes: bytes / components,
            }
        });
        FetchFacts {
            slot,
            reads,
            inputs: inputs.collect(),
        }
    });
    facts.collect()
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
    let slots = fetch.slots.iter();
    said.extend(slots.map(|s| format!("slot {} reads {} bytes", s.slot, s.reads)));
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

/// The draw entries' line of `entries` made.
fn made_line((vertex, pixel, _): &Entries) -> String {
    let pixel = pixel.as_ref().map(|p| Ok(&p.entry));
    entries_line(Ok(&vertex.entry), pixel)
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

/// What the create call of a rectangle pipeline says when its stream asks
/// for the culling of `asked`: the title's own values, in D3D12's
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
    fetch: &'a [FetchFacts],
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
        learns: [Some(vertex), pixel.as_ref()].map(|entry| entry?.learns.as_deref()),
        fetch,
        interpolates: pixel.as_ref().is_some_and(|p| p.launch_assumed()),
        images: [&vertex.images, pixel.as_ref().map_or(&[], |p| &p.images)],
        table_slots: [
            &vertex.table_slots,
            pixel.as_ref().map_or(&[], |p| &p.table_slots),
        ],
        written: [Some(vertex), pixel.as_ref()].map(|entry| entry?.written.as_ref()?.as_ref().ok()),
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
/// step 11).
pub struct Described;

/// Description `number`'s pair and state, and whether this is the first
/// time its entries are asked for, when its draw line is logged.
fn asked(number: usize) -> Result<(Arc<Pair>, State, bool), String> {
    let mut draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
    let described = draws
        .descriptions
        .get_mut(number)
        .ok_or_else(|| format!("no description {number}"))?;
    let first = !std::mem::replace(&mut described.asked, true);
    Ok((Arc::clone(&described.pair), described.state.clone(), first))
}

/// Makes `description`'s host pipeline with `make`: lowers its entries
/// when no other of its pair has, on the calling thread, and gives `say`
/// its draw line the first time.
fn make_described(
    description: usize,
    make: &mut dyn FnMut(&DrawPipeline<'_>) -> Result<usize, String>,
    say: &mut dyn FnMut(&str),
) -> Result<usize, String> {
    // Copied out, so the host lowers and compiles with the lock free.
    let (pair, state, first) = asked(description)?;
    let carried = state
        .carried
        .as_ref()
        .map_err(|e| format!("state not carried: {e}"))?;
    let entries = pair.entries().map_err(|why| said_of(pair.mesh, why))?;
    if first {
        say(&draw_said(&pair, entries, description, &state, carried));
    }
    let fetch = fetch_facts(entries.0.fetch.as_ref());
    let unwritten = unwritten(entries, &state);
    if let (true, Some(why)) = (
        entries.1.is_some(),
        colour_missing(&carried.blend, state.targets.len(), &unwritten),
    ) {
        return Err(format!("state not carried: {why}"));
    }
    if stores_twice(entries, &state, &carried.rasterizer) {
        return Err(format!("state not carried: {STORES_TWICE}"));
    }
    let carried = unwritten_masked(carried, &unwritten);
    let geometry = geometry(entries, &state).map_err(|e| format!("geometry not made: {e}"))?;
    let geometry = geometry.map(|g| Arc::new(ShaderText::new(g)));
    let stop_names = [
        entries.0.stop_names(),
        entries.1.as_ref().map_or_else(Vec::new, |p| p.stop_names()),
    ];
    make(&draw_pipeline(
        entries,
        geometry.as_ref(),
        &state,
        &carried,
        &fetch,
        &stop_names,
    ))
}

impl Descriptions for Described {
    fn make(
        &self,
        description: usize,
        make: &mut dyn FnMut(&DrawPipeline<'_>) -> Result<usize, String>,
    ) -> Result<usize, String> {
        make_described(description, make, &mut |line| eprintln!("[shader] {line}"))
    }

    /// Gives the host what lowers compute program `program`'s entry, once:
    /// the code goes with it, as the host keeps what it makes of it
    /// (rule 19).
    fn compute(&self, program: usize) -> Result<ComputeLowering, String> {
        let code = COMPUTE_CODES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&program)
            .ok_or_else(|| format!("no compute entry for program {program}, or taken before"))?;
        Ok(ComputeLowering {
            code_bytes: code.bytes().len(),
            lower: Box::new(move || lowered_program(program, code.bytes())),
        })
    }

    fn unserved(&self, descriptor: u64) -> bool {
        crate::device::write_targets().unserved(descriptor)
    }
}

/// The entry of compute program `program`, lowered from its `code`
/// (`anaconda_shader::container::compute_entry`, compute replay plan C3),
/// as the host takes it, with the line on what stops its waves; or the
/// line on why it is not made.
fn lowered_program(program: usize, code: &[u8]) -> Result<ComputeProgram, String> {
    let entry = compute_entry(code, step_limits());
    let line = compute_line(&entry);
    let Ok(entry) = entry else { return Err(line) };
    eprintln!("[shader] compute program {program}: {line}");
    Ok(host_program(entry, dumped_programs().0.contains(&program)))
}

/// `entry` as the host takes it, `dumped` when the owner named its program
/// for evidence.
fn host_program(entry: ComputeEntry, dumped: bool) -> ComputeProgram {
    ComputeProgram {
        hlsl: entry.hlsl,
        launch: entry.launch,
        table_slots: entry.table_slots,
        images: entry.images,
        program: entry.program,
        wave_dwords: entry.wave_dwords,
        waves_a_group: entry.waves_a_group,
        stop_names: entry.stop_names,
        not_given_stops: anaconda_shader::not_given_stop_slots(&entry.stops),
        shape_image: entry.shape_image,
        shape_rows: entry.shape_rows,
        group: entry.group,
        step_limit: entry.step_limit,
        dumped,
        assumes: MadeDispatch {
            depth_assumed: entry.depth_assumed,
            past_bound_zero: entry.past_bound_zero,
            approximate: entry.approximate,
            lds_assumed: entry.lds_assumed,
            placeholder: false,
            loaded: false,
            footprint_assumed: false,
        },
    }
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

/// Why `blend` cannot be made with a pixel entry of `targets` render targets
/// that leaves `unwritten`: it reads a colour the entry does not give.
fn colour_missing(blend: &Blend, targets: usize, unwritten: &[u8]) -> Option<&'static str> {
    if dual_source(blend) && unwritten.contains(&1) {
        return Some("dual-source blend with no second colour");
    }
    // The entry gives zeros there, so no sample would be covered.
    let no_first = targets == 0 || unwritten.contains(&0);
    (blend.alpha_to_coverage && no_first).then_some("alpha to coverage with no first colour")
}

/// Why a pipeline of which [`stores_twice`] is true is not made.
const STORES_TWICE: &str = "a pixel on a rectangle's diagonal would store twice";

/// Whether a pixel of `entries` that stores may run twice for one
/// rectangle, of which the host draws two triangles: on their shared edge,
/// where both cover some of its samples, or any of it for a conservative
/// rasterizer, or both draw the edge itself, in wireframe. With none of these
/// just one of them covers its centre.
fn stores_twice(entries: &Entries, state: &State, rasterizer: &Rasterizer) -> bool {
    let pixel = entries.1.as_ref();
    state.topology == TOPOLOGY_RECTANGLE
        && (rasterizer.conservative != 0
            || rasterizer.fill_mode != OPAQUE.rasterizer.fill_mode
            || state.samples > 1)
        && pixel.is_some_and(|pixel| {
            pixel.images.iter().any(|image| image.stored) || matches!(pixel.written, Some(Ok(_)))
        })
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

/// The pair of a pipeline's vertex (for a `mesh` pipeline, primitive) and
/// pixel code drawing with `state`, and the number of its description, or
/// the line on why it has none: no readable code, or targets no entry is
/// made for. With no `pixel` code the pair has no target, so every state
/// shares it. A new pair keeps a copy of its codes and the numbered input
/// `layout` of this pipeline; of two threads that make one at once, the
/// first to insert wins.
fn pair_of(
    vertex: Shader,
    pixel: Option<Shader>,
    layout: Option<&(usize, InputLayout)>,
    state: &State,
    mesh: bool,
) -> Result<(Arc<Pair>, usize), String> {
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
    let code = |(at, read): Shader| read.map(|(bytes, hash)| (at, bytes, hash)).ok_or(no_code);
    let vertex = code(vertex)?;
    let pixel = pixel.map(code).transpose()?;
    let formats: Option<Vec<_>> = targets.iter().map(|&f| export_format(f)).collect();
    let formats = formats.ok_or_else(|| {
        format!("draw entries: a target format of {targets:?} has no export format")
    })?;
    let lock = || DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
    let key = (vertex.2, pixel.as_ref().map(|p| p.2), targets.clone(), mesh);
    let seen = lock().pairs.get(&key).cloned();
    // Copied and read with the lock free, so other threads' pipelines are
    // not held behind it.
    let pair = seen.unwrap_or_else(|| {
        let kept = |(at, bytes, hash): &(Blob, Vec<u8>, CodeHash)| {
            let code = ReadCode { bytes, hash: *hash };
            (*at, kept_code(code), *hash)
        };
        let inputs = vertex_inputs(&vertex.1, mesh);
        Arc::new(Pair {
            vertex: kept(&vertex),
            pixel: pixel.as_ref().map(kept),
            formats,
            integer: integer_targets(targets),
            mesh,
            layout: layout.cloned(),
            plan: fetch_planned(&inputs, layout),
            inputs,
            entries: OnceLock::new(),
        })
    });
    let mut draws = lock();
    let pair = Arc::clone(draws.pairs.entry(key).or_insert(pair));
    let number = draws.number(&pair, state);
    Ok((pair, number))
}

/// The entries of `vertex` and `pixel` code (none for a pipeline with no
/// pixel shader, whose pixel half is not lowered) drawing to export `formats`
/// with the numbered input `layout`, as [`draw_entries`] makes them, or the
/// line on why not. For a `mesh` pipeline the vertex half is the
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
) -> Result<Entries, String> {
    let ((vertex, handed_on), _) = if mesh {
        first_seen_unlocked(&MESHES, vertex.hash, |_| {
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
    match (vertex, pixel) {
        (Ok(vertex), None) => Ok(entries(vertex, None)),
        (Ok(vertex), Some(Ok(pixel))) => Ok(entries(vertex, Some(pixel))),
        (vertex, pixel) => Err(entries_line(
            vertex.as_ref().map(|v| &v.entry),
            pixel.as_ref().map(|p| p.as_ref().map(|p| &p.entry)),
        )),
    }
}

/// Shader code read from the title for a pipeline: the bytes and their
/// hash.
#[derive(Clone, Copy)]
struct ReadCode<'a> {
    bytes: &'a [u8],
    hash: CodeHash,
}

/// Lowers a half again from the copy of its code kept for its [`Pair`]
/// ([`kept_code`]), as the title may since have freed or reused its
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

/// The kept copy of `code`, one for the run, shared by every [`Pair`] and
/// half of it: a pair may be asked for its entries at any time. Not bounded
/// by [`draw_text_bound`]: a bound would drop code that a text needs again,
/// which is the loss this keeps from happening. Counted on the `[measure]
/// memory` line (§12.4 step 66).
fn kept_code(code: ReadCode<'_>) -> Arc<KeptCode> {
    static KEPT: Mutex<BTreeMap<CodeHash, Arc<KeptCode>>> = Mutex::new(BTreeMap::new());
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    let new = || Arc::new(KeptCode::new(code.bytes));
    Arc::clone(kept.entry(code.hash).or_insert_with(new))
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

/// The code of each compute program with an entry to lower
/// ([`compute_form`]) that the host has not asked for yet
/// ([`Described::compute`]), by its number.
static COMPUTE_CODES: Mutex<BTreeMap<usize, KeptCode>> = Mutex::new(BTreeMap::new());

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

/// Compute programs whose lines are logged whatever they are; after them
/// only those of one with an entry, or one the dump switch names.
const COMPUTE_PROGRAMS_LOGGED: u64 = 64;

/// Compute programs seen so far, by whether they have an entry: a run of
/// thousands of programs logs a tally instead of two lines each (compute
/// replay plan D).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ComputeTally {
    programs: u64,
    with_entry: u64,
    group_shared: u64,
    undescribed: u64,
}

impl ComputeTally {
    /// None seen.
    const fn new() -> ComputeTally {
        ComputeTally {
            programs: 0,
            with_entry: 0,
            group_shared: 0,
            undescribed: 0,
        }
    }

    /// Counts a program of `form`, and says whether its lines are logged:
    /// for the first [`COMPUTE_PROGRAMS_LOGGED`], one with an entry, or one the
    /// dump switch `named`. With it the tally line, when the count reaches
    /// [`COMPUTE_PROGRAMS_LOGGED`] and each time it doubles after.
    fn count(&mut self, form: recorded::ComputeForm, named: bool) -> (bool, Option<String>) {
        use recorded::ComputeForm::{GroupShared, Undescribed, Waves};
        self.programs += 1;
        match form {
            Waves => self.with_entry += 1,
            GroupShared => self.group_shared += 1,
            Undescribed => self.undescribed += 1,
        }
        let n = self.programs;
        let logged = n <= COMPUTE_PROGRAMS_LOGGED || form == Waves || named;
        let tally = (n >= COMPUTE_PROGRAMS_LOGGED && n.is_power_of_two()).then(|| {
            format!(
                "compute programs so far {n}: with an entry {}, group shared {}, undescribed {}",
                self.with_entry, self.group_shared, self.undescribed
            )
        });
        (logged, tally)
    }
}

/// The compute programs seen in this process ([`ComputeTally`]).
static COMPUTE_TALLY: Mutex<ComputeTally> = Mutex::new(ComputeTally::new());

/// The form of compute program `program`, whose code is `code`: whether it
/// has an entry to lower (`anaconda_shader::container::compute_refusal`),
/// told once a program, with the lock free. The entry itself waits for the
/// first dispatch that asks for it, and the code of one that has an entry is
/// kept for that in [`COMPUTE_CODES`] (docs/shader-draw-form.md §12.4 step
/// 76). It is lowered here as well when `surveyed`, to say what stops it.
/// With it, at that first time, the line on its entry when lowered here or why it has none, and a
/// short line on its launch (threads a group, user-SGPR rows by kind, the
/// launch map), with an entry or not, so a run shows them without
/// `ANACONDA_SHADER_SURVEY` (compute replay plan E). Past the first
/// programs both lines are kept to those with an entry and the dumped ones,
/// and a tally is logged instead ([`ComputeTally`]); a dumped program's raw
/// rows are logged too (plan D). The pipeline returned says too what a
/// refused dispatch of it may write ([`program_writes`],
/// docs/shader-draw-form.md §12.4 step 18).
fn compute_form(program: usize, code: &[u8], surveyed: bool) -> (ComputeForm, Vec<String>) {
    first_seen_unlocked(&COMPUTE_FORMS, program, |&program| {
        let entry = if surveyed {
            Some(compute_entry(code, step_limits()))
        } else {
            compute_refusal(code).map(Err)
        };
        let form = match &entry {
            None | Some(Ok(_)) => {
                COMPUTE_CODES
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(program, KeptCode::new(code));
                recorded::ComputeForm::Waves
            }
            Some(Err(ComputeNotMade::Undescribed(_))) => recorded::ComputeForm::Undescribed,
            Some(Err(ComputeNotMade::GroupShared(_))) => recorded::ComputeForm::GroupShared,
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
            let entry = entry.as_ref().map(compute_line);
            let launch = format!("{}, {code_writes}", compute_launch_line(code));
            let said = entry.into_iter().chain([launch]);
            lines.extend(said.map(|said| format!("compute program {program}: {said}")));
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
    let form = form.map(|(program, code)| compute_form(program, code, surveyed()));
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
            count_missing();
        }
        (pipeline, slots)
    });
    (line, compute)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use anaconda_shader::container::read;
    use anaconda_shader::container::testcontainer::one_wave_compute;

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

    /// A blend that reads a colour the pixel entry does not give is refused
    /// by name, and one that reads none of it is not.
    #[test]
    fn a_blend_that_needs_a_missing_colour_is_refused() {
        let plain = anaconda_pipeline::OPAQUE.blend;
        let covered = Blend {
            alpha_to_coverage: true,
            ..plain
        };
        let first = Some("alpha to coverage with no first colour");
        for (blend, targets, unwritten, want) in [
            (&covered, 1, &[][..], None),
            (&covered, 2, &[1], None),
            (&covered, 2, &[0], first),
            (&covered, 0, &[], first),
            (&plain, 2, &[0, 1], None),
            (&plain, 0, &[], None),
        ] {
            let got = colour_missing(blend, targets, unwritten);
            assert_eq!(got, want, "{targets} targets, {unwritten:?} unwritten");
        }
        let mut dual = plain;
        dual.targets[0].blend = true;
        // D3D12_BLEND_SRC1_COLOR.
        dual.targets[0].source = 16;
        assert!(dual_source(&dual));
        assert_eq!(colour_missing(&dual, 2, &[0]), None);
        let second = Some("dual-source blend with no second colour");
        assert_eq!(colour_missing(&dual, 2, &[1]), second);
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
    use anaconda_pipeline::launch::StageMap;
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

    /// A vertex or mesh entry of `text` that hands on [`HANDED_ON`].
    fn handing_on(text: &str, waves: Option<&str>) -> DrawEntry {
        DrawEntry {
            handed_on: vec![HANDED_ON],
            ..text_entry(text, waves)
        }
    }

    /// Keeps the pair of `code`, as a vertex or a `mesh` pipeline's shader
    /// that reads `inputs` of the numbered `layout`, and as the pixel shader
    /// drawing to [`FLOAT4`] when `entries` has a pixel entry, with `entries`
    /// already made, so no shader is lowered for it.
    fn seed(
        code: &[u8],
        mesh: bool,
        inputs: Result<Option<VertexInputs>, InputRefusal>,
        layout: Option<(usize, InputLayout)>,
        entries: Entries,
    ) {
        let hash = CodeHash::of(code);
        let at = Blob {
            address: code.as_ptr() as u64,
            len: code.len() as u64,
        };
        let kept = || (at, kept_code(read_code(code)), hash);
        let pixel = entries.1.is_some();
        let targets = if pixel { vec![FLOAT4] } else { Vec::new() };
        let key = (hash, pixel.then_some(hash), targets, mesh);
        let pair = Pair {
            vertex: kept(),
            pixel: pixel.then(kept),
            formats: Vec::new(),
            integer: 0,
            mesh,
            plan: fetch_planned(&inputs, layout.as_ref()),
            layout,
            inputs,
            entries: OnceLock::from(Ok(entries)),
        };
        let mut draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
        draws.pairs.entry(key).or_insert_with(|| Arc::new(pair));
    }

    /// The pair and state of description `number`.
    fn description(number: usize) -> (Arc<Pair>, State) {
        let draws = DRAWS.lock().unwrap_or_else(PoisonError::into_inner);
        let Description { pair, state, .. } = &draws.descriptions[number];
        (Arc::clone(pair), state.clone())
    }

    /// The draw line of description `number`, which its first draw logs.
    fn draw_line_of(number: usize) -> String {
        let (pair, state) = description(number);
        let carried = state.carried.as_ref().expect("a state carried");
        let entries = pair.entries().expect("entries made");
        draw_said(&pair, entries, number, &state, carried)
    }

    /// A graphics stream with the depth format `depth` whose draw entries
    /// are already made, so it is described without real shaders.
    pub(crate) fn described_stream(depth: u32) -> Vec<u8> {
        let entry = || Held::new(handing_on("entry", None));
        let made = entries(entry(), Some(entry()));
        seed(&DESCRIBED_CODE, false, Ok(None), None, made);
        graphics_stream(&DESCRIBED_CODE, FLOAT4, depth)
    }

    /// `stream` with the state records of a pipeline that culls nothing, so
    /// its state is carried.
    fn carried_stream(mut stream: Vec<u8>) -> Vec<u8> {
        stream.extend(state_records(CULL_NONE));
        stream
    }

    /// What a description whose entries are refused answers the GPU side,
    /// which it hands nothing.
    fn refused(number: usize) -> String {
        let never = &mut |_: &DrawPipeline<'_>| panic!("handed over");
        Described.make(number, never).expect_err("no entries")
    }

    #[test]
    fn a_pipeline_is_numbered_when_created_and_lowered_when_first_drawn() {
        use crate::title_time::timed_here;
        // No container, so its entries are refused; named by no other test.
        let first = *b"lowered at first";
        let mut code = first;
        let at = code.as_ptr() as u64;
        let stream = carried_stream(graphics_stream(&code, FLOAT4, 0));
        timed_here();
        let (lines, bound, gap) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        // Both stages name the same code, reported once, and nothing is
        // lowered.
        assert_eq!(timed_here(), [Work::ShaderReport]);
        assert_eq!((lines.len(), gap), (2, None), "a line a shader: {lines:?}");
        let number = bound.expect("numbered").description;
        // The title may reuse its code before it draws.
        code.fill(0);
        let why = refused(number);
        assert_eq!(timed_here(), [Work::DrawEntries]);
        let unread = read(&first).expect_err("no container");
        assert_eq!(
            why,
            format!(
                "draw entries: vertex not read: {unread}, pixel not read: {unread}; \
                 vertex code 0x10 bytes at {at:#x}, pixel code 0x10 bytes at {at:#x}"
            )
        );
        assert_ne!(read(&code).expect_err("no container"), unread);
        // Asked again, it is refused without another lowering.
        assert_eq!((refused(number), timed_here()), (why, Vec::new()));
    }

    #[test]
    fn a_target_format_with_no_export_format_is_refused_when_created() {
        let code = *b"not a container!";
        let stream = graphics_stream(&code, TYPELESS4, 0);
        let (lines, bound, gap) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        let why = "draw entries: a target format of [1] has no export format";
        assert_eq!(lines[2], why);
        assert_eq!((bound, gap), (None, None));
        // A mesh pipeline's dispatches say so by name.
        let stream = as_mesh(stream);
        let (lines, bound, gap) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert_eq!(lines[2], format!("mesh pipeline: {why}"));
        assert_eq!((bound, gap), (None, Some(MeshGap::EntriesRefused)));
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

    /// A GPU that makes each draw pipeline as host pipeline 7.
    #[derive(Debug)]
    struct MakesDraws;

    impl anaconda_memory::GpuMemory for MakesDraws {
        fn commit(&self, _: u64, _: u64) -> Result<(), String> {
            Ok(())
        }

        fn draw_pipeline(&self, _: &DrawPipeline<'_>) -> Option<Result<usize, String>> {
            Some(Ok(7))
        }

        fn makes_draw_pipelines(&self) -> bool {
            true
        }
    }

    #[test]
    fn a_run_that_makes_draw_pipelines_makes_them_when_created() {
        let hatches = Arc::new(anaconda_measure::HatchTally::new());
        let gpu = Arc::new(MakesDraws);
        let run = anaconda_native::RunContext::new(0, Arc::clone(&hatches), Some(gpu));
        let last = |stream: Vec<u8>| {
            let (lines, bound, _) = anaconda_native::with_current(&run, || {
                of_stream(stream.as_ptr() as u64, stream.len() as u64)
            });
            let number = bound.expect("numbered").description;
            (lines.last().expect("a line").clone(), number)
        };
        let (line, number) = last(carried_stream(described_stream(0)));
        assert_eq!(line, format!("description {number}: host pipeline 7"));
        assert_eq!(hatches.get(Hatch::PipelineMissing), 0);
        // One whose entries are refused is missing.
        static CODE: [u8; 16] = *b"made at creation";
        let (line, number) = last(carried_stream(graphics_stream(&CODE, FLOAT4, 0)));
        let start =
            format!("description {number}: no host pipeline: draw entries: vertex not read");
        assert!(line.starts_with(&start), "{line}");
        assert_eq!(hatches.get(Hatch::PipelineMissing), 1);
        // And one whose state is not carried, and one with no description.
        last(described_stream(0));
        assert_eq!(hatches.get(Hatch::PipelineMissing), 2);
        let stream = graphics_stream(&CODE, TYPELESS4, 0);
        let (_, none, _) = anaconda_native::with_current(&run, || {
            of_stream(stream.as_ptr() as u64, stream.len() as u64)
        });
        assert_eq!(none, None);
        assert_eq!(hatches.get(Hatch::PipelineMissing), 3);
    }

    #[test]
    fn a_survey_lowers_the_entries_of_every_pipeline_in_its_create_call() {
        use crate::title_time::timed_here;
        // Codes no other test names: one whose entries are made, and one
        // that is no container.
        static MADE: [u8; 16] = *b"surveyed: made..";
        static REFUSED: [u8; 16] = *b"surveyed: no....";
        let entry = || Held::new(handing_on("entry", None));
        let made = entries(entry(), Some(entry()));
        seed(&MADE, false, Ok(None), None, made);
        let numbered = |stream: Vec<u8>| bound(stream).expect("numbered").description;
        let states = [
            carried_stream(graphics_stream(&MADE, FLOAT4, 0)),
            graphics_stream(&MADE, FLOAT4, 0),
        ]
        .map(|stream| description(numbered(stream)).1);
        let [carried, not_carried] = &states;
        let create = |code: &[u8], state: &State, surveyed| {
            let at = Blob {
                address: code.as_ptr() as u64,
                len: code.len() as u64,
            };
            let shader = || (at, Some((code.to_vec(), CodeHash::of(code))));
            timed_here();
            let (lines, described) =
                of_draw(shader(), Some(shader()), None, state, false, surveyed);
            (lines, described.expect("numbered").0, timed_here())
        };
        // With no survey nothing is asked for.
        let (lines, number, timed) = create(&MADE, carried, false);
        assert_eq!((lines, timed), (Vec::new(), Vec::new()));
        let asked_before = |number: usize| DRAWS.lock().unwrap().descriptions[number].asked;
        assert!(!asked_before(number));
        // Made: the draw line says so, and no host pipeline is missed.
        let (lines, _, _) = create(&MADE, carried, true);
        assert_eq!(lines, Vec::<String>::new());
        assert!(asked_before(number));
        // Refused: the create call says why.
        let (lines, number, timed) = create(&REFUSED, carried, true);
        assert_eq!((lines.len(), timed), (1, vec![Work::DrawEntries]));
        let start =
            format!("description {number}: no host pipeline: draw entries: vertex not read: ");
        assert!(lines[0].starts_with(&start), "{lines:?}");
        // And so it does where the state is not carried, as no draw asks.
        let start = |number| format!("description {number}: state not carried: no blend record");
        let (lines, number, _) = create(&REFUSED, not_carried, false);
        assert_eq!(lines, [start(number)]);
        let (lines, number, _) = create(&REFUSED, not_carried, true);
        let refused = format!("{}; draw entries: vertex not read: ", start(number));
        assert!(lines[0].starts_with(&refused), "{lines:?}");
    }

    #[test]
    fn a_description_s_draw_line_is_said_by_the_first_that_makes_it() {
        static CODE: [u8; 8] = *b"lineonce";
        let entry = || Held::new(handing_on("entry", None));
        seed(
            &CODE,
            false,
            Ok(None),
            None,
            entries(entry(), Some(entry())),
        );
        let number = bound(carried_stream(graphics_stream(&CODE, FLOAT4, 0)))
            .expect("numbered")
            .description;
        let mut lines = Vec::new();
        for host in [7, 8] {
            let mut say = |line: &str| lines.push(line.to_string());
            let made = make_described(number, &mut |_| Ok(host), &mut say);
            assert_eq!(made, Ok(host));
        }
        assert_eq!(lines, [draw_line_of(number)]);
        assert!(asked(usize::MAX).is_err());
    }

    #[test]
    fn a_pair_lowers_its_own_codes_formats_and_kind() {
        // Codes no other test names.
        static VERTEX: [u8; 16] = *b"a pair's vertex.";
        static PIXEL: [u8; 16] = *b"a pair's pixel..";
        const PIXEL_SHADER: u32 = 2;
        let mut stream = shader_record(VERTEX_SHADER, &VERTEX);
        stream.extend(shader_record(PIXEL_SHADER, &PIXEL));
        stream.extend(target_record(INTEGER_ABGR32));
        stream.extend(record(DEPTH_STENCIL_FORMAT, &[0]));
        let stream = carried_stream(stream);
        // How often the vertex code is lowered as a vertex and as a mesh
        // shader's.
        let halves = || {
            let vertices = VERTICES.lock().unwrap_or_else(PoisonError::into_inner);
            let meshes = MESHES.lock().unwrap_or_else(PoisonError::into_inner);
            let hash = CodeHash::of(&VERTEX);
            let vertices = vertices.keys().filter(|key| key.0 == hash).count();
            (vertices, usize::from(meshes.contains_key(&hash)))
        };
        refused(bound(stream.clone()).expect("described").description);
        assert_eq!(halves(), (1, 0));
        refused(bound(as_mesh(stream)).expect("described").description);
        assert_eq!(halves(), (1, 1));
        let pixels = PIXELS.lock().unwrap_or_else(PoisonError::into_inner);
        let hash = CodeHash::of(&PIXEL);
        let lowered: Vec<_> = pixels.keys().filter(|key| key.0 == hash).collect();
        // One for both pipelines, whose vertex code hands nothing on.
        assert_eq!(lowered, [&(hash, vec![ColourFormat::Abgr32], 1, None)]);
    }

    #[test]
    fn what_a_compute_create_call_surveys_is_timed_under_its_own_name() {
        use crate::title_time::timed_here;
        // Code no other test reads, so it is surveyed here.
        let code = *b"timed compute...";
        timed_here();
        of_compute(&compute_description(&code));
        assert_eq!(timed_here(), [Work::ComputeWrites, Work::ShaderReport]);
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
        let described = carried_stream(described_stream(0));
        let vertex = bound(described.clone()).expect("described");
        assert!(!vertex.mesh);
        let stream = as_mesh(described.clone());
        let (lines, mesh, gap) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert!(
            lines[0].starts_with("Primitive shader of 0x8 bytes"),
            "{lines:?}"
        );
        assert_eq!(gap, None, "described");
        let mesh = mesh.expect("described");
        assert!(mesh.mesh && mesh.description != vertex.description);
        let why = refused(mesh.description);
        let start = "mesh pipeline: draw entries: vertex not read: ";
        assert!(why.starts_with(start), "{why}");
        // With no pixel shader and no depth format it is a mesh pipeline
        // with nothing to draw.
        let alone = shader_record(PRIMITIVE_SHADER, &DESCRIBED_CODE);
        let (lines, none, gap) = of_stream(alone.as_ptr() as u64, alone.len() as u64);
        assert_eq!(gap, Some(MeshGap::NoPixelShader));
        assert!(none.is_none());
        assert_eq!(lines.last().map(String::as_str), Some(MESH_LINE));
        // With a depth format its mesh entry alone is lowered, and code
        // that is no container refuses it as any mesh pipeline's.
        let mut deep = alone.clone();
        deep.extend(record(DEPTH_STENCIL_FORMAT, &[DEPTH_D32]));
        let deep = bound(carried_stream(deep)).expect("described");
        let why = refused(deep.description);
        assert!(why.starts_with(start), "{why}");
        assert!(why.contains(", pixel none, depth only; "), "{why}");
        // A vertex shader with no pixel shader is no mesh pipeline either.
        let vertex = shader_record(VERTEX_SHADER, &DESCRIBED_CODE);
        let (_, bound, gap) = of_stream(vertex.as_ptr() as u64, vertex.len() as u64);
        assert_eq!((bound, gap), (None, None));
    }

    /// Code no other test names, whose mesh entries [`described_mesh`]
    /// makes without lowering.
    static MESH_CODE: [u8; 8] = *b"meshlet!";

    /// A mesh stream whose entries are already made: an assembly entry
    /// with its compute pass, and a pixel entry, which name a slot each.
    fn described_mesh() -> Vec<u8> {
        let mesh = DrawEntry {
            stops: vec![anaconda_shader::Stop::NotRun],
            table_slots: vec![(3, 1)],
            learns: Some(vec![6, 7]),
            ..handing_on("assembly", Some("waves"))
        };
        let pixel = Held::new(DrawEntry {
            table_slots: vec![(4, 2)],
            learns: Some(vec![8]),
            ..text_entry("pixel", None)
        });
        let made = entries(Held::new(mesh), Some(pixel));
        seed(&MESH_CODE, true, Ok(None), None, made);
        as_mesh(graphics_stream(&MESH_CODE, FLOAT4, 0))
    }

    /// D3D12's cull mode none.
    const CULL_NONE: u32 = 1;

    #[test]
    fn a_mesh_pipeline_whose_entries_are_made_is_described_as_mesh() {
        let stream = carried_stream(described_mesh());
        let (lines, bound, gap) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert_eq!(gap, None, "described, so no gap");
        let bound = bound.expect("a description");
        assert!(bound.mesh, "its bind is a mesh pipeline's");
        assert_eq!(lines.len(), 2, "a line a shader: {lines:?}");
        let line = draw_line_of(bound.description);
        let start = "mesh pipeline: draw entries: vertex made";
        assert!(line.starts_with(start), "{line}");
        // Its description hands the GPU side the compute pass with the
        // assembly and pixel entries, the slots each stage's entry is given
        // regions of, and the stops that teach it a commit.
        let mut made = None;
        let n = Described.make(bound.description, &mut |p| {
            assert_eq!(p.table_slots, [&[(3, 1)][..], &[(4, 2)][..]]);
            assert_eq!(p.learns, [Some(&[6, 7][..]), Some(&[8][..])]);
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
                Some(("waves".to_string(), 4))
            ))
        );
        // The same code as a vertex shader is another pair: its entries are
        // not the mesh ones.
        let graphics = self::bound(carried_stream(graphics_stream(&MESH_CODE, FLOAT4, 0)));
        let why = refused(graphics.expect("described").description);
        assert!(why.starts_with("draw entries: vertex not read: "), "{why}");
    }

    /// A stream of `code` as a mesh (primitive) or vertex shader with no
    /// pixel shader, drawing to the depth format [`DEPTH_D32`] and the
    /// render targets of `targets`, whose entries are already made: the
    /// vertex or mesh entry of `code` alone, launched from no SGPR.
    fn described_depth_only(code: &'static [u8], mesh: bool, targets: &[u32]) -> Vec<u8> {
        let entry = DrawEntry {
            user_sgprs: Ok(StageMap {
                user_sgprs: 9,
                sources: Vec::new(),
            }),
            ..handing_on("depth", mesh.then_some("waves"))
        };
        seed(code, mesh, Ok(None), None, entries(Held::new(entry), None));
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
        carried_stream(stream)
    }

    /// What `stream`'s description hands the GPU side: the pixel entry,
    /// its stop slots, whether it is a mesh pipeline, the launch's mask
    /// SGPR, the targets and the write mask of each.
    type Handed = (Option<String>, usize, bool, Option<u8>, Vec<u32>, Vec<u8>);

    /// `stream` described, its draw line, and what its description hands the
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
        (bound, draw_line_of(bound.description), handed.unwrap())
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
            setup,
            ..handing_on("", None)
        };
        let setup = Setup {
            read: vec![(HANDED_ON, 1)],
            diff10: vec![(HANDED_ON, 1)],
            diff20: Vec::new(),
            halves: Vec::new(),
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
            &[],
            &no_names,
        );
        assert!(pipeline.interpolates);
        assert_eq!(pipeline.stop_slots[2], GeometryStop::ALL.len());
        // A flat pixel's launch is assumed too by its record's mark.
        let mut narrow = entry(None);
        narrow.wave = anaconda_shader::Wave::Wave32;
        let narrow = entries(Held::new(entry(None)), Some(Held::new(narrow)));
        let pipeline = draw_pipeline(&narrow, None, &triangles, &carried, &[], &no_names);
        assert!(pipeline.interpolates);
        let pipeline = draw_pipeline(&flat, None, &triangles, &carried, &[], &no_names);
        assert!(!pipeline.interpolates);
        // One that runs its pixel's whole quad, whatever it reads, is launched
        // with an EXEC that is assumed.
        let swizzling = [0xd8d4_80f5, 0x0300_0002, 0xbf81_0000];
        let quad =
            anaconda_shader::lower_quad(&swizzling, 1, anaconda_shader::container::PIXEL_LAUNCH);
        let mut alone = entry(None);
        alone.stops = quad.stops().to_vec();
        let quad = entries(Held::new(entry(None)), Some(Held::new(alone)));
        let pipeline = draw_pipeline(&quad, None, &triangles, &carried, &[], &no_names);
        assert!(pipeline.interpolates);
        assert_eq!(pipeline.images, [&[]; 2]);
        // It carries where each entry loads its images' T#s.
        let [read, sampled] = [0x40, 0x20].map(|offset| image(offset, false));
        let [mut reading, mut sampling] = [entry(None), entry(None)];
        reading.images = vec![read.clone()];
        sampling.images = vec![sampled.clone()];
        let sampling = entries(Held::new(reading), Some(Held::new(sampling)));
        let pipeline = draw_pipeline(&sampling, None, &triangles, &carried, &[], &no_names);
        assert_eq!(pipeline.images, [&[read], &[sampled]]);
        // And where the V# each stage stores by has its base from, when it has
        // a place.
        let (site, lost) = (Ok(buffer_site()), Err("no place".to_string()));
        for (vertex, pixel) in [
            (None, None),
            (Some(&site), None),
            (None, Some(&site)),
            (Some(&lost), Some(&lost)),
        ] {
            let storing = [vertex, pixel].map(|written| {
                let mut storing = entry(None);
                storing.written = written.cloned();
                Held::new(storing)
            });
            let [first, second] = storing;
            let storing = entries(first, Some(second));
            let pipeline = draw_pipeline(&storing, None, &triangles, &carried, &[], &no_names);
            let places = [vertex, pixel].map(|written| written?.as_ref().ok());
            assert_eq!(pipeline.written, places);
            assert_eq!(pipeline.wide(), places != [None; 2]);
        }
    }

    #[test]
    fn a_description_says_whether_the_host_served_a_descriptors_last_view() {
        // A descriptor no other test names.
        let at = 0x6fed_cba0_0040;
        assert!(!Described.unserved(at));
        for served in [false, true] {
            crate::device::write_targets().view_created(at, served);
            assert_eq!(Described.unserved(at), !served);
        }
    }

    /// [`described_stream`] of the depth format `depth` under a rectangle
    /// list, asking for cull mode `cull`.
    fn rectangle_stream(cull: u32, depth: u32) -> Vec<u8> {
        let mut stream = described_stream(depth);
        stream.extend(rectangle_records(cull));
        stream
    }

    /// The state records of cull mode `cull` with the rectangle list's
    /// topology record in place of the triangle's, their last.
    fn rectangle_records(cull: u32) -> Vec<u8> {
        let triangle = record(PRIMITIVE_TOPOLOGY, &[TOPOLOGY_TRIANGLE]);
        let mut state = state_records(cull);
        state.truncate(state.len() - triangle.len());
        state.extend(record(PRIMITIVE_TOPOLOGY, &[TOPOLOGY_RECTANGLE]));
        state
    }

    /// What this proves: a rectangle list whose pixels write an image or a
    /// buffer is refused where the host's two triangles may run one pixel
    /// twice, and only there.
    #[test]
    fn a_rectangle_whose_pixels_would_store_twice_is_refused() {
        // D3D12's conservative rasterization on and fill modes, and the sample
        // description record's tag.
        const ON: u32 = 1;
        const WIREFRAME: u32 = 2;
        const SOLID: u32 = 3;
        const SAMPLE_DESC: u32 = 17;
        let pixel = |stored| DrawEntry {
            images: vec![image(0x40, stored)],
            ..handing_on("pixel", None)
        };
        let to_buffer = |written| DrawEntry {
            written: Some(written),
            ..handing_on("pixel", None)
        };
        let of = |pixel: Option<DrawEntry>| {
            entries(Held::new(handing_on("entry", None)), pixel.map(Held::new))
        };
        let (writes, reads) = (of(Some(pixel(true))), of(Some(pixel(false))));
        let fills = of(Some(to_buffer(Ok(buffer_site()))));
        let stops = of(Some(to_buffer(Err("not followed".to_string()))));
        for (entries, topology, conservative, fill_mode, samples, want) in [
            (&writes, TOPOLOGY_RECTANGLE, ON, SOLID, 1, true),
            (&writes, TOPOLOGY_RECTANGLE, 0, WIREFRAME, 1, true),
            (&writes, TOPOLOGY_RECTANGLE, 0, SOLID, 4, true),
            (&writes, TOPOLOGY_RECTANGLE, 0, SOLID, 1, false),
            (&writes, TOPOLOGY_TRIANGLE, ON, WIREFRAME, 4, false),
            (&reads, TOPOLOGY_RECTANGLE, ON, WIREFRAME, 4, false),
            (&fills, TOPOLOGY_RECTANGLE, 0, SOLID, 4, true),
            (&fills, TOPOLOGY_RECTANGLE, 0, SOLID, 1, false),
            (&stops, TOPOLOGY_RECTANGLE, ON, WIREFRAME, 4, false),
            (&of(None), TOPOLOGY_RECTANGLE, ON, WIREFRAME, 4, false),
        ] {
            let state = State {
                targets: Vec::new(),
                depth: 0,
                topology,
                samples,
                carried: Err("not asked".to_string()),
            };
            let rasterizer = Rasterizer {
                conservative,
                fill_mode,
                ..OPAQUE.rasterizer
            };
            let got = stores_twice(entries, &state, &rasterizer);
            assert_eq!(got, want, "{topology}, {rasterizer:?}, {samples} samples");
        }
        // And so its description is not handed over.
        static CODE: [u8; 8] = *b"twostore";
        let made = of(Some(pixel(true)));
        seed(&CODE, false, Ok(None), None, made);
        for (samples, want) in [(1, Ok(3)), (4, Err(STORES_TWICE))] {
            let mut stream = graphics_stream(&CODE, FLOAT4, 0);
            stream.extend(rectangle_records(CULL_NONE));
            stream.extend(record(SAMPLE_DESC, &[samples, 0]));
            let number = bound(stream).expect("described").description;
            let want = want.map_err(|why| format!("state not carried: {why}"));
            assert_eq!(Described.make(number, &mut |_| Ok(3)), want);
        }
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
        let number = culled.1.description;
        assert_eq!(
            culled.0,
            format!(
                "description {number}: rectangle list drawn with no culling, \
                 asked for cull 3, front counter-clockwise false"
            )
        );
        let line = draw_line_of(number);
        assert!(line.contains(", cull 1, "), "{line}");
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
        let line = draw_line_of(rectangles.description);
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
        let triangles = bound(carried_stream(described_stream(0))).expect("described");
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
        let bare = bare.expect("described");
        let said = format!(
            "description {}: state not carried: no blend record",
            bare.description
        );
        assert_eq!(lines.last(), Some(&said));
        // The carried one's draw line says what it is drawn with.
        let at = DESCRIBED_CODE.as_ptr() as u64;
        let said = format!(
            "; description {}; vertex code 0x8 bytes at {at:#x}, pixel code 0x8 bytes at {at:#x}; \
             no input layout; targets [{FLOAT4}], depth 0; launch not taken: \
             the user-SGPR table was not read; depth test false function 2 write 0, \
             stencil false, cull {NONE}, blend false write mask 0xf",
            flat.description
        );
        let line = draw_line_of(flat.description);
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
        assert!(Arc::ptr_eq(&first.pair, &deep.pair));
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
    fn a_bound_of_no_mib_is_the_default() {
        let bound = |mib| bound_of(mib, DRAW_TEXT_MIB_DEFAULT);
        let default = bound(DRAW_TEXT_MIB_DEFAULT);
        assert_eq!(bound(0), default);
        assert_eq!(bound(1), 1 << 20);
        assert_eq!(bound(u64::MAX), usize::MAX, "saturated");
    }

    /// An image of the T# at byte `offset` from launch SGPR 0's address.
    fn image(offset: u32, stored: bool) -> anaconda_shader::ImageUse {
        anaconda_shader::ImageUse {
            site: anaconda_shader::ImageSite::through(0, false, offset),
            shape: anaconda_memory::list::shader_view::Shape::Plane,
            stored,
            texels: anaconda_memory::list::shader_view::Texels::Either,
            sampled: false,
            levels: false,
        }
    }

    /// A buffer whose V# holds a base of 0.
    fn buffer_site() -> anaconda_shader::BufferSite {
        let none = anaconda_shader::ImageSite::through(0, false, 0);
        anaconda_shader::BufferSite {
            steps: none.steps,
            base: [none.load.register; 2],
        }
    }

    /// A draw entry of `text`, a mesh entry's with `waves` when given.
    fn text_entry(text: &str, waves: Option<&str>) -> DrawEntry {
        DrawEntry {
            hlsl: text.to_string(),
            stops: Vec::new(),
            handed_on: Vec::new(),
            user_sgprs: Err(LaunchRefusal::NotRead),
            table_slots: Vec::new(),
            setup: None,
            wave: anaconda_shader::Wave::Wave64,
            fetch: None,
            images: Vec::new(),
            written: None,
            learns: None,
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
        named[5] = 600;
        assert_eq!(
            slots_past_read(&named).unwrap(),
            "rows name table 2 slot 512, table 5 slot 599, past the 512 slots read of a table: those stay unread"
        );
    }

    #[test]
    fn a_compute_program_s_first_lines_say_its_entry_and_its_launch() {
        // A number no other test gives, so this test sees the first lines.
        let program = usize::MAX - 0xe;
        let ((pipeline, _), lines) = compute_form(program, b"DXBC", false);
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
            compute_form(program, b"DXBC", false).1.is_empty(),
            "once a program"
        );
    }

    /// `s_endpgm`.
    const ENDPGM: u32 = 0xbf81_0000;

    #[test]
    fn a_compute_program_s_lowering_is_handed_out_once_with_its_own_code() {
        // `s_load_dwordx8 s[4:11], s[0:1], 0x20`, whose memory may not be
        // given.
        const LOADS: [u32; 3] = [0xf40c_0100, 0xfa00_0020, ENDPGM];
        // Numbers no other test gives.
        let [program, surveyed, refused] = [0xd, 0xc, 0xb].map(|n| usize::MAX - n);
        let mut title = one_wave_compute(&LOADS);
        let len = title.len();
        let ((pipeline, _), lines) = compute_form(program, &title, false);
        assert_eq!(pipeline.form, recorded::ComputeForm::Waves);
        assert_eq!(lines.len(), 1, "its launch, nothing lowered: {lines:?}");
        // A survey lowers it there and says what stops it, and a dispatch
        // still finds its code.
        let ((pipeline, _), lines) = compute_form(surveyed, &title, true);
        assert_eq!(pipeline.form, recorded::ComputeForm::Waves);
        let made = format!("compute program {surveyed}: compute entry made (");
        assert!(lines[0].starts_with(&made), "{lines:?}");
        assert!(Described.compute(surveyed).is_ok());
        // The title may use its code's memory again once the create call
        // returned.
        title.fill(0);
        let lowering = Described.compute(program).unwrap();
        assert_eq!(lowering.code_bytes, len);
        let again = Described.compute(program).err().unwrap();
        assert!(again.ends_with("or taken before"), "{again}");
        let made = (lowering.lower)().unwrap();
        // Its stage record gives it 3 VGPRs.
        let group = anaconda_shader::GroupForm {
            vgprs: 3,
            ..64.into()
        };
        assert_eq!((made.program, made.group), (LOADS.to_vec(), group));
        let [slot] = made.not_given_stops[..] else {
            panic!("its one load: {:?}", made.stop_names);
        };
        let why = "a load from memory the wave was not given";
        assert!(made.stop_names[slot].contains(why), "{:?}", made.stop_names);
        // A program with no entry to lower leaves no code.
        compute_form(refused, b"DXBC", false);
        assert!(Described.compute(refused).is_err());
    }

    #[test]
    fn a_compute_entry_is_told_to_the_host_whole() {
        let launch = anaconda_pipeline::launch::StageMap {
            user_sgprs: 4,
            sources: Vec::new(),
        };
        // No assumption, then each alone.
        for flags in [
            [false; 4],
            [true, false, false, false],
            [false, true, false, false],
            [false, false, true, false],
            [false, false, false, true],
        ] {
            let [depth_assumed, past_bound_zero, lds_assumed, approximate] = flags;
            let entry = ComputeEntry {
                hlsl: "entry".to_string(),
                stops: Vec::new(),
                stop_names: vec!["the step limit".to_string()],
                launch: launch.clone(),
                table_slots: vec![(1, 2)],
                images: vec![image(0x40, true)],
                program: vec![1, 2],
                wave_dwords: 9,
                waves_a_group: 2,
                depth_assumed,
                past_bound_zero,
                lds_assumed,
                approximate,
                shape_image: vec![3, 0, 0, 0, 7],
                shape_rows: 2,
                group: 128.into(),
                step_limit: 7,
            };
            let program = ComputeProgram {
                hlsl: "entry".to_string(),
                launch: launch.clone(),
                table_slots: vec![(1, 2)],
                images: vec![image(0x40, true)],
                program: vec![1, 2],
                wave_dwords: 9,
                waves_a_group: 2,
                stop_names: vec!["the step limit".to_string()],
                not_given_stops: Vec::new(),
                shape_image: vec![3, 0, 0, 0, 7],
                shape_rows: 2,
                group: 128.into(),
                step_limit: 7,
                dumped: true,
                assumes: MadeDispatch {
                    depth_assumed,
                    past_bound_zero,
                    lds_assumed,
                    approximate,
                    placeholder: false,
                    loaded: false,
                    footprint_assumed: false,
                },
            };
            assert_eq!(host_program(entry, true), program);
        }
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
            Some("compute programs so far 64: with an entry 1, group shared 31, undescribed 32")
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
            .starts_with("compute programs so far 128: with an entry 2, "));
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
    fn each_input_layout_is_logged_once_and_the_first_created_is_the_pairs() {
        use anaconda_shader::input::{R32G32B32_FLOAT, R8G8B8A8_UNORM};
        let name = name_buffer(b"LOGGEDONCE");
        let mut descs = element_desc(&name, 0, R32G32B32_FLOAT, 0);
        descs.extend(element_desc(&name, 1, R8G8B8A8_UNORM, APPEND_ALIGNED));
        // Code no other test names, so no other layout is its first.
        static CODE: [u8; 8] = *b"layouts!";
        let mut stream = carried_stream(graphics_stream(&CODE, FLOAT4, 0));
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
        // Seen again: the same pipeline, not logged.
        let (lines, again, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
        assert!(!lines.iter().any(|l| l.starts_with("input layout ")));
        assert_eq!(again, bound);
        // A pipeline created later with other elements is the same
        // description, whose entries are lowered with the first's.
        let mut later = carried_stream(graphics_stream(&CODE, FLOAT4, 0));
        later.extend(layout_record(descs.as_ptr() as u64, 1));
        let later = self::bound(later).expect("described").description;
        assert_eq!(later, bound.expect("described").description);
        let (pair, _) = description(later);
        assert_eq!(pair.layout.as_ref().map(|(n, _)| *n), Some(number));
        refused(later);
        let vertices = VERTICES.lock().unwrap_or_else(PoisonError::into_inner);
        let hash = CodeHash::of(&CODE);
        let lowered: Vec<_> = vertices.keys().filter(|key| key.0 == hash).collect();
        assert_eq!(lowered, [&(hash, Some(number))]);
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
            let mut stream = described_stream(0);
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
        let mut stream = described_stream(0);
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
        let entry = text_entry("vertex text", Some("waves text"));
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
        let a = draw_pipeline(&entries, None, &state, &carried, &[], &no_names);
        let b = draw_pipeline(&entries, None, &state, &carried, &[], &no_names);
        assert!(Arc::ptr_eq(a.vertex, b.vertex) && Arc::ptr_eq(a.vertex, &held.text));
        assert!(Arc::ptr_eq(
            a.mesh.unwrap().waves,
            held.waves.as_ref().unwrap()
        ));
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
        let lower = |pixel, formats: &[_], layout| {
            lowered_entries(vertex, Some(pixel), formats, 0, layout, false)
                .expect_err("not containers")
        };
        // The halves of these codes lowered so far.
        let halves = || {
            let vertices = VERTICES.lock().unwrap_or_else(PoisonError::into_inner);
            let pixels = PIXELS.lock().unwrap_or_else(PoisonError::into_inner);
            let codes = [pixel.hash, other.hash];
            (
                vertices.keys().filter(|key| key.0 == vertex.hash).count(),
                pixels.keys().filter(|key| codes.contains(&key.0)).count(),
            )
        };
        let line = lower(pixel, &one, None);
        let start = "draw entries: vertex not read: ";
        assert!(line.starts_with(start), "{line}");
        assert_eq!(halves(), (1, 1));
        // Another pixel shares the vertex half; the same pair shares both.
        lower(other, &one, None);
        assert_eq!(halves(), (1, 2));
        assert_eq!(lower(pixel, &one, None), line);
        assert_eq!(halves(), (1, 2));
        // Other formats or another layout are other halves.
        lower(pixel, &[ColourFormat::R32; 2], None);
        assert_eq!(halves(), (1, 3));
        let layout = (usize::MAX, Ok(Vec::new()));
        lower(pixel, &one, Some(&layout));
        assert_eq!(halves(), (2, 3));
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
        let count = |descs: &[u8]| (descs.len() / INPUT_ELEMENT_BYTES) as u32;
        let (layout, _) = of_layout(first.as_ptr() as u64, count(&first));
        let number = layout.0;
        let inputs = Ok(Some((record, signature)));
        let entry = || Held::new(handing_on("entry", None));
        let made = entries(entry(), Some(entry()));
        seed(&PLANNED_CODE, false, inputs, Some(layout), made);
        let created = |descs: &[u8]| {
            let mut stream = carried_stream(graphics_stream(&PLANNED_CODE, FLOAT4, 0));
            stream.extend(layout_record(descs.as_ptr() as u64, count(descs)));
            let (lines, bound, _) = of_stream(stream.as_ptr() as u64, stream.len() as u64);
            (lines, bound.expect("described"))
        };
        let pipeline = |descs: &[u8]| created(descs).1;
        let planned = pipeline(&first);
        assert_eq!(planned.plan_changed, None);
        // An element the shader does not read changes no plan.
        let unread = pipeline(&more);
        assert_eq!(unread.plan_changed, None);
        // Another offset is another plan: the same number, both layouts.
        let (lines, other) = created(&moved);
        assert_eq!(other.description, planned.description);
        assert_eq!(unread.description, planned.description);
        let changed = other.plan_changed.expect("another plan");
        assert_eq!(changed.entries, Some(number));
        let own = changed.pipeline.expect("a layout");
        assert_ne!(own, number);
        // Its own plan is in no draw line: the create call says it.
        let said = format!(
            "description {}: another plan: vertex inputs: layout {own}; \
             PLANNED0 -> register 0 -> v4-v6; slot 0 reads 28 bytes",
            other.description
        );
        assert_eq!(lines.last(), Some(&said));
        // The first plan's pipelines are still not changed.
        assert_eq!(pipeline(&first).plan_changed, None);
        // The draw line names the layout the entries are lowered with.
        let line = draw_line_of(other.description);
        let said = format!(
            "; input layout {number}; vertex inputs: layout {number}; \
             PLANNED0 -> register 0 -> v4-v6; slot 0 reads 12 bytes; "
        );
        assert!(line.contains(&said), "{line}");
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
        fn facts(inputs: &Inputs, layout: Option<&(usize, InputLayout)>) -> Vec<FetchFacts> {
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
            [FetchFacts {
                slot: 0,
                reads: 24,
                inputs: vec![
                    input("POSITION0", 0, 3, 4),
                    input("COLOR0", 12, 4, 1),
                    input("TEXCOORD0", 16, 2, 4),
                ],
            }]
        );
        assert_eq!(facts(&inputs, None), [], "a refused plan");
        assert_eq!(facts(&Ok(None), None), [], "no fetch");
        // Inputs in two buffers, the second's between the first's.
        let mut apart = elements.clone();
        (apart[1].slot, apart[1].offset) = (3, 4);
        let apart = (5, Ok(apart));
        assert_eq!(
            said(&inputs, Some(&apart)).unwrap(),
            "vertex inputs: layout 5; POSITION0 -> register 0 -> v4-v6; \
             COLOR0 -> register 1 -> v8-v11; TEXCOORD0 -> register 2 -> v12-v13; \
             slot 0 reads 24 bytes; slot 3 reads 8 bytes"
        );
        assert_eq!(
            facts(&inputs, Some(&apart)),
            [
                FetchFacts {
                    slot: 0,
                    reads: 24,
                    inputs: vec![input("POSITION0", 0, 3, 4), input("TEXCOORD0", 16, 2, 4)],
                },
                FetchFacts {
                    slot: 3,
                    reads: 8,
                    inputs: vec![input("COLOR0", 4, 4, 1)],
                },
            ]
        );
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
