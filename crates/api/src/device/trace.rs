//! The trace of graphics methods the host does not serve yet (§5 step 3;
//! docs/shader-draw-form.md §9.4): how one call and one kind's counts are
//! worded, which calls are worded at all, and the counts behind both.
//! Nothing here serves a method.

use super::view::RefusedView;
use super::{
    CLOSES_WITH_FIELDS, DEVICE_KIND, KINDS, LIST_KIND, QUEUE_KIND, SLOTS, UNMET_WAITS, VTABLES,
};
use anaconda_memory::list::barrier::{GROUP_BYTES, GROUP_RECORDS_AT, TEXTURE_BARRIER_BYTES};
use anaconda_memory::list::dump::located;
use anaconda_memory::list::{u32_at, u64_at, VIEW_ADDRESS_AT, VIEW_LAST_AT, VIEW_SIZE_AT};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Argument words logged after `this`: three registers and five stack
/// words. Enough for every PC list method at a slot run 59 saw called;
/// raise it if a call site shows more.
pub(super) const ARGS: usize = 8;

/// Calls of each method logged in full from the start of a run. Run 59
/// logged one, which could not tell a set argument from a leftover.
pub(super) const LOGGED: u32 = 4;

/// Bytes printed from behind a logged word. Run 59 logged no pointee, so
/// no payload could be told from another.
const POINTED_BYTES: usize = 64;

/// The frames, counted by present-like calls, whose every call is logged
/// in call order: one at start-up and two later ones.
pub(super) const ORDER_FRAMES: [u64; 3] = [1, 300, 900];

/// Calls logged in one such frame. A frame lasts until the next
/// present-like call, so without this a title that stops presenting would
/// be logged call by call with no end.
pub(super) const ORDER_CALLS: u64 = 4096;

/// The queue method that ends a frame (run 58: called once a frame).
pub(super) const PRESENT_LIKE: usize = 32;

/// The list method whose first call had a draw's shape (run 59).
pub(super) const DRAW_LIKE: usize = 12;

/// The device methods read as view creations and a descriptor copy
/// (shader-resources PR 3): the PC's shader resource, unordered access,
/// render target and depth views, and the simple copy; and, since compute
/// replay plan E, the PC's constant buffer view and the console's buffer
/// view at an address (slot 70), whose unserved calls may fill the
/// descriptors compute tables hold. With them slot 61, which fills each
/// descriptor of the title's sampler heap that slot 24 copies on
/// (docs/shader-draw-form.md §12.4 step 108).
pub(super) const VIEW_CREATIONS: [usize; 8] = [17, 18, 19, 20, 21, 24, 61, 70];

/// Calls of each view creation logged from the start of a run: the title
/// makes its targets' views at start-up, before any frame logged in order,
/// and the first [`LOGGED`] calls cannot say which handles they fill. A
/// refused view past them is logged when it is the run's first refused for
/// its check and form ([`unserved_logged`]).
const VIEW_CREATIONS_LOGGED: u32 = 256;

/// Bytes printed from behind a group's records pointer: two texture
/// barriers, as the logged groups count one or two.
const BARRIER_RECORD_BYTES: usize = 2 * TEXTURE_BARRIER_BYTES;

/// Groups of one barrier call whose records are printed; the rest are
/// counted.
const BARRIER_GROUPS_LOGGED: u32 = 4;

/// The list method read as the index buffer, PC `IASetIndexBuffer(*const
/// view)` (§9.2 evidence for slot 13's index buffer).
pub(super) const INDEX_BUFFER_LIKE: usize = 47;

/// Calls with a non-null view logged from any frame.
const INDEX_VIEWS_LOGGED: u32 = 4;

/// Bytes of an index buffer view: `{u64 address, u32 size, u32 format}`.
const INDEX_VIEW_BYTES: usize = 16;

/// The list method read as `CopyBufferRegion(dst, dst offset, src, src
/// offset, bytes)` by its shape.
pub(super) const COPY_LIKE: usize = 15;

/// Bytes printed from a copy's source at call time.
const COPY_SOURCE_BYTES: u64 = 128;

/// The list method whose callers the provers asked for (§9.2 evidence).
pub(super) const LIST_62: usize = 62;

/// The list methods read as the compute root views by their place: PC
/// `SetComputeRootConstantBufferView`, `ShaderResourceView` and
/// `UnorderedAccessView` (PC slots 37, 39 and 41), four slots on as the
/// served slots 32 to 48 are. None is served, so a call marks its list,
/// and the dispatches after it count by its slot (docs/shader-draw-form.md
/// §12.4 step 7). Not proven by a call site.
const COMPUTE_ROOT_VIEW_LIKE: [usize; 3] = [41, 43, 45];

/// Calls of each compute root view logged from the start of a run.
const COMPUTE_ROOT_VIEWS_LOGGED: u32 = 16;

/// List methods logged in full past the first [`LOGGED`] calls, with
/// how many calls of each: every copy up to a cap, slot 62's first calls
/// and the compute root views' first calls.
const LIST_EVIDENCE: [(usize, u32); 5] = [
    (COPY_LIKE, 64),
    (LIST_62, 16),
    (COMPUTE_ROOT_VIEW_LIKE[0], COMPUTE_ROOT_VIEWS_LOGGED),
    (COMPUTE_ROOT_VIEW_LIKE[1], COMPUTE_ROOT_VIEWS_LOGGED),
    (COMPUTE_ROOT_VIEW_LIKE[2], COMPUTE_ROOT_VIEWS_LOGGED),
];

/// Calls of slot 20 with a value it does not serve logged from any frame,
/// and slot 12 or 13 draws logged after such a value on the same list.
pub(super) const TOPOLOGIES_LOGGED: u32 = 8;

/// Vertices of vertex buffer slot 0 printed at a draw after an unserved
/// topology: enough to tell a strip from a fan.
const TOPOLOGY_VERTICES: u64 = 4;

/// Bytes printed from vertex buffer slot 0 at most, whatever its stride.
const TOPOLOGY_VERTEX_BYTES_MAX: u64 = 256;

/// Unserved barrier calls (list slot 146) logged from any frame, with
/// their groups and records.
const UNSERVED_BARRIERS_LOGGED: u32 = 16;
/// Unserved barrier calls so far.
static UNSERVED_BARRIERS: AtomicU32 = AtomicU32::new(0);

/// Unserved calls of each list method logged from any frame, after the
/// ones logged for another reason: a served method's failed check can come
/// long after its first calls. Run 183 marked draws by slots 24, 25, 72 and
/// 74 and logged none of those calls.
const LATE_UNSERVED_LOGGED: u32 = 4;
/// Unserved list calls so far logged as late, by method.
static LATE_UNSERVED: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];

/// Whether an unserved call of `kind` method `n` that nothing else logs is
/// logged: a list method's, under [`LATE_UNSERVED_LOGGED`].
pub(super) fn late_unserved_logged(kind: usize, n: usize) -> bool {
    kind == LIST_KIND
        && LATE_UNSERVED
            .get(n)
            .is_some_and(|counter| take(counter, LATE_UNSERVED_LOGGED))
}

/// Index buffer calls with a non-null view so far.
pub(super) static INDEX_VIEWS: AtomicU32 = AtomicU32::new(0);
/// Slot 20 calls with an unserved value so far.
pub(super) static TOPOLOGY_VALUES: AtomicU32 = AtomicU32::new(0);
/// Draws after an unserved topology logged so far.
pub(super) static TOPOLOGY_DRAWS: AtomicU32 = AtomicU32::new(0);

/// Takes one of `cap` turns from `counter`: whether this call is under it.
/// A call past the cap does not count, so the counter cannot wrap.
pub(super) fn take(counter: &AtomicU32, cap: u32) -> bool {
    counter.load(Ordering::Relaxed) < cap && counter.fetch_add(1, Ordering::Relaxed) < cap
}

/// Whether a call of `kind` method `n`, after `before` others, is one of
/// the list methods logged past the first calls, or a non-null index
/// buffer view in `args` under its cap.
pub(super) fn evidence_logged(kind: usize, n: usize, before: u32, args: &[usize]) -> bool {
    if kind != LIST_KIND {
        return false;
    }
    if n == INDEX_BUFFER_LIKE {
        return args[0] != 0 && take(&INDEX_VIEWS, INDEX_VIEWS_LOGGED);
    }
    if n == super::BARRIER {
        // Each one puts every resource out of step for the run (run 151).
        return take(&UNSERVED_BARRIERS, UNSERVED_BARRIERS_LOGGED);
    }
    LIST_EVIDENCE
        .iter()
        .any(|&(slot, cap)| slot == n && before < cap)
}

/// Calls so far of each method of each kind: the unserved ones, and the
/// served ones that mark the trace.
pub(super) static CALLS: [[AtomicU32; SLOTS]; KINDS.len()] =
    [const { [const { AtomicU32::new(0) }; SLOTS] }; KINDS.len()];
/// Frames so far: the present-like calls.
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Calls so far in the current frame whose every call is logged.
static ORDERED: AtomicU64 = AtomicU64::new(0);

/// Where a call falls in the trace.
#[derive(Debug, PartialEq)]
pub(super) struct Seen {
    /// Calls of its method before it.
    pub(super) before: u32,
    /// The frame it is in: the present-like calls up to and with it.
    pub(super) frame: u64,
    /// Whether it is in a frame whose every call is logged, and under that
    /// frame's cap.
    pub(super) ordered: bool,
}

impl Seen {
    /// Whether it is one of its method's first calls, which are logged in
    /// any frame.
    pub(super) fn first(&self) -> bool {
        self.before < LOGGED
    }

    /// Whether the call is logged in full.
    pub(super) fn logged(&self) -> bool {
        self.first() || self.ordered
    }

    /// Whether a logged call of list method `slot` is followed by the
    /// list's own fields: at a method's first calls, and at each
    /// draw-shaped call of the frames logged in order.
    pub(super) fn with_fields(&self, slot: usize) -> bool {
        self.first() || slot == DRAW_LIKE
    }
}

/// Whether a call of `kind` method `n`, after `before` others, is one of
/// the view creations logged past the first calls.
pub(super) fn view_creation_logged(kind: usize, n: usize, before: u32) -> bool {
    kind == DEVICE_KIND && VIEW_CREATIONS.contains(&n) && before < VIEW_CREATIONS_LOGGED
}

/// Whether an unserved call of `kind` method `n` with `args`, counted as
/// `seen`, is logged: one of the first calls, one of a frame logged in
/// order, one a cap above still takes, or a view creation that is the run's
/// first `refused` for its check and form.
pub(super) fn unserved_logged(
    kind: usize,
    n: usize,
    args: &[usize],
    seen: &Seen,
    refused: Option<RefusedView>,
) -> bool {
    // Noted whatever else logs the call, so each is logged once.
    let first_refused = refused.is_some_and(RefusedView::first);
    // Counted first: the index buffer's cap counts its non-null views.
    let evidence = evidence_logged(kind, n, seen.before, args);
    // Last, so a call logged for another reason takes no late turn.
    seen.logged()
        || view_creation_logged(kind, n, seen.before)
        || evidence
        || first_refused
        || late_unserved_logged(kind, n)
}

/// Whether a call of `frame` is logged in call order, after `logged`
/// others of that frame.
fn orders(frame: u64, logged: u64) -> bool {
    ORDER_FRAMES.contains(&frame) && logged < ORDER_CALLS
}

/// Counts a call on method `n` of a `kind` object. The present-like call
/// starts a frame, and prints the counts at the start of each frame whose
/// every call is logged.
pub(super) fn seen(kind: usize, n: usize) -> Seen {
    let before = CALLS[kind][n].fetch_add(1, Ordering::Relaxed);
    if kind == QUEUE_KIND && n == PRESENT_LIKE {
        let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        // The call ends the frame before it: frame n's calls come after
        // the nth present-like call.
        super::capture::presented(frame - 1);
        super::memory_line::presented(frame);
        if ORDER_FRAMES.contains(&frame) {
            ORDERED.store(0, Ordering::Relaxed);
            print_counts(frame);
        }
    }
    let frame = frame();
    // Only a frame logged in order counts its calls, so the count cannot
    // wrap in a run.
    let ordered = ORDER_FRAMES.contains(&frame) && {
        let logged = ORDERED.fetch_add(1, Ordering::Relaxed);
        if logged == ORDER_CALLS {
            eprintln!("[graphics] frame {frame}: cut, {ORDER_CALLS} calls logged");
        }
        orders(frame, logged)
    };
    Seen {
        before,
        frame,
        ordered,
    }
}

/// The frame so far: the present-like calls made.
pub(super) fn frame() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// The calls so far by kind and method, with the closes that had fields
/// set and the queue waits that were unmet, on stderr.
fn print_counts(frame: u64) {
    eprintln!(
        "[graphics] frame {frame}: {} closes or resets with list fields set, {} queue \
         waits unmet when made",
        CLOSES_WITH_FIELDS.load(Ordering::Relaxed),
        UNMET_WAITS.load(Ordering::Relaxed)
    );
    for (kind, calls) in KINDS.iter().zip(&CALLS) {
        let counts: Vec<u32> = calls.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        if let Some(table) = counts_table(kind, &counts) {
            eprintln!("[graphics] {table}");
        }
    }
}

/// The thread a call is on, as logged.
pub(super) fn thread() -> String {
    format!("{:?}", std::thread::current().id())
}

/// A served method's mark in the trace: counted, and named with the
/// `args` that tell its calls apart in a frame whose every call is logged.
pub(super) fn mark(kind: usize, n: usize, this: usize, args: &[usize]) -> Seen {
    let seen = seen(kind, n);
    if seen.ordered {
        let line = call_line(seen.frame, KINDS[kind], n, this, &thread(), &words(args));
        eprintln!("[graphics] {line}, served");
    }
    seen
}

/// The index in `tables` of the vtable address `first`, an object's first
/// 8 bytes.
fn kind_of(first: u64, tables: &[u64]) -> Option<usize> {
    tables.iter().position(|&table| table == first)
}

/// `word` as logged: with its object kind when the bytes it points at
/// start with one of `tables`, else with those bytes (at most
/// [`POINTED_BYTES`]), else alone.
fn described(word: usize, pointed: Option<&[u8]>, tables: &[u64]) -> String {
    let Some(bytes) = pointed else {
        return format!("{word:#x}");
    };
    let first = bytes.first_chunk().map(|b| u64::from_le_bytes(*b));
    if let Some(kind) = first.and_then(|first| kind_of(first, tables)) {
        return format!("{word:#x}({})", KINDS[kind]);
    }
    format!(
        "{word:#x}[{}]",
        hex(&bytes[..bytes.len().min(POINTED_BYTES)])
    )
}

/// `bytes` as lowercase hex, two digits a byte.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `address` and the `bytes` read behind it, or `unreadable`.
pub(super) fn pointee(address: u64, bytes: Option<&[u8]>) -> String {
    match bytes {
        Some(bytes) => format!("{address:#x}: {}", hex(bytes)),
        None => format!("{address:#x}: unreadable"),
    }
}

/// `address` and `len` bytes behind it, read by `read`. No read is made
/// for no bytes, so `unreadable` always means a read that failed.
fn pointee_of(address: u64, len: usize, read: impl Fn(u64, usize) -> Option<Vec<u8>>) -> String {
    if len == 0 {
        return format!("{address:#x}: no bytes asked");
    }
    pointee(address, read(address, len).as_deref())
}

/// The lines of a barrier-like call of `count` groups at `groups`: each
/// group's type, barrier count and the bytes behind its records pointer,
/// read by `read`, up to [`BARRIER_GROUPS_LOGGED`] groups.
pub(super) fn barrier_lines(
    count: u32,
    groups: u64,
    read: impl Fn(u64, usize) -> Option<Vec<u8>>,
) -> Vec<String> {
    let shown = count.min(BARRIER_GROUPS_LOGGED);
    if shown == 0 {
        return vec!["no barrier groups".to_string()];
    }
    let Some(bytes) = read(groups, shown as usize * GROUP_BYTES) else {
        return vec![format!("barrier groups {}", pointee(groups, None))];
    };
    let mut lines: Vec<String> = bytes
        .chunks_exact(GROUP_BYTES)
        .enumerate()
        .map(|(i, group)| {
            let word = |at: usize| u32::from_le_bytes(group[at..at + 4].try_into().unwrap());
            let records =
                u64::from_le_bytes(group[GROUP_RECORDS_AT..GROUP_BYTES].try_into().unwrap());
            let behind = read(records, BARRIER_RECORD_BYTES);
            format!(
                "barrier group {i}: type {}, {} barriers, records {}",
                word(0),
                word(4),
                pointee(records, behind.as_deref())
            )
        })
        .collect();
    if count > shown {
        lines.push(format!("and {} more barrier groups", count - shown));
    }
    lines
}

/// The first qword at `address`, read by `read`.
fn qword(address: u64, read: &impl Fn(u64, usize) -> Option<Vec<u8>>) -> Option<u64> {
    let bytes = read(address, 8)?;
    Some(u64::from_le_bytes(*bytes.first_chunk()?))
}

/// The kind of the host object `word` points at, told by its first qword
/// (read by `read`) among the vtable addresses `tables`.
pub(super) fn host_kind(
    word: usize,
    read: &impl Fn(u64, usize) -> Option<Vec<u8>>,
    tables: &[u64],
) -> Option<usize> {
    kind_of(qword(word as u64, read)?, tables)
}

/// The index buffer view at `view`, read by `read`: its address, located
/// by `region`, its size and its format.
pub(super) fn index_view_line(
    view: u64,
    read: impl Fn(u64, usize) -> Option<Vec<u8>>,
    region: impl Fn(u64) -> Option<(u64, u64)>,
) -> String {
    match read(view, INDEX_VIEW_BYTES) {
        Some(b) if b.len() == INDEX_VIEW_BYTES => format!(
            "index buffer view {view:#x}: address {} size {:#x} format {:#x}",
            located(u64_at(&b, VIEW_ADDRESS_AT), &region),
            u32_at(&b, VIEW_SIZE_AT),
            u32_at(&b, VIEW_LAST_AT)
        ),
        _ => format!("index buffer view {}", pointee(view, None)),
    }
}

/// A slot 20 call with a `value` it does not serve.
pub(super) fn topology_line(value: u32) -> String {
    format!("topology {value:#x} not served")
}

/// A `draw` after the unserved topology `value`, with the first
/// [`TOPOLOGY_VERTICES`] vertices of vertex buffer slot 0, `(address,
/// stride)`, read by `read`.
pub(super) fn after_topology_line(
    value: u32,
    draw: &impl std::fmt::Debug,
    vertex0: Option<(u64, u32)>,
    read: impl Fn(u64, usize) -> Option<Vec<u8>>,
) -> String {
    let vertices = match vertex0 {
        None => "none bound".to_string(),
        Some((address, stride)) => {
            let len = (TOPOLOGY_VERTICES * u64::from(stride)).min(TOPOLOGY_VERTEX_BYTES_MAX);
            format!(
                "stride {stride}, {}",
                pointee_of(address, len as usize, read)
            )
        }
    };
    format!("{draw:?} after unserved topology {value:#x}: vertex buffer 0 {vertices}")
}

/// What the host knows of an object a word names.
#[derive(Debug, PartialEq)]
pub(super) enum Host {
    /// An object of the kind with this index, not a resource.
    Object(usize),
    /// A resource, its memory at `address`, `size` bytes. Its heap type is
    /// not kept by the host.
    Resource { address: u64, size: u64 },
}

/// `word` with what the host knows of the object it names.
fn named(word: usize, host: Option<&Host>) -> String {
    match host {
        None => format!("{word:#x} (not a host object)"),
        Some(Host::Object(kind)) => format!("{word:#x} ({})", KINDS[*kind]),
        Some(Host::Resource { address, size }) => {
            format!("{word:#x} (resource at {address:#x}, {size:#x} bytes, heap type not kept)")
        }
    }
}

/// The lines of a copy-like call of `words` `(dst, dst offset, src, src
/// offset, bytes)`: each object as `host` knows it, then up to
/// [`COPY_SOURCE_BYTES`] bytes at the source, read by `read`.
pub(super) fn copy_lines(
    words: &[usize],
    host: impl Fn(usize) -> Option<Host>,
    read: impl Fn(u64, usize) -> Option<Vec<u8>>,
) -> [String; 2] {
    let [dst, dst_offset, src, src_offset, bytes] = [0, 1, 2, 3, 4].map(|i| words[i]);
    let source = host(src);
    let copy = format!(
        "copy {bytes:#x} bytes to {} at {dst_offset:#x} from {} at {src_offset:#x}",
        named(dst, host(dst).as_ref()),
        named(src, source.as_ref())
    );
    let behind = match source {
        Some(Host::Resource { address, .. }) => {
            let at = address.wrapping_add(src_offset as u64);
            let len = (bytes as u64).min(COPY_SOURCE_BYTES) as usize;
            format!("copy source {}", pointee_of(at, len, read))
        }
        _ => "copy source not read: not a host resource".to_string(),
    };
    [copy, behind]
}

/// Slot 62's `rdx`, the first word: the host object it points at, told
/// by its first qword (read by `read`) among `tables`, and that qword.
pub(super) fn rdx_line(
    rdx: usize,
    read: impl Fn(u64, usize) -> Option<Vec<u8>>,
    tables: &[u64],
) -> String {
    match qword(rdx as u64, &read) {
        None => format!("rdx {rdx:#x}: unreadable"),
        Some(first) => match kind_of(first, tables) {
            Some(kind) => format!("rdx {rdx:#x}: a host {}, qword {first:#x}", KINDS[kind]),
            None => format!("rdx {rdx:#x}: not a host object, qword {first:#x}"),
        },
    }
}

/// The vtable address of each kind, by kind.
pub(super) fn tables() -> [u64; KINDS.len()] {
    std::array::from_fn(|kind| std::ptr::from_ref(&VTABLES[kind]) as u64)
}

/// The bytes behind `word`, copied through the system, so a word that is
/// not a pointer costs nothing but the call.
// shortcut: a pointee with fewer than `POINTED_BYTES` readable bytes is
// logged as a plain number; read up to the page end if a run shows a
// payload that close to one.
fn pointed(word: usize) -> Option<Vec<u8>> {
    read(word as u64, POINTED_BYTES)
}

/// `len` bytes of title memory at `address` for the log, copied through
/// the system, so an address that is not readable costs nothing but the
/// line.
#[cfg(windows)]
pub(super) fn read(address: u64, len: usize) -> Option<Vec<u8>> {
    crate::shaders::title_bytes(address, len as u64)
}

/// Off Windows `title_bytes` reads in place, and the tests pass plain
/// numbers as addresses, so nothing is read through.
#[cfg(not(windows))]
pub(super) fn read(_address: u64, _len: usize) -> Option<Vec<u8>> {
    None
}

/// Each of `args` as logged. A word the title did not pass is whatever the
/// register or stack held, so only a call site says which words count.
pub(super) fn words(args: &[usize]) -> Vec<String> {
    let tables = tables();
    args.iter()
        .map(|&word| described(word, pointed(word).as_deref(), &tables))
        .collect()
}

/// One call's line: its `frame`, the object, its method `slot`, the thread,
/// and the argument `words` (none for a served method that takes none).
pub(super) fn call_line(
    frame: u64,
    kind: &str,
    slot: usize,
    this: usize,
    thread: &str,
    words: &[String],
) -> String {
    let call = format!(
        "frame {frame}: {kind} {this:#x} method {slot} (vtable +{:#x}) on {thread}",
        slot * 8
    );
    if words.is_empty() {
        call
    } else {
        format!("{call}: {}", words.join(" "))
    }
}

/// The calls so far of each of a `kind`'s methods, by slot, when any was
/// called.
pub(super) fn counts_table(kind: &str, counts: &[u32]) -> Option<String> {
    let called: Vec<String> = counts
        .iter()
        .enumerate()
        .filter(|(_, count)| **count != 0)
        .map(|(slot, count)| format!("{slot}={count}"))
        .collect();
    (!called.is_empty()).then(|| format!("{kind} calls by method: {}", called.join(" ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLES: [u64; 3] = [0x1000, 0x2000, 0x3000];

    #[test]
    fn a_vtable_address_names_its_kind_and_a_stray_value_none() {
        assert_eq!(kind_of(0x2000, &TABLES), Some(1));
        assert_eq!(kind_of(0x2008, &TABLES), None);
        assert_eq!(kind_of(0x1000, &[]), None);
    }

    #[test]
    fn a_word_is_described_by_kind_then_bytes_then_number() {
        let object = 0x2000u64.to_le_bytes();
        assert_eq!(
            described(0x50, Some(&object), &TABLES),
            format!("0x50({})", KINDS[1])
        );
        assert_eq!(described(0x50, Some(&[0xab, 1]), &TABLES), "0x50[ab01]");
        assert_eq!(described(0x50, None, &TABLES), "0x50");
        // Fewer than 8 bytes name no kind, even with a zero table.
        assert_eq!(described(0x50, Some(&[0; 4]), &[0]), "0x50[00000000]");
    }

    #[test]
    fn the_bytes_behind_a_word_are_cut_at_the_cap() {
        let long = [0x11u8; POINTED_BYTES + 9];
        let line = described(0, Some(&long), &TABLES);
        assert_eq!(line, format!("0x0[{}]", "11".repeat(POINTED_BYTES)));
    }

    #[test]
    fn the_counts_table_holds_only_called_methods() {
        assert_eq!(counts_table("fence", &[]), None);
        assert_eq!(counts_table("fence", &[0, 0, 0]), None);
        assert_eq!(
            counts_table("fence", &[0, 2, 0, 40]).as_deref(),
            Some("fence calls by method: 1=2 3=40")
        );
    }

    #[test]
    fn a_call_line_names_the_object_method_thread_and_words() {
        let words = ["0x1".to_string(), "0x2[ff]".to_string()];
        assert_eq!(
            call_line(300, "command list", 12, 0x40, "ThreadId(7)", &words),
            "frame 300: command list 0x40 method 12 (vtable +0x60) on ThreadId(7): 0x1 0x2[ff]"
        );
        assert_eq!(
            call_line(0, "fence", 8, 0x40, "ThreadId(7)", &[]),
            "frame 0: fence 0x40 method 8 (vtable +0x40) on ThreadId(7)"
        );
    }

    fn seen(before: u32, ordered: bool) -> Seen {
        Seen {
            before,
            frame: 0,
            ordered,
        }
    }

    #[test]
    fn the_first_calls_and_the_ordered_ones_are_logged() {
        assert!(seen(LOGGED - 1, false).logged());
        assert!(!seen(LOGGED, false).logged());
        // Past the first calls, a frame logged in order still logs.
        assert!(seen(LOGGED, true).logged());
        assert!(seen(u32::MAX, true).logged());
    }

    #[test]
    fn list_fields_follow_first_calls_and_draw_shaped_ones() {
        assert!(seen(LOGGED - 1, false).with_fields(DRAW_LIKE + 1));
        assert!(!seen(LOGGED, true).with_fields(DRAW_LIKE + 1));
        assert!(seen(LOGGED, true).with_fields(DRAW_LIKE));
    }

    #[test]
    fn a_named_frame_is_logged_in_order_up_to_its_cap() {
        for frame in ORDER_FRAMES {
            assert!(orders(frame, 0));
            assert!(orders(frame, ORDER_CALLS - 1));
            assert!(!orders(frame, ORDER_CALLS));
            assert!(!orders(frame, u64::MAX));
            // The frames around it are not named.
            assert!(!orders(frame - 1, 0));
            assert!(!orders(frame + 1, 0));
        }
    }

    #[test]
    fn a_pointee_prints_its_bytes_or_unreadable() {
        assert_eq!(pointee(0x40, Some(&[0xab, 0x01])), "0x40: ab01");
        assert_eq!(pointee(0x40, None), "0x40: unreadable");
    }

    /// Two groups at 0x100, records at 0x200 (readable, 3 bytes) and
    /// 0x300 (not readable).
    fn barrier_memory(address: u64, len: usize) -> Option<Vec<u8>> {
        let group = |kind: u32, barriers: u32, records: u64| {
            let mut g = kind.to_le_bytes().to_vec();
            g.extend(barriers.to_le_bytes());
            g.extend(records.to_le_bytes());
            g
        };
        let mut groups = group(2, 1, 0x200);
        groups.extend(group(0, 2, 0x300));
        match address {
            0x100 if len <= groups.len() => Some(groups[..len].to_vec()),
            0x200 => Some(vec![0xaa, 0xbb, 0xcc]),
            _ => None,
        }
    }

    #[test]
    fn barrier_groups_print_their_records_or_unreadable() {
        assert_eq!(
            barrier_lines(2, 0x100, barrier_memory),
            [
                "barrier group 0: type 2, 1 barriers, records 0x200: aabbcc",
                "barrier group 1: type 0, 2 barriers, records 0x300: unreadable",
            ]
        );
        assert_eq!(
            barrier_lines(1, 0x500, barrier_memory),
            ["barrier groups 0x500: unreadable"]
        );
        assert_eq!(
            barrier_lines(0, 0x100, barrier_memory),
            ["no barrier groups"]
        );
    }

    #[test]
    fn barrier_groups_past_the_cap_are_counted_not_read() {
        let asked = std::cell::RefCell::new(Vec::new());
        let read = |address, len| {
            asked.borrow_mut().push((address, len));
            None
        };
        let lines = barrier_lines(u32::MAX, 0x100, read);
        assert_eq!(lines, ["barrier groups 0x100: unreadable"]);
        assert_eq!(
            asked.into_inner(),
            [(0x100, BARRIER_GROUPS_LOGGED as usize * GROUP_BYTES)]
        );
        // Readable groups: the shown ones, then the rest counted.
        let groups = |address, len: usize| (address == 0x100).then(|| vec![0; len]);
        let lines = barrier_lines(BARRIER_GROUPS_LOGGED + 3, 0x100, groups);
        assert_eq!(lines.len(), BARRIER_GROUPS_LOGGED as usize + 1);
        assert_eq!(lines.last().unwrap(), "and 3 more barrier groups");
    }

    #[test]
    fn view_creations_are_logged_past_the_first_calls_up_to_their_cap() {
        for n in VIEW_CREATIONS {
            assert!(view_creation_logged(DEVICE_KIND, n, LOGGED));
            assert!(view_creation_logged(
                DEVICE_KIND,
                n,
                VIEW_CREATIONS_LOGGED - 1
            ));
            assert!(!view_creation_logged(DEVICE_KIND, n, VIEW_CREATIONS_LOGGED));
            assert!(
                !view_creation_logged(QUEUE_KIND, n, 0),
                "a device method only"
            );
        }
        // Each of the 54 samplers the title made in run 334.
        assert!(view_creation_logged(DEVICE_KIND, 61, 53));
        assert!(!view_creation_logged(DEVICE_KIND, 22, 0));
    }

    /// An index buffer view at 0x100 of `{0x1100, 0x60, 0x2a}`, a host
    /// object of kind 1 at 0x400, a stray qword at 0x500, and 0x11 bytes
    /// from 0x1000 on; nothing else is readable.
    fn evidence_memory(address: u64, len: usize) -> Option<Vec<u8>> {
        let bytes = match address {
            0x100 => {
                let mut view = 0x1100u64.to_le_bytes().to_vec();
                view.extend(0x60u32.to_le_bytes());
                view.extend(0x2au32.to_le_bytes());
                view
            }
            0x400 => TABLES[1].to_le_bytes().to_vec(),
            0x500 => 0x7777u64.to_le_bytes().to_vec(),
            0x1000.. => vec![0x11; 0x400],
            _ => return None,
        };
        bytes.get(..len).map(<[u8]>::to_vec)
    }

    /// One region, 0x1000 to 0x1200, is tracked.
    fn region(address: u64) -> Option<(u64, u64)> {
        (0x1000..0x1200)
            .contains(&address)
            .then_some((0x1000, 0x200))
    }

    #[test]
    fn an_index_buffer_view_is_decoded_and_located_or_unreadable() {
        assert_eq!(
            index_view_line(0x100, evidence_memory, region),
            "index buffer view 0x100: address 0x1100 (region 0x1000 length 0x200) size 0x60 \
             format 0x2a"
        );
        assert_eq!(
            index_view_line(0x100, evidence_memory, |_| None),
            "index buffer view 0x100: address 0x1100 (not tracked) size 0x60 format 0x2a"
        );
        assert_eq!(
            index_view_line(0x300, evidence_memory, region),
            "index buffer view 0x300: unreadable"
        );
    }

    #[test]
    fn only_non_null_index_views_and_the_named_slots_raise_the_cap() {
        let before = INDEX_VIEWS.load(Ordering::Relaxed);
        assert!(!evidence_logged(
            LIST_KIND,
            INDEX_BUFFER_LIKE,
            0,
            &[0; ARGS]
        ));
        assert_eq!(
            INDEX_VIEWS.load(Ordering::Relaxed),
            before,
            "a null view is not counted"
        );
        assert!(!evidence_logged(
            QUEUE_KIND,
            INDEX_BUFFER_LIKE,
            0,
            &[1; ARGS]
        ));
        for (slot, cap) in LIST_EVIDENCE {
            assert!(evidence_logged(LIST_KIND, slot, cap - 1, &[0; ARGS]));
            assert!(!evidence_logged(LIST_KIND, slot, cap, &[0; ARGS]));
            assert!(!evidence_logged(DEVICE_KIND, slot, 0, &[0; ARGS]));
        }
        assert!(!evidence_logged(LIST_KIND, DRAW_LIKE, 0, &[1; ARGS]));
        // Other tests may take turns too, but none past the cap: after
        // one call more than the cap, the counter stands at it.
        let logged: Vec<bool> = (0..=INDEX_VIEWS_LOGGED)
            .map(|_| evidence_logged(LIST_KIND, INDEX_BUFFER_LIKE, LOGGED, &[1; ARGS]))
            .collect();
        assert_eq!(logged.last(), Some(&false), "a view past the cap");
        assert_eq!(INDEX_VIEWS.load(Ordering::Relaxed), INDEX_VIEWS_LOGGED);
    }

    #[test]
    fn late_unserved_list_calls_are_logged_up_to_the_cap() {
        // A slot no other test calls.
        let slot = SLOTS - 1;
        let logged: Vec<bool> = (0..=LATE_UNSERVED_LOGGED)
            .map(|_| late_unserved_logged(LIST_KIND, slot))
            .collect();
        assert_eq!(logged.iter().filter(|&&l| l).count(), 4);
        assert_eq!(logged.last(), Some(&false), "past the cap");
        assert!(!late_unserved_logged(DEVICE_KIND, slot), "a list's only");
        assert!(!late_unserved_logged(LIST_KIND, SLOTS), "no such method");
    }

    #[test]
    fn a_turn_is_taken_up_to_the_cap_and_the_counter_stops_there() {
        let counter = AtomicU32::new(0);
        assert!((0..3).all(|_| take(&counter, 3)));
        assert!(!take(&counter, 3));
        assert!(!take(&counter, 3));
        assert_eq!(counter.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn an_unserved_topology_names_its_value() {
        assert_eq!(topology_line(5), "topology 0x5 not served");
    }

    #[test]
    fn a_draw_after_an_unserved_topology_prints_four_vertices_of_slot_0() {
        let asked = std::cell::RefCell::new(Vec::new());
        let read = |address, len| {
            asked.borrow_mut().push((address, len));
            evidence_memory(address, len)
        };
        assert_eq!(
            after_topology_line(5, &"Draw", Some((0x1000, 2)), read),
            format!(
                "\"Draw\" after unserved topology 0x5: vertex buffer 0 stride 2, 0x1000: {}",
                "11".repeat(8)
            )
        );
        assert_eq!(
            after_topology_line(6, &"Draw", None, evidence_memory),
            "\"Draw\" after unserved topology 0x6: vertex buffer 0 none bound"
        );
        assert_eq!(
            after_topology_line(5, &"Draw", Some((0x1000, 0)), read),
            "\"Draw\" after unserved topology 0x5: vertex buffer 0 stride 0, 0x1000: no bytes \
             asked",
            "a stride of 0 is not read"
        );
        // A wide stride is cut at the cap.
        after_topology_line(5, &"Draw", Some((0x1000, u32::MAX)), read);
        assert_eq!(
            asked.into_inner(),
            [(0x1000, 8), (0x1000, TOPOLOGY_VERTEX_BYTES_MAX as usize)]
        );
    }

    #[test]
    fn a_copy_names_its_objects_and_reads_a_host_resource_source() {
        let host = |word| match word {
            0x400 => Some(Host::Object(1)),
            0x600 => Some(Host::Resource {
                address: 0x1000,
                size: 0x200,
            }),
            _ => None,
        };
        let [copy, source] = copy_lines(
            &[0x400, 0x10, 0x600, 0x20, 3, 0, 0, 0],
            host,
            evidence_memory,
        );
        assert_eq!(
            copy,
            format!(
                "copy 0x3 bytes to 0x400 ({}) at 0x10 from 0x600 (resource at 0x1000, 0x200 \
                 bytes, heap type not kept) at 0x20",
                KINDS[1]
            )
        );
        assert_eq!(source, "copy source 0x1020: 111111");
        // A source the host did not make is not read; a long copy is cut.
        let [copy, source] = copy_lines(
            &[0x600, 0, 0x700, 0, 0x1000, 0, 0, 0],
            host,
            evidence_memory,
        );
        assert!(copy.contains("from 0x700 (not a host object)"), "{copy}");
        assert_eq!(source, "copy source not read: not a host resource");
        let [_, source] = copy_lines(&[0, 0, 0x600, 0, 0x1000, 0, 0, 0], host, evidence_memory);
        assert_eq!(
            source,
            format!(
                "copy source 0x1000: {}",
                "11".repeat(COPY_SOURCE_BYTES as usize)
            )
        );
        let [_, source] = copy_lines(&[0, 0, 0x600, 0, 0, 0, 0, 0], host, |_, _| {
            panic!("a copy of no bytes is not read")
        });
        assert_eq!(source, "copy source 0x1000: no bytes asked");
    }

    #[test]
    fn slot_62_rdx_names_a_host_object_a_stray_qword_or_unreadable() {
        assert_eq!(
            rdx_line(0x400, evidence_memory, &TABLES),
            format!("rdx 0x400: a host {}, qword 0x2000", KINDS[1])
        );
        assert_eq!(
            rdx_line(0x500, evidence_memory, &TABLES),
            "rdx 0x500: not a host object, qword 0x7777"
        );
        assert_eq!(
            rdx_line(0x300, evidence_memory, &TABLES),
            "rdx 0x300: unreadable"
        );
        assert_eq!(host_kind(0x400, &evidence_memory, &TABLES), Some(1));
        assert_eq!(host_kind(0x500, &evidence_memory, &TABLES), None);
    }

    #[test]
    fn logged_words_are_not_read_through_off_the_title() {
        // A null word has no readable bytes on any platform.
        assert_eq!(words(&[0]), ["0x0"]);
    }
}
