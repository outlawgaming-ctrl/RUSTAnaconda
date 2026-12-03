//! The trace of graphics methods the host does not serve yet (§5 step 3;
//! docs/shader-draw-form.md §9.4): how one call and one kind's counts are
//! worded, which calls are worded at all, and the counts behind both.
//! Nothing here serves a method.

use super::{CLOSES_WITH_FIELDS, KINDS, QUEUE_KIND, SLOTS, UNMET_WAITS, VTABLES};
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
    let hex: String = bytes[..bytes.len().min(POINTED_BYTES)]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("{word:#x}[{hex}]")
}

/// The bytes behind `word`, copied through the system, so a word that is
/// not a pointer costs nothing but the call.
// shortcut: a pointee with fewer than `POINTED_BYTES` readable bytes is
// logged as a plain number; read up to the page end if a run shows a
// payload that close to one.
#[cfg(windows)]
fn pointed(word: usize) -> Option<Vec<u8>> {
    crate::shaders::title_bytes(word as u64, POINTED_BYTES as u64)
}

/// Off Windows `title_bytes` reads in place, and the tests pass plain
/// numbers as arguments, so no word is read through.
#[cfg(not(windows))]
fn pointed(_word: usize) -> Option<Vec<u8>> {
    None
}

/// Each of `args` as logged. A word the title did not pass is whatever the
/// register or stack held, so only a call site says which words count.
pub(super) fn words(args: &[usize]) -> Vec<String> {
    let tables: [u64; KINDS.len()] =
        std::array::from_fn(|kind| std::ptr::from_ref(&VTABLES[kind]) as u64);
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
    fn logged_words_are_not_read_through_off_the_title() {
        // A null word has no readable bytes on any platform.
        assert_eq!(words(&[0]), ["0x0"]);
    }
}
