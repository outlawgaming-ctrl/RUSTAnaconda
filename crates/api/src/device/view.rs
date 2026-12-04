//! The console device's buffer view at an address
//! (docs/shader-draw-form.md §9.2): the title describes a buffer and a
//! view of it and names a descriptor to fill; no resource object exists.
//!
//! Run 78 read the two call sites that make one view each a frame. Only
//! their two forms are served (`anaconda_memory::list::view`), with the
//! buffer's bytes readable and the descriptor writable; any other call,
//! and every call while lists are not recorded, goes to `unserved` as
//! before. The title does not read the result. A third call site, at
//! load, is not read: a call from it is served only if it passes every
//! check, and the first [`trace::LOGGED`] served calls, and each served
//! call of a frame logged in order, name their callers so a run shows it.
//!
//! The host writes its own 32-byte record into the descriptor. The title
//! copies descriptors into its root tables itself, so the record reaches
//! whatever table the view is bound through. Nothing decodes a table yet,
//! so each view made counts `Hatch::GraphicsNotServed`.

use super::{callers, is_kind, trace, unserved, Object, CREATE_BUFFER_VIEW, DEVICE_KIND, S_OK};
use crate::shaders::{title_bytes, title_write};
use anaconda_measure::Hatch;
use anaconda_memory::list::view::{BufferView, RESOURCE_DESC_BYTES, VIEW_DESC_BYTES};
use anaconda_native::{with_run, RunContext};
use std::sync::atomic::{AtomicU32, Ordering};

/// The most bytes a served view spans. Its bytes are read once to show
/// they are mapped, so this caps that copy; a larger view stays unserved.
const VIEW_BYTES_MAX: u64 = 64 << 10;

/// Served calls so far. The slot's own count in the trace also holds its
/// unserved calls, which would use up the callers logged for the first
/// served ones.
// shortcut: one count for the process, like the trace's; it goes with the
// caller line once the third call site is read.
static SERVED: AtomicU32 = AtomicU32::new(0);

/// The words a device method is passed after `this`, as `method` logs
/// them.
type Words = [usize; trace::ARGS];

/// Slot 70, `(*const resource description, *const view description, *mut
/// descriptor)`: no stack argument (run 78).
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn create_buffer_view(
    this: *const Object,
    a: usize,
    b: usize,
    c: usize,
    s0: usize,
    s1: usize,
    s2: usize,
    s3: usize,
    s4: usize,
) -> u32 {
    let words = [a, b, c, s0, s1, s2, s3, s4];
    let made = with_run(|run| made_in(run, this, words)).flatten();
    serve(made, this, words)
}

/// Answers the call: served when its view was `made`, else unserved with
/// all its `words`.
fn serve(made: Option<BufferView>, this: *const Object, words: Words) -> u32 {
    if made.is_none() {
        return unserved(DEVICE_KIND, CREATE_BUFFER_VIEW, this as usize, words);
    }
    let seen = trace::mark(DEVICE_KIND, CREATE_BUFFER_VIEW, this as usize, &words[..3]);
    let served_before = SERVED.fetch_add(1, Ordering::Relaxed);
    if names_callers(served_before, seen.ordered) {
        eprintln!(
            "[graphics] frame {}: buffer view made, callers {}",
            seen.frame,
            callers()
        );
    }
    S_OK
}

/// Whether a served call names its callers: the first served calls, and
/// each one in a frame logged in order (`ordered`).
fn names_callers(served_before: u32, ordered: bool) -> bool {
    served_before < trace::LOGGED || ordered
}

/// The view the call makes in `run`, when its GPU has the lists recorded
/// and every argument passes. The view is made but nothing reads its
/// record yet, so it is counted.
fn made_in(run: &RunContext, this: *const Object, words: Words) -> Option<BufferView> {
    run.gpu().filter(|gpu| gpu.replays_lists())?;
    let made = made(this, words)?;
    run.hatches.add(Hatch::GraphicsNotServed);
    Some(made)
}

/// The view the call makes, its record written into the title's
/// descriptor, or `None` when an argument fails a check. Nothing is
/// written unless every check passed.
fn made(this: *const Object, words: Words) -> Option<BufferView> {
    let [resource, view, descriptor] = [0, 1, 2].map(|i| words[i] as u64);
    if !is_kind(this.cast(), DEVICE_KIND) {
        return None;
    }
    let resource = title_bytes(resource, RESOURCE_DESC_BYTES as u64)?;
    let view = title_bytes(view, VIEW_DESC_BYTES as u64)?;
    let made = BufferView::checked(&resource, &view)?;
    // The address must name mapped title memory for the whole view. The
    // title may rebase it through a window the host cannot see; such an
    // address reads as unmapped and the call stays unserved.
    if made.bytes() > VIEW_BYTES_MAX {
        return None;
    }
    title_bytes(made.address, made.bytes())?;
    title_write(descriptor, &made.descriptor()).then_some(made)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, Replays};
    use super::super::{DEVICE, E_NOTIMPL, QUEUE_KIND, VTABLES};
    use super::*;
    use anaconda_memory::list::view::fixture::{resource_desc, view_desc, FORMAT_CODE};
    use anaconda_memory::list::view::DESCRIPTOR_BYTES;

    /// The call as the vtable entry makes it, in `run`.
    fn call(run: &RunContext, this: *const Object, words: Words) -> u32 {
        serve(made_in(run, this, words), this, words)
    }

    fn address<T>(value: &T) -> usize {
        value as *const T as usize
    }

    fn at(bytes: &[u8]) -> usize {
        bytes.as_ptr() as usize
    }

    fn device() -> *const Object {
        &DEVICE
    }

    fn calls() -> u32 {
        super::super::tests::calls(DEVICE_KIND, CREATE_BUFFER_VIEW)
    }

    /// `words` as a method's eight, the rest stale.
    fn w(words: [usize; 3]) -> Words {
        let [a, b, c] = words;
        [a, b, c, 7, 7, 7, 7, 7]
    }

    #[test]
    fn a_proven_view_writes_its_record_into_the_descriptor_and_is_counted() {
        let (run, hatches) = run(Some(Replays(true)));
        let buffer = [0u32; 6];
        let resource = resource_desc(24);
        let view = view_desc(6, 0, address(&buffer) as u64);
        let mut descriptor = [0u8; DESCRIPTOR_BYTES];
        let d = descriptor.as_mut_ptr() as usize;
        let words = w([at(&resource), at(&view), d]);
        assert_eq!(call(&run, device(), words), S_OK);
        let made = BufferView::from_descriptor(&descriptor).unwrap();
        assert_eq!(
            made,
            BufferView {
                address: address(&buffer) as u64,
                elements: 6,
                stride: 0,
                format_code: FORMAT_CODE,
            }
        );
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
        // The structured form too.
        let view = view_desc(2, 12, address(&buffer) as u64);
        assert_eq!(call(&run, device(), w([at(&resource), at(&view), d])), S_OK);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 2);
    }

    #[test]
    fn a_failed_check_leaves_the_descriptor_alone_and_the_call_unserved() {
        let (on, hatches) = run(Some(Replays(true)));
        let (off, off_hatches) = run(Some(Replays(false)));
        let (no_gpu, no_gpu_hatches) = run(None);
        let buffer = [0u32; 6];
        let bytes = address(&buffer) as u64;
        let (resource, view) = (resource_desc(24), view_desc(6, 0, bytes));
        let mut descriptor = [0u8; DESCRIPTOR_BYTES];
        let (r, v, d) = (at(&resource), at(&view), descriptor.as_mut_ptr() as usize);
        let other_width = resource_desc(28);
        let other_form = view_desc(5, 0, bytes);
        let no_address = view_desc(6, 0, 0);
        let queue = Object::new(&VTABLES[QUEUE_KIND]);
        let before = calls();
        let refused: [(&RunContext, *const Object, [usize; 3]); 9] = [
            // Lists not recorded: today's path.
            (&off, device(), [r, v, d]),
            (&no_gpu, device(), [r, v, d]),
            (&on, &queue, [r, v, d]),
            (&on, device(), [0, v, d]),
            (&on, device(), [r, 0, d]),
            (&on, device(), [r, v, 0]),
            (&on, device(), [at(&other_width), v, d]),
            (&on, device(), [r, at(&other_form), d]),
            // No address at all. One that is set and not mapped is the
            // Windows test's below.
            (&on, device(), [r, at(&no_address), d]),
        ];
        for (n, (run, this, words)) in refused.into_iter().enumerate() {
            assert_eq!(call(run, this, w(words)), E_NOTIMPL, "case {n}");
        }
        assert!(calls() >= before + 9, "each is counted");
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES]);
        for tally in [&hatches, &off_hatches, &no_gpu_hatches] {
            assert_eq!(tally.get(Hatch::GraphicsNotServed), 0, "no view made");
        }
        // The same call with nothing wrong is served.
        assert_eq!(call(&on, device(), w([r, v, d])), S_OK);
        assert_ne!(descriptor, [0; DESCRIPTOR_BYTES]);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
    }

    #[cfg(windows)]
    #[test]
    fn a_view_of_unmapped_bytes_is_not_served() {
        let (run, hatches) = run(Some(Replays(true)));
        let unmapped = super::super::tests::reserved_page() as u64;
        let (resource, view) = (resource_desc(24), view_desc(6, 0, unmapped));
        let mut descriptor = [0u8; DESCRIPTOR_BYTES];
        let d = descriptor.as_mut_ptr() as usize;
        let words = w([at(&resource), at(&view), d]);
        assert_eq!(call(&run, device(), words), E_NOTIMPL);
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES]);
        // Nor is one whose descriptor cannot be written.
        let buffer = [0u32; 6];
        let view = view_desc(6, 0, address(&buffer) as u64);
        let words = w([at(&resource), at(&view), unmapped as usize]);
        assert_eq!(call(&run, device(), words), E_NOTIMPL);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 0);
    }

    #[test]
    fn a_view_past_the_cap_is_not_served() {
        let (run, _) = run(Some(Replays(true)));
        let elements = (VIEW_BYTES_MAX / 4) as u32;
        let buffer = vec![0u32; elements as usize + 1];
        let bytes = buffer.as_ptr() as u64;
        let mut descriptor = [0u8; DESCRIPTOR_BYTES];
        let d = descriptor.as_mut_ptr() as usize;
        let (resource, view) = (resource_desc(VIEW_BYTES_MAX), view_desc(elements, 0, bytes));
        let words = w([at(&resource), at(&view), d]);
        assert_eq!(call(&run, device(), words), S_OK, "the cap itself");
        assert_ne!(descriptor, [0; DESCRIPTOR_BYTES]);
        descriptor.fill(0);
        let (resource, view) = (
            resource_desc(VIEW_BYTES_MAX + 4),
            view_desc(elements + 1, 0, bytes),
        );
        let words = w([at(&resource), at(&view), d]);
        assert_eq!(call(&run, device(), words), E_NOTIMPL);
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES]);
    }

    #[test]
    fn the_first_served_calls_and_the_ordered_ones_name_their_callers() {
        assert!(names_callers(0, false));
        assert!(names_callers(trace::LOGGED - 1, false));
        assert!(!names_callers(trace::LOGGED, false));
        assert!(names_callers(trace::LOGGED, true));
    }

    #[test]
    fn the_vtable_serves_nothing_while_no_run_is_current() {
        // No run is current in a test, so nothing is recorded.
        let buffer = [0u32; 6];
        let resource = resource_desc(24);
        let view = view_desc(6, 0, address(&buffer) as u64);
        let descriptor = [0u8; DESCRIPTOR_BYTES];
        let [a, b, c, ..] = w([at(&resource), at(&view), address(&descriptor)]);
        let before = calls();
        assert_eq!(
            create_buffer_view(device(), a, b, c, 0, 0, 0, 0, 0),
            E_NOTIMPL
        );
        assert!(calls() > before);
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES]);
        assert_eq!(
            VTABLES[DEVICE_KIND].0[CREATE_BUFFER_VIEW],
            create_buffer_view as *const ()
        );
    }
}
