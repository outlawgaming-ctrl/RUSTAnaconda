//! The console device's views (docs/shader-draw-form.md §9.2): the buffer
//! or texture view at an address (slot 70), where the title describes a
//! resource and a view of it and names a descriptor to fill and no resource
//! object exists, and the render target and depth views of a resource the
//! host made (slots 20 and 21).
//!
//! Run 78 read the two call sites that make one buffer view each a frame.
//! Of slot 70's buffer views only their two forms are served
//! (`anaconda_memory::list::view`), with the descriptor writable; any other
//! call but a texture's (below), and every call while lists are not
//! recorded, goes to `unserved` as before, its line naming the check that
//! refused it. A buffer view whose bytes are past the cap of the readable
//! check or not readable when it is made is served all the same and
//! counted `Hatch::ViewOverUncheckedBytes` (docs/shader-draw-form.md §12.4
//! step 50): on the console a view is an address and a size, and the
//! replay checks what a dispatch may touch through it when it is used.
//! The title does not read the result. A third call site, at load, is not
//! read: a call from it is served only if it passes every check, and the
//! first [`trace::LOGGED`] served calls, and each served call of a frame
//! logged in order, name their callers so a run shows it. Views of no
//! resource have a count of their own ([`NULLS_LOGGED`]).
//!
//! The host writes its own 32-byte record into the descriptor. The title
//! copies descriptors into its root tables itself, so the record reaches
//! whatever table the view is bound through. Nothing decodes a table yet,
//! so each view made counts `Hatch::GraphicsNotServed`.
//!
//! Slot 70 is also how the title views a streamed texture, whose bytes its
//! storage requests put at the address (§12.4 step 89), and the small ones
//! it writes there itself (step 139). A call that is no buffer view is tried
//! as the view slot 18 takes of a 2D texture, of an array's slices or of
//! cubes (`TextureView::at_address`), gets the same T#, and the GPU is told
//! of the texture, with no resource object to name. The title repeats the
//! call after each streaming change, so each one fills the descriptor and
//! tells the GPU, even one equal to the last: the bytes may have changed.
//! They are not checked here, as the GPU checks the pages it loads a level
//! from.
//!
//! Run 86 read the one call site of slot 20 and of slot 21: each builds
//! the PC's description on its stack, never passes a null description or
//! resource, and takes the handle from its own free list. Only the forms
//! with at least four logged calls are served (`anaconda_memory::list::
//! target`), over a resource the host made, the description's format the
//! resource's and its 32 descriptor bytes readable and writable. The
//! record goes into the descriptor, where slot 50 and slot 52 read it when
//! a list binds or clears the target. No resolver makes a host view from
//! one yet, so each view made counts `Hatch::GraphicsNotServed` too, and
//! is logged as slot 70's are.
//!
//! Run 132 logged slot 18's calls, all from one call site: a 2D texture
//! view of a host-made render target sits in the descriptor the title
//! later copies into the root table a pixel shader loads its T# from.
//! Since §12.4 step 102 a 1D, a 3D and a 2D array texture view are served
//! too, and no other (`anaconda_memory::list::shader_view`), over a
//! resource the host made with an address, in a format the T# table knows,
//! the 32 descriptor bytes readable and writable. The host writes a real T#
//! there, not a record: the shader reads those words as they are. The run's
//! GPU is told of the view's resource (`GpuMemory::texture_viewed`) and
//! makes its host texture when a shader names it by that T#; the view still
//! counts and logs as the others. A buffer's view through slot 18 (half of
//! the calls logged in run 334) gets slot 70's record, tagged read-only, in
//! the forms `BufferView::shader_resource` takes (§12.4 step 118), and the
//! GPU is told of none. A view of no resource, which the title fills its
//! heap's first ten descriptors with (run 334), is a null descriptor of what
//! its description names (`NullView`, §12.4 step 122). A cube's view gets
//! the T# of a cube, whose faces the GPU gives a shader as an array (§12.4
//! step 131).
//!
//! Slot 19 takes the PC's `(resource, counter, description, handle)` (251
//! logged calls of run 225 name a resource and a heap index in that
//! order; none passed a counter). Only a resource the host made over title
//! memory is served, or none, as slot 18's, with no counter. A buffer's
//! description is one of the three forms `BufferView::unordered` takes; the
//! record goes into the descriptor as slot 70's does, tagged writable, and a
//! dispatch binds the buffer from it (compute replay plan D). A texture's is
//! one mip of a form slot 18 takes, and gets the same T# (§12.4 step 83), the
//! GPU told of its resource too. Both count and log as the others. An
//! unserved call's line holds the description's dwords and ends with the
//! check that refused it and the view's form ([`RefusedView`]), and the
//! first call of each such pair is logged however many came before it, so a
//! run names each form not taken.

use super::{
    callers, is_kind, trace, unserved, Object, Resource, COPY_DESCRIPTORS_SIMPLE,
    CREATE_CONSTANT_BUFFER_VIEW, CREATE_DEPTH_STENCIL_VIEW, CREATE_RENDER_TARGET_VIEW,
    CREATE_SHADER_RESOURCE_VIEW, CREATE_UNORDERED_ACCESS_VIEW, CREATE_VIEW_AT_ADDRESS, DEVICE_KIND,
    S_OK,
};
use crate::shaders::{
    title_bytes, title_readable, title_write, TitlePages, PAGE_BYTES, RESIDENT_PAGES_MAX,
};
use anaconda_measure::Hatch;
use anaconda_memory::list::shader_view::{self, TextureView, Viewed};
use anaconda_memory::list::table::WriteTargets;
use anaconda_memory::list::target::{self, TargetKind, TargetView};
use anaconda_memory::list::view::{
    BufferView, Form, NullView, DESCRIPTOR_BYTES, RESOURCE_DESC_BYTES, UNORDERED_DESC_BYTES,
    VIEW_DESC_BYTES,
};
use anaconda_native::{with_run, RunContext};
use std::collections::BTreeSet;
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// The most bytes whose pages a buffer view's creation checks readable:
/// it caps that check. A larger view is served unchecked, counted
/// (docs/shader-draw-form.md §12.4 step 50).
const VIEW_BYTES_MAX: u64 = 64 << 10;

/// Switch that refuses a buffer view past [`VIEW_BYTES_MAX`] or over bytes
/// not readable when it is made, as before docs/shader-draw-form.md §12.4
/// step 50.
const EARLY_VIEWS_REFUSED_SWITCH: &str = "ANACONDA_EARLY_VIEWS_REFUSED";

/// Buffer views served over bytes not checked readable whose line is
/// logged.
const UNCHECKED_LOGGED: u32 = 16;

/// Buffer views served over bytes not checked readable logged so far.
static UNCHECKED_SO_FAR: AtomicU32 = AtomicU32::new(0);

// The check answers from the working set for every served view whose
// pages are resident, at any alignment, not by the slow region query.
const _: () = assert!(VIEW_BYTES_MAX / PAGE_BYTES < RESIDENT_PAGES_MAX as u64);

/// The served device slots, in the order [`SERVED`] counts them.
const SERVED_SLOTS: [usize; 5] = [
    CREATE_VIEW_AT_ADDRESS,
    CREATE_RENDER_TARGET_VIEW,
    CREATE_DEPTH_STENCIL_VIEW,
    CREATE_SHADER_RESOURCE_VIEW,
    CREATE_UNORDERED_ACCESS_VIEW,
];

/// Where [`SERVED`] counts the views of no resource, by any slot: the title
/// makes ten before any other view (run 334), which would use up the lines
/// of slots 18 and 19.
const NULLS: usize = SERVED_SLOTS.len();

/// Views of no resource whose line is logged: the ten, and a few more.
const NULLS_LOGGED: u32 = 16;

/// Served calls so far logged as first ones, by slot in [`SERVED_SLOTS`],
/// then at [`NULLS`].
type Served = [AtomicU32; SERVED_SLOTS.len() + 1];

/// [`Served`] of this process. A slot's own count in the trace also holds its
/// unserved calls, which would use up the callers logged for the first served
/// ones.
// shortcut: one count for the process, like the trace's; it goes with the
// caller line once the third call site is read.
static SERVED: Served = [const { AtomicU32::new(0) }; SERVED_SLOTS.len() + 1];

/// The words a device method is passed after `this`, as `method` logs
/// them.
type Words = [usize; trace::ARGS];

/// Slot 70, a buffer or texture view at an address, `(*const resource
/// description, *const view description, *mut descriptor)`: no stack
/// argument (run 78).
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn create_view_at_address(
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
    let made = with_run(|run| {
        counted_in(run, || {
            read_noted(made(run, early_views_refused, this, words), words[2])
        })
    })
    .flatten();
    serve(
        CREATE_VIEW_AT_ADDRESS,
        made.map(|v| at_address_line(&v, words[2])),
        this,
        words,
    )
}

/// Slot 20, `CreateRenderTargetView(resource, *const description, CPU
/// handle)`: three registers, no stack argument (run 86).
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn create_render_target_view(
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
    serve_target(TargetKind::RenderTarget, this, words)
}

/// Slot 21, `CreateDepthStencilView(resource, *const description, CPU
/// handle)`: three registers, no stack argument (run 86).
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn create_depth_stencil_view(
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
    serve_target(TargetKind::Depth, this, words)
}

/// Slot 18, `CreateShaderResourceView(resource, *const description, CPU
/// handle)`: three registers, no stack argument (run 132).
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn create_shader_resource_view(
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
    let made = with_run(|run| {
        counted_in(run, || {
            let made = made_over(run, CREATE_SHADER_RESOURCE_VIEW, this, words);
            read_noted(made, words[2])
        })
    })
    .flatten();
    serve(
        CREATE_SHADER_RESOURCE_VIEW,
        made.map(|v| shader_view_line(&v, words[2])),
        this,
        words,
    )
}

/// Slot 19, `CreateUnorderedAccessView(resource, counter resource, *const
/// description, CPU handle)`: three registers and the handle on the stack.
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn create_unordered_access_view(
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
    let made = with_run(|run| counted_in(run, || unordered_noted(run, this, words))).flatten();
    serve(
        CREATE_UNORDERED_ACCESS_VIEW,
        made.map(|v| unordered_line(&v, words[3])),
        this,
        words,
    )
}

/// A made slot 18, 19 or 70 view: of a buffer, whose record a dispatch
/// binds, of a texture, whose T# a shader loads, or, by slots 18 and 19, of
/// no resource.
enum Made {
    Buffer(BufferView),
    Texture(TextureView),
    Null(NullView),
}

/// A made view at an address as logged.
fn at_address_line(view: &Made, handle: usize) -> String {
    match view {
        Made::Buffer(_) => "buffer view".into(),
        Made::Texture(_) | Made::Null(_) => shader_view_line(view, handle),
    }
}

/// A made unordered-access view as logged.
fn unordered_line(view: &Made, handle: usize) -> String {
    format!("unordered access view {}", made_line(view, handle))
}

/// A made shader resource view as logged.
fn shader_view_line(view: &Made, handle: usize) -> String {
    format!("shader resource view {}", made_line(view, handle))
}

/// What a made view at `handle` is of, as logged.
fn made_line(view: &Made, handle: usize) -> String {
    match view {
        Made::Buffer(view) => format!(
            "{handle:#x} -> buffer {:#x}, {:#x} bytes, stride {}, format {}",
            view.address,
            view.bytes(),
            view.stride,
            view.format_code
        ),
        Made::Texture(view) => view.line(handle as u64),
        Made::Null(view) => format!("{handle:#x} -> {view}"),
    }
}

/// Answers a slot 20 or 21 call of `kind`.
fn serve_target(kind: TargetKind, this: *const Object, words: Words) -> u32 {
    let made = with_run(|run| counted_in(run, || target_made(kind, this, words))).flatten();
    serve(
        target_slot(kind),
        made.map(|v| target_line(&v, words[2])),
        this,
        words,
    )
}

/// The device slot that makes a view of `kind`.
fn target_slot(kind: TargetKind) -> usize {
    match kind {
        TargetKind::RenderTarget => CREATE_RENDER_TARGET_VIEW,
        TargetKind::Depth => CREATE_DEPTH_STENCIL_VIEW,
    }
}

/// A made target view as logged: `kind handle -> resource, format,
/// dimension`.
fn target_line(view: &TargetView, handle: usize) -> String {
    let kind = match view.kind {
        TargetKind::RenderTarget => "render target view",
        TargetKind::Depth => "depth view",
    };
    format!("{kind} {}", view.line(handle as u64))
}

/// Answers a call of device `slot`: served when it made what `made`
/// names, else unserved with all its `words`.
fn serve(slot: usize, made: Option<String>, this: *const Object, words: Words) -> u32 {
    let Some(made) = made else {
        return unserved(DEVICE_KIND, slot, this as usize, words);
    };
    let seen = trace::mark(DEVICE_KIND, slot, this as usize, &words[..3]);
    if names_callers(&SERVED, slot, words[0], seen.ordered) {
        eprintln!(
            "[graphics] frame {}: {made} made, callers {}",
            seen.frame,
            callers()
        );
    }
    S_OK
}

/// Whether a served call of device `slot` with the first argument `first`
/// names its callers: the first ones counted in `served`, and each one in a
/// frame logged in order (`ordered`).
fn names_callers(served: &Served, slot: usize, first: usize, ordered: bool) -> bool {
    // The first argument is the resource or its description, so only a view
    // of no resource is served with 0.
    let (at, cap) = match first {
        0 => (Some(NULLS), NULLS_LOGGED),
        _ => (SERVED_SLOTS.iter().position(|&s| s == slot), trace::LOGGED),
    };
    at.map_or(true, |at| trace::take(&served[at], cap)) || ordered
}

/// The view `make` makes in `run`, when its GPU has the lists recorded
/// and every argument passes. The view is made but nothing makes a host
/// view from its record yet, so it is counted.
fn counted_in<T>(run: &RunContext, make: impl FnOnce() -> Option<T>) -> Option<T> {
    if !replays(run) {
        return None;
    }
    let made = make()?;
    run.hatches.add(Hatch::GraphicsNotServed);
    Some(made)
}

/// Whether `run`'s GPU replays the lists, so a view made in it is used.
pub(super) fn replays(run: &RunContext) -> bool {
    run.gpu().is_some_and(|gpu| gpu.replays_lists())
}

/// The view the slot 70 call makes in `run`, its record or T# written into
/// the title's descriptor and the GPU told of a texture's, or `None` when an
/// argument fails a check. Nothing is written unless every check passed. A
/// buffer's bytes not checked readable refuse the view only when
/// `refuse_unchecked` says so (asked only then); else the view is served and
/// counted `Hatch::ViewOverUncheckedBytes`.
fn made(
    run: &RunContext,
    refuse_unchecked: fn() -> bool,
    this: *const Object,
    words: Words,
) -> Option<Made> {
    let (view, desc) = described_view(this, words).ok()?;
    let descriptor = words[2] as u64;
    let made = match view {
        Made::Buffer(made) => made,
        Made::Texture(made) => {
            if !filled(descriptor, &made.descriptor()) {
                return None;
            }
            // No resource object: the address and description name it.
            texture_viewed(run, 0, made.texture.base, desc);
            return Some(view);
        }
        // `described_view` gives none.
        Made::Null(_) => return None,
    };
    let unchecked = bytes_unchecked(&made);
    if unchecked.is_some() && refuse_unchecked() {
        return None;
    }
    if !title_write(descriptor, &made.descriptor()) {
        return None;
    }
    if let Some(why) = unchecked {
        run.hatches.add(Hatch::ViewOverUncheckedBytes);
        if trace::take(&UNCHECKED_SO_FAR, UNCHECKED_LOGGED) {
            let line = unchecked_line(descriptor, &made, why);
            eprintln!("[graphics] frame {}: {line}", trace::frame());
        }
    }
    Some(view)
}

/// Writes `bytes` into the title's descriptor at `descriptor`, or says
/// `false`. The title copies or binds the descriptor itself, so its bytes
/// must be there to read back, not only to write.
fn filled(descriptor: u64, bytes: &[u8; DESCRIPTOR_BYTES]) -> bool {
    title_bytes(descriptor, DESCRIPTOR_BYTES as u64).is_some() && title_write(descriptor, bytes)
}

/// Whether [`EARLY_VIEWS_REFUSED_SWITCH`] is set, read once.
pub(super) fn early_views_refused() -> bool {
    static REFUSED: OnceLock<bool> = OnceLock::new();
    *REFUSED.get_or_init(|| {
        anaconda_switch::Switches::from_env()
            .is_ok_and(|switches| switches.flag(EARLY_VIEWS_REFUSED_SWITCH))
    })
}

/// A buffer view served at `descriptor` over bytes not checked readable,
/// and why, as logged.
fn unchecked_line(descriptor: u64, made: &BufferView, why: Refused) -> String {
    format!(
        "buffer view {descriptor:#x} made over bytes not checked readable: {:#x}+{:#x}, {why}",
        made.address,
        made.bytes()
    )
}

/// Why a slot 18, 19 or 70 call was not served, as its unserved line names
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Refused {
    /// The run's GPU does not replay lists, or there is no run or GPU.
    NoReplay,
    /// `this` is not the device.
    NotDevice,
    /// A slot 19 call names a counter resource.
    Counter,
    /// A slot 18 or 19 call names no resource, and its description no view of
    /// none the host makes (`Form::null`).
    NoResource,
    /// A slot 18 or 19 call's resource is not one the host made over title
    /// memory.
    Resource,
    /// The resource description's bytes are not readable.
    ResourceDescription,
    /// The view description's bytes are not readable.
    ViewDescription,
    /// Slot 70's two descriptions are not a form `BufferView::checked` or
    /// `TextureView::at_address` takes, or a slot 18 or 19 view's form is
    /// taken of no resource (`Form::taken`).
    Form,
    /// A slot 18 or 19 view's form is taken, but not with its other fields or
    /// not of this resource.
    // shortcut: one name for a buffer's elements and a texture's levels,
    // slices, plane and format family, so only the first of them is logged
    // late for a form; split it when a run's line leaves the cause open.
    Fields,
    /// The view spans more than [`VIEW_BYTES_MAX`] bytes.
    PastCap,
    /// The view's bytes are not all readable title memory.
    NotReadable,
    /// Every other check passes when run again for the log, so the
    /// descriptor write is what is left; not an observed write failure.
    Descriptor,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Refused::NoReplay => "lists not replayed",
            Refused::NotDevice => "not the device",
            Refused::Counter => "a counter resource",
            Refused::NoResource => "no resource",
            Refused::Resource => "not a resource over title memory",
            Refused::ResourceDescription => "resource description not readable",
            Refused::ViewDescription => "view description not readable",
            Refused::Form => "form not taken",
            Refused::Fields => "form taken, but not its other fields or its resource",
            Refused::PastCap => "past the cap",
            Refused::NotReadable => "bytes not readable",
            Refused::Descriptor => "descriptor not writable (all other checks pass now)",
        })
    }
}

/// The view a slot 70 call describes, a buffer's or else a texture's, and
/// the resource description it was read from: from the device and the two
/// descriptions alone, nothing about the bytes it views, nothing written.
fn described_view(
    this: *const Object,
    words: Words,
) -> Result<(Made, [u8; RESOURCE_DESC_BYTES]), Refused> {
    let [resource, view] = [0, 1].map(|i| words[i] as u64);
    if !is_kind(this.cast(), DEVICE_KIND) {
        return Err(Refused::NotDevice);
    }
    // Each description is copied once, out of place, before it is decoded:
    // no copy through the system (run 233). The page map still allocates
    // once per call, for the one or two pages the descriptions span.
    let mut pages = TitlePages::default();
    let resource = pages
        .read::<RESOURCE_DESC_BYTES>(resource)
        .ok_or(Refused::ResourceDescription)?;
    let view = pages
        .read::<VIEW_DESC_BYTES>(view)
        .ok_or(Refused::ViewDescription)?;
    BufferView::checked(&resource, &view)
        .map(Made::Buffer)
        .or_else(|| TextureView::at_address(&resource, &view).map(Made::Texture))
        .map(|made| (made, resource))
        .ok_or(Refused::Form)
}

/// Why the bytes `made` views were not checked readable, or `None` when
/// they were. The address must name readable title memory for the whole
/// view, as it stands. The title may rebase it through a window the host
/// cannot see; such an address reads as unmapped.
fn bytes_unchecked(made: &BufferView) -> Option<Refused> {
    if made.bytes() > VIEW_BYTES_MAX {
        return Some(Refused::PastCap);
    }
    (!title_readable(made.address, made.bytes())).then_some(Refused::NotReadable)
}

/// Why the unserved slot 70 call with `words` was refused in a run that
/// [`replays`] or not, with unchecked bytes refused or not
/// (`refuse_unchecked`), its checks run again in [`counted_in`]'s and
/// [`made`]'s order. Only for the log: it costs a served call nothing. A
/// call that passes every check now names the one check left, the
/// descriptor's write.
fn view_at_address_refusal(
    replays: bool,
    refuse_unchecked: bool,
    this: *const Object,
    words: Words,
) -> Refused {
    if !replays {
        return Refused::NoReplay;
    }
    match described_view(this, words) {
        Err(refused) => refused,
        Ok((Made::Buffer(made), _)) if refuse_unchecked => {
            bytes_unchecked(&made).unwrap_or(Refused::Descriptor)
        }
        Ok(_) => Refused::Descriptor,
    }
}

/// The view of `kind` the call makes, its record written into the title's
/// descriptor, or `None` when an argument fails a check. Nothing is
/// written unless every check passed.
fn target_made(kind: TargetKind, this: *const Object, words: Words) -> Option<TargetView> {
    let [resource, view, descriptor] = [0, 1, 2].map(|i| words[i] as u64);
    if !is_kind(this.cast(), DEVICE_KIND) {
        return None;
    }
    let made_over = host_resource(resource)?;
    let view = title_bytes(view, target::VIEW_DESC_BYTES as u64)?;
    let made = TargetView::checked(kind, resource, &view, &made_over.desc)?;
    filled(descriptor, &made.descriptor()).then_some(made)
}

/// The bytes of the view description a slot 18, 19 or 70 call passes, or
/// `None` when they are not readable.
fn description(slot: usize, words: &Words) -> Option<Vec<u8>> {
    let (at, bytes) = match slot {
        CREATE_UNORDERED_ACCESS_VIEW => (words[2], UNORDERED_DESC_BYTES),
        CREATE_VIEW_AT_ADDRESS => (words[1], VIEW_DESC_BYTES),
        _ => (words[1], shader_view::VIEW_DESC_BYTES),
    };
    title_bytes(at as u64, bytes as u64)
}

/// The form `description` of a call of device method `slot` names, as
/// [`description`] gives it.
fn form_of(slot: usize, description: &[u8]) -> Option<Form> {
    match slot {
        CREATE_UNORDERED_ACCESS_VIEW => Form::unordered(description),
        _ => Form::shader_resource(description),
    }
}

/// The view a slot 18 or 19 call describes, a buffer's or else a texture's,
/// and the resource it is over, or a null one over none, or the check that
/// refuses it. Nothing is written.
fn described_over(
    slot: usize,
    this: *const Object,
    words: &Words,
) -> Result<(Made, Option<Arc<Resource>>), Refused> {
    let unordered = slot == CREATE_UNORDERED_ACCESS_VIEW;
    let resource = words[0] as u64;
    if !is_kind(this.cast(), DEVICE_KIND) {
        return Err(Refused::NotDevice);
    }
    if unordered && words[1] != 0 {
        return Err(Refused::Counter);
    }
    if resource == 0 {
        let view = description(slot, words).ok_or(Refused::ViewDescription)?;
        let null = form_of(slot, &view).and_then(|form| form.null());
        let null = null.ok_or(Refused::NoResource)?;
        return Ok((Made::Null(null), None));
    }
    // Over title memory: a wave reads and writes the title's bytes through a
    // buffer view, and a T# names a texture by its title address.
    let over = host_resource(resource)
        .filter(|r| r.title)
        .ok_or(Refused::Resource)?;
    let view = description(slot, words).ok_or(Refused::ViewDescription)?;
    let (address, width, desc) = (over.address, over.width(), &over.desc);
    let made = if unordered {
        let texture = || TextureView::unordered(resource, address, &view, desc);
        BufferView::unordered(address, width, &view)
            .map(Made::Buffer)
            .or_else(|| texture().map(Made::Texture))
    } else {
        let texture = || TextureView::checked(resource, address, &view, desc);
        BufferView::shader_resource(address, width, &view)
            .map(Made::Buffer)
            .or_else(|| texture().map(Made::Texture))
    };
    made.map(|made| (made, Some(over))).ok_or(Refused::Form)
}

/// The view a slot 18 or 19 call makes in `run` ([`described_over`]), its
/// record, T# or null descriptor written into the title's descriptor and the
/// GPU told of a texture's, or `None` when an argument fails a check. Nothing
/// is written unless every check passed.
fn made_over(run: &RunContext, slot: usize, this: *const Object, words: Words) -> Option<Made> {
    let (made, over) = described_over(slot, this, &words).ok()?;
    let bytes = match &made {
        Made::Buffer(view) => view.descriptor(),
        Made::Texture(view) => view.descriptor(),
        Made::Null(view) => view.descriptor(),
    };
    let descriptor = match slot {
        CREATE_UNORDERED_ACCESS_VIEW => words[3],
        _ => words[2],
    };
    if !filled(descriptor as u64, &bytes) {
        return None;
    }
    if let (Made::Texture(_), Some(over)) = (&made, over) {
        texture_viewed(run, words[0] as u64, over.address, over.desc);
    }
    Some(made)
}

/// Tells the GPU of `run` that the title made a texture view of its
/// resource object `resource`, or of none (0), over the texture at
/// `address` that `desc` describes.
fn texture_viewed(run: &RunContext, resource: u64, address: u64, desc: [u8; RESOURCE_DESC_BYTES]) {
    if let Some(gpu) = run.gpu() {
        gpu.texture_viewed(&Viewed {
            resource,
            address,
            desc,
        });
    }
}

/// The view a slot 19 call makes ([`made_over`]), noted in the write
/// targets by its descriptor: a descriptor whose last creation was not
/// served holds bytes that do not name the buffer the title's GPU writes
/// through it (docs/shader-draw-form.md §12.4 step 18). A texture's T# does
/// not say that it is written, nor its bytes, so it is noted as one too
/// (§12.4 step 83). A null view's is none: nothing is written through it.
fn unordered_noted(run: &RunContext, this: *const Object, words: Words) -> Option<Made> {
    let made = made_over(run, CREATE_UNORDERED_ACCESS_VIEW, this, words);
    // A null handle names no descriptor a table can hold.
    let descriptor = words[3] as u64;
    if descriptor != 0 {
        let written_known = matches!(made, Some(Made::Buffer(_) | Made::Null(_)));
        super::write_targets().view_created(descriptor, written_known);
    }
    made
}

/// A buffer or shader-resource view creation's `made` view, noted in the
/// write targets by its `descriptor`: one whose last creation was not
/// served holds bytes, zeros among them, that do not name the view the
/// title's GPU reads through it (docs/shader-draw-form.md §12.4 step 38).
fn read_noted<T>(made: Option<T>, descriptor: usize) -> Option<T> {
    // A null handle names no descriptor a table can hold.
    if descriptor != 0 {
        super::write_targets().read_view_created(descriptor as u64, made.is_some());
    }
    made
}

/// A descriptor heap's memory: where it starts, how many descriptors it
/// holds and the bytes of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HeapSpan {
    pub(super) start: u64,
    pub(super) count: u32,
    pub(super) increment: u32,
}

/// The start of the newest heap in `heaps` that holds `handle`, and the index of
/// the descriptor it falls in.
pub(super) fn slot_in(heaps: &[HeapSpan], handle: u64) -> Option<(u64, u64)> {
    heaps.iter().rev().find_map(|heap| {
        let increment = u64::from(heap.increment).max(1);
        let offset = handle.checked_sub(heap.start)?;
        let index = offset / increment;
        (index < u64::from(heap.count)).then_some((heap.start, index))
    })
}

/// Notes in `targets` each descriptor an unserved call of device method
/// `slot` fills on the console, from its argument `words`: a constant
/// buffer view's handle as a read view, and each of a simple copy's
/// destinations as an unordered-access one, since the copied descriptor
/// may be one. Their bytes here are what the slot held before (a free-list
/// link, zeros, an older record), not what the title's GPU reads, so a
/// table slot of no records there is not passed over
/// (docs/shader-draw-form.md §12.4 step 40). A copy's destinations are
/// found by the heap in `heaps` that holds the first; outside every heap
/// only the first is known.
pub(super) fn note_unserved_fills(
    slot: usize,
    words: &[usize],
    heaps: &[HeapSpan],
    targets: &mut WriteTargets,
) {
    // A null handle names no descriptor a table can hold.
    match slot {
        CREATE_CONSTANT_BUFFER_VIEW if words[1] != 0 => {
            targets.read_view_created(words[1] as u64, false);
        }
        COPY_DESCRIPTORS_SIMPLE if words[1] != 0 => {
            let (count, first) = (u64::from(words[0] as u32), words[1] as u64);
            for at in copy_destinations(heaps, first, count) {
                targets.view_created(at, false);
            }
        }
        _ => {}
    }
}

/// The `count` descriptors a simple copy into `first` fills: those of the
/// newest heap in `heaps` that holds `first`, from it on and no further
/// than that heap's end; only `first` when no heap holds it.
fn copy_destinations(heaps: &[HeapSpan], first: u64, count: u64) -> Vec<u64> {
    let Some(heap) = heaps.iter().rev().find(|heap| {
        let increment = u64::from(heap.increment).max(1);
        first
            .checked_sub(heap.start)
            .is_some_and(|offset| offset / increment < u64::from(heap.count))
    }) else {
        // shortcut: with no heap the spacing is unknown, so only the first
        // destination is noted; upgrade if a run logs a copy into no heap.
        return vec![first];
    };
    let increment = u64::from(heap.increment).max(1);
    let index = (first - heap.start) / increment;
    let left = u64::from(heap.count) - index;
    (0..count.min(left))
        .map(|i| first + i * increment)
        .collect()
}

/// The most refused view creations kept, and so logged.
const REFUSED_VIEWS_MOST: usize = 256;

/// The view creations refused so far, one of each. A global, as the title's
/// calls carry no host state (coding rule 16).
static REFUSED_VIEWS: Mutex<BTreeSet<RefusedView>> = Mutex::new(BTreeSet::new());

/// A view creation the host refused, by its method, the check that refused
/// it and its form: what a run must name for the form to be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RefusedView {
    slot: usize,
    why: Refused,
    /// `None` for a description not readable.
    form: Option<Form>,
}

impl RefusedView {
    /// The unserved call of device method `slot` with `words`, in a run that
    /// [`replays`] or not, as [`view_at_address_refusal`]. `None` for a
    /// method other than 18, 19 and 70.
    pub(super) fn of(
        slot: usize,
        replays: bool,
        refuse_unchecked: bool,
        this: *const Object,
        words: Words,
    ) -> Option<RefusedView> {
        if !matches!(
            slot,
            CREATE_SHADER_RESOURCE_VIEW | CREATE_UNORDERED_ACCESS_VIEW | CREATE_VIEW_AT_ADDRESS
        ) {
            return None;
        }
        let form = description(slot, &words).and_then(|view| form_of(slot, &view));
        let why = if slot == CREATE_VIEW_AT_ADDRESS {
            view_at_address_refusal(replays, refuse_unchecked, this, words)
        } else if !replays {
            Refused::NoReplay
        } else {
            match described_over(slot, this, &words) {
                Err(Refused::Form) if form.is_some_and(|form| form.taken()) => Refused::Fields,
                Err(why) => why,
                Ok(_) => Refused::Descriptor,
            }
        };
        Some(RefusedView { slot, why, form })
    }

    /// Whether it is the first of its kind in `refused`, which then holds
    /// it, under [`REFUSED_VIEWS_MOST`].
    fn first_in(self, refused: &mut BTreeSet<RefusedView>) -> bool {
        refused.len() < REFUSED_VIEWS_MOST && refused.insert(self)
    }

    /// Whether it is the first of its kind in the run. A method's first calls
    /// are all logged, but a form can come later (run 334 had used those up
    /// before its scene; docs/shader-draw-form.md §12.4 step 118).
    pub(super) fn first(self) -> bool {
        self.first_in(&mut REFUSED_VIEWS.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl std::fmt::Display for RefusedView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.why)?;
        match self.form {
            Some(form) => write!(f, ", a view of {form}"),
            None => Ok(()),
        }
    }
}

/// Where an unserved view creation's arguments are, by argument word: its
/// resource object, its counter resource, each descriptor handle with its
/// role, and each description whose dwords the line holds, with its bytes
/// and name.
struct ViewShape {
    resource: Option<usize>,
    counter: Option<usize>,
    descriptors: &'static [(usize, &'static str)],
    descriptions: &'static [(usize, usize, &'static str)],
}

/// The bytes logged of a sampler's description, whose size is not known: past
/// the 64 a method's first calls log, where border colours seem to lie.
const SAMPLER_DESC_BYTES: usize = 96;

/// The argument layout of device method `slot` read as a view creation
/// (`trace::VIEW_CREATIONS`), as the PC's methods take them; the console's
/// slot 70 takes its descriptor third, and its slot 61 a sampler's
/// description and then its descriptor.
fn view_shape(slot: usize) -> Option<ViewShape> {
    const DESCRIPTOR_SECOND: &[(usize, &str)] = &[(1, "descriptor")];
    const DESCRIPTOR_THIRD: &[(usize, &str)] = &[(2, "descriptor")];
    let (resource, counter, descriptors) = match slot {
        // CreateConstantBufferView(desc, handle), and a sampler's the same.
        17 | 61 => (None, None, DESCRIPTOR_SECOND),
        // Shader resource, render target, depth: (resource, desc, handle).
        18 | 20 | 21 => (Some(0), None, DESCRIPTOR_THIRD),
        // CreateUnorderedAccessView(resource, counter, desc, handle).
        CREATE_UNORDERED_ACCESS_VIEW => (Some(0), Some(1), &[(3, "descriptor")][..]),
        // CopyDescriptorsSimple(count, destination, source, type).
        24 => (None, None, &[(1, "destination"), (2, "source")][..]),
        // The view at an address: (resource desc, view desc, handle).
        CREATE_VIEW_AT_ADDRESS => (None, None, DESCRIPTOR_THIRD),
        _ => return None,
    };
    // The descriptions of the slots whose forms a run must name.
    let descriptions: &[(usize, usize, &str)] = match slot {
        18 => &[(1, shader_view::VIEW_DESC_BYTES, "description")],
        CREATE_UNORDERED_ACCESS_VIEW => &[(2, UNORDERED_DESC_BYTES, "description")],
        61 => &[(0, SAMPLER_DESC_BYTES, "description")],
        CREATE_VIEW_AT_ADDRESS => &[
            (0, RESOURCE_DESC_BYTES, "resource description"),
            (1, VIEW_DESC_BYTES, "view description"),
        ],
        _ => &[],
    };
    Some(ViewShape {
        resource,
        counter,
        descriptors,
        descriptions,
    })
}

/// The evidence line on an unserved call of device method `slot` read as a
/// view creation, from its argument `words` (compute replay plan E): each
/// resource object with its title address and bytes when `resource` knows
/// it, and each descriptor handle with its heap and index when `heap`
/// knows it, the dwords of slot 18's, 19's, 61's and 70's descriptions when
/// `read` reads them, and what `refused` the call when known. `None` for a
/// method not read as one.
pub(super) fn unserved_view_line(
    slot: usize,
    words: &[usize],
    resource: impl Fn(u64) -> Option<(u64, u64)>,
    heap: impl Fn(u64) -> Option<(u64, u64)>,
    read: impl Fn(u64, u64) -> Option<Vec<u8>>,
    refused: Option<&dyn std::fmt::Display>,
) -> Option<String> {
    let shape = view_shape(slot)?;
    let object = |role: &str, at: usize| {
        let id = words[at] as u64;
        match (id, resource(id)) {
            (0, _) => format!("{role} none"),
            (_, Some((address, bytes))) => {
                format!("{role} {id:#x} at title address {address:#x} ({bytes:#x} bytes)")
            }
            (_, None) => format!("{role} {id:#x}, not a resource made here"),
        }
    };
    let mut said: Vec<_> = [("resource", shape.resource), ("counter", shape.counter)]
        .into_iter()
        .filter_map(|(role, at)| Some(object(role, at?)))
        .collect();
    said.extend(shape.descriptors.iter().map(|&(at, role)| {
        let handle = words[at] as u64;
        match heap(handle) {
            Some((start, index)) => {
                format!("{role} {handle:#x} = heap {start:#x} index {index:#x}")
            }
            None => format!("{role} {handle:#x}, in no heap made here"),
        }
    }));
    said.extend(shape.descriptions.iter().map(|&(at, bytes, name)| {
        let pointer = words[at] as u64;
        match read(pointer, bytes as u64) {
            Some(bytes) => {
                let dwords: Vec<u32> = bytes
                    .chunks_exact(4)
                    .map(|d| u32::from_le_bytes([d[0], d[1], d[2], d[3]]))
                    .collect();
                format!("{name} {dwords:08x?}")
            }
            None => format!("{name} {pointer:#x}, not readable"),
        }
    }));
    if let Some(refused) = refused {
        said.push(format!("refused: {refused}"));
    }
    Some(format!(
        "view creation by method {slot} not served: {}",
        said.join(", ")
    ))
}

/// The live resource whose object is at `address`, or `None`, without
/// reading `address`, when it names none.
pub(super) fn host_resource(address: u64) -> Option<Arc<Resource>> {
    super::live_resource(address)
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::tests::Method;
    use super::super::tests::{run, Replays};
    use super::super::{DEVICE, E_NOTIMPL, QUEUE_KIND, VTABLES};
    use super::*;
    use anaconda_memory::list::shader_view::fixture::{
        shaped_desc, shaped_unordered_desc, shaped_view_desc, texture_view_desc,
        texture_view_desc_at, DIMENSION, MIP_LEVELS,
    };
    use anaconda_memory::list::shader_view::{Shape, R8G8B8A8_UNORM};
    use anaconda_memory::list::target::fixture::{
        depth_desc, render_target_desc, texture_desc, with_dimension, COLOR_FORMAT, DEPTH_FORMAT,
    };
    use anaconda_memory::list::target::fixture::{with, SIDE};
    use anaconda_memory::list::target::{DSV_TEXTURE2D, DSV_TEXTURE2DARRAY, RTV_TEXTURE2D};
    use anaconda_memory::list::view::fixture::{resource_desc, view_desc, FORMAT_CODE};

    #[test]
    fn a_handle_is_named_by_its_heap_and_index() {
        let heaps = [
            HeapSpan {
                start: 0x1000,
                count: 4,
                increment: 32,
            },
            HeapSpan {
                start: 0x8000,
                count: 2,
                increment: 16,
            },
        ];
        assert_eq!(slot_in(&heaps, 0x1000), Some((0x1000, 0)));
        assert_eq!(
            slot_in(&heaps, 0x1000 + 3 * 32 + 31),
            Some((0x1000, 3)),
            "last byte"
        );
        assert_eq!(slot_in(&heaps, 0x1000 + 4 * 32), None, "just past the heap");
        assert_eq!(slot_in(&heaps, 0xfff), None, "just before");
        assert_eq!(slot_in(&heaps, 0x8010), Some((0x8000, 1)), "a sampler heap");
        assert_eq!(slot_in(&[], 0x1000), None);
    }

    #[test]
    fn every_view_creation_logged_has_a_shape() {
        for slot in super::super::trace::VIEW_CREATIONS {
            assert!(view_shape(slot).is_some(), "slot {slot}");
        }
        assert!(view_shape(22).is_none());
    }

    #[test]
    fn an_unserved_view_creation_names_its_resources_and_descriptors() {
        let resource = |id| (id == 0x50).then_some((0xd659c4000, 0x8000));
        let heap = |handle| {
            slot_in(
                &[HeapSpan {
                    start: 0x1000,
                    count: 0x100,
                    increment: 32,
                }],
                handle,
            )
        };
        let description: Vec<u8> = (1..=10u32).flat_map(u32::to_le_bytes).collect();
        let read = |at, len| (at == 0x777 && len == 0x28).then(|| description.clone());
        let line =
            |slot, words: &[usize]| unserved_view_line(slot, words, resource, heap, read, None);
        assert_eq!(
            line(19, &[0x50, 0, 0x777, 0x1000 + 0x98 * 32]).unwrap(),
            "view creation by method 19 not served: resource 0x50 at title address \
             0xd659c4000 (0x8000 bytes), counter none, descriptor 0x2300 = heap 0x1000 index 0x98, \
             description [00000001, 00000002, 00000003, 00000004, 00000005, 00000006, 00000007, \
             00000008, 00000009, 0000000a]"
        );
        assert!(line(19, &[0x50, 0, 0x778, 0x1000])
            .unwrap()
            .ends_with(", description 0x778, not readable"));
        assert_eq!(
            line(18, &[0x60, 0x777, 0x9000]).unwrap(),
            "view creation by method 18 not served: resource 0x60, not a resource made here, \
             descriptor 0x9000, in no heap made here, description [00000001, 00000002, \
             00000003, 00000004, 00000005, 00000006, 00000007, 00000008, 00000009, 0000000a]"
        );
        assert_eq!(
            line(24, &[1, 0x1020, 0x1040, 0]).unwrap(),
            "view creation by method 24 not served: destination 0x1020 = heap 0x1000 index 0x1, \
             source 0x1040 = heap 0x1000 index 0x2"
        );
        assert_eq!(
            line(CREATE_VIEW_AT_ADDRESS, &[0x777, 0x778, 0x1000]).unwrap(),
            "view creation by method 70 not served: descriptor 0x1000 = heap 0x1000 index 0x0, \
             resource description 0x777, not readable, view description 0x778, not readable"
        );
        let both = |at, len| Some(vec![at as u8; len as usize]);
        let refused = Refused::Form;
        let named = unserved_view_line(
            CREATE_VIEW_AT_ADDRESS,
            &[0x33, 0x44, 0x1000],
            resource,
            heap,
            both,
            Some(&refused),
        )
        .unwrap();
        let resource_dwords = vec!["33333333"; RESOURCE_DESC_BYTES / 4].join(", ");
        let view_dwords = vec!["44444444"; VIEW_DESC_BYTES / 4].join(", ");
        assert_eq!(
            named,
            format!(
                "view creation by method 70 not served: descriptor 0x1000 = heap 0x1000 index \
                 0x0, resource description [{resource_dwords}], view description \
                 [{view_dwords}], refused: form not taken"
            )
        );
        assert_eq!(
            line(17, &[0x777, 0x1000]).unwrap(),
            "view creation by method 17 not served: descriptor 0x1000 = heap 0x1000 index 0x0"
        );
        let description = vec!["77777777"; 24].join(", ");
        let sampler = unserved_view_line(61, &[0x77, 0x1040], resource, heap, both, None);
        assert_eq!(
            sampler.unwrap(),
            format!(
                "view creation by method 61 not served: descriptor 0x1040 = heap 0x1000 index \
                 0x2, description [{description}]"
            )
        );
        assert_eq!(line(22, &[0; 8]), None, "not read as a view creation");
    }

    /// The call as the vtable entry makes it, in `run`, with the switch
    /// off.
    fn call(run: &RunContext, this: *const Object, words: Words) -> u32 {
        call_refusing(run, || false, this, words)
    }

    /// [`call`], unchecked bytes refused when `refuse_unchecked` says so.
    fn call_refusing(
        run: &RunContext,
        refuse_unchecked: fn() -> bool,
        this: *const Object,
        words: Words,
    ) -> u32 {
        let made = counted_in(run, || {
            read_noted(made(run, refuse_unchecked, this, words), words[2])
        })
        .map(|v| at_address_line(&v, words[2]));
        serve(CREATE_VIEW_AT_ADDRESS, made, this, words)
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
        super::super::tests::calls(DEVICE_KIND, CREATE_VIEW_AT_ADDRESS)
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
                writable: false,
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
        // The zeros left are not a null buffer: the creation was not served.
        assert!(slot_unserved(d));
        // The same call with nothing wrong is served.
        assert_eq!(call(&on, device(), w([r, v, d])), S_OK);
        assert_ne!(descriptor, [0; DESCRIPTOR_BYTES]);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
        assert!(!slot_unserved(d), "served since");
    }

    #[test]
    fn each_refused_call_names_the_check_it_failed() {
        let (on, _) = run(Some(Replays(true)));
        let (off, _) = run(Some(Replays(false)));
        let (no_gpu, _) = run(None);
        let buffer = [0u32; 6];
        let bytes = address(&buffer) as u64;
        let (resource, view) = (resource_desc(24), view_desc(6, 0, bytes));
        let descriptor = [0u8; DESCRIPTOR_BYTES];
        let (r, v, d) = (at(&resource), at(&view), at(&descriptor));
        let other_form = view_desc(5, 0, bytes);
        // Under the first page: not readable title memory off Windows.
        let low = view_desc(6, 0, 0x100);
        let wide = resource_desc(VIEW_BYTES_MAX + 4);
        let past_cap = view_desc((VIEW_BYTES_MAX / 4) as u32 + 1, 0, bytes);
        let queue = Object::new(&VTABLES[QUEUE_KIND]);
        let cases: [(&RunContext, *const Object, [usize; 3], Refused); 11] = [
            (&off, device(), [r, v, d], Refused::NoReplay),
            (&no_gpu, device(), [r, v, d], Refused::NoReplay),
            (&on, &queue, [r, v, d], Refused::NotDevice),
            (&on, device(), [0, v, d], Refused::ResourceDescription),
            (&on, device(), [r, 0, d], Refused::ViewDescription),
            (&on, device(), [r, at(&other_form), d], Refused::Form),
            (
                &on,
                device(),
                [at(&wide), at(&past_cap), d],
                Refused::PastCap,
            ),
            (&on, device(), [r, at(&low), d], Refused::NotReadable),
            // Every check passes now: only the write is left.
            (&on, device(), [r, v, d], Refused::Descriptor),
            // With the switch off, unchecked bytes refuse nothing.
            (&on, device(), [r, at(&low), d], Refused::Descriptor),
            (
                &on,
                device(),
                [at(&wide), at(&past_cap), d],
                Refused::Descriptor,
            ),
        ];
        for (n, (run, this, words, refused)) in cases.into_iter().enumerate() {
            let refuse_unchecked = n < 9;
            let got = view_at_address_refusal(replays(run), refuse_unchecked, this, w(words));
            assert_eq!(got, refused, "case {n}");
        }
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES], "nothing written");
    }

    /// Whether a table at descriptor `d` reads its first slot as last
    /// named by a view creation the host did not serve.
    fn slot_unserved(d: usize) -> bool {
        let targets = super::super::write_targets();
        let zeros = [0; DESCRIPTOR_BYTES];
        TableRead::of(0, d as u64, Some(&zeros), &targets, false).slot_unserved(0)
    }

    #[cfg(windows)]
    #[test]
    fn a_view_of_unmapped_bytes_is_served_and_counted() {
        let (run, hatches) = run(Some(Replays(true)));
        let unmapped = super::super::tests::reserved_page() as u64;
        let (resource, view) = (resource_desc(24), view_desc(6, 0, unmapped));
        let mut descriptor = [0u8; DESCRIPTOR_BYTES];
        let d = descriptor.as_mut_ptr() as usize;
        let words = w([at(&resource), at(&view), d]);
        assert_eq!(call_refusing(&run, || true, device(), words), E_NOTIMPL);
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES], "the old path");
        assert_eq!(call(&run, device(), words), S_OK);
        let made = BufferView::from_descriptor(&descriptor).unwrap();
        assert_eq!(made.address, unmapped);
        assert_eq!(hatches.get(Hatch::ViewOverUncheckedBytes), 1);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
        // One whose descriptor cannot be written is still not served.
        let buffer = [0u32; 6];
        let view = view_desc(6, 0, address(&buffer) as u64);
        let words = w([at(&resource), at(&view), unmapped as usize]);
        assert_eq!(call(&run, device(), words), E_NOTIMPL);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
        // Nor is one over unchecked bytes, and it is not counted as made.
        let view = view_desc(6, 0, unmapped);
        let words = w([at(&resource), at(&view), unmapped as usize]);
        assert_eq!(call(&run, device(), words), E_NOTIMPL);
        assert_eq!(hatches.get(Hatch::ViewOverUncheckedBytes), 1);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
    }

    #[test]
    fn a_view_past_the_cap_or_over_unreadable_bytes_is_served_and_counted() {
        let (run, hatches) = run(Some(Replays(true)));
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
        assert_eq!(hatches.get(Hatch::ViewOverUncheckedBytes), 0, "checked");
        let (resource, view) = (
            resource_desc(VIEW_BYTES_MAX + 4),
            view_desc(elements + 1, 0, bytes),
        );
        let words = w([at(&resource), at(&view), d]);
        assert_eq!(call_refusing(&run, || true, device(), words), E_NOTIMPL);
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES], "the old path");
        assert!(slot_unserved(d));
        assert_eq!(call(&run, device(), words), S_OK, "past the cap");
        let made = BufferView::from_descriptor(&descriptor).unwrap();
        assert_eq!(made.bytes(), VIEW_BYTES_MAX + 4);
        assert_eq!(hatches.get(Hatch::ViewOverUncheckedBytes), 1);
        assert!(!slot_unserved(d), "served");
        // Bytes not readable title memory: under the first page here.
        descriptor.fill(0);
        let (resource, view) = (resource_desc(24), view_desc(6, 0, 0x100));
        let words = w([at(&resource), at(&view), d]);
        assert_eq!(call_refusing(&run, || true, device(), words), E_NOTIMPL);
        assert_eq!(call(&run, device(), words), S_OK, "not readable");
        assert_eq!(
            BufferView::from_descriptor(&descriptor).unwrap().address,
            0x100
        );
        assert_eq!(hatches.get(Hatch::ViewOverUncheckedBytes), 2);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 3);
    }

    #[test]
    fn a_view_over_unchecked_bytes_is_logged_with_why() {
        let made = BufferView {
            address: 0x2000,
            elements: 6,
            stride: 0,
            format_code: FORMAT_CODE,
            writable: false,
        };
        assert_eq!(
            unchecked_line(0x1000, &made, Refused::NotReadable),
            "buffer view 0x1000 made over bytes not checked readable: 0x2000+0x18, \
             bytes not readable"
        );
    }

    #[test]
    fn refusing_early_views_is_an_old_path_off_by_default_with_a_deletion_step() {
        use anaconda_switch::{Kind, Switches, REGISTRY};
        assert!(!Switches::defaults().flag(EARLY_VIEWS_REFUSED_SWITCH));
        let switch = REGISTRY
            .iter()
            .find(|s| s.name == EARLY_VIEWS_REFUSED_SWITCH);
        assert!(matches!(
            switch.map(|s| s.kind),
            Some(Kind::Compare { delete_in_step: 5 })
        ));
    }

    /// A slot 20 or 21 call as the vtable entry makes it, in `run`.
    fn call_target(run: &RunContext, kind: TargetKind, this: *const Object, words: Words) -> u32 {
        let made =
            counted_in(run, || target_made(kind, this, words)).map(|v| target_line(&v, words[2]));
        serve(target_slot(kind), made, this, words)
    }

    /// A resource as the creator makes it, described by `desc`, by its
    /// address; alive for the process.
    pub(in super::super) fn resource(desc: Vec<u8>) -> usize {
        resource_at(desc, 0)
    }

    /// As [`resource`], over title memory at `at`.
    fn resource_at(desc: Vec<u8>, at: u64) -> usize {
        resource_over(desc, at, true)
    }

    /// As [`resource`], at `at`, over title memory when `title`.
    pub(in super::super) fn resource_over(desc: Vec<u8>, at: u64, title: bool) -> usize {
        // The memory at `at` is the test's own, so the record owns none.
        let made = Resource::register(Resource::new(at, desc.try_into().unwrap(), title, None));
        made as usize
    }

    #[test]
    fn a_taken_target_view_writes_its_record_and_is_counted() {
        let (run, hatches) = run(Some(Replays(true)));
        let color = resource(texture_desc(COLOR_FORMAT, 1, 1));
        let view = render_target_desc(COLOR_FORMAT, 0);
        let mut descriptor = [0u8; DESCRIPTOR_BYTES];
        let d = descriptor.as_mut_ptr() as usize;
        let kind = TargetKind::RenderTarget;
        assert_eq!(
            call_target(&run, kind, device(), w([color, at(&view), d])),
            S_OK
        );
        let made = TargetView::from_descriptor(&descriptor).unwrap();
        assert_eq!(
            (made.kind, made.resource, made.format, made.dimension),
            (kind, color as u64, COLOR_FORMAT, RTV_TEXTURE2D)
        );
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
        // A depth view of a texture array, and of a 2D texture.
        let depth = resource(texture_desc(DEPTH_FORMAT, 2, 1));
        let view = depth_desc(DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, 0, 2);
        let kind = TargetKind::Depth;
        assert_eq!(
            call_target(&run, kind, device(), w([depth, at(&view), d])),
            S_OK
        );
        let made = TargetView::from_descriptor(&descriptor).unwrap();
        assert_eq!((made.kind, made.slices), (kind, 2));
        let plain = resource(texture_desc(DEPTH_FORMAT, 1, 1));
        let view = depth_desc(DEPTH_FORMAT, DSV_TEXTURE2D, 0, 0, 0);
        assert_eq!(
            call_target(&run, kind, device(), w([plain, at(&view), d])),
            S_OK
        );
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 3);
    }

    #[test]
    fn a_target_view_that_fails_a_check_leaves_the_descriptor_alone() {
        let (on, hatches) = run(Some(Replays(true)));
        let (off, off_hatches) = run(Some(Replays(false)));
        let (no_gpu, no_gpu_hatches) = run(None);
        let color = resource(texture_desc(COLOR_FORMAT, 1, 1));
        let view = render_target_desc(COLOR_FORMAT, 0);
        let mut descriptor = [0u8; DESCRIPTOR_BYTES];
        let (r, v, d) = (color, at(&view), descriptor.as_mut_ptr() as usize);
        // Not a resource object: a plain word, and the device.
        let word = [0u64; 8];
        let other_format = render_target_desc(COLOR_FORMAT + 1, 0);
        let multisampled = with_dimension(view.clone(), 6);
        let depth_form = depth_desc(COLOR_FORMAT, DSV_TEXTURE2D, 0, 0, 0);
        let queue = Object::new(&VTABLES[QUEUE_KIND]);
        let kind = TargetKind::RenderTarget;
        let before = target_calls(kind);
        let refused: [(&RunContext, *const Object, [usize; 3]); 12] = [
            (&off, device(), [r, v, d]),
            (&no_gpu, device(), [r, v, d]),
            (&on, &queue, [r, v, d]),
            (&on, device(), [0, v, d]),
            (&on, device(), [address(&word), v, d]),
            // Readable, but not aligned for a resource.
            (&on, device(), [r + 1, v, d]),
            (&on, device(), [device() as usize, v, d]),
            (&on, device(), [r, 0, d]),
            (&on, device(), [r, v, 0]),
            (&on, device(), [r, at(&other_format), d]),
            (&on, device(), [r, at(&multisampled), d]),
            (&on, device(), [r, at(&depth_form), d]),
        ];
        for (n, (run, this, words)) in refused.into_iter().enumerate() {
            assert_eq!(
                call_target(run, kind, this, w(words)),
                E_NOTIMPL,
                "case {n}"
            );
        }
        assert!(target_calls(kind) >= before + 12, "each is counted");
        // A render target description is no depth view's.
        let depth = TargetKind::Depth;
        assert_eq!(call_target(&on, depth, device(), w([r, v, d])), E_NOTIMPL);
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES]);
        for tally in [&hatches, &off_hatches, &no_gpu_hatches] {
            assert_eq!(tally.get(Hatch::GraphicsNotServed), 0, "no view made");
        }
        // The same call with nothing wrong is served.
        assert_eq!(call_target(&on, kind, device(), w([r, v, d])), S_OK);
        assert_ne!(descriptor, [0; DESCRIPTOR_BYTES]);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
    }

    fn target_calls(kind: TargetKind) -> u32 {
        super::super::tests::calls(DEVICE_KIND, target_slot(kind))
    }

    #[cfg(windows)]
    #[test]
    fn a_target_view_into_an_unmapped_descriptor_is_not_served() {
        let (run, hatches) = run(Some(Replays(true)));
        let unmapped = super::super::tests::reserved_page();
        let color = resource(texture_desc(COLOR_FORMAT, 1, 1));
        let view = render_target_desc(COLOR_FORMAT, 0);
        let words = w([color, at(&view), unmapped]);
        let kind = TargetKind::RenderTarget;
        assert_eq!(call_target(&run, kind, device(), words), E_NOTIMPL);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 0);
    }

    #[test]
    fn the_target_view_slots_serve_nothing_while_no_run_is_current() {
        let color = resource(texture_desc(COLOR_FORMAT, 1, 1));
        let view = render_target_desc(COLOR_FORMAT, 0);
        let descriptor = [0u8; DESCRIPTOR_BYTES];
        let [a, b, c, ..] = w([color, at(&view), address(&descriptor)]);
        for (slot, f) in [
            (
                CREATE_RENDER_TARGET_VIEW,
                create_render_target_view as Method,
            ),
            (
                CREATE_DEPTH_STENCIL_VIEW,
                create_depth_stencil_view as Method,
            ),
        ] {
            assert_eq!(f(device(), a, b, c, 0, 0, 0, 0, 0), E_NOTIMPL);
            assert_eq!(VTABLES[DEVICE_KIND].0[slot], f as *const ());
        }
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES]);
    }

    /// A slot 18 call as the vtable entry makes it, in `run`.
    fn call_shader_view(run: &RunContext, this: *const Object, words: Words) -> u32 {
        let made = counted_in(run, || {
            let made = made_over(run, CREATE_SHADER_RESOURCE_VIEW, this, words);
            read_noted(made, words[2])
        })
        .map(|v| shader_view_line(&v, words[2]));
        serve(CREATE_SHADER_RESOURCE_VIEW, made, this, words)
    }

    /// Where the test render target's memory is: 256-aligned, as a T#'s
    /// base must be. Nothing reads it.
    const TARGET_AT: u64 = 0xd_5f06_0000;

    /// A descriptor slot as the title's free list leaves it: a link to the
    /// next slot, then zeros.
    fn free_slot() -> [u8; DESCRIPTOR_BYTES] {
        let mut slot = [0; DESCRIPTOR_BYTES];
        slot[0] = 0x63;
        slot
    }

    #[test]
    fn a_shader_view_writes_a_t_sharp_into_the_descriptor_and_is_counted() {
        let (run, hatches) = run(Some(Replays(true)));
        let color = resource_at(texture_desc(R8G8B8A8_UNORM, 1, 1), TARGET_AT);
        let view = texture_view_desc(R8G8B8A8_UNORM);
        let mut descriptor = free_slot();
        let d = descriptor.as_mut_ptr() as usize;
        let words = w([color, at(&view), d]);
        assert_eq!(call_shader_view(&run, device(), words), S_OK);
        // The T# the pure logic makes (its own tests decode it); its first
        // word is the base address shifted right by 8.
        let desc = texture_desc(R8G8B8A8_UNORM, 1, 1);
        let want = TextureView::checked(color as u64, TARGET_AT, &view, &desc).unwrap();
        assert_eq!(descriptor, want.descriptor());
        assert_eq!(descriptor[..4], ((TARGET_AT >> 8) as u32).to_le_bytes());
        assert_eq!((want.texture.width, want.texture.height), (SIDE, SIDE));
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
    }

    #[test]
    fn a_shader_view_that_fails_a_check_leaves_the_descriptor_alone() {
        let (on, hatches) = run(Some(Replays(true)));
        let (off, off_hatches) = run(Some(Replays(false)));
        let (no_gpu, no_gpu_hatches) = run(None);
        let desc = texture_desc(R8G8B8A8_UNORM, 1, 1);
        let color = resource_at(desc.clone(), TARGET_AT);
        let view = texture_view_desc(R8G8B8A8_UNORM);
        let mut descriptor = free_slot();
        let (r, v, d) = (color, at(&view), descriptor.as_mut_ptr() as usize);
        let word = [0u64; 8];
        let no_address = resource_at(desc.clone(), 0);
        let host_memory = resource_over(desc, TARGET_AT, false);
        // A 2D view of a 3D texture.
        let deep = shaped_desc(R8G8B8A8_UNORM, Shape::Volume, 2, 1);
        let deep = resource_at(deep, TARGET_AT);
        // R10G10B10A2_UNORM, not in the table.
        let unknown = resource_at(texture_desc(0x18, 1, 1), TARGET_AT);
        let other_dimension = with(view.clone(), DIMENSION, 1);
        let lines = with(view.clone(), DIMENSION, 3);
        let all_levels = with(view.clone(), MIP_LEVELS, u32::MAX);
        let unknown_view = texture_view_desc(0x18);
        // R8G8B8A8_TYPELESS: a resource format in the table, never a view
        // format.
        let typeless_view = texture_view_desc(R8G8B8A8_UNORM - 1);
        let queue = Object::new(&VTABLES[QUEUE_KIND]);
        let before = super::super::tests::calls(DEVICE_KIND, CREATE_SHADER_RESOURCE_VIEW);
        let refused: [(&RunContext, *const Object, [usize; 3]); 18] = [
            // Lists not recorded: today's path.
            (&off, device(), [r, v, d]),
            (&no_gpu, device(), [r, v, d]),
            (&on, &queue, [r, v, d]),
            // No resource, and no T# of a 1D array or of no description.
            (&on, device(), [0, at(&lines), d]),
            (&on, device(), [0, 0, d]),
            (&on, device(), [address(&word), v, d]),
            (&on, device(), [r + 1, v, d]),
            (&on, device(), [no_address, v, d]),
            (&on, device(), [host_memory, v, d]),
            (&on, device(), [r, 0, d]),
            (&on, device(), [r, v, 0]),
            (&on, device(), [r, at(&other_dimension), d]),
            (&on, device(), [r, at(&all_levels), d]),
            (&on, device(), [deep, v, d]),
            (&on, device(), [unknown, at(&unknown_view), d]),
            // A view format the resource's does not match.
            (&on, device(), [unknown, v, d]),
            (&on, device(), [r, at(&unknown_view), d]),
            (&on, device(), [r, at(&typeless_view), d]),
        ];
        for (n, (run, this, words)) in refused.into_iter().enumerate() {
            assert_eq!(call_shader_view(run, this, w(words)), E_NOTIMPL, "case {n}");
        }
        let after = super::super::tests::calls(DEVICE_KIND, CREATE_SHADER_RESOURCE_VIEW);
        assert!(after >= before + 18, "each is counted");
        assert_eq!(descriptor, free_slot());
        for tally in [&hatches, &off_hatches, &no_gpu_hatches] {
            assert_eq!(tally.get(Hatch::GraphicsNotServed), 0, "no view made");
        }
        assert!(slot_unserved(d), "noted unserved");
        // The same call with nothing wrong is served.
        assert_eq!(call_shader_view(&on, device(), w([r, v, d])), S_OK);
        assert_ne!(descriptor, free_slot());
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
        assert!(!slot_unserved(d), "served since");
    }

    #[test]
    fn a_shader_view_of_a_host_buffer_writes_a_read_only_record() {
        let gpu = Arc::new(Views::default());
        let run = RunContext::new(0, Arc::default(), Some(gpu.clone()));
        let resource = resource_desc(0x8000);
        let buffer = resource_at(resource, BUFFER_AT);
        // A typed view of 8-bit elements, a structured and a raw one.
        for (format, stride, flags) in [(62, 0, 0), (0, 32, 0), (R32_TYPELESS, 0, UNORDERED_RAW)] {
            let view = shader_resource_desc(format, 2, 0x100, stride, flags);
            let mut descriptor = free_slot();
            let d = descriptor.as_mut_ptr() as usize;
            let before = run.hatches.get(Hatch::GraphicsNotServed);
            let words = w([buffer, at(&view), d]);
            assert_eq!(call_shader_view(&run, device(), words), S_OK, "{format}");
            let want = BufferView::shader_resource(BUFFER_AT, 0x8000, &view).unwrap();
            assert_eq!(descriptor, want.descriptor());
            assert_eq!(BufferView::from_descriptor(&descriptor), Some(want));
            assert!(!slot_unserved(d), "served");
            assert_eq!(run.hatches.get(Hatch::GraphicsNotServed), before + 1);
            // Known to write nothing, as no record there is writable.
            let targets = super::super::write_targets();
            let read = TableRead::of(0, d as u64, Some(&descriptor), &targets, false);
            assert_eq!(read.writes_through(SLOT_0), Some(Vec::new()));
            assert_eq!(read.writable_views().count(), 0);
        }
        // A buffer has no texture for the GPU to make.
        assert_eq!(*gpu.0.lock().unwrap(), []);
    }

    #[test]
    fn a_buffer_s_shader_view_that_fails_a_check_leaves_the_descriptor_alone() {
        let (on, hatches) = run(Some(Replays(true)));
        let (off, _) = run(Some(Replays(false)));
        let buffer = resource_at(resource_desc(0x8000), BUFFER_AT);
        let host_memory = resource_over(resource_desc(0x8000), BUFFER_AT, false);
        let texture = resource_at(texture_desc(R8G8B8A8_UNORM, 1, 1), BUFFER_AT);
        let view = shader_resource_desc(62, 0, 0x8000, 0, 0);
        let past = shader_resource_desc(62, 1, 0x8000, 0, 0);
        let packed = shader_resource_desc(24, 0, 4, 0, 0);
        let swapped = mapped_otherwise(32);
        let mut descriptor = free_slot();
        let (r, v, d) = (buffer, at(&view), descriptor.as_mut_ptr() as usize);
        let refused: [(&RunContext, [usize; 3]); 8] = [
            (&off, [r, v, d]),
            // One of no resource with its channels not mapped as they are,
            // one over host memory, and one of a texture.
            (&on, [0, at(&swapped), d]),
            (&on, [host_memory, v, d]),
            (&on, [texture, v, d]),
            // No description, one past the buffer, a format not taken, and
            // no descriptor.
            (&on, [r, 0, d]),
            (&on, [r, at(&past), d]),
            (&on, [r, at(&packed), d]),
            (&on, [r, v, 0]),
        ];
        for (n, (run, words)) in refused.into_iter().enumerate() {
            let answer = call_shader_view(run, device(), w(words));
            assert_eq!(answer, E_NOTIMPL, "case {n}");
        }
        assert_eq!(descriptor, free_slot());
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 0, "no view made");
        assert!(slot_unserved(d), "noted unserved");
        assert_eq!(call_shader_view(&on, device(), w([r, v, d])), S_OK);
        assert_ne!(descriptor, free_slot());
        assert!(!slot_unserved(d), "served since");
    }

    #[test]
    fn a_made_buffer_view_is_logged_by_what_it_reads() {
        let desc = shader_resource_desc(62, 2, 0x100, 0, 0);
        let view = BufferView::shader_resource(BUFFER_AT, 0x8000, &desc).unwrap();
        assert_eq!(
            shader_view_line(&Made::Buffer(view), 0x1000),
            "shader resource view 0x1000 -> buffer 0xd60000002, 0x100 bytes, stride 1, format 62"
        );
        let desc = unordered_desc(0, 2, 0x100, 32, 0);
        let view = BufferView::unordered(BUFFER_AT, 0x8000, &desc).unwrap();
        assert_eq!(
            unordered_line(&Made::Buffer(view), 0x1000),
            "unordered access view 0x1000 -> buffer 0xd60000040, 0x2000 bytes, stride 32, \
             format 0"
        );
    }

    /// A structured view of a buffer whose channels are not mapped as they
    /// are, so that it is refused of no resource too.
    fn mapped_otherwise(stride: u32) -> Vec<u8> {
        const MAPPING: usize = 8;
        with(shader_resource_desc(0, 0, 4, stride, 0), MAPPING, 0x1689)
    }

    /// The slots [`RefusedView`] is of, by their short names here.
    const READ: usize = CREATE_SHADER_RESOURCE_VIEW;
    const WRITTEN: usize = CREATE_UNORDERED_ACCESS_VIEW;

    /// The unserved call of `slot` on the device in a run that replays lists.
    fn refused_view(slot: usize, words: [usize; 4]) -> RefusedView {
        let [a, b, c, d] = words;
        let words = [a, b, c, d, 7, 7, 7, 7];
        RefusedView::of(slot, true, false, device(), words).unwrap()
    }

    #[test]
    fn a_refused_view_is_named_by_the_check_it_failed_and_its_form() {
        let buffer = resource_at(resource_desc(0x8000), BUFFER_AT);
        let host_memory = resource_over(resource_desc(0x8000), BUFFER_AT, false);
        let texture = resource_at(texture_desc(R8G8B8A8_UNORM, 1, 1), TARGET_AT);
        let descriptor = free_slot();
        let d = at(&descriptor);
        // Views of taken forms: 8-bit typed elements, the last of them past
        // the buffer, and records, no counter but a place for one.
        let taken = shader_resource_desc(62, 0, 0x8000, 0, 0);
        let past = shader_resource_desc(62, 1, 0x8000, 0, 0);
        let packed = shader_resource_desc(24, 0, 4, 0, 0);
        let records = unordered_desc(0, 0, 0x400, 32, 0);
        let counted = with(records.clone(), 0x18, 16);
        let image_of_none = with(records.clone(), DIMENSION, 3);
        let image = texture_view_desc(R8G8B8A8_UNORM);
        let all_levels = with(image.clone(), MIP_LEVELS, u32::MAX);
        let lines = with(image, DIMENSION, 3);
        // A raw view at an address that does not fill its buffer.
        let (six, five) = (resource_desc(24), view_desc(5, 0, BUFFER_AT));
        let typed = "a view of dimension 1, format 62, typed";
        let structured = "a view of dimension 1, format 0, structured of 32 bytes";
        let fields = "form taken, but not its other fields or its resource";
        let cases = [
            (
                READ,
                [0, at(&lines), d, 0],
                "no resource",
                "a view of dimension 3, format 28",
            ),
            // Of no resource, whatever its format, but into no descriptor.
            (
                READ,
                [0, at(&packed), 0, 0],
                "descriptor not writable (all other checks pass now)",
                "a view of dimension 1, format 24, typed",
            ),
            (
                READ,
                [host_memory, at(&taken), d, 0],
                "not a resource over title memory",
                typed,
            ),
            (READ, [buffer, at(&past), d, 0], fields, typed),
            (
                READ,
                [buffer, at(&taken), 0, 0],
                "descriptor not writable (all other checks pass now)",
                typed,
            ),
            (
                READ,
                [buffer, at(&packed), d, 0],
                "form not taken",
                "a view of dimension 1, format 24, typed",
            ),
            (
                READ,
                [texture, at(&all_levels), d, 0],
                fields,
                "a view of dimension 4, format 28",
            ),
            (
                READ,
                [texture, at(&lines), d, 0],
                "form not taken",
                "a view of dimension 3, format 28",
            ),
            (
                WRITTEN,
                [buffer, buffer, at(&records), d],
                "a counter resource",
                structured,
            ),
            (WRITTEN, [buffer, 0, at(&counted), d], fields, structured),
            (
                WRITTEN,
                [0, 0, at(&image_of_none), d],
                "no resource",
                "a view of dimension 3, format 0",
            ),
            (
                CREATE_VIEW_AT_ADDRESS,
                [at(&six), at(&five), d, 0],
                "form not taken",
                "a view of dimension 1, format 39, raw",
            ),
        ];
        // Each is the first of its kind, and not again: one form refused by
        // another check, or of another method, is another.
        let mut kept = BTreeSet::new();
        for (slot, words, why, form) in cases {
            let refused = refused_view(slot, words);
            assert_eq!(refused.to_string(), format!("{why}, {form}"));
            assert!(refused.first_in(&mut kept), "{refused}");
            assert!(!refused.first_in(&mut kept), "{refused} again");
        }
        // Other elements are no other form.
        let further = shader_resource_desc(62, 9, 0x8000, 0, 0);
        let refused = refused_view(READ, [buffer, at(&further), d, 0]);
        assert!(!refused.first_in(&mut kept));
        // No description to read, and the checks before it.
        let unread = refused_view(READ, [buffer, 0, d, 0]);
        assert_eq!(unread.to_string(), "view description not readable");
        let words = w([buffer, at(&taken), d]);
        let queue = Object::new(&VTABLES[QUEUE_KIND]);
        for (replays, this, why) in [
            (false, device(), Refused::NoReplay),
            (true, &queue as *const Object, Refused::NotDevice),
        ] {
            let refused = RefusedView::of(READ, replays, false, this, words).unwrap();
            assert_eq!(refused.why, why);
        }
        // A method that takes no such description.
        let constant = CREATE_CONSTANT_BUFFER_VIEW;
        assert_eq!(
            RefusedView::of(constant, true, false, device(), words),
            None
        );
        assert_eq!(descriptor, free_slot(), "nothing written");
        // No more than the most are kept.
        for stride in 1..=REFUSED_VIEWS_MOST as u32 {
            let desc = mapped_otherwise(stride);
            refused_view(READ, [0, at(&desc), d, 0]).first_in(&mut kept);
        }
        assert_eq!(kept.len(), REFUSED_VIEWS_MOST);
    }

    #[test]
    fn the_first_view_refused_so_is_logged_however_many_calls_came_before() {
        // Strides no other test's refused view has: the run's set is one.
        let desc = mapped_otherwise;
        let refused = |desc: &Vec<u8>| refused_view(READ, [0, at(desc), 0, 0]);
        let late = trace::Seen {
            before: 100_000,
            frame: 4_000,
            ordered: false,
        };
        let logged = |refused| trace::unserved_logged(DEVICE_KIND, READ, &[0; 8], &late, refused);
        let (one, other) = (refused(&desc(1001)), refused(&desc(1002)));
        assert!(logged(Some(one)) && !logged(Some(one)));
        assert!(logged(Some(other)) && !logged(None));
        // One noted though another rule logs it, so it is not logged again.
        let early = trace::Seen { before: 0, ..late };
        let noted = refused(&desc(1003));
        let log = |seen| trace::unserved_logged(DEVICE_KIND, READ, &[0; 8], seen, Some(noted));
        assert!(log(&early) && !log(&late));
        // The vtable's entry notes what it refuses, here with no run.
        let desc = desc(1004);
        let words = w([0, at(&desc), 0]);
        let refused = RefusedView::of(READ, false, false, device(), words).unwrap();
        let held = || REFUSED_VIEWS.lock().unwrap().contains(&refused);
        assert!(!held());
        let [a, b, c, ..] = words;
        let answer = create_shader_resource_view(device(), a, b, c, 0, 0, 0, 0, 0);
        assert_eq!(answer, E_NOTIMPL);
        assert!(held());
    }

    #[cfg(windows)]
    #[test]
    fn a_shader_view_into_an_unmapped_descriptor_is_not_served() {
        let (run, hatches) = run(Some(Replays(true)));
        let unmapped = super::super::tests::reserved_page();
        let color = resource_at(texture_desc(R8G8B8A8_UNORM, 1, 1), TARGET_AT);
        let view = texture_view_desc(R8G8B8A8_UNORM);
        let words = w([color, at(&view), unmapped]);
        assert_eq!(call_shader_view(&run, device(), words), E_NOTIMPL);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 0);
    }

    #[test]
    fn the_shader_view_slot_serves_nothing_while_no_run_is_current() {
        let color = resource_at(texture_desc(R8G8B8A8_UNORM, 1, 1), TARGET_AT);
        let view = texture_view_desc(R8G8B8A8_UNORM);
        let descriptor = free_slot();
        let [a, b, c, ..] = w([color, at(&view), address(&descriptor)]);
        let f = create_shader_resource_view as Method;
        assert_eq!(f(device(), a, b, c, 0, 0, 0, 0, 0), E_NOTIMPL);
        assert_eq!(
            VTABLES[DEVICE_KIND].0[CREATE_SHADER_RESOURCE_VIEW],
            f as *const ()
        );
        assert_eq!(descriptor, free_slot());
    }

    #[test]
    fn a_copy_fills_its_count_of_descriptors_up_to_its_heaps_end() {
        let heaps = [HeapSpan {
            start: 0x1000,
            count: 4,
            increment: 32,
        }];
        let copy = |first, count| copy_destinations(&heaps, first, count);
        assert_eq!(copy(0x1020, 2), [0x1020, 0x1040]);
        assert_eq!(copy(0x1040, 9), [0x1040, 0x1060], "not past the heap");
        assert_eq!(copy(0x1000, 0), [0u64; 0], "a copy of none");
        assert_eq!(copy(0x9000, 3), [0x9000], "in no heap: the first only");
    }

    #[test]
    fn an_unserved_constant_view_or_copy_marks_what_it_fills_unserved() {
        // A free-list link, as an allocated slot holds: no records.
        let link = |d: &mut [u8; DESCRIPTOR_BYTES]| d[..4].copy_from_slice(&0x63u32.to_le_bytes());
        let mut descriptors = [[0u8; DESCRIPTOR_BYTES]; 4];
        descriptors.iter_mut().for_each(link);
        let [view, first, second, left] = descriptors.each_ref().map(|d| d.as_ptr() as usize);
        let call = |slot, words: [usize; 4]| {
            let [a, b, c, s0] = words;
            super::super::unserved(
                DEVICE_KIND,
                slot,
                device() as usize,
                [a, b, c, s0, 0, 0, 0, 0],
            )
        };
        // CreateConstantBufferView(description, handle).
        assert_eq!(
            call(CREATE_CONSTANT_BUFFER_VIEW, [0x777, view, 0, 0]),
            E_NOTIMPL
        );
        assert!(slot_unserved(view));
        // CopyDescriptorsSimple(count, destination, source, type), into a
        // heap made here, and into none.
        let mut heaps = vec![HeapSpan {
            start: first as u64,
            count: 2,
            increment: DESCRIPTOR_BYTES as u32,
        }];
        let mut targets = WriteTargets::new();
        note_unserved_fills(
            COPY_DESCRIPTORS_SIMPLE,
            &[2, first, 0x777, 0],
            &heaps,
            &mut targets,
        );
        let unserved = |targets: &WriteTargets, d: usize| {
            let zeros = [0; DESCRIPTOR_BYTES];
            TableRead::of(0, d as u64, Some(&zeros), targets, false).slot_unserved(0)
        };
        assert!(unserved(&targets, first) && unserved(&targets, second));
        assert!(!unserved(&targets, left), "past the heap");
        heaps.clear();
        assert_eq!(
            call(COPY_DESCRIPTORS_SIMPLE, [2, left, 0x777, 0]),
            E_NOTIMPL
        );
        assert!(slot_unserved(left));
        // A null handle and a method that fills nothing note nothing.
        let mut none = WriteTargets::new();
        note_unserved_fills(CREATE_CONSTANT_BUFFER_VIEW, &[0x777, 0], &heaps, &mut none);
        note_unserved_fills(
            COPY_DESCRIPTORS_SIMPLE,
            &[1, 0, 0x777, 0],
            &heaps,
            &mut none,
        );
        note_unserved_fills(
            CREATE_DEPTH_STENCIL_VIEW,
            &[0, 0x777, view],
            &heaps,
            &mut none,
        );
        assert!(!unserved(&none, view));
    }

    #[test]
    fn the_first_served_calls_and_the_ordered_ones_name_their_callers() {
        let served = Served::default();
        let named = |slot, first, ordered| names_callers(&served, slot, first, ordered);
        // Run 334's ten views of no resource, by slots 18 and 19, take none
        // of the slots' own lines.
        let nulls = [
            (CREATE_SHADER_RESOURCE_VIEW, 5),
            (CREATE_UNORDERED_ACCESS_VIEW, 5),
        ];
        for (slot, made) in nulls {
            assert!((0..made).all(|_| named(slot, 0, false)), "{slot}");
        }
        for slot in SERVED_SLOTS {
            assert!((0..trace::LOGGED).all(|_| named(slot, 1, false)), "{slot}");
            assert!(!named(slot, 1, false), "{slot}");
            assert!(named(slot, 1, true), "{slot}");
        }
        let left = NULLS_LOGGED - 10;
        let nulls = (0..=left).filter(|_| named(CREATE_SHADER_RESOURCE_VIEW, 0, false));
        assert_eq!(nulls.count() as u32, left);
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
            create_view_at_address(device(), a, b, c, 0, 0, 0, 0, 0),
            E_NOTIMPL
        );
        assert!(calls() > before);
        assert_eq!(descriptor, [0; DESCRIPTOR_BYTES]);
        assert_eq!(
            VTABLES[DEVICE_KIND].0[CREATE_VIEW_AT_ADDRESS],
            create_view_at_address as *const ()
        );
    }

    use anaconda_memory::list::shader_view::fixture::unordered_texture_desc;
    use anaconda_memory::list::table::TableRead;
    use anaconda_memory::list::view::fixture::{
        shader_resource_desc, unordered_desc, R32_TYPELESS, UNORDERED_RAW,
    };

    /// A slot 19 call as the vtable entry makes it, in `run`.
    fn call_unordered(run: &RunContext, this: *const Object, words: [usize; 4]) -> u32 {
        let [a, b, c, d] = words;
        let words = [a, b, c, d, 7, 7, 7, 7];
        let made = counted_in(run, || unordered_noted(run, this, words))
            .map(|v| unordered_line(&v, words[3]));
        serve(CREATE_UNORDERED_ACCESS_VIEW, made, this, words)
    }

    /// Where the test buffer's title memory is. Nothing reads it.
    const BUFFER_AT: u64 = 0xd_6000_0000;

    /// The slot mask of a table's first record: a store through slot 0.
    const SLOT_0: anaconda_pipeline::launch::SlotMask = anaconda_pipeline::launch::SlotMask(1 << 0);

    #[test]
    fn an_unordered_view_of_a_host_buffer_writes_a_writable_record() {
        let (run, hatches) = run(Some(Replays(true)));
        let buffer = resource_at(resource_desc(0x8000), BUFFER_AT);
        let view = unordered_desc(0, 0, 0x400, 32, 0);
        let mut descriptor = free_slot();
        let d = descriptor.as_mut_ptr() as usize;
        assert_eq!(
            call_unordered(&run, device(), [buffer, 0, at(&view), d]),
            S_OK
        );
        let made = BufferView::from_descriptor(&descriptor).unwrap();
        assert_eq!(
            (made.address, made.bytes(), made.writable),
            (BUFFER_AT, 0x8000, true)
        );
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
        // The raw form too.
        let raw = unordered_desc(R32_TYPELESS, 0, 0x2000, 0, UNORDERED_RAW);
        assert_eq!(
            call_unordered(&run, device(), [buffer, 0, at(&raw), d]),
            S_OK
        );
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 2);
        assert_eq!(
            VTABLES[DEVICE_KIND].0[CREATE_UNORDERED_ACCESS_VIEW],
            create_unordered_access_view as *const ()
        );
    }

    #[test]
    fn an_unordered_view_of_a_host_texture_writes_a_t_sharp_of_unknown_writes() {
        let (run, hatches) = run(Some(Replays(true)));
        let desc = texture_desc(R8G8B8A8_UNORM, 1, 3);
        let texture = resource_at(desc.clone(), TARGET_AT);
        let view = unordered_texture_desc(R8G8B8A8_UNORM, 2);
        let mut descriptor = free_slot();
        let d = descriptor.as_mut_ptr() as usize;
        let words = [texture, 0, at(&view), d];
        assert_eq!(call_unordered(&run, device(), words), S_OK);
        let want = TextureView::unordered(texture as u64, TARGET_AT, &view, &desc).unwrap();
        assert_eq!(descriptor, want.descriptor());
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
        // What a dispatch writes through its slot is not known, though the
        // T# alone reads as an image that writes no buffer.
        let writes = || {
            let targets = super::super::write_targets();
            TableRead::of(0, d as u64, Some(&descriptor), &targets, false).writes_through(SLOT_0)
        };
        assert_eq!(writes(), None);
        // A shader resource view in another slot is known to write nothing.
        let mut read_only = free_slot();
        let r = read_only.as_mut_ptr() as usize;
        let view = texture_view_desc(R8G8B8A8_UNORM);
        let words = w([texture, at(&view), r]);
        assert_eq!(call_shader_view(&run, device(), words), S_OK);
        let targets = super::super::write_targets();
        let read = TableRead::of(0, r as u64, Some(&read_only), &targets, false);
        assert_eq!(read.writes_through(SLOT_0), Some(Vec::new()));
    }

    #[test]
    fn a_view_of_each_texture_shape_writes_its_t_sharp() {
        let (run, _) = run(Some(Replays(true)));
        // A store takes a 3D level whole, and only level 0 is two deep.
        for (shape, slices, mip) in [
            (Shape::Line, 1, 1),
            (Shape::Volume, 2, 0),
            (Shape::Layers, 2, 1),
        ] {
            let desc = shaped_desc(R8G8B8A8_UNORM, shape, slices, 2);
            let texture = resource_at(desc.clone(), TARGET_AT);
            let of = [0, slices.into()];
            let read = shaped_view_desc(R8G8B8A8_UNORM, shape, [mip, 1], of);
            let written = shaped_unordered_desc(R8G8B8A8_UNORM, shape, mip, of);
            let want = TextureView::checked(texture as u64, TARGET_AT, &read, &desc).unwrap();
            let mut descriptor = free_slot();
            let d = descriptor.as_mut_ptr() as usize;
            let words = w([texture, at(&read), d]);
            assert_eq!(call_shader_view(&run, device(), words), S_OK, "{shape:?}");
            assert_eq!(descriptor, want.descriptor(), "{shape:?}");
            descriptor = free_slot();
            let words = [texture, 0, at(&written), d];
            assert_eq!(call_unordered(&run, device(), words), S_OK, "{shape:?}");
            assert_eq!(descriptor, want.descriptor(), "{shape:?} stored to");
        }
    }

    /// What this proves: a view of no resource by either method fills its
    /// descriptor with the null one of its dimension, counted as any view
    /// made, its slot served and known to write nothing, over whatever view
    /// the slot held before; and the GPU is told of no texture.
    #[test]
    fn a_view_of_no_resource_writes_its_null_descriptor() {
        let gpu = Arc::new(Views::default());
        let run = RunContext::new(0, Arc::default(), Some(gpu.clone()));
        let texture = resource_at(texture_desc(R8G8B8A8_UNORM, 1, 1), TARGET_AT);
        let stored = unordered_texture_desc(R8G8B8A8_UNORM, 0);
        let mut descriptor = free_slot();
        let d = descriptor.as_mut_ptr() as usize;
        // What is written through the slot, and whether it is no view served.
        let noted = |bytes: &[u8]| {
            let targets = super::super::write_targets();
            let table = TableRead::of(0, d as u64, Some(bytes), &targets, false);
            (table.writes_through(SLOT_0), table.slot_unserved(0))
        };
        // Each dimension run 334's ten first views name.
        for (dimension, null) in [
            (1, NullView::Buffer),
            (2, NullView::Image(Shape::Line)),
            (4, NullView::Image(Shape::Plane)),
            (5, NullView::Image(Shape::Layers)),
            (8, NullView::Image(Shape::Volume)),
            (9, NullView::Image(Shape::Layers)),
        ] {
            let read = with(shader_resource_desc(42, 0, 0, 0, 0), DIMENSION, dimension);
            let written = with(unordered_desc(42, 0, 0, 0, 0), DIMENSION, dimension);
            for unordered in [false, true] {
                // No unordered view is of a cube.
                if unordered && dimension == 9 {
                    let words = [0, 0, at(&written), d];
                    assert_eq!(call_unordered(&run, device(), words), E_NOTIMPL);
                    continue;
                }
                // A texture's view that a dispatch writes, before and after.
                let words = [texture, 0, at(&stored), d];
                assert_eq!(call_unordered(&run, device(), words), S_OK);
                assert_eq!(noted(&descriptor), (None, true));
                gpu.0.lock().unwrap().clear();
                let before = run.hatches.get(Hatch::GraphicsNotServed);
                let answer = match unordered {
                    true => call_unordered(&run, device(), [0, 0, at(&written), d]),
                    false => call_shader_view(&run, device(), w([0, at(&read), d])),
                };
                assert_eq!(answer, S_OK, "{null}, {unordered}");
                assert_eq!(descriptor, null.descriptor(), "{null}");
                assert_eq!(noted(&descriptor), (Some(Vec::new()), false), "{null}");
                let made = run.hatches.get(Hatch::GraphicsNotServed);
                assert_eq!(made, before + 1);
                assert_eq!(*gpu.0.lock().unwrap(), []);
            }
        }
        // A view of a resource over the null one.
        let words = [texture, 0, at(&stored), d];
        assert_eq!(call_unordered(&run, device(), words), S_OK);
        assert_eq!(noted(&descriptor), (None, true));
        assert_eq!(
            shader_view_line(&Made::Null(NullView::Image(Shape::Layers)), 0x1000),
            "shader resource view 0x1000 -> null view of a 2D texture array"
        );
    }

    /// A GPU that replays lists and keeps each texture view's resource it
    /// is told of.
    #[derive(Debug, Default)]
    struct Views(std::sync::Mutex<Vec<Viewed>>);

    impl anaconda_memory::GpuMemory for Views {
        fn commit(&self, _address: u64, _len: u64) -> Result<(), String> {
            Ok(())
        }

        fn replays_lists(&self) -> bool {
            true
        }

        fn texture_viewed(&self, viewed: &Viewed) {
            self.0.lock().unwrap().push(*viewed);
        }
    }

    #[test]
    fn the_gpu_is_told_the_resource_of_each_texture_view_made() {
        let gpu = Arc::new(Views::default());
        let run = RunContext::new(0, Arc::default(), Some(gpu.clone()));
        let desc = texture_desc(R8G8B8A8_UNORM, 1, 1);
        let texture = resource_at(desc.clone(), TARGET_AT);
        let buffer = resource_at(resource_desc(0x8000), BUFFER_AT);
        let view = texture_view_desc(R8G8B8A8_UNORM);
        let written = unordered_texture_desc(R8G8B8A8_UNORM, 0);
        let records = unordered_desc(0, 0, 0x400, 32, 0);
        let mut descriptor = free_slot();
        let d = descriptor.as_mut_ptr() as usize;
        let told = || std::mem::take(&mut *gpu.0.lock().unwrap());
        let viewed = Viewed {
            resource: texture as u64,
            address: TARGET_AT,
            desc: desc.try_into().unwrap(),
        };

        assert_eq!(
            call_shader_view(&run, device(), w([texture, at(&view), d])),
            S_OK
        );
        assert_eq!(told(), [viewed]);
        let words = [texture, 0, at(&written), d];
        assert_eq!(call_unordered(&run, device(), words), S_OK);
        assert_eq!(told(), [viewed]);
        // A buffer has no T#, and a view not made, here for want of a
        // descriptor, names nothing.
        let words = [buffer, 0, at(&records), d];
        assert_eq!(call_unordered(&run, device(), words), S_OK);
        assert_eq!(
            call_shader_view(&run, device(), w([texture, at(&view), 0])),
            E_NOTIMPL
        );
        let words = [texture, 0, at(&written), 0];
        assert_eq!(call_unordered(&run, device(), words), E_NOTIMPL);
        assert_eq!(told(), []);
    }

    /// `DXGI_FORMAT_BC7_UNORM`, a streamed texture's format.
    const BC7_UNORM: u32 = 98;

    #[test]
    fn each_texture_view_at_an_address_fills_its_descriptor_and_tells_the_gpu() {
        let gpu = Arc::new(Views::default());
        let run = RunContext::new(0, Arc::default(), Some(gpu.clone()));
        let desc = texture_desc(BC7_UNORM, 1, 7);
        let view = with(texture_view_desc_at(BC7_UNORM, TARGET_AT), MIP_LEVELS, 7);
        let want = TextureView::at_address(&desc, &view).unwrap();
        let viewed = Viewed {
            resource: 0,
            address: TARGET_AT,
            desc: desc.clone().try_into().unwrap(),
        };
        let told = || std::mem::take(&mut *gpu.0.lock().unwrap());
        let mut descriptor = free_slot();
        let d = descriptor.as_mut_ptr() as usize;
        let words = w([at(&desc), at(&view), d]);
        // The title repeats the call after each streaming change, and its
        // free list may have been through the slot between. The switch that
        // refuses buffers of unchecked bytes is not asked.
        for made in 1..=2 {
            descriptor = free_slot();
            assert_eq!(call_refusing(&run, || true, device(), words), S_OK);
            assert_eq!(descriptor, want.descriptor());
            assert_eq!(told(), [viewed], "call {made}");
            assert_eq!(run.hatches.get(Hatch::GraphicsNotServed), made);
        }
        assert!(!slot_unserved(d), "served");
        assert_eq!(run.hatches.get(Hatch::ViewOverUncheckedBytes), 0);

        // A view not made, for its form or for want of a descriptor, and a
        // buffer's tell the GPU nothing.
        let other_form = with(view.clone(), DIMENSION, 9);
        let refused = |words| {
            assert_eq!(call(&run, device(), w(words)), E_NOTIMPL);
            view_at_address_refusal(true, true, device(), w(words))
        };
        let before = descriptor;
        let form = refused([at(&desc), at(&other_form), d]);
        assert_eq!(form, Refused::Form);
        assert!(slot_unserved(d), "noted unserved");
        let no_descriptor = refused([at(&desc), at(&view), 0]);
        assert_eq!(no_descriptor, Refused::Descriptor);
        assert_eq!(descriptor, before);
        let buffer = [0u32; 6];
        let (plain, view) = (resource_desc(24), view_desc(6, 0, address(&buffer) as u64));
        assert_eq!(call(&run, device(), w([at(&plain), at(&view), d])), S_OK);
        assert!(BufferView::from_descriptor(&descriptor).is_some());
        assert_eq!(told(), []);
    }

    #[test]
    fn a_served_view_at_an_address_says_what_was_made() {
        let desc = texture_desc(BC7_UNORM, 1, 7);
        let view = texture_view_desc_at(BC7_UNORM, TARGET_AT);
        let texture = TextureView::at_address(&desc, &view).unwrap();
        assert_eq!(
            at_address_line(&Made::Texture(texture), 0x1000),
            "shader resource view 0x1000 -> no resource, format 0x62, image at 0xd5f060000, \
             64x64, levels 0 to 0"
        );
        let buffer = BufferView::checked(&resource_desc(24), &view_desc(6, 0, BUFFER_AT));
        let buffer = Made::Buffer(buffer.unwrap());
        assert_eq!(at_address_line(&buffer, 0x1000), "buffer view");
    }

    #[test]
    fn an_unordered_view_that_fails_a_check_leaves_the_descriptor_alone() {
        let (on, hatches) = run(Some(Replays(true)));
        let (off, off_hatches) = run(Some(Replays(false)));
        let buffer = resource_at(resource_desc(0x8000), BUFFER_AT);
        let host_memory = resource_over(resource_desc(0x8000), BUFFER_AT, false);
        let texture = resource_at(texture_desc(R8G8B8A8_UNORM, 1, 1), BUFFER_AT);
        let view = unordered_desc(0, 0, 0x400, 32, 0);
        let past = unordered_desc(0, 0, 0x401, 32, 0);
        let array_1d = with(view.clone(), DIMENSION, 3);
        let mut descriptor = free_slot();
        let (r, v, d) = (buffer, at(&view), descriptor.as_mut_ptr() as usize);
        let word = [0u64; 8];
        let queue = Object::new(&VTABLES[QUEUE_KIND]);
        let refused: [(&RunContext, *const Object, [usize; 4]); 10] = [
            (&off, device(), [r, 0, v, d]),
            (&on, &queue, [r, 0, v, d]),
            // A counter resource.
            (&on, device(), [r, r, v, d]),
            // No resource under a 1D array's description, not a resource
            // made here, one over host memory, a texture under a buffer's
            // description.
            (&on, device(), [0, 0, at(&array_1d), d]),
            (&on, device(), [address(&word), 0, v, d]),
            (&on, device(), [host_memory, 0, v, d]),
            (&on, device(), [texture, 0, v, d]),
            // No description, one past the buffer, no descriptor.
            (&on, device(), [r, 0, 0, d]),
            (&on, device(), [r, 0, at(&past), d]),
            (&on, device(), [r, 0, v, 0]),
        ];
        for (n, (run, this, words)) in refused.into_iter().enumerate() {
            assert_eq!(call_unordered(run, this, words), E_NOTIMPL, "case {n}");
        }
        assert_eq!(descriptor, free_slot());
        for tally in [&hatches, &off_hatches] {
            assert_eq!(tally.get(Hatch::GraphicsNotServed), 0, "no view made");
        }
        // A table at it, even one read as holding a record: what is
        // written through it is not known.
        let record = BufferView {
            address: BUFFER_AT,
            elements: 1,
            stride: 4,
            format_code: 0,
            writable: false,
        }
        .descriptor();
        let writes = || {
            let targets = super::super::write_targets();
            TableRead::of(0, d as u64, Some(&record), &targets, false).writes_through(SLOT_0)
        };
        assert_eq!(writes(), None);
        // The same call with nothing wrong is served.
        assert_eq!(call_unordered(&on, device(), [r, 0, v, d]), S_OK);
        assert_ne!(descriptor, free_slot());
        assert!(writes().is_some(), "served since");
    }

    #[cfg(windows)]
    #[test]
    fn an_unordered_view_into_an_unmapped_descriptor_is_not_served() {
        let (run, hatches) = run(Some(Replays(true)));
        let unmapped = super::super::tests::reserved_page();
        let buffer = resource_at(resource_desc(0x8000), BUFFER_AT);
        let view = unordered_desc(0, 0, 0x400, 32, 0);
        let words = [buffer, 0, at(&view), unmapped];
        assert_eq!(call_unordered(&run, device(), words), E_NOTIMPL);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 0);
    }
}
