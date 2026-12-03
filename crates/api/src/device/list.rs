//! The typed command list and the list methods it serves
//! (docs/shader-draw-form.md §9.5, §9.9 step 5).
//!
//! A method is served only when run 62 settled its signature and run 63
//! read its call site (§9.2): slots 21, 22, 23, 25 and 50. Each handler
//! checks every argument and records one [`Command`]; payloads passed by
//! pointer are copied through [`title_bytes`] at call time. A failed check,
//! or recording off (`ANACONDA_DRAW_REPLAY`, through
//! [`GpuMemory::replays_lists`](anaconda_memory::GpuMemory::replays_lists)),
//! goes to `unserved` as before: counted, `E_NOTIMPL`. Every call marks the
//! trace either way, so its counts stay whole.
//!
//! No draw is served: slot 12's signature is not settled, so no draw is
//! recorded and none is counted as dropped yet.

use super::{
    is_kind, trace, unserved, Object, Pipeline, LIST_KIND, OM_SET_BLEND_FACTOR,
    OM_SET_RENDER_TARGETS, PIPELINE_KIND, RS_SET_SCISSOR_RECTS, RS_SET_VIEWPORTS,
    SET_PIPELINE_STATE, S_OK,
};
use crate::shaders::title_bytes;
use anaconda_memory::list::{self as recorded, Command, Recording, RenderTargets};
use anaconda_native::with_run;
use std::ffi::c_void;
use std::sync::{Mutex, PoisonError};

/// The bytes of one `D3D12_VIEWPORT`: six f32.
const VIEWPORT_BYTES: usize = 24;
/// The bytes of one `RECT`: four i32.
const RECT_BYTES: usize = 16;
/// The bytes of a blend factor: four f32.
const BLEND_FACTOR_BYTES: usize = 16;
/// The bytes of one CPU descriptor handle.
const CPU_HANDLE_BYTES: usize = 8;
/// The most viewports or scissor rectangles one call sets
/// (`D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE`). With
/// [`VIEWPORT_BYTES`] it caps one copy at 384 bytes.
const VIEWPORTS_MAX: u32 = 16;
/// The most render targets one call binds
/// (`D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT`).
const RENDER_TARGETS_MAX: u32 = 8;

/// A command list: the object, then its recording. Close keeps the
/// recording; the reset clears it.
#[repr(C)]
pub(super) struct List {
    object: Object,
    recording: Mutex<Recording>,
}

impl List {
    /// A list around `object`, with nothing recorded.
    pub(super) fn new(object: Object) -> List {
        List {
            object,
            recording: Mutex::default(),
        }
    }

    fn recording(&self) -> std::sync::MutexGuard<'_, Recording> {
        self.recording
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Empties the recording of the list `this`, for its reset.
pub(super) fn clear(this: *const List) {
    // SAFETY: a list this module made, alive for the process.
    unsafe { &*this }.recording().clear();
}

/// Whether the run's GPU wants the lists recorded.
fn records() -> bool {
    with_run(|r| r.gpu().is_some_and(|gpu| gpu.replays_lists())).unwrap_or(false)
}

/// The eight words a list method is passed after `this`: rcx is `this`,
/// then rdx, r8, r9 and five stack words, as `method` logs them.
type Words = [usize; trace::ARGS];

/// Serves list method `slot` when `on`: records what `command` makes of
/// the recording and marks the trace. Off, or when `command` makes
/// nothing, the call is unserved with all its `words`, so the log shows
/// only what the title passed.
fn record(
    on: bool,
    this: *const List,
    slot: usize,
    words: Words,
    command: impl FnOnce(&mut Recording) -> Option<Command>,
) -> u32 {
    if on {
        // SAFETY: a list this module made, alive for the process.
        let list = unsafe { &*this };
        let made = {
            let mut recording = list.recording();
            command(&mut recording).map(|c| recording.push(c))
        };
        if made.is_some() {
            trace::mark(LIST_KIND, slot, this as usize, &words);
            return S_OK;
        }
    }
    unserved(LIST_KIND, slot, this as usize, words)
}

/// The `count` elements of `size` bytes the title passes at `at`, when
/// `count` is 1 to `max` and every byte is readable.
fn counted(count: u32, max: u32, size: usize, at: u64) -> Option<Vec<u8>> {
    if !(1..=max).contains(&count) {
        return None;
    }
    title_bytes(at, (count as usize * size) as u64)
}

/// An extern handler for list method `slot`, in the shape of `method`:
/// `this`, then every word, handed to `serve` with whether lists are
/// recorded.
macro_rules! handler {
    ($(#[$doc:meta])* $name:ident, $serve:ident) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        pub(super) extern "win64" fn $name(
            this: *const List,
            a: usize,
            b: usize,
            c: usize,
            s0: usize,
            s1: usize,
            s2: usize,
            s3: usize,
            s4: usize,
        ) -> u32 {
            $serve(records(), this, [a, b, c, s0, s1, s2, s3, s4])
        }
    };
}

handler!(
    /// Slot 21, `RSSetViewports(u32 count, *const D3D12_VIEWPORT)`.
    set_viewports,
    viewports
);

fn viewports(on: bool, this: *const List, words: Words) -> u32 {
    let (count, at) = (words[0] as u32, words[1] as u64);
    record(on, this, RS_SET_VIEWPORTS, words, |r| {
        let bytes = counted(count, VIEWPORTS_MAX, VIEWPORT_BYTES, at)?;
        Some(Command::Viewports(r.copy(&bytes).ok()?))
    })
}

handler!(
    /// Slot 22, `RSSetScissorRects(u32 count, *const RECT)`.
    set_scissor_rects,
    scissors
);

fn scissors(on: bool, this: *const List, words: Words) -> u32 {
    let (count, at) = (words[0] as u32, words[1] as u64);
    record(on, this, RS_SET_SCISSOR_RECTS, words, |r| {
        let bytes = counted(count, VIEWPORTS_MAX, RECT_BYTES, at)?;
        Some(Command::Scissors(r.copy(&bytes).ok()?))
    })
}

handler!(
    /// Slot 23, `OMSetBlendFactor(*const [f32; 4])`.
    set_blend_factor,
    blend_factor
);

fn blend_factor(on: bool, this: *const List, words: Words) -> u32 {
    let at = words[0] as u64;
    record(on, this, OM_SET_BLEND_FACTOR, words, |r| {
        let bytes = title_bytes(at, BLEND_FACTOR_BYTES as u64)?;
        Some(Command::BlendFactor(r.copy(&bytes).ok()?))
    })
}

handler!(
    /// Slot 25, `SetPipelineState(pipeline object)`.
    set_pipeline_state,
    pipeline_state
);

fn pipeline_state(on: bool, this: *const List, words: Words) -> u32 {
    let pipeline = words[0] as *const c_void;
    record(on, this, SET_PIPELINE_STATE, words, |_| {
        if !is_kind(pipeline, PIPELINE_KIND) {
            return None;
        }
        // shortcut: a pipeline with no description number (a compute
        // pipeline, or a graphics pipeline whose draw entries were not
        // made) stays unserved, so the recording keeps the pipeline bound
        // before it; record an unbind before the draw method is served.
        // SAFETY: a pipeline this module made, alive for the process.
        let description = unsafe { &*pipeline.cast::<Pipeline>() }.description?;
        // shortcut: the host carries none of the title's blend, rasteriser
        // and depth-stencil state yet, so every draw would be refused; set
        // this from the description when §9.9 step 9 carries that state.
        let state_carried = false;
        Some(Command::Pipeline(recorded::Pipeline {
            description,
            state_carried,
        }))
    })
}

handler!(
    /// Slot 50 (PC slot 46), `OMSetRenderTargets(u32 count, *const CPU
    /// handle, BOOL single range, *const CPU handle or null)`. A count of 0
    /// binds no render target, as for a depth-only pass, and reads no
    /// handle.
    set_render_targets,
    render_targets
);

fn render_targets(on: bool, this: *const List, words: Words) -> u32 {
    let (count, handles) = (words[0] as u32, words[1] as u64);
    let (single_range, depth) = (words[2] as u32, words[3] as u64);
    record(on, this, OM_SET_RENDER_TARGETS, words, |r| {
        // A BOOL other than 0 or 1 is not what the call site passes.
        let single_range = match single_range {
            0 => false,
            1 => true,
            _ => return None,
        };
        if count > RENDER_TARGETS_MAX {
            return None;
        }
        let depth = match depth {
            0 => None,
            at => Some(u64::from_le_bytes(
                title_bytes(at, CPU_HANDLE_BYTES as u64)?.try_into().ok()?,
            )),
        };
        let read = if single_range { 1 } else { count };
        let handles = match count {
            0 => None,
            _ => {
                let bytes = counted(read, RENDER_TARGETS_MAX, CPU_HANDLE_BYTES, handles)?;
                Some(r.copy(&bytes).ok()?)
            }
        };
        Some(Command::RenderTargets(RenderTargets {
            count,
            handles,
            single_range,
            depth,
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::super::{CLOSE, E_NOTIMPL, LIST_RESET_X, VTABLES};
    use super::*;

    /// A list as the creator makes it, alive for the process.
    fn list() -> *const List {
        Box::leak(Box::new(List::new(Object::new(&VTABLES[LIST_KIND]))))
    }

    fn calls(slot: usize) -> u32 {
        super::super::tests::calls(LIST_KIND, slot)
    }

    /// `words` as a method's eight, the rest zero.
    fn w(words: &[usize]) -> Words {
        let mut all = [0; trace::ARGS];
        all[..words.len()].copy_from_slice(words);
        all
    }

    fn commands(this: *const List) -> Vec<Command> {
        // SAFETY: a list made by `list`.
        unsafe { &*this }.recording().commands().to_vec()
    }

    fn bytes(this: *const List, span: recorded::Span) -> Vec<u8> {
        // SAFETY: a list made by `list`.
        let list = unsafe { &*this };
        list.recording().bytes(span).unwrap().to_vec()
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn address<T>(value: &T) -> usize {
        value as *const T as usize
    }

    #[test]
    fn viewports_and_scissors_are_recorded_with_their_bytes() {
        let l = list();
        let two = [[0.0f32, 0.0, 64.0, 32.0, 0.0, 1.0], [1.0; 6]];
        assert_eq!(viewports(true, l, w(&[2, address(&two)])), S_OK);
        let rect = [0i32, 0, 64, 32];
        assert_eq!(scissors(true, l, w(&[1, address(&rect)])), S_OK);
        let [Command::Viewports(v), Command::Scissors(s)] = commands(l)[..] else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, v), f32_bytes(two.as_flattened()));
        let rect_bytes: Vec<u8> = rect.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(bytes(l, s), rect_bytes);
    }

    #[test]
    fn a_bad_count_or_a_null_pointer_is_not_served() {
        let l = list();
        let rects = [0i32; 4 * (VIEWPORTS_MAX as usize + 1)];
        let before = calls(RS_SET_SCISSOR_RECTS);
        assert_eq!(scissors(true, l, w(&[0, address(&rects)])), E_NOTIMPL);
        let past = VIEWPORTS_MAX as usize + 1;
        assert_eq!(scissors(true, l, w(&[past, address(&rects)])), E_NOTIMPL);
        assert_eq!(scissors(true, l, w(&[1, 0])), E_NOTIMPL);
        assert_eq!(viewports(true, l, w(&[1, 0])), E_NOTIMPL);
        assert_eq!(blend_factor(true, l, w(&[0])), E_NOTIMPL);
        assert!(calls(RS_SET_SCISSOR_RECTS) >= before + 3, "each is counted");
        assert!(commands(l).is_empty());
        // SAFETY: a list made by `list`.
        let mut r = unsafe { &*l }.recording();
        assert_eq!(r.copy(&[]).unwrap().start, 0, "no payload was kept");
    }

    #[test]
    fn the_blend_factor_is_recorded_with_its_bytes() {
        let l = list();
        let factor = [0.25f32, 0.5, 0.75, 1.0];
        assert_eq!(blend_factor(true, l, w(&[address(&factor)])), S_OK);
        let [Command::BlendFactor(span)] = commands(l)[..] else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, span), f32_bytes(&factor));
    }

    #[test]
    fn a_pipeline_is_recorded_by_its_description_and_nothing_else_is() {
        let l = list();
        let pipeline = Pipeline {
            object: Object::new(&VTABLES[PIPELINE_KIND]),
            description: Some(7),
        };
        let p: *const c_void = (&pipeline as *const Pipeline).cast();
        assert_eq!(pipeline_state(true, l, w(&[p as usize])), S_OK);
        assert_eq!(
            commands(l),
            [Command::Pipeline(recorded::Pipeline {
                description: 7,
                state_carried: false,
            })]
        );
        let compute = Pipeline {
            object: Object::new(&VTABLES[PIPELINE_KIND]),
            description: None,
        };
        let c: *const c_void = (&compute as *const Pipeline).cast();
        assert_eq!(pipeline_state(true, l, w(&[c as usize])), E_NOTIMPL);
        let not_one = Object::new(&VTABLES[LIST_KIND]);
        let n: *const c_void = (&not_one as *const Object).cast();
        assert_eq!(pipeline_state(true, l, w(&[n as usize])), E_NOTIMPL);
        assert_eq!(pipeline_state(true, l, w(&[0])), E_NOTIMPL);
        assert_eq!(commands(l).len(), 1);
    }

    #[test]
    fn render_targets_are_recorded_with_their_handles_and_depth() {
        let l = list();
        let handles = [0x100u64, 0x200];
        let depth = 0x300u64;
        let at = address(&handles);
        assert_eq!(
            render_targets(true, l, w(&[2, at, 0, address(&depth)])),
            S_OK
        );
        assert_eq!(render_targets(true, l, w(&[2, at, 1, 0])), S_OK);
        assert_eq!(
            render_targets(true, l, w(&[0, 0, 0, address(&depth)])),
            S_OK
        );
        let [Command::RenderTargets(two), Command::RenderTargets(range), Command::RenderTargets(depth_only)] =
            commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(
            (two.count, two.single_range, two.depth),
            (2, false, Some(depth))
        );
        let handle_bytes: Vec<u8> = handles.iter().flat_map(|h| h.to_le_bytes()).collect();
        assert_eq!(bytes(l, two.handles.unwrap()), handle_bytes);
        assert_eq!((range.single_range, range.depth), (true, None));
        assert_eq!(
            bytes(l, range.handles.unwrap()),
            handle_bytes[..CPU_HANDLE_BYTES]
        );
        assert_eq!(
            depth_only,
            RenderTargets {
                count: 0,
                handles: None,
                single_range: false,
                depth: Some(depth),
            }
        );
    }

    #[test]
    fn bad_render_target_arguments_are_not_served() {
        let l = list();
        let handles = [0u64; RENDER_TARGETS_MAX as usize + 1];
        let at = address(&handles);
        let before = calls(OM_SET_RENDER_TARGETS);
        assert_eq!(
            render_targets(true, l, w(&[RENDER_TARGETS_MAX as usize + 1, at, 0, 0])),
            E_NOTIMPL
        );
        let past_in_one_range = RENDER_TARGETS_MAX as usize + 1;
        assert_eq!(
            render_targets(true, l, w(&[past_in_one_range, at, 1, 0])),
            E_NOTIMPL
        );
        assert_eq!(render_targets(true, l, w(&[1, 0, 0, 0])), E_NOTIMPL);
        assert_eq!(render_targets(true, l, w(&[1, at, 2, 0])), E_NOTIMPL);
        assert!(calls(OM_SET_RENDER_TARGETS) >= before + 4);
        assert!(commands(l).is_empty());
    }

    #[test]
    fn with_recording_off_every_served_slot_is_unserved_and_counted() {
        // No run is current in a test, so the vtable's handlers find
        // recording off, as a run without `ANACONDA_DRAW_REPLAY` does.
        assert!(!records());
        let l = list();
        let this: *const c_void = l.cast();
        let factor = [1.0f32; 4];
        let slot = |n: usize| VTABLES[LIST_KIND].0[n];
        for n in [
            RS_SET_VIEWPORTS,
            RS_SET_SCISSOR_RECTS,
            OM_SET_BLEND_FACTOR,
            SET_PIPELINE_STATE,
            OM_SET_RENDER_TARGETS,
        ] {
            let before = calls(n);
            // SAFETY: every served slot takes `this` and eight words; the
            // factor's address stands for any pointer.
            type Method = extern "win64" fn(
                *const c_void,
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
            ) -> u32;
            let f: Method = unsafe { std::mem::transmute(slot(n)) };
            let [a, b, c, s0, s1, s2, s3, s4] = w(&[1, address(&factor)]);
            assert_eq!(f(this, a, b, c, s0, s1, s2, s3, s4), E_NOTIMPL, "slot {n}");
            assert!(calls(n) > before, "slot {n} is counted");
        }
        assert!(commands(l).is_empty());
        assert_eq!(slot(RS_SET_VIEWPORTS), set_viewports as *const ());
        assert_eq!(slot(RS_SET_SCISSOR_RECTS), set_scissor_rects as *const ());
        assert_eq!(slot(OM_SET_BLEND_FACTOR), set_blend_factor as *const ());
        assert_eq!(slot(SET_PIPELINE_STATE), set_pipeline_state as *const ());
        assert_eq!(slot(OM_SET_RENDER_TARGETS), set_render_targets as *const ());
    }

    #[test]
    fn close_keeps_the_recording_and_the_reset_clears_it() {
        let l = list();
        let factor = [1.0f32; 4];
        assert_eq!(blend_factor(true, l, w(&[address(&factor)])), S_OK);
        let this: *const c_void = l.cast();
        let call = |n: usize| {
            // SAFETY: close and the reset take only `this`.
            let f: extern "win64" fn(*const c_void) -> u32 =
                unsafe { std::mem::transmute(VTABLES[LIST_KIND].0[n]) };
            f(this)
        };
        // No other test resets a list, so the reset count is exact.
        let resets = calls(LIST_RESET_X);
        assert_eq!(call(CLOSE), S_OK);
        assert_eq!(commands(l).len(), 1);
        assert_eq!(calls(LIST_RESET_X), resets, "a close is not a reset");
        assert_eq!(call(LIST_RESET_X), S_OK);
        assert!(commands(l).is_empty());
        assert_eq!(calls(LIST_RESET_X), resets + 1);
    }
}
