//! The title's video middleware (§5 step 11, "the rest, by frequency").
//! Run 81: the front end waits for a start-up movie to be ready, and a null
//! open fails the movie and drops its record in the same update, so the
//! wait never ends. The open is served with a host handle that decodes
//! nothing: one frame at 30 frames a second, no audio tracks. The frame
//! buffers info gives a size, which the title needs to make the movie's
//! texture, and no buffer sets. Next frame moves the handle's frame number
//! on: run 90 showed the title waits for it to reach the frame count before
//! it leaves the title screen, and with it stuck at 0 no later press had an
//! input map to reach. Every other video import stays a stub that answers
//! 0, as before.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::alloc::{alloc_zeroed, Layout};

/// The handle's size: the title reads up to +0x11c (run 81).
const HANDLE_BYTES: usize = 0x200;
/// The frame buffers info the title passes: 0x108 bytes, all written.
const INFO_BYTES: usize = 0x108;
/// The size the movie reports: non-zero and even, as the title's texture
/// needs.
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

/// Open with options (`source`, `options`, `flags`): a zeroed host handle
/// with 1 frame, frame 0, 30 / 1 frames a second, no audio tracks. The
/// source (the movie's bytes, or a name) is not read. Null only when the
/// host has no memory, which the title takes as a failed movie.
extern "win64" fn open(_source: usize, _options: usize, _flags: usize) -> *mut u8 {
    let Ok(layout) = Layout::from_size_align(HANDLE_BYTES, 16) else {
        return std::ptr::null_mut();
    };
    // SAFETY: a non-zero size. The block is the title's until it closes
    // the movie, and close is a stub, so it is never freed (one per movie).
    let handle = unsafe { alloc_zeroed(layout) };
    if handle.is_null() {
        return handle;
    }
    // SAFETY: inside the block just made, which is 16-byte aligned.
    unsafe {
        handle.add(0x8).cast::<u32>().write(1); // frames
        handle.add(0x14).cast::<u32>().write(30); // rate
        handle.add(0x18).cast::<u32>().write(1); // rate divisor, never 0
    }
    eprintln!("[video] served without decoding: a movie opened, 1 frame of {WIDTH}x{HEIGHT}");
    with_run(|r| r.hatches.add(Hatch::VideoNotDecoded));
    handle
}

/// Next frame (`handle`): the frame number (+0x10) goes up by one, up to
/// the frame count (+0x8), which the title reads as the movie's end
/// (title+0x2ef341, run 90g). Nothing is decoded.
extern "win64" fn next_frame(handle: *mut u8) {
    if handle.is_null() {
        return;
    }
    // SAFETY: a handle `open` made (0x200 bytes, 16-byte aligned).
    unsafe {
        let frames = handle.add(0x8).cast::<u32>().read();
        let frame = handle.add(0x10).cast::<u32>();
        frame.write(frame.read().saturating_add(1).min(frames));
    }
}

/// Get frame buffers info (`handle`, `out`): the size, and no buffer sets.
extern "win64" fn frame_buffers_info(_handle: usize, out: *mut u8) {
    if out.is_null() {
        return;
    }
    // SAFETY: the title's 0x108-byte info block.
    unsafe {
        out.write_bytes(0, INFO_BYTES);
        out.add(4).cast::<u32>().write_unaligned(WIDTH);
        out.add(8).cast::<u32>().write_unaligned(HEIGHT);
    }
}

/// The served function for the import `name` (`dll!function`), if any.
/// The middleware's exports are a 4-letter stem and then the call's name,
/// from a DLL whose name starts with the same stem.
fn served(name: &str) -> Option<*const ()> {
    let (dll, function) = name.split_once('!')?;
    let stem = function.get(..4)?;
    if !dll.get(..4)?.eq_ignore_ascii_case(stem) {
        return None;
    }
    match &function[4..] {
        "OpenWithOptions" => Some(open as *const ()),
        "GetFrameBuffersInfo" => Some(frame_buffers_info as *const ()),
        "NextFrame" => Some(next_frame as *const ()),
        _ => None,
    }
}

/// Serves the title's video open, frame buffers info and next frame imports.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if let Some(function) = served(&slot.name) {
            // SAFETY: each reads only its register arguments, and lives as
            // long as the program.
            unsafe { table.insert(&slot.name, function) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_open_and_info_are_served_by_name() {
        assert!(served("Abcd2Movies.dll!AbcdOpenWithOptions").is_some());
        assert!(served("abcd2movies.dll!AbcdGetFrameBuffersInfo").is_some());
        assert!(served("Abcd2Movies.dll!AbcdNextFrame").is_some());
        assert!(served("Abcd2Movies.dll!AbcdClose").is_none());
        assert!(served("other.dll!AbcdOpenWithOptions").is_none());
        assert!(served("ab.dll!ab").is_none());
    }

    #[test]
    fn the_handle_reports_one_frame_at_30_and_no_audio() {
        let h = open(0, 0, 0x0400_0000);
        assert!(!h.is_null());
        // SAFETY: the handle just made, 0x200 bytes.
        let dword = |at: usize| unsafe { h.add(at).cast::<u32>().read() };
        assert_eq!(
            (dword(8), dword(0x10), dword(0x14), dword(0x18)),
            (1, 0, 30, 1)
        );
        assert_eq!((dword(0x38), dword(0x11c)), (0, 0));
    }

    #[test]
    fn next_frame_moves_the_frame_number_to_the_end_and_stops() {
        let h = open(0, 0, 0);
        // SAFETY: the handle just made, 0x200 bytes.
        let frame = || unsafe { h.add(0x10).cast::<u32>().read() };
        assert_eq!(frame(), 0);
        next_frame(h);
        assert_eq!(frame(), 1, "the one frame's end");
        next_frame(h);
        assert_eq!(frame(), 1, "not past the frame count");
        next_frame(std::ptr::null_mut());
    }

    #[test]
    fn the_info_gives_a_size_and_no_buffer_sets() {
        let mut info = [0xffu8; INFO_BYTES];
        frame_buffers_info(0, info.as_mut_ptr());
        let dword = |at: usize| u32::from_le_bytes(info[at..at + 4].try_into().unwrap());
        assert_eq!(
            (dword(0), dword(4), dword(8), dword(0x14)),
            (0, WIDTH, HEIGHT, 0)
        );
        assert!(info[0xc..].iter().all(|&b| b == 0));
        frame_buffers_info(0, std::ptr::null_mut());
    }
}
