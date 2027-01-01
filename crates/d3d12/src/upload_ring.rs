//! The upload ring's bookkeeping: one persistent, mapped upload buffer,
//! handed out in pieces at offsets ("one big buffer with offsets", port plan
//! §60 fps), each piece reused only once the GPU has passed the fence value
//! of the submission that read it. Pure logic, tested headless; the buffer
//! itself is the D3D12 code's.
//!
//! Positions only grow; a position modulo the capacity is its offset. A
//! piece never wraps past the end: the bytes left at the end are skipped
//! and come back with the submission they were skipped in, or at once when
//! nothing is in use.

use std::collections::VecDeque;

/// D3D12 needs each row of a texture copied from a buffer to start at a
/// multiple of this (`D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`).
pub const ROW_PITCH_ALIGN: u64 = 256;

/// ... and the copy's first byte at a multiple of this
/// (`D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`). Also the ring's piece
/// alignment, so every piece can hold a texture copy.
pub const PLACEMENT_ALIGN: u64 = 512;

/// Bytes per pixel of the RGBA8 frames uploaded.
const PIXEL_BYTES: u64 = 4;

/// Where an image's rows go in the ring: each row starts at a multiple of
/// [`ROW_PITCH_ALIGN`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureLayout {
    /// Bytes from one row's start to the next's.
    pub row_pitch: u64,
    /// Bytes of one row's pixels.
    pub row_bytes: u64,
    /// Bytes the whole image takes: every row but the last padded.
    pub bytes: u64,
}

impl TextureLayout {
    /// The layout of `rows` rows, at least one, of `row_bytes` each.
    pub fn of_rows(row_bytes: u64, rows: u64) -> TextureLayout {
        let row_pitch = row_bytes.next_multiple_of(ROW_PITCH_ALIGN);
        TextureLayout {
            row_pitch,
            row_bytes,
            bytes: row_pitch * (rows - 1) + row_bytes,
        }
    }

    /// The layouts of several images in one piece, each given by its
    /// `row_bytes` and `rows` as [`TextureLayout::of_rows`] takes them: each
    /// with its start in the piece, a multiple of [`PLACEMENT_ALIGN`], and
    /// the piece's bytes.
    pub fn of_images(images: &[(u64, u64)]) -> (Vec<(u64, TextureLayout)>, u64) {
        let mut bytes = 0u64;
        let images = images.iter().map(|&(row_bytes, rows)| {
            let start = bytes.next_multiple_of(PLACEMENT_ALIGN);
            let layout = TextureLayout::of_rows(row_bytes, rows);
            bytes = start + layout.bytes;
            (start, layout)
        });
        (images.collect(), bytes)
    }
}

/// The layout of a `width` x `height` RGBA8 image in the ring; none for an
/// empty one.
pub fn texture_layout(width: u32, height: u32) -> Option<TextureLayout> {
    if width == 0 || height == 0 {
        return None;
    }
    let row_bytes = u64::from(width) * PIXEL_BYTES;
    Some(TextureLayout::of_rows(row_bytes, height.into()))
}

/// Why a piece could not be handed out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Full {
    /// Pieces in use hold the room: wait for the GPU to pass this fence
    /// value, [`UploadRing::retire`] it, and ask again.
    WaitFor(u64),
    /// The piece is larger than the whole ring: make a larger one.
    TooLarge,
}

/// Hands out pieces of a ring of `capacity` bytes and takes them back as
/// the fences of the submissions that read them pass.
#[derive(Debug)]
pub struct UploadRing {
    capacity: u64,
    /// Next free position.
    head: u64,
    /// Oldest position still in use.
    tail: u64,
    /// Each closed submission: its fence value and the position its pieces
    /// end at, oldest first.
    closed: VecDeque<(u64, u64)>,
}

impl UploadRing {
    /// A ring of `capacity` bytes, a whole number of [`PLACEMENT_ALIGN`]s.
    pub fn new(capacity: u64) -> Result<UploadRing, String> {
        if capacity == 0 || capacity % PLACEMENT_ALIGN != 0 {
            return Err(format!(
                "upload ring of {capacity} bytes: needs a positive multiple of {PLACEMENT_ALIGN}"
            ));
        }
        Ok(UploadRing {
            capacity,
            head: 0,
            tail: 0,
            closed: VecDeque::new(),
        })
    }

    /// The ring's size in bytes.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Bytes handed out and not yet taken back.
    pub fn in_use(&self) -> u64 {
        self.head - self.tail
    }

    /// The offset of a new piece of `size` bytes, starting at a multiple of
    /// [`PLACEMENT_ALIGN`]; or what to do first ([`Full`]).
    pub fn alloc(&mut self, size: u64) -> Result<u64, Full> {
        let size = size.max(1).next_multiple_of(PLACEMENT_ALIGN);
        if size > self.capacity {
            return Err(Full::TooLarge);
        }
        let offset = self.head % self.capacity;
        // Skip the end of the ring when the piece would run past it.
        let mut skip = if offset + size > self.capacity {
            self.capacity - offset
        } else {
            0
        };
        // With nothing in use the end is not waited for either: the ring
        // starts again, so that a piece of its whole size always fits.
        if self.in_use() == 0 {
            self.head += skip;
            self.tail = self.head;
            skip = 0;
        }
        if self.in_use() + skip + size > self.capacity {
            return Err(match self.closed.front() {
                Some(&(fence, _)) => Full::WaitFor(fence),
                // Everything in use belongs to the submission being built:
                // waiting would never free it.
                None => Full::TooLarge,
            });
        }
        self.head += skip;
        let at = self.head % self.capacity;
        self.head += size;
        Ok(at)
    }

    /// The pieces handed out since the last close are read by the
    /// submission that signals `fence`: they come back once it passes.
    pub fn close(&mut self, fence: u64) {
        let open_from = self.closed.back().map_or(self.tail, |&(_, end)| end);
        if self.head > open_from {
            self.closed.push_back((fence, self.head));
        }
    }

    /// Takes back every piece whose submission's fence is at or below
    /// `completed`.
    pub fn retire(&mut self, completed: u64) {
        while let Some(&(fence, end)) = self.closed.front() {
            if fence > completed {
                break;
            }
            self.tail = end;
            self.closed.pop_front();
        }
    }
}

/// The capacity of a new ring to make for pieces of `bytes`, so that
/// `frames` of them fit at once; none when the ring there is (of
/// `capacity`, none: no ring yet) already holds them. Sized by the frame
/// being uploaded, not only grown when a piece no longer fits at all: a
/// frame larger than the one a ring was made for but still smaller than
/// the ring would leave room for fewer frames in flight, and every frame
/// would then wait for the GPU to read the one before.
pub fn ring_to_make(capacity: Option<u64>, bytes: u64, frames: u64) -> Option<u64> {
    let needed = bytes.max(1).next_multiple_of(PLACEMENT_ALIGN) * frames;
    match capacity {
        Some(have) if have >= needed => None,
        _ => Some(needed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: u64 = PLACEMENT_ALIGN;

    #[test]
    fn layouts_pad_rows_but_not_the_last() {
        // 64 pixels: 256 bytes, already aligned.
        assert_eq!(
            texture_layout(64, 3),
            Some(TextureLayout {
                row_pitch: 256,
                row_bytes: 256,
                bytes: 768
            })
        );
        // 1280 pixels: 5120 bytes, a multiple of 256.
        assert_eq!(texture_layout(1280, 720).unwrap().bytes, 5120 * 720);
        // 3 pixels: 12 bytes, padded to 256 except the last row.
        assert_eq!(
            texture_layout(3, 2),
            Some(TextureLayout {
                row_pitch: 256,
                row_bytes: 12,
                bytes: 268
            })
        );
        assert_eq!(texture_layout(0, 2), None);
        assert_eq!(texture_layout(2, 0), None);
    }

    #[test]
    fn each_image_of_a_piece_starts_at_a_placement() {
        let layout = TextureLayout::of_rows;
        // Two rows that end past a placement, one that ends short of one,
        // and a last one: the piece ends with it.
        let (images, bytes) = TextureLayout::of_images(&[(300, 2), (4, 1), (16, 1)]);
        let starts = [
            (0, layout(300, 2)),
            (2 * P, layout(4, 1)),
            (3 * P, layout(16, 1)),
        ];
        assert_eq!((images, bytes), (starts.to_vec(), 3 * P + 16));
    }

    #[test]
    fn sizes_must_be_whole_placements() {
        assert!(UploadRing::new(0).is_err());
        assert!(UploadRing::new(P + 1).is_err());
        assert_eq!(UploadRing::new(4 * P).unwrap().capacity(), 4 * P);
    }

    #[test]
    fn pieces_are_aligned_and_follow_each_other() {
        let mut r = UploadRing::new(8 * P).unwrap();
        assert_eq!(r.alloc(1), Ok(0));
        assert_eq!(r.alloc(P + 1), Ok(P));
        assert_eq!(r.alloc(P), Ok(3 * P));
        assert_eq!(r.in_use(), 4 * P);
    }

    #[test]
    fn a_full_ring_waits_for_the_oldest_submission_then_reuses_its_room() {
        let mut r = UploadRing::new(4 * P).unwrap();
        assert_eq!(r.alloc(2 * P), Ok(0));
        r.close(1);
        assert_eq!(r.alloc(2 * P), Ok(2 * P));
        r.close(2);
        assert_eq!(r.alloc(P), Err(Full::WaitFor(1)));
        // Fence 1 not passed yet: nothing comes back.
        r.retire(0);
        assert_eq!(r.alloc(P), Err(Full::WaitFor(1)));
        r.retire(1);
        assert_eq!(r.alloc(P), Ok(0));
        assert_eq!(r.in_use(), 3 * P);
    }

    #[test]
    fn a_piece_never_wraps_past_the_end() {
        let mut r = UploadRing::new(4 * P).unwrap();
        assert_eq!(r.alloc(3 * P), Ok(0));
        r.close(1);
        r.retire(1);
        // One placement left at the end; two do not fit there.
        assert_eq!(r.alloc(2 * P), Ok(0));
        assert_eq!(r.in_use(), 2 * P);
    }

    #[test]
    fn a_skipped_end_comes_back_with_its_submission() {
        let mut r = UploadRing::new(4 * P).unwrap();
        assert_eq!(r.alloc(2 * P), Ok(0));
        r.close(1);
        assert_eq!(r.alloc(P), Ok(2 * P));
        r.close(2);
        r.retire(1);
        assert_eq!(r.alloc(2 * P), Ok(0));
        assert_eq!(r.in_use(), 4 * P, "the skipped end counts as used");
        r.close(3);
        r.retire(3);
        assert_eq!(r.in_use(), 0);
    }

    #[test]
    fn a_ring_with_nothing_in_use_holds_a_piece_of_its_whole_size() {
        let mut r = UploadRing::new(4 * P).unwrap();
        assert_eq!(r.alloc(P), Ok(0));
        r.close(1);
        r.retire(1);
        assert_eq!(r.alloc(4 * P), Ok(0));
        r.close(2);
        assert_eq!(r.alloc(P), Err(Full::WaitFor(2)));
        r.retire(2);
        assert_eq!(r.in_use(), 0);
    }

    #[test]
    fn a_skip_that_does_not_fit_waits() {
        let mut r = UploadRing::new(4 * P).unwrap();
        assert_eq!(r.alloc(P), Ok(0));
        r.close(1);
        assert_eq!(r.alloc(2 * P), Ok(P));
        r.close(2);
        r.retire(1);
        // Head at 3P: a 2P piece must skip one placement at the end and
        // then needs 0..2P, of which P..3P is still read by fence 2.
        assert_eq!(r.alloc(2 * P), Err(Full::WaitFor(2)));
        r.retire(2);
        assert_eq!(r.alloc(2 * P), Ok(0));
    }

    #[test]
    fn too_large_pieces_ask_for_a_larger_ring() {
        let mut r = UploadRing::new(2 * P).unwrap();
        assert_eq!(r.alloc(2 * P + 1), Err(Full::TooLarge));
        // Room held only by the submission being built: no fence to wait
        // for, so the ring must grow too.
        assert_eq!(r.alloc(P), Ok(0));
        assert_eq!(r.alloc(2 * P), Err(Full::TooLarge));
        // A piece refused takes no room: one that fits still gets it.
        assert_eq!(r.alloc(P), Ok(P));
    }

    #[test]
    fn closing_with_nothing_new_adds_no_submission() {
        let mut r = UploadRing::new(4 * P).unwrap();
        r.close(1);
        assert_eq!(r.alloc(4 * P), Ok(0));
        r.close(2);
        r.close(3);
        assert_eq!(r.alloc(P), Err(Full::WaitFor(2)));
        r.retire(2);
        assert_eq!(r.in_use(), 0);
    }

    /// Frames in flight the tests size rings for.
    const FRAMES: u64 = 3;

    #[test]
    fn a_ring_is_made_for_the_frames_in_flight_of_the_frame_uploaded() {
        let small = texture_layout(1280, 720).unwrap().bytes;
        let large = texture_layout(1920, 1080).unwrap().bytes;
        let first = ring_to_make(None, small, FRAMES).unwrap();
        assert_eq!(first, small.next_multiple_of(P) * FRAMES);
        assert_eq!(ring_to_make(Some(first), small, FRAMES), None);
        assert_eq!(ring_to_make(Some(first), small / 2, FRAMES), None);
        // Larger than 1.5 times the first frame but still smaller than the
        // ring: the ring is made again all the same.
        assert!(large < first && 2 * large > first);
        let second = ring_to_make(Some(first), large, FRAMES).unwrap();
        assert_eq!(second, large.next_multiple_of(P) * FRAMES);
        // Why: in the first ring a second such frame waits for the one
        // before it; in the one made for it, three are in flight at once.
        let mut old = UploadRing::new(first).unwrap();
        assert!(old.alloc(large).is_ok());
        old.close(1);
        assert_eq!(old.alloc(large), Err(Full::WaitFor(1)));
        let mut new = UploadRing::new(second).unwrap();
        for fence in 1..=FRAMES {
            assert!(new.alloc(large).is_ok(), "frame {fence}");
            new.close(fence);
        }
        assert_eq!(ring_to_make(Some(second), large, FRAMES), None);
    }
}
