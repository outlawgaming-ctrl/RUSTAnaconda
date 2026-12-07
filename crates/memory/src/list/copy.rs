//! List slot 15's buffer copies, as pure logic (docs/shader-draw-form.md
//! §9.2, §9.9 step 11).
//!
//! The slot reads as `CopyBufferRegion(dst, u64 dst offset, src, u64 src
//! offset, u64 bytes)` (run 143 logged 64 calls, every one unserved).
//! Every logged source and destination is a buffer the device made over
//! title memory, so the copy is title memory to title memory: the api side
//! checks a call with [`BufferCopy::checked`] and records it, and the
//! queue makes it on the CPU at the execute, before the replay.

use super::view::in_resource;
use super::{u32_at, u64_at};

/// `D3D12_RESOURCE_DIMENSION_BUFFER`.
const DIMENSION_BUFFER: u32 = 1;

/// One buffer over title memory, as a copy names it: its title address
/// and the description its resource was made with.
#[derive(Clone, Copy, Debug)]
pub struct Buffer<'a> {
    /// Where the buffer's bytes start in title memory.
    pub address: u64,
    /// The resource description it was made with.
    pub desc: &'a [u8],
}

impl Buffer<'_> {
    /// Its width in bytes, when the description is a buffer's.
    pub fn width(&self) -> Option<u64> {
        (self.desc.len() > in_resource::WIDTH + 8
            && u32_at(self.desc, in_resource::DIMENSION) == DIMENSION_BUFFER)
            .then(|| u64_at(self.desc, in_resource::WIDTH))
    }

    /// The title address `offset` bytes in, when `bytes` from there stay
    /// inside the buffer.
    pub fn at(&self, offset: u64, bytes: u64) -> Option<u64> {
        let end = offset.checked_add(bytes)?;
        (end <= self.width()?).then_some(())?;
        self.address.checked_add(offset)
    }
}

/// A buffer copy in title memory: `bytes` from `src` to `dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferCopy {
    pub dst: u64,
    pub src: u64,
    pub bytes: u64,
}

impl BufferCopy {
    /// The copy of `bytes` from `src_offset` in `src` to `dst_offset` in
    /// `dst`, when both are buffers, the bytes are not zero, each range lies
    /// inside its buffer and the two do not overlap (as D3D12 requires).
    pub fn checked(
        dst: Buffer,
        dst_offset: u64,
        src: Buffer,
        src_offset: u64,
        bytes: u64,
    ) -> Option<BufferCopy> {
        if bytes == 0 {
            return None;
        }
        let copy = BufferCopy {
            dst: dst.at(dst_offset, bytes)?,
            src: src.at(src_offset, bytes)?,
            bytes,
        };
        let apart = copy.dst + bytes <= copy.src || copy.src + bytes <= copy.dst;
        apart.then_some(copy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(dimension: u32, width: u64) -> Vec<u8> {
        let mut d = vec![0; 0x38];
        d[..4].copy_from_slice(&dimension.to_le_bytes());
        d[in_resource::WIDTH..in_resource::WIDTH + 8].copy_from_slice(&width.to_le_bytes());
        d
    }

    #[test]
    fn a_copy_inside_two_buffers_is_taken() {
        let (d, s) = (desc(1, 0x4b0000), desc(1, 0xae00000));
        let dst = Buffer {
            address: 0xd5f060000,
            desc: &d,
        };
        let src = Buffer {
            address: 0x12f2f0000,
            desc: &s,
        };
        // Run 143's call: 0xf00 bytes from 0x11df080 in to the start.
        assert_eq!(
            BufferCopy::checked(dst, 0, src, 0x11df080, 0xf00),
            Some(BufferCopy {
                dst: 0xd5f060000,
                src: 0x12f2f0000 + 0x11df080,
                bytes: 0xf00
            })
        );
        // The last byte of each.
        assert!(BufferCopy::checked(dst, 0x4b0000 - 1, src, 0xae00000 - 1, 1).is_some());
    }

    #[test]
    fn other_copies_are_refused() {
        let (b, t) = (desc(1, 0x100), desc(3, 0x100));
        let buffer = |address| Buffer { address, desc: &b };
        let (dst, src) = (buffer(0x1000), buffer(0x2000));
        let texture = Buffer {
            address: 0x3000,
            desc: &t,
        };
        assert_eq!(BufferCopy::checked(dst, 0, src, 0, 0), None, "no bytes");
        assert_eq!(BufferCopy::checked(dst, 1, src, 0, 0x100), None, "past dst");
        assert_eq!(
            BufferCopy::checked(dst, 0, src, 0x80, 0x81),
            None,
            "past src"
        );
        assert_eq!(BufferCopy::checked(dst, u64::MAX, src, 0, 1), None, "wraps");
        assert_eq!(
            BufferCopy::checked(texture, 0, src, 0, 1),
            None,
            "a texture"
        );
        let short = [0u8; 8];
        let torn = Buffer {
            address: 0x4000,
            desc: &short,
        };
        assert_eq!(BufferCopy::checked(dst, 0, torn, 0, 1), None, "short desc");
        // The same buffer: apart is taken, overlapping is not.
        assert!(BufferCopy::checked(dst, 0, dst, 0x80, 0x80).is_some());
        assert_eq!(
            BufferCopy::checked(dst, 0, dst, 0x40, 0x80),
            None,
            "overlap"
        );
    }
}
