//! The host-written vertex fetch (design vertex-fetch.md F5, F7): the
//! vertex buffer a fetching vertex wave reads its inputs from.
//!
//! A [`Buffer`] is made by [`Buffer::checked`] only, so the range check
//! on a vertex index (`n` below [`Buffer::vertices`]) is never made
//! against a buffer whose stride was not checked: together they keep
//! every byte a vertex's inputs read inside the bound view.

use crate::memory::DWORD_BYTES;

/// What a vertex buffer's address and stride must be a multiple of: the
/// fetch reads aligned dwords only (F5).
pub const FETCH_ALIGNMENT: u32 = DWORD_BYTES as u32;

/// The bytes of one 32-bit float component the fetch reads.
pub const FLOAT_BYTES: u32 = DWORD_BYTES as u32;

/// The bytes of one normalised 8-bit component the fetch reads.
pub const UNORM8_BYTES: u32 = 1;

/// Why a bound vertex buffer view cannot be fetched from (F7). D3D12
/// would take each of these; the fetch reads aligned dwords inside one
/// vertex, so it refuses them by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferRefusal {
    /// A stride of 0: every vertex would read vertex 0's bytes.
    NoStride,
    /// The address is not a multiple of [`FETCH_ALIGNMENT`].
    Address,
    /// The stride is not a multiple of [`FETCH_ALIGNMENT`].
    Stride,
    /// The inputs read more bytes of a vertex than the stride holds.
    PastStride,
}

/// A vertex buffer the fetch reads: where vertex 0 starts, the bytes from
/// one vertex to the next, and how many whole vertices the view holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    address: u64,
    stride: u32,
    vertices: u32,
}

impl Buffer {
    /// The buffer of the view of `size` bytes at `address` with `stride`,
    /// whose inputs read the first `reads` bytes of each vertex (the
    /// plan's largest offset plus its format's bytes), or why it cannot
    /// be fetched from. Checked in this order: [`BufferRefusal::NoStride`],
    /// [`BufferRefusal::Address`], [`BufferRefusal::Stride`],
    /// [`BufferRefusal::PastStride`].
    pub fn checked(
        address: u64,
        size: u32,
        stride: u32,
        reads: u32,
    ) -> Result<Buffer, BufferRefusal> {
        if stride == 0 {
            return Err(BufferRefusal::NoStride);
        }
        if address % u64::from(FETCH_ALIGNMENT) != 0 {
            return Err(BufferRefusal::Address);
        }
        if stride % FETCH_ALIGNMENT != 0 {
            return Err(BufferRefusal::Stride);
        }
        if reads > stride {
            return Err(BufferRefusal::PastStride);
        }
        Ok(Buffer {
            address,
            stride,
            vertices: size / stride,
        })
    }

    /// The address of vertex 0.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The bytes from one vertex to the next.
    pub fn stride(&self) -> u32 {
        self.stride
    }

    /// The whole vertices the view holds: a vertex index at or past this
    /// is out of range.
    pub fn vertices(&self) -> u32 {
        self.vertices
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dword-aligned address above 4 GiB.
    const ADDRESS: u64 = 0x1_2f2f_0000;

    #[test]
    fn the_last_vertex_read_lies_inside_the_view() {
        // (size, stride, reads): whole vertices, a partial vertex left
        // over, a stride wider than the reads, and a view under a vertex.
        for (size, stride, reads) in [(4080, 24, 24), (4090, 24, 24), (64, 16, 12), (20, 24, 24)] {
            let buffer = Buffer::checked(ADDRESS, size, stride, reads).unwrap();
            assert_eq!(buffer.address(), ADDRESS);
            assert_eq!(buffer.stride(), stride);
            let end = ADDRESS + u64::from(size);
            let vertex = |n: u32| buffer.address() + u64::from(n) * u64::from(buffer.stride());
            if let Some(last) = buffer.vertices().checked_sub(1) {
                assert!(vertex(last) + u64::from(reads) <= end, "{size} {stride}");
            }
            // The first index out of range would read past the view.
            assert!(
                vertex(buffer.vertices()) + u64::from(reads) > end,
                "{size} {stride}"
            );
        }
        assert_eq!(
            Buffer::checked(ADDRESS, 4080, 24, 24).unwrap().vertices(),
            170
        );
    }

    #[test]
    fn a_stride_of_0_is_refused() {
        assert_eq!(
            Buffer::checked(ADDRESS, 4080, 0, 0),
            Err(BufferRefusal::NoStride)
        );
    }

    #[test]
    fn an_unaligned_address_or_stride_is_refused() {
        assert_eq!(
            Buffer::checked(ADDRESS + 2, 4080, 24, 24),
            Err(BufferRefusal::Address)
        );
        assert_eq!(
            Buffer::checked(ADDRESS, 4080, 26, 24),
            Err(BufferRefusal::Stride)
        );
    }

    #[test]
    fn inputs_reading_past_the_stride_are_refused() {
        assert_eq!(
            Buffer::checked(ADDRESS, 4080, 20, 24),
            Err(BufferRefusal::PastStride)
        );
        assert!(Buffer::checked(ADDRESS, 4080, 24, 24).is_ok());
    }
}
