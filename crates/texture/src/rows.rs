//! The packed row layout: each slice's mips one after another, each mip
//! its rows with no padding. It is the layout the host's uploads take, and
//! the one the title's memory holds wherever this program answers the
//! title's questions about sizes and offsets itself, but for a 2D texture
//! in 64 KiB tiles ([`crate::Tiles`]).

use crate::format::Texel;
use crate::Description;
use std::fmt;

/// Where one subresource (one mip of one slice) lies in the packed rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Subresource {
    /// Its first byte, from the start of the resource.
    pub offset: u64,
    /// The bytes of one row of elements.
    pub row_bytes: u64,
    /// The rows of elements in one layer.
    pub rows: u64,
    /// The layers: a 3D texture's depth at this mip, otherwise 1.
    pub depth: u64,
}

impl Subresource {
    /// The subresource's bytes.
    pub fn size(&self) -> u64 {
        self.row_bytes
            .saturating_mul(self.rows)
            .saturating_mul(self.depth)
    }
}

/// Why a copy into a subresource could not be done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyError {
    /// The source's rows are closer together than a row is long, or its
    /// layers closer than a layer's rows.
    Pitch { row_pitch: u64, slice_pitch: u64 },
    /// The source ends before the subresource's last row does.
    SourceLength { needed: u64, len: usize },
    /// The destination ends before the subresource does.
    DestinationLength { needed: u64, len: usize },
}

impl fmt::Display for CopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Pitch {
                row_pitch,
                slice_pitch,
            } => write!(
                f,
                "a row pitch of {row_pitch:#x} and a slice pitch of {slice_pitch:#x} are \
                 smaller than the rows they hold"
            ),
            Self::SourceLength { needed, len } => {
                write!(f, "the source needs {needed:#x} bytes and has {len:#x}")
            }
            Self::DestinationLength { needed, len } => {
                write!(
                    f,
                    "the destination needs {needed:#x} bytes and has {len:#x}"
                )
            }
        }
    }
}

impl std::error::Error for CopyError {}

/// A resource's packed rows: its size and where each subresource lies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rows {
    /// One slice's mips, largest first, offsets from the slice's start.
    mips: Vec<Subresource>,
    /// One slice's bytes.
    slice_bytes: u64,
    slices: u64,
}

impl Rows {
    /// The packed rows of `desc`, its texels sized by `texel`. A buffer is
    /// one row of its bytes. Sizes past a `u64` stay at its largest value.
    pub fn new(desc: &Description, texel: Texel) -> Self {
        if desc.is_buffer() {
            let whole = Subresource {
                offset: 0,
                row_bytes: desc.width,
                rows: 1,
                depth: 1,
            };
            return Self {
                mips: vec![whole],
                slice_bytes: desc.width,
                slices: 1,
            };
        }
        let (slices, mut depth) = match desc.is_3d() {
            true => (1, u64::from(desc.depth_or_array)),
            false => (u64::from(desc.depth_or_array), 1),
        };
        let element_bytes = u64::from(texel.element_bytes()) * u64::from(desc.samples);
        let (mut width, mut height) = (desc.width.max(1), u64::from(desc.height));
        let mut mips = Vec::new();
        let mut slice_bytes = 0u64;
        for _ in 0..desc.mip_count() {
            let mip = Subresource {
                offset: slice_bytes,
                row_bytes: texel.elements(width).saturating_mul(element_bytes),
                rows: texel.elements(height),
                depth,
            };
            slice_bytes = slice_bytes.saturating_add(mip.size());
            mips.push(mip);
            (width, height, depth) = ((width / 2).max(1), (height / 2).max(1), (depth / 2).max(1));
        }
        Self {
            mips,
            slice_bytes,
            slices,
        }
    }

    /// The resource's bytes.
    pub fn size(&self) -> u64 {
        self.slice_bytes.saturating_mul(self.slices)
    }

    /// Subresource `index`, in D3D12's order (a slice's mips together,
    /// slice after slice), or `None` past the last.
    pub fn subresource(&self, index: u32) -> Option<Subresource> {
        let (slice, mip) = (
            u64::from(index) / self.mips.len() as u64,
            index as usize % self.mips.len(),
        );
        (slice < self.slices).then(|| Subresource {
            offset: self.mips[mip]
                .offset
                .saturating_add(slice.saturating_mul(self.slice_bytes)),
            ..self.mips[mip]
        })
    }
}

impl Subresource {
    /// The bytes a source must have to fill this subresource when its rows
    /// are `row_pitch` apart and its layers `slice_pitch`: up to the end of
    /// the last row. `None` when the pitches are too small or it overflows.
    pub fn source_len(&self, row_pitch: u64, slice_pitch: u64) -> Option<u64> {
        if self.size() == 0 {
            return Some(0);
        }
        let layer = (self.rows - 1)
            .checked_mul(row_pitch)?
            .checked_add(self.row_bytes)?;
        if row_pitch < self.row_bytes || (self.depth > 1 && slice_pitch < layer) {
            return None;
        }
        (self.depth - 1)
            .checked_mul(slice_pitch)?
            .checked_add(layer)
    }

    /// Copies `source`'s rows (`row_pitch` apart, layers `slice_pitch`
    /// apart) into this subresource's place in `resource`, the resource's
    /// packed rows from its first byte.
    pub fn copy_in(
        &self,
        source: &[u8],
        row_pitch: u64,
        slice_pitch: u64,
        resource: &mut [u8],
    ) -> Result<(), CopyError> {
        let needed = self
            .source_len(row_pitch, slice_pitch)
            .ok_or(CopyError::Pitch {
                row_pitch,
                slice_pitch,
            })?;
        if (source.len() as u64) < needed {
            return Err(CopyError::SourceLength {
                needed,
                len: source.len(),
            });
        }
        let end = self.offset.saturating_add(self.size());
        if (resource.len() as u64) < end {
            return Err(CopyError::DestinationLength {
                needed: end,
                len: resource.len(),
            });
        }
        if self.size() == 0 {
            return Ok(());
        }
        // Every index is below a slice's length now, so it fits a usize.
        let row_bytes = self.row_bytes as usize;
        let rows = resource[self.offset as usize..end as usize].chunks_exact_mut(row_bytes);
        let starts = (0..self.depth)
            .flat_map(|layer| (0..self.rows).map(move |row| layer * slice_pitch + row * row_pitch));
        for (to, start) in rows.zip(starts) {
            to.copy_from_slice(&source[start as usize..start as usize + row_bytes]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::texel;
    use crate::DESCRIPTION_BYTES;

    fn desc(dimension: u8, width: u16, height: u16, depth: u8, mips: u8, format: u8) -> Rows {
        let mut bytes = [0u8; DESCRIPTION_BYTES];
        bytes[0] = dimension;
        bytes[16..18].copy_from_slice(&width.to_le_bytes());
        bytes[24..26].copy_from_slice(&height.to_le_bytes());
        bytes[28] = depth;
        bytes[30] = mips;
        bytes[32] = format;
        Rows::new(
            &Description::from_bytes(&bytes),
            texel(format.into()).unwrap(),
        )
    }

    fn sub(offset: u64, row_bytes: u64, rows: u64, depth: u64) -> Option<Subresource> {
        Some(Subresource {
            offset,
            row_bytes,
            rows,
            depth,
        })
    }

    #[test]
    fn an_array_s_slices_each_hold_their_mips_largest_first() {
        // 8 x 4 RGBA8 (28), full chain (8x4, 4x2, 2x1, 1x1), 2 slices.
        let rows = desc(3, 8, 4, 2, 0, 28);
        assert_eq!(rows.size(), 2 * (128 + 32 + 8 + 4));
        assert_eq!(rows.subresource(0), sub(0, 32, 4, 1));
        assert_eq!(rows.subresource(1), sub(128, 16, 2, 1));
        assert_eq!(rows.subresource(3), sub(168, 4, 1, 1));
        assert_eq!(rows.subresource(4), sub(172, 32, 4, 1));
        assert_eq!(rows.subresource(7), sub(340, 4, 1, 1));
        assert_eq!(rows.subresource(8), None);
    }

    #[test]
    fn a_3d_texture_s_depth_halves_and_blocks_round_up() {
        // 4 x 4 x 4 R8 (61), full chain: 64, 8 and 1 bytes.
        let volume = desc(4, 4, 4, 4, 0, 61);
        assert_eq!(volume.size(), 73);
        assert_eq!(volume.subresource(1), sub(64, 2, 2, 2));
        assert_eq!(volume.subresource(3), None);
        // 10 x 6 BC1 (71): 3 x 2 blocks of 8 bytes, then 2 x 1.
        let blocks = desc(3, 10, 6, 1, 2, 71);
        assert_eq!(blocks.subresource(0), sub(0, 24, 2, 1));
        assert_eq!(blocks.subresource(1), sub(48, 16, 1, 1));
        assert_eq!(blocks.size(), 64);
    }

    #[test]
    fn a_buffer_is_one_row_of_its_bytes() {
        let buffer = desc(1, 100, 0, 0, 0, 61);
        assert_eq!(buffer.size(), 100);
        assert_eq!(buffer.subresource(0), sub(0, 100, 1, 1));
        assert_eq!(buffer.subresource(1), None);
    }

    #[test]
    fn rows_are_copied_from_their_pitch_to_their_place() {
        // Mip 1 of a 4 x 4 x 4 R8 volume: 2 x 2 x 2 at offset 64. The
        // source has rows 3 apart and layers 8 apart.
        let mip = desc(4, 4, 4, 4, 0, 61).subresource(1).unwrap();
        assert_eq!(mip.source_len(3, 8), Some(8 + 3 + 2));
        let source: Vec<u8> = (0..13).collect();
        let mut resource = [0xee; 73];
        mip.copy_in(&source, 3, 8, &mut resource).unwrap();
        assert_eq!(resource[64..72], [0, 1, 3, 4, 8, 9, 11, 12]);
        assert!(resource[..64].iter().all(|&b| b == 0xee) && resource[72] == 0xee);
    }

    #[test]
    fn a_copy_that_does_not_fit_is_refused() {
        let mip = desc(4, 4, 4, 4, 0, 61).subresource(1).unwrap();
        let (source, mut resource) = ([0u8; 13], [0u8; 73]);
        // Rows closer than a row is long; layers closer than a layer.
        for (row_pitch, slice_pitch) in [(1, 8), (3, 4), (u64::MAX, 8), (3, u64::MAX)] {
            assert_eq!(
                mip.copy_in(&source, row_pitch, slice_pitch, &mut resource),
                Err(CopyError::Pitch {
                    row_pitch,
                    slice_pitch
                })
            );
        }
        assert_eq!(
            mip.copy_in(&source[..12], 3, 8, &mut resource),
            Err(CopyError::SourceLength {
                needed: 13,
                len: 12
            })
        );
        assert_eq!(
            mip.copy_in(&source, 3, 8, &mut resource[..71]),
            Err(CopyError::DestinationLength {
                needed: 72,
                len: 71
            })
        );
        // One layer needs no slice pitch.
        let flat = desc(3, 2, 2, 1, 1, 61).subresource(0).unwrap();
        assert_eq!(flat.copy_in(&[1, 2, 3, 4], 2, 0, &mut resource), Ok(()));
        assert_eq!(resource[..4], [1, 2, 3, 4]);
    }

    #[test]
    fn a_size_past_a_u64_stays_at_its_largest() {
        let mut bytes = [0u8; DESCRIPTION_BYTES];
        bytes[0] = 3;
        bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        bytes[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        bytes[30] = 1;
        let rows = Rows::new(&Description::from_bytes(&bytes), texel(2).unwrap());
        assert_eq!(rows.size(), u64::MAX);
        assert_eq!(rows.subresource(0).unwrap().source_len(u64::MAX, 0), None);
    }
}
