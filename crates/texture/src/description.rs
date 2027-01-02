//! A resource description's fields, as the title passes them.

use std::ops::RangeInclusive;

/// The bytes of a `D3D12_RESOURCE_DESC` up to and including its layout.
/// Its flags follow; the texture computer's description ends here.
pub const DESCRIPTION_BYTES: usize = 48;

/// `D3D12_RESOURCE_DIMENSION_BUFFER` and `_TEXTURE3D`.
const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;
/// The `DXGI_FORMAT`s of depth with stencil: R32G8X24's, R24G8's and the
/// console's own of 16-bit depth.
const WITH_STENCIL: [RangeInclusive<u32>; 3] = [19..=22, 44..=47, 118..=120];

/// What the title asked for, read from a description's bytes. Counts the
/// title left at 0 that mean 1 are 1 here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Description {
    /// `D3D12_RESOURCE_DIMENSION`.
    pub dimension: u32,
    /// The placement alignment asked for, 0 for the default.
    pub alignment: u64,
    /// Texels across, or a buffer's bytes.
    pub width: u64,
    /// Texels down.
    pub height: u32,
    /// A 3D texture's depth, or the slices of an array.
    pub depth_or_array: u16,
    /// 0 asks for the full chain.
    pub mips: u16,
    /// `DXGI_FORMAT`, see [`crate::format::texel`].
    pub format: u32,
    /// Samples a texel.
    pub samples: u32,
    /// The layout field, see [`crate::Layout::from_field`].
    pub layout: u32,
}

impl Description {
    /// Reads the fields at their `D3D12_RESOURCE_DESC` offsets.
    pub fn from_bytes(desc: &[u8; DESCRIPTION_BYTES]) -> Self {
        let u16_at = |o: usize| u16::from_le_bytes([desc[o], desc[o + 1]]);
        let u32_at = |o: usize| u32::from_le_bytes(desc[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(desc[o..o + 8].try_into().unwrap());
        Self {
            dimension: u32_at(0),
            alignment: u64_at(8),
            width: u64_at(16),
            height: u32_at(24).max(1),
            depth_or_array: u16_at(28).max(1),
            mips: u16_at(30),
            format: u32_at(32),
            samples: u32_at(36).max(1),
            layout: u32_at(44),
        }
    }

    /// Whether this is a buffer, not a texture.
    pub fn is_buffer(&self) -> bool {
        self.dimension == BUFFER
    }

    /// Whether this is a 3D texture: its depth halves with each mip.
    pub fn is_3d(&self) -> bool {
        self.dimension == TEXTURE_3D
    }

    /// The mips the texture has: the count asked for, or the full chain
    /// down to one texel (a 3D texture's depth counts as a side).
    pub fn mip_count(&self) -> u32 {
        match self.mips {
            0 => {
                let depth = if self.is_3d() { self.depth_or_array } else { 1 };
                let longest = self.width.max(u64::from(self.height)).max(u64::from(depth));
                64 - longest.max(1).leading_zeros()
            }
            mips => u32::from(mips),
        }
    }

    /// The slices each mip has: an array's, and 1 of a 3D texture, whose
    /// mip is one whole.
    pub fn slice_count(&self) -> u32 {
        match self.is_3d() {
            true => 1,
            false => u32::from(self.depth_or_array),
        }
    }

    /// The planes the format has: depth and stencil lie in two.
    // shortcut: a video format counts as one plane, so a barrier on its
    // second is refused; add their planes once a run binds such a texture.
    pub fn plane_count(&self) -> u32 {
        let stencil = WITH_STENCIL.iter().any(|f| f.contains(&self.format));
        1 + u32::from(stencil)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_are_read_at_their_offsets() {
        // A description from a run's log: a 3D texture, 4 KiB alignment,
        // 1 x 1 x 1, one mip, format 28, layout 0x105.
        let mut bytes = [0u8; DESCRIPTION_BYTES];
        bytes[0] = 4;
        bytes[9] = 0x10;
        bytes[16] = 1;
        bytes[24] = 1;
        bytes[28] = 1;
        bytes[30] = 1;
        bytes[32] = 28;
        bytes[36] = 1;
        bytes[44..46].copy_from_slice(&[0x05, 0x01]);
        let d = Description::from_bytes(&bytes);
        assert_eq!(
            d,
            Description {
                dimension: 4,
                alignment: 0x1000,
                width: 1,
                height: 1,
                depth_or_array: 1,
                mips: 1,
                format: 28,
                samples: 1,
                layout: 0x105,
            }
        );
        assert!(d.is_3d() && !d.is_buffer());
    }

    #[test]
    fn zero_counts_mean_one_and_zero_mips_the_full_chain() {
        let mut bytes = [0u8; DESCRIPTION_BYTES];
        bytes[16..18].copy_from_slice(&300u16.to_le_bytes());
        let d = Description::from_bytes(&bytes);
        assert_eq!((d.height, d.depth_or_array, d.samples), (1, 1, 1));
        // 300, 150, 75, 37, 18, 9, 4, 2, 1.
        assert_eq!(d.mip_count(), 9);
        bytes[16..24].fill(0);
        assert_eq!(Description::from_bytes(&bytes).mip_count(), 1);
        // A 3D texture 1 x 1 x 8 deep has 4 mips; an array of 8 has 1.
        bytes[28] = 8;
        assert_eq!(Description::from_bytes(&bytes).mip_count(), 1);
        bytes[0] = 4;
        assert_eq!(Description::from_bytes(&bytes).mip_count(), 4);
        bytes[30] = 3;
        assert_eq!(Description::from_bytes(&bytes).mip_count(), 3);
    }

    #[test]
    fn depth_with_stencil_has_two_planes_and_a_3d_texture_one_slice() {
        let of = |dimension, format: u32| {
            let mut bytes = [0u8; DESCRIPTION_BYTES];
            bytes[0] = dimension;
            bytes[28] = 6;
            bytes[32] = format as u8;
            Description::from_bytes(&bytes)
        };
        // R32G8X24, R24G8 and the console's D16 S8, each with its views.
        for format in (19..=22).chain(44..=47).chain(118..=120) {
            assert_eq!(of(3, format).plane_count(), 2, "{format}");
        }
        // The formats either side of them, D32_FLOAT and D16_UNORM.
        for format in [18, 23, 43, 48, 117, 121, 40, 55] {
            assert_eq!(of(3, format).plane_count(), 1, "{format}");
        }
        assert_eq!([2, 3, 4].map(|d| of(d, 28).slice_count()), [6, 6, 1]);
    }
}
