//! How big a format's texels are. The console's formats are `DXGI_FORMAT`
//! numbers; every one a run has shown so far is a number the PC has too,
//! so a format maps to the host unchanged and only its size is needed.

/// A side of a block format's block, in texels.
pub const BLOCK_TEXELS: u64 = 4;

/// A format's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texel {
    /// Bits a texel.
    pub bits: u32,
    /// Whether texels are stored in 4x4 blocks.
    pub block: bool,
}

impl Texel {
    /// The bytes of one stored element: a texel, or a whole block.
    pub fn element_bytes(&self) -> u32 {
        if self.block {
            self.bits * (BLOCK_TEXELS * BLOCK_TEXELS) as u32 / 8
        } else {
            self.bits / 8
        }
    }

    /// The stored elements along a side of `texels` texels.
    pub fn elements(&self, texels: u64) -> u64 {
        if self.block {
            texels.div_ceil(BLOCK_TEXELS)
        } else {
            texels
        }
    }
}

/// The size of a `DXGI_FORMAT`'s texels, or `None` for a number this table
/// does not hold.
pub fn texel(format: u32) -> Option<Texel> {
    let (bits, block) = match format {
        1..=4 => (128, false),
        5..=8 => (96, false),
        9..=22 => (64, false),
        23..=47 | 67..=69 | 87..=93 => (32, false),
        48..=59 | 85 | 86 | 115 => (16, false),
        60..=65 => (8, false),
        // BC1 and BC4: 8 bytes a block; BC2, 3, 5, 6H and 7: 16.
        70..=72 | 79..=81 => (4, true),
        73..=78 | 82..=84 | 94..=99 => (8, true),
        _ => return None,
    };
    Some(Texel { bits, block })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_are_texels_or_whole_blocks() {
        // R8G8B8A8 (28): 4 bytes a texel, one element a texel.
        let rgba = texel(28).unwrap();
        assert_eq!((rgba.element_bytes(), rgba.elements(10)), (4, 10));
        // BC1 (71): 8 bytes a block; BC7 (98): 16. A partial block is whole.
        let (bc1, bc7) = (texel(71).unwrap(), texel(98).unwrap());
        assert_eq!((bc1.element_bytes(), bc7.element_bytes()), (8, 16));
        assert_eq!(
            (bc1.elements(1), bc1.elements(8), bc1.elements(9)),
            (1, 2, 3)
        );
    }

    #[test]
    fn a_number_outside_the_table_has_no_size() {
        assert_eq!(texel(0), None);
        assert_eq!(texel(66), None);
        assert_eq!(texel(0x1000), None);
    }
}
