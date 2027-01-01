//! The console's tiled element order, and the copy out of it into rows.
//!
//! Memory is cut into blocks of a power-of-two size, laid out in rows of
//! blocks. Inside a block, each bit of an element's byte offset is the XOR
//! of some bits of its coordinates: that table of bits is the [`Equation`].

use std::fmt;

/// The most offset bits an equation may have: an offset is a `u32`.
const MAX_OFFSET_BITS: usize = 31;
/// The largest element is 16 bytes (a 128-bit texel, or a 16-byte block).
const MAX_ELEMENT_LOG2: u32 = 4;

/// One bit of an offset inside a block: the XOR of the coordinate bits its
/// masks select.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AddressBit {
    /// Bits of x, where x counts bytes along the row (the element's column
    /// times its size), so the bits inside an element are zero.
    pub x: u32,
    /// Bits of the element's row.
    pub y: u32,
    /// Bits of the element's slice.
    pub z: u32,
}

/// How a block orders its bytes: one [`AddressBit`] per offset bit, lowest
/// first. A block is `1 << bits` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Equation {
    bits: Vec<AddressBit>,
}

impl Equation {
    /// An equation of these offset bits, lowest first.
    pub fn new(bits: Vec<AddressBit>) -> Result<Self, TilingError> {
        if bits.is_empty() || bits.len() > MAX_OFFSET_BITS {
            return Err(TilingError::OffsetBits(bits.len()));
        }
        Ok(Self { bits })
    }

    /// The block's size, as a power of two.
    pub fn block_log2(&self) -> u32 {
        self.bits.len() as u32
    }

    /// The offset in its block of the byte at (`x_bytes`, `y`, `z`).
    pub fn offset(&self, x_bytes: u32, y: u32, z: u32) -> u32 {
        self.part(|bit| bit.x & x_bytes) ^ self.part(|bit| bit.y & y) ^ self.part(|bit| bit.z & z)
    }

    /// The offset bits one coordinate gives: XOR is bit by bit, so an
    /// offset is the XOR of each coordinate's part, and a row's part is
    /// worked out once for the row.
    fn part(&self, selected: impl Fn(&AddressBit) -> u32) -> u32 {
        self.bits.iter().enumerate().fold(0, |offset, (i, bit)| {
            offset | (selected(bit).count_ones() & 1) << i
        })
    }
}

/// Why a tiling could not be made or a copy could not be done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilingError {
    /// An equation needs 1 to 31 offset bits.
    OffsetBits(usize),
    /// An element is 1, 2, 4, 8 or 16 bytes.
    ElementSize { element_log2: u32 },
    /// A block's sides are powers of two, in elements, and a row has at
    /// least one block.
    BlockShape {
        block_width: u32,
        block_height: u32,
        pitch_blocks: u32,
    },
    /// Offset bit `bit` lies inside an element, so it may only be that
    /// same bit of x: anything else would start elements off their size.
    SplitsElements { bit: u32 },
    /// A block's elements take more bytes than the equation's block has.
    BlockTooSmall {
        element_bytes: u128,
        block_bytes: u64,
    },
    /// The texture is wider than the row of blocks.
    TooWide { width: u32, pitch: u64 },
    /// The rows are closer together than a row is long.
    RowPitch { row_bytes: u64, row_pitch: usize },
    /// `rows` ends before the last row does.
    RowsLength { needed: u128, len: usize },
    /// The element at (`x`, `y`) lies past the end of the tiled bytes.
    PastEnd {
        x: u32,
        y: u32,
        end: u64,
        len: usize,
    },
}

impl fmt::Display for TilingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::OffsetBits(bits) => {
                write!(
                    f,
                    "an equation of {bits} offset bits; it needs 1 to {MAX_OFFSET_BITS}"
                )
            }
            Self::ElementSize { element_log2 } => write!(
                f,
                "elements of 2^{element_log2} bytes; the largest is 2^{MAX_ELEMENT_LOG2}"
            ),
            Self::BlockShape {
                block_width,
                block_height,
                pitch_blocks,
            } => write!(
                f,
                "blocks of {block_width} x {block_height} elements, {pitch_blocks} to a row: \
                 the sides must be powers of two and a row needs a block"
            ),
            Self::SplitsElements { bit } => write!(
                f,
                "offset bit {bit} lies inside an element and is not bit {bit} of x alone"
            ),
            Self::BlockTooSmall {
                element_bytes,
                block_bytes,
            } => write!(
                f,
                "a block's elements take {element_bytes:#x} bytes, the equation's block has \
                 {block_bytes:#x}"
            ),
            Self::TooWide { width, pitch } => {
                write!(
                    f,
                    "{width} elements across, in rows of blocks {pitch} across"
                )
            }
            Self::RowPitch {
                row_bytes,
                row_pitch,
            } => write!(
                f,
                "rows of {row_bytes:#x} bytes, {row_pitch:#x} bytes apart"
            ),
            Self::RowsLength { needed, len } => {
                write!(
                    f,
                    "the rows take {needed:#x} bytes, the buffer has {len:#x}"
                )
            }
            Self::PastEnd { x, y, end, len } => write!(
                f,
                "the element at ({x}, {y}) ends at {end:#x}, past the {len:#x} tiled bytes"
            ),
        }
    }
}

impl std::error::Error for TilingError {}

/// Each of `count` rows' number and its first `row_bytes` bytes, row `n` at
/// `n * row_pitch` in `rows`; `rows` ends with the last of them or later.
pub(crate) fn row_slices(
    rows: &mut [u8],
    row_pitch: usize,
    row_bytes: u64,
    count: u32,
) -> Result<impl Iterator<Item = (u32, &mut [u8])>, TilingError> {
    if (row_pitch as u64) < row_bytes {
        return Err(TilingError::RowPitch {
            row_bytes,
            row_pitch,
        });
    }
    // u128: 2^32 rows of 2^32 elements of 16 bytes do not fit a u64.
    let needed = count.checked_sub(1).map_or(0, |last| {
        u128::from(last) * row_pitch as u128 + u128::from(row_bytes)
    });
    if (rows.len() as u128) < needed {
        return Err(TilingError::RowsLength {
            needed,
            len: rows.len(),
        });
    }
    // Only empty rows may be 0 apart, and a chunk may not be 0 long.
    Ok((0..count)
        .zip(rows.chunks_mut(row_pitch.max(1)))
        .map(move |(n, row)| (n, &mut row[..row_bytes as usize])))
}

/// One slice of one mip in tiled order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tiling {
    equation: Equation,
    element_log2: u32,
    block_width: u32,
    block_height: u32,
    pitch_blocks: u32,
}

impl Tiling {
    /// A tiling of `1 << element_log2`-byte elements in blocks of
    /// `block_width` x `block_height` elements, `pitch_blocks` to a row.
    pub fn new(
        equation: Equation,
        element_log2: u32,
        block_width: u32,
        block_height: u32,
        pitch_blocks: u32,
    ) -> Result<Self, TilingError> {
        if element_log2 > MAX_ELEMENT_LOG2 {
            return Err(TilingError::ElementSize { element_log2 });
        }
        if !block_width.is_power_of_two() || !block_height.is_power_of_two() || pitch_blocks == 0 {
            return Err(TilingError::BlockShape {
                block_width,
                block_height,
                pitch_blocks,
            });
        }
        for (bit, in_element) in (0..element_log2).zip(&equation.bits) {
            let x_alone = AddressBit {
                x: 1 << bit,
                ..Default::default()
            };
            if *in_element != x_alone {
                return Err(TilingError::SplitsElements { bit });
            }
        }
        // In powers of two: the sides are, and a product could overflow.
        let elements_log2 = block_width.trailing_zeros() + block_height.trailing_zeros();
        if elements_log2 + element_log2 > equation.block_log2() {
            return Err(TilingError::BlockTooSmall {
                element_bytes: 1 << (elements_log2 + element_log2),
                block_bytes: 1 << equation.block_log2(),
            });
        }
        Ok(Self {
            equation,
            element_log2,
            block_width,
            block_height,
            pitch_blocks,
        })
    }

    /// The byte offset, from the start of the slice's tiled bytes, of the
    /// element at (`x`, `y`) of slice `z`.
    pub fn offset(&self, x: u32, y: u32, z: u32) -> u64 {
        self.block_base(x, y) + u64::from(self.equation.offset(x << self.element_log2, y, z))
    }

    /// The start of the block holding (`x`, `y`).
    fn block_base(&self, x: u32, y: u32) -> u64 {
        let block = u64::from(y / self.block_height) * u64::from(self.pitch_blocks)
            + u64::from(x / self.block_width);
        block << self.equation.block_log2()
    }

    /// Copies slice `z`'s `width` x `height` elements out of `tiled` into
    /// `rows`, row `n` at `n * row_pitch`; the bytes between rows are left
    /// as they are. `tiled` starts where the slice's blocks start; `rows`
    /// ends with the last row's bytes or later.
    pub fn to_rows(
        &self,
        tiled: &[u8],
        z: u32,
        width: u32,
        height: u32,
        rows: &mut [u8],
        row_pitch: usize,
    ) -> Result<(), TilingError> {
        let pitch = u64::from(self.pitch_blocks) * u64::from(self.block_width);
        if u64::from(width) > pitch {
            return Err(TilingError::TooWide { width, pitch });
        }
        let element = 1usize << self.element_log2;
        let row_bytes = u64::from(width) << self.element_log2;
        let rows = row_slices(rows, row_pitch, row_bytes, height)?;
        let columns: Vec<u32> = (0..width)
            .map(|x| self.equation.part(|bit| bit.x & (x << self.element_log2)))
            .collect();
        for (y, row) in rows {
            let row_part = self.equation.offset(0, y, z);
            for ((x, column), out) in (0..width).zip(&columns).zip(row.chunks_exact_mut(element)) {
                let start = self.block_base(x, y) + u64::from(column ^ row_part);
                let end = start + element as u64;
                let from = usize::try_from(start)
                    .ok()
                    .and_then(|start| tiled.get(start..start + element))
                    .ok_or(TilingError::PastEnd {
                        x,
                        y,
                        end,
                        len: tiled.len(),
                    })?;
                out.copy_from_slice(from);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 256-byte block of 8 x 8 four-byte elements in Z order: offset bits
    /// 0 and 1 are inside the element, then y0, x0, y1, x1, y2, x2 of the
    /// element's coordinates (x's bits sit two higher, as x counts bytes).
    fn z_order() -> Equation {
        let x = |bit: u32| AddressBit {
            x: 1 << bit,
            ..Default::default()
        };
        let y = |bit: u32| AddressBit {
            y: 1 << bit,
            ..Default::default()
        };
        Equation::new(vec![x(0), x(1), y(0), x(2), y(1), x(3), y(2), x(4)]).unwrap()
    }

    fn z_order_tiling(pitch_blocks: u32) -> Tiling {
        Tiling::new(z_order(), 2, 8, 8, pitch_blocks).unwrap()
    }

    /// The element's own coordinates as its four bytes.
    fn element(x: u32, y: u32, z: u32) -> [u8; 4] {
        [x as u8, y as u8, z as u8, 0xa5]
    }

    /// Tiled bytes holding `element(x, y, z)` at each element's offset.
    fn tiled(tiling: &Tiling, z: u32, width: u32, height: u32, len: usize) -> Vec<u8> {
        let mut bytes = vec![0xee; len];
        for y in 0..height {
            for x in 0..width {
                let at = tiling.offset(x, y, z) as usize;
                bytes[at..at + 4].copy_from_slice(&element(x, y, z));
            }
        }
        bytes
    }

    #[test]
    fn an_offset_is_the_block_s_start_and_the_equation_s_bits() {
        let tiling = z_order_tiling(2);
        assert_eq!(tiling.offset(0, 0, 0), 0);
        assert_eq!(tiling.offset(1, 0, 0), 0b1000);
        assert_eq!(tiling.offset(0, 1, 0), 0b0100);
        // (3, 5): y0, x0, x1 and y2 are set.
        assert_eq!(tiling.offset(3, 5, 0), 0x6c);
        // (11, 5) is (3, 5) of the next block; (3, 13) of the next row's.
        assert_eq!(tiling.offset(11, 5, 0), 0x16c);
        assert_eq!(tiling.offset(3, 13, 0), 0x26c);
        assert_eq!(z_order_tiling(5).offset(3, 13, 0), 0x56c);
    }

    #[test]
    fn a_bit_is_the_xor_of_every_coordinate_bit_it_names() {
        // Bit 0: x0 ^ x3 ^ y1 ^ z2. Bit 1: z0 alone.
        let equation = Equation::new(vec![
            AddressBit {
                x: 0b1001,
                y: 0b10,
                z: 0b100,
            },
            AddressBit {
                z: 1,
                ..Default::default()
            },
        ])
        .unwrap();
        assert_eq!(equation.block_log2(), 2);
        for (x, y, z, offset) in [
            (0, 0, 0, 0),
            (1, 0, 0, 1),
            (9, 0, 0, 0),
            (9, 2, 0, 1),
            (9, 2, 4, 0),
            (8, 2, 4, 1),
            (8, 2, 5, 3),
            (6, 5, 3, 2),
        ] {
            assert_eq!(equation.offset(x, y, z), offset, "({x}, {y}, {z})");
        }
    }

    #[test]
    fn tiled_elements_come_out_as_rows() {
        // 13 x 11 does not fill its blocks, and the row of blocks is wider
        // than the texture.
        let (tiling, width, height) = (z_order_tiling(3), 13, 11);
        let bytes = tiled(&tiling, 0, width, height, 2 * 3 * 256);
        let mut rows = vec![0; (width * height * 4) as usize];
        tiling
            .to_rows(&bytes, 0, width, height, &mut rows, 13 * 4)
            .unwrap();
        let expected: Vec<u8> = (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| element(x, y, 0)))
            .collect();
        assert_eq!(rows, expected);
        // Rows 64 bytes apart, and a buffer that goes on past the last:
        // the bytes that are not a row's stay as they were.
        let mut apart = vec![0x77; 11 * 64];
        tiling
            .to_rows(&bytes, 0, width, height, &mut apart, 64)
            .unwrap();
        for (row, expected) in apart.chunks(64).zip(expected.chunks(13 * 4)) {
            assert_eq!(row[..13 * 4], *expected);
            assert_eq!(row[13 * 4..], [0x77; 12]);
        }
    }

    #[test]
    fn a_slice_s_number_reaches_the_equation() {
        // A 4 x 4 x 4 block of one-byte elements: x0 x1 y0 y1 z0 z1.
        let bit = |x, y, z| AddressBit { x, y, z };
        let equation = Equation::new(vec![
            bit(1, 0, 0),
            bit(2, 0, 0),
            bit(0, 1, 0),
            bit(0, 2, 0),
            bit(0, 0, 1),
            bit(0, 0, 2),
        ])
        .unwrap();
        let tiling = Tiling::new(equation, 0, 4, 4, 1).unwrap();
        let bytes: Vec<u8> = (0..64).collect();
        let mut rows = [0; 16];
        tiling.to_rows(&bytes, 2, 4, 4, &mut rows, 4).unwrap();
        assert_eq!(rows.to_vec(), (32..48).collect::<Vec<u8>>());
    }

    #[test]
    fn tiled_bytes_that_end_early_are_an_error_naming_the_element() {
        let (tiling, width, height) = (z_order_tiling(1), 8, 8);
        let bytes = tiled(&tiling, 0, width, height, 256);
        let mut rows = vec![0; 256];
        assert_eq!(
            tiling.to_rows(&bytes, 0, width, height, &mut rows, 32),
            Ok(())
        );
        // One byte short: the last element of the block, (7, 7), is cut.
        assert_eq!(
            tiling.to_rows(&bytes[..255], 0, width, height, &mut rows, 32),
            Err(TilingError::PastEnd {
                x: 7,
                y: 7,
                end: 256,
                len: 255
            })
        );
        assert_eq!(
            tiling.to_rows(&[], 0, 1, 1, &mut rows[..4], 4),
            Err(TilingError::PastEnd {
                x: 0,
                y: 0,
                end: 4,
                len: 0
            })
        );
    }

    #[test]
    fn a_copy_that_does_not_fit_is_refused() {
        let tiling = z_order_tiling(2);
        let bytes = vec![0; 512];
        assert_eq!(
            tiling.to_rows(&bytes, 0, 17, 1, &mut [0; 68], 68),
            Err(TilingError::TooWide {
                width: 17,
                pitch: 16
            })
        );
        // Three rows, each 80 bytes after the last, end at 2 * 80 + 64.
        for (height, row_pitch, needed) in [(1, 64, 64), (3, 80, 224)] {
            let copy = |len| tiling.to_rows(&bytes, 0, 16, height, &mut vec![0; len], row_pitch);
            for len in [0, needed - 1] {
                assert_eq!(
                    copy(len),
                    Err(TilingError::RowsLength {
                        needed: needed as u128,
                        len
                    })
                );
            }
            assert_eq!((copy(needed), copy(needed + 1)), (Ok(()), Ok(())));
        }
        assert_eq!(
            tiling.to_rows(&bytes, 0, 16, 2, &mut [0; 512], 63),
            Err(TilingError::RowPitch {
                row_bytes: 64,
                row_pitch: 63
            })
        );
        // 2^30 x 2^30 sixteen-byte elements are 2^64 bytes, not 0.
        let x = |bit: u32| AddressBit {
            x: 1 << bit,
            ..Default::default()
        };
        let huge = Tiling::new(
            Equation::new((0..4).map(x).collect()).unwrap(),
            4,
            1,
            1,
            1 << 30,
        );
        assert_eq!(
            huge.unwrap()
                .to_rows(&[], 0, 1 << 30, 1 << 30, &mut [], 1 << 34),
            Err(TilingError::RowsLength {
                needed: 1u128 << 64,
                len: 0
            })
        );
        // No elements: nothing to copy, even from no bytes.
        assert_eq!(tiling.to_rows(&[], 0, 0, 5, &mut [], 0), Ok(()));
        assert_eq!(tiling.to_rows(&[], 0, 5, 0, &mut [], 20), Ok(()));
    }

    #[test]
    fn a_tiling_that_cannot_be_is_refused() {
        assert_eq!(Equation::new(vec![]), Err(TilingError::OffsetBits(0)));
        assert_eq!(
            Equation::new(vec![AddressBit::default(); 32]),
            Err(TilingError::OffsetBits(32))
        );
        assert!(Equation::new(vec![AddressBit::default(); 31]).is_ok());
        assert_eq!(
            Tiling::new(z_order(), 5, 8, 8, 1),
            Err(TilingError::ElementSize { element_log2: 5 })
        );
        for (block_width, block_height, pitch_blocks) in [(0, 8, 1), (8, 6, 1), (8, 8, 0)] {
            assert_eq!(
                Tiling::new(z_order(), 2, block_width, block_height, pitch_blocks),
                Err(TilingError::BlockShape {
                    block_width,
                    block_height,
                    pitch_blocks
                })
            );
        }
        // Offset bit 1 is inside a four-byte element; here it is a bit of y.
        let mut bits = vec![AddressBit::default(); 8];
        bits[0].x = 1;
        bits[1].y = 1;
        assert_eq!(
            Tiling::new(Equation::new(bits).unwrap(), 2, 8, 8, 1),
            Err(TilingError::SplitsElements { bit: 1 })
        );
        // Sides whose product of bytes passes a u64 are still too big.
        assert_eq!(
            Tiling::new(z_order(), 2, 1 << 31, 1 << 31, 1),
            Err(TilingError::BlockTooSmall {
                element_bytes: 1u128 << 64,
                block_bytes: 256
            })
        );
        // 16 x 8 four-byte elements are 512 bytes; the block has 256.
        assert_eq!(
            Tiling::new(z_order(), 2, 16, 8, 1),
            Err(TilingError::BlockTooSmall {
                element_bytes: 512,
                block_bytes: 256
            })
        );
    }
}
