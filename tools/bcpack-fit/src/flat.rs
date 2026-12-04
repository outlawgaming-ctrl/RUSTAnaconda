//! Oracle O6, the flat rule. A BC7 subset whose two endpoints decode to
//! the same colour gives every index the same colour. An encoder that
//! takes the lowest index on a tie writes index 0 on every pixel of such a
//! subset; its anchor then needs no endpoint swap, so the rule survives the
//! anchor fix-up. Which pixels share a subset is the partition's choice, so
//! on the mode-0 and mode-2 control codes the anchor rule leaves open, the
//! rule can tell the partitions of one anchor class apart. (In those modes
//! two different endpoint values are at least 8 apart after expansion, so
//! a subset's palette has a repeated colour only when the subset is flat.)
//!
//! On blocks whose state is wholly known (no table entry on either
//! reference chain) this counts:
//! * per mode, on the ruled codes: the blocks with a pixel off index 0 in a
//!   flat subset, and those with such a pixel whose index residual is not
//!   zero (an encoder that keeps its reference's index where any index
//!   will do keeps that weaker rule);
//! * per open code and partition: the same two counts, the blocks'
//!   roughness (the squared colour steps between neighbouring pixels, which
//!   the right partition should keep low), and the blocks on which the
//!   partition alone is the smoothest of those the anchor rule allows.
//!
//! The colours follow the BPTC specification (ARB_texture_compression_bptc;
//! the partition tables below are its `Table.P2` and `Table.P3`, see
//! `CREDITS.md`). Modes 4 and 5 (rotation, two index sets) are not tested.
//! No table value is read.

use crate::anchors::{breaks, tables};
use anaconda_bcpack::bc7::{self, Control, State, Unknown, CHANNEL_BITS, PARTITION_BITS};
use anaconda_bcpack::format;
use anaconda_bcpack::rans::LaneOutput;

/// Subset of each pixel (raster order) in the two-subset partitions:
/// `Table.P2` of the ARB_texture_compression_bptc specification.
pub const P2: [[u8; 16]; 64] = [
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
    [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1],
    [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1],
    [0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0],
    [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
    [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1],
    [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
    [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
    [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0],
    [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
    [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0],
    [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0],
    [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1],
    [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1],
    [0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
    [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
    [0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1],
    [0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0],
    [0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1],
    [0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0],
    [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0],
    [0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1],
    [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1],
    [0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1],
    [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1],
];
/// Subset of each pixel (raster order) in the three-subset partitions:
/// `Table.P3` of the ARB_texture_compression_bptc specification.
pub const P3: [[u8; 16]; 64] = [
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 1, 2, 2, 2, 2],
    [0, 0, 0, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 2, 0, 0, 1, 2, 2, 1, 1, 2, 2, 1, 1],
    [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2],
    [0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2],
    [0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2],
    [0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2],
    [0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 2],
    [0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0, 2, 2, 2, 0],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2],
    [0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0],
    [0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2],
    [0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1],
    [0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2, 0, 2, 2, 2],
    [0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2],
    [0, 0, 0, 0, 1, 1, 0, 0, 2, 2, 1, 0, 2, 2, 1, 0],
    [0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1, 0, 0, 0, 0],
    [0, 0, 1, 2, 0, 0, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2],
    [0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1],
    [0, 0, 2, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 0, 2, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 2, 0, 0, 2, 2, 2, 2, 2],
    [0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1],
    [0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 1, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 2, 2, 2],
    [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 2, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 2, 0, 0, 2, 2, 0, 2, 2, 2],
    [0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0],
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0],
    [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
    [0, 1, 2, 0, 2, 0, 1, 2, 1, 2, 0, 1, 0, 1, 2, 0],
    [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1],
    [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1],
    [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1],
    [0, 0, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2, 1, 1, 2, 2],
    [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 1, 1],
    [0, 2, 2, 0, 1, 2, 2, 1, 0, 2, 2, 0, 1, 2, 2, 1],
    [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 1, 0, 1],
    [0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2],
    [0, 2, 2, 2, 0, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 1],
    [0, 0, 0, 2, 1, 1, 1, 2, 0, 0, 0, 2, 1, 1, 1, 2],
    [0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2],
    [0, 2, 2, 2, 0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2],
    [0, 0, 0, 2, 1, 1, 1, 2, 1, 1, 1, 2, 0, 0, 0, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2],
    [0, 0, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2],
    [0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1],
    [0, 2, 2, 2, 1, 2, 2, 2, 0, 2, 2, 2, 1, 2, 2, 2],
    [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 1, 1, 1, 2, 0, 1, 1, 2, 2, 0, 1, 2, 2, 2, 0],
];

/// The 6-bit interpolation weights of 2-, 3- and 4-bit indices.
const WEIGHTS_2: [u32; 4] = [0, 21, 43, 64];
const WEIGHTS_3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const WEIGHTS_4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// Rule counts on the ruled codes of one mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ruled {
    pub tested: u64,
    /// Blocks with a pixel off index 0 in a flat subset.
    pub breaks: u64,
    /// Blocks with such a pixel whose index residual is not zero.
    pub uncopied: u64,
}

/// One open control code's counts, per partition of its mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenFlat {
    pub code: usize,
    pub mode: u8,
    pub tested: u64,
    pub breaks: Vec<u64>,
    pub uncopied: Vec<u64>,
    /// Sum over the blocks of the squared RGBA steps between neighbours.
    pub roughness: Vec<u64>,
    /// Blocks on which the partition alone is the smoothest of those whose
    /// anchors the block keeps, from even and from odd stores (the split
    /// halves).
    pub wins: Vec<[u64; 2]>,
}

/// O6 over the BC7 chunks read so far.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flat {
    /// Per mode (4 and 5 stay zero).
    pub ruled: [Ruled; 8],
    /// The open codes in rank order.
    pub open: Vec<OpenFlat>,
}

/// An endpoint value of `n` bits (4 to 8) as a byte: the top bits repeat
/// into the low ones.
fn expand(v: u32, n: u8) -> u8 {
    let n = n as u32;
    ((v << (8 - n)) | (v >> (2 * n - 8))) as u8
}

/// Subset `s`'s two decoded RGBA endpoints. The state keeps a mode's
/// p-bit as red's lowest bit; it extends every channel, and mode 1 shares
/// endpoint 0's between both endpoints of a subset (as `bc7::pack`
/// writes it).
fn endpoints(c: Control, st: &State, s: usize) -> [[u8; 4]; 2] {
    let prec = c.precision();
    let bits = CHANNEL_BITS[c.mode as usize];
    let field = |col: usize, p: u8| (st.ep[s][col] >> (8 - p)) as u32;
    let mut out = [[255u8; 4]; 2];
    for (e, colour) in out.iter_mut().enumerate() {
        let pbit = if c.mode == 1 {
            field(0, prec[0]) & 1
        } else {
            field(e, prec[0]) & 1
        };
        for ch in 0..4 {
            if bits[ch] == 0 {
                continue;
            }
            let v = field(2 * ch + e, prec[ch]);
            colour[ch] = match (c.has_pbits(), ch) {
                (false, _) => expand(v, prec[ch]),
                (true, 0) => expand(v & !1 | pbit, prec[0]),
                (true, _) => expand(v << 1 | pbit, prec[ch] + 1),
            };
        }
    }
    out
}

/// A subset's palette for indices of `b` bits, and whether it is flat.
fn palette(c: Control, st: &State, s: usize, b: u8) -> (Vec<[u8; 4]>, bool) {
    let [e0, e1] = endpoints(c, st, s);
    let weights: &[u32] = match b {
        2 => &WEIGHTS_2,
        3 => &WEIGHTS_3,
        _ => &WEIGHTS_4,
    };
    let colours = weights
        .iter()
        .map(|&w| {
            let mut colour = [0u8; 4];
            for ch in 0..4 {
                colour[ch] = (((64 - w) * e0[ch] as u32 + w * e1[ch] as u32 + 32) >> 6) as u8;
            }
            colour
        })
        .collect();
    (colours, e0 == e1)
}

/// The subset of pixel `p` under `c`.
fn subset(c: Control, p: usize) -> usize {
    let q = c.partition as usize & 63;
    match c.subsets() {
        2 => P2[q][p] as usize,
        3 => P3[q][p] as usize,
        _ => 0,
    }
}

/// Block `i`'s set-0 indices, and whether each one's residual is zero.
fn indices(lanes: &LaneOutput, i: usize, b: u8, st: &State) -> [(usize, bool); 16] {
    let codes = bc7::index_codes(lanes, i, 0);
    std::array::from_fn(|p| {
        let ix = (st.ix[0][p] >> (4 - b)) as usize;
        (ix, format::residual(codes[p], b as u32) == 0)
    })
}

/// Under the subsets `of`: (a pixel is off index 0 in a flat subset, one
/// whose residual is not zero is), and the block's roughness.
fn judge(
    palettes: &[(Vec<[u8; 4]>, bool)],
    ix: &[(usize, bool); 16],
    of: impl Fn(usize) -> usize,
) -> (bool, bool, u64) {
    let (mut broken, mut uncopied) = (false, false);
    let mut colour = [[0u8; 4]; 16];
    for (p, &(i, zero)) in ix.iter().enumerate() {
        let (pal, flat) = &palettes[of(p)];
        colour[p] = pal[i];
        if *flat && i != 0 {
            broken = true;
            uncopied |= !zero;
        }
    }
    let step = |a: usize, b: usize| -> u64 {
        (0..4)
            .map(|ch| (colour[a][ch] as i64 - colour[b][ch] as i64).pow(2) as u64)
            .sum()
    };
    let mut rough = 0;
    for y in 0..4 {
        for x in 0..4 {
            let p = 4 * y + x;
            if x < 3 {
                rough += step(p, p + 1);
            }
            if y < 3 {
                rough += step(p, p + 4);
            }
        }
    }
    (broken, uncopied, rough)
}

impl Flat {
    pub fn new() -> Flat {
        let open = bc7::ranked_codes()
            .into_iter()
            .filter(|r| r.2.is_none())
            .map(|(code, mode, _)| {
                let n = 1 << PARTITION_BITS[mode as usize];
                OpenFlat {
                    code,
                    mode,
                    tested: 0,
                    breaks: vec![0; n],
                    uncopied: vec![0; n],
                    roughness: vec![0; n],
                    wins: vec![[0; 2]; n],
                }
            })
            .collect();
        Flat {
            ruled: [Ruled::default(); 8],
            open,
        }
    }

    /// Tests one BC7 chunk's wholly known blocks; `half` (0 or 1) is the
    /// split half of the chunk's store.
    pub fn add(&mut self, lanes: &LaneOutput, half: usize) {
        let (tables, open_at) = tables();
        let (ruled, open) = (&mut self.ruled, &mut self.open);
        bc7::rebuild_with(
            lanes,
            tables,
            |_| {},
            |i, code, c, st, unk| {
                let Some(c) = c else {
                    return;
                };
                if *unk != Unknown::default() || matches!(c.mode, 4 | 5) {
                    return;
                }
                let b = c.index_bits()[0];
                let palettes: Vec<_> = (0..c.subsets()).map(|s| palette(c, st, s, b)).collect();
                let ix = indices(lanes, i, b, st);
                let Some(k) = open_at[code] else {
                    let (broken, uncopied, _) = judge(&palettes, &ix, |p| subset(c, p));
                    let r = &mut ruled[c.mode as usize];
                    r.tested += 1;
                    r.breaks += broken as u64;
                    r.uncopied += uncopied as u64;
                    return;
                };
                let o = &mut open[k];
                o.tested += 1;
                // The smoothest partition the anchors allow, and whether it is alone.
                let mut best: Option<(u64, usize, bool)> = None;
                for q in 0..o.breaks.len() {
                    let cq = Control {
                        partition: q as u8,
                        ..c
                    };
                    let (broken, uncopied, rough) = judge(&palettes, &ix, |p| subset(cq, p));
                    o.breaks[q] += broken as u64;
                    o.uncopied[q] += uncopied as u64;
                    o.roughness[q] += rough;
                    if breaks(cq, st) {
                        continue;
                    }
                    best = match best {
                        Some((r, _, _)) if rough > r => best,
                        Some((r, at, _)) if rough == r => Some((r, at, false)),
                        _ => Some((rough, q, true)),
                    };
                }
                if let Some((_, q, true)) = best {
                    o.wins[q][half] += 1;
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anchors::tests::{set_code, set_index};
    use crate::census::tests::{hand_lanes, set, set_refs};
    use anaconda_bcpack::format::Mode;

    /// The first open code of mode 2.
    fn open_mode_2() -> usize {
        Flat::new()
            .open
            .into_iter()
            .find(|o| o.mode == 2)
            .unwrap()
            .code
    }

    #[test]
    fn the_specification_tables_agree_with_the_anchors() {
        for (q, (p2, p3)) in P2.iter().zip(&P3).enumerate() {
            assert_eq!((p2[0], p3[0]), (0, 0));
            assert_eq!(p2[bc7::ANCHOR_2[q] as usize], 1, "P2 {q}");
            assert_eq!(p3[bc7::ANCHOR_3A[q] as usize], 1, "P3 {q}");
            assert_eq!(p3[bc7::ANCHOR_3B[q] as usize], 2, "P3 {q}");
        }
    }

    #[test]
    fn endpoints_expand_with_their_p_bits() {
        assert_eq!(
            (expand(31, 5), expand(1, 5), expand(0x7F, 7)),
            (255, 8, 255)
        );
        // Mode 6: R0 = 0b1010101 + p-bit 1 (state red 8 bits), G0 = 0b0000001.
        let c = Control {
            mode: 6,
            ..Default::default()
        };
        let mut st = State::default();
        st.ep[0][0] = 0b1010_1011;
        st.ep[0][2] = 0b0000_0010;
        let [e0, _] = endpoints(c, &st, 0);
        assert_eq!(e0[0], 0b1010_1011);
        assert_eq!(e0[1], 0b0000_0011, "G gets the p-bit below its 7 bits");
        // Mode 1 shares endpoint 0's p-bit.
        let c = Control {
            mode: 1,
            ..Default::default()
        };
        let mut st = State::default();
        st.ep[0][0] = 1 << 1; // R0 = 0b0000001 at 7 bits: p-bit 1
        let [e0, e1] = endpoints(c, &st, 0);
        assert_eq!((e0[0], e1[0]), (expand(1, 7), expand(1, 7)));
        assert_eq!((e0[3], e1[3]), (255, 255), "no alpha bits");
    }

    #[test]
    fn a_pixel_in_a_flat_subset_off_index_0_breaks_the_rule() {
        // An open mode-2 code; subset 0 runs R from 0 to 31, subsets 1 and 2
        // are flat (zero). Pixel 5 has index 1: the rule breaks exactly under
        // the partitions that put pixel 5 in subset 1 or 2.
        let code = open_mode_2();
        let mut l = hand_lanes(Mode::Bc7, 1);
        set_code(&mut l, 0, code);
        set(&mut l, 2, 1, format::zigzag(-1));
        set_index(&mut l, 0, 5, 1);
        let mut t = Flat::new();
        t.add(&l, 0);
        let o = t.open.iter().find(|x| x.code == code).unwrap();
        assert_eq!(o.tested, 1);
        for (q, subsets) in P3.iter().enumerate() {
            let broken = (subsets[5] != 0) as u64;
            assert_eq!((o.breaks[q], o.uncopied[q]), (broken, broken), "{q}");
            // Pixel 5 (four neighbours) is R 84 in subset 0, else black.
            let rough = (subsets[5] == 0) as u64 * 4 * 84 * 84;
            assert_eq!(o.roughness[q], rough, "{q}");
        }
        // Every partition that puts pixel 5 in a flat subset is black: no
        // one partition is the smoothest.
        assert_eq!(o.wins, vec![[0; 2]; 64]);
        assert_eq!(t.ruled, [Ruled::default(); 8]);
    }

    #[test]
    fn only_the_smoothest_partition_that_keeps_its_anchors_wins() {
        // Partition 61 alone has subset 0 within pixels {0, 8}. Subset 0 runs
        // R from 0 to 31, subsets 1 and 2 are flat; every pixel outside
        // partition 61's subset 0 has index 1, so only partition 61 shows a
        // black block. Block 1 also gives pixel 12, partition 61's subset-1
        // anchor, index 2 (top bit set): partition 61 is not allowed there.
        assert_eq!(
            (
                bc7::ANCHOR_3A[61],
                (0..16).filter(|&p| P3[61][p] == 0).count()
            ),
            (12, 2)
        );
        let code = open_mode_2();
        let mut l = hand_lanes(Mode::Bc7, 2);
        for i in 0..2 {
            set_code(&mut l, i, code);
            set(&mut l, 2, 2 * i + 1, format::zigzag(-1));
            for p in (0..16).filter(|&p| P3[61][p] != 0) {
                set_index(&mut l, i, p, 1);
            }
        }
        set_index(&mut l, 1, 12, 2);
        let mut t = Flat::new();
        t.add(&l, 0);
        let o = t.open.iter().find(|x| x.code == code).unwrap();
        assert_eq!((o.tested, o.roughness[61]), (2, 0));
        assert_eq!(o.wins[61], [1, 0], "block 1 breaks partition 61's anchors");
        // The same chunk from an odd store counts in the other half.
        t.add(&l, 1);
        let o = t.open.iter().find(|x| x.code == code).unwrap();
        assert_eq!(o.wins[61], [1, 1]);
        for h in 0..2 {
            assert_eq!(
                o.wins.iter().map(|w| w[h]).sum::<u64>(),
                2,
                "one win per block"
            );
        }
    }

    #[test]
    fn ruled_blocks_are_judged_with_their_own_partition() {
        // A ruled mode-7 code (two subsets): subset 0 runs R from 0 up,
        // subset 1 is flat. Index 1 breaks the rule only at a pixel the
        // code's own partition puts in subset 1. Block 2 copies block 1:
        // the break stays, but its residual is zero.
        let (code, _, c) = bc7::ranked_codes().into_iter().find(|r| r.1 == 7).unwrap();
        let q = c.unwrap().partition as usize;
        let in_subset = |s| (0..16).find(|&p| P2[q][p] == s).unwrap();
        // The placeholder partition 0 would put the two pixels elsewhere.
        assert_ne!(P2[0][in_subset(1)], 1);
        let mut l = hand_lanes(Mode::Bc7, 3);
        for i in 0..3 {
            set_code(&mut l, i, code);
        }
        for i in 0..2 {
            set(&mut l, 2, 2 * i + 1, format::zigzag(-1));
        }
        set_index(&mut l, 0, in_subset(0), 1);
        set_index(&mut l, 1, in_subset(1), 1);
        set_refs(&mut l, Mode::Bc7, 2, 1, 1);
        let mut t = Flat::new();
        t.add(&l, 0);
        let expected = Ruled {
            tested: 3,
            breaks: 2,
            uncopied: 1,
        };
        assert_eq!(t.ruled[7], expected);
    }
}
