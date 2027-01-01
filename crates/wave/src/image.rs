//! Image accesses: `image_sample`, `image_sample_lz`, `image_gather4_lz`,
//! `image_load` and `image_store` of one level of a 2D image (the image
//! sample plan's PR 2 and its second amendment; docs/shader-draw-form.md
//! §12.4 step 84), their address VGPRs in a run or each named (NSA).
//!
//! An image sample names an eight-dword image descriptor (T#) and a
//! four-dword sampler (S#) in SGPRs. Their fields, by the register layout
//! AMD published for gfx10.3 (`SQ_IMG_RSRC_WORD0..7` and
//! `SQ_IMG_SAMP_WORD0..3`, as Mesa's `src/amd/registers/gfx10-rsrc.json`
//! gives them; the values they take as Mesa's `gfx9.json` names them for
//! the same registers): see [`Texture`] and [`Sampler`]. The T#'s width
//! and height hold the size less one and its base address the address
//! shifted right by 8, as Mesa's RADV writes them.
//!
//! The wave does not read texels from memory: it is given each image
//! level the host binds ([`Image`]), its texels already as single floats,
//! for exactly the T# words it was bound for, and an access finds its own
//! by those. So no tiling or texel
//! format is modelled; a format only has to be one the table knows
//! ([`KNOWN_FORMATS`]).
//!
//! An `image_sample` is run only when the T# and S# leave its level of
//! detail nothing to choose: one level (`BASE_LEVEL == LAST_LEVEL`), and a
//! magnification and a minification filter of one kind, point or
//! bilinear (`SQ_TEX_XY_FILTER_BILINEAR` and `_ANISO_BILINEAR` are both
//! bilinear here). The mip filter is then not looked at: the levels it
//! chooses are clamped to the ones available (D3D11.3 functional spec
//! §7.18.10), so with one level any mip blend mixes the base level's
//! result with itself. An S# with an anisotropy ratio other than 1x may
//! still take several taps on that one level (Mesa's `ac_descriptors.c`
//! leaves `ANISO_OVERRIDE` clear, which keeps anisotropy on single-level
//! images), so such a sample runs only where each lane's footprint is
//! isotropic (the D3D11.3 spec's anisotropic ratio, [`isotropic`]). The
//! footprint comes from the quad's lanes where the wave holds them all
//! (coarse differences, helper lanes included); else, where the wave was
//! given its barycentrics' screen derivatives
//! ([`Wave64::give_barycentric_derivatives`]) and each coordinate is the
//! result of a `v_interp_p1_f32` then `v_interp_p2_f32` of one attribute
//! channel on those barycentrics ([`crate::input::Tag`]), from the analytic
//! gradient `P10 * dI + P20 * dJ` ([`derivative`]): a coordinate linear in
//! I and J has exactly that gradient, which the console's quad differences
//! measure up to the rounding of the values differenced. Anything else
//! would take the level of detail from the quad's other lanes
//! ([`launch::LOD_FROM_QUAD`]).
//!
//! Wrap or clamp-to-last-texel addressing. Point: texel
//! `x = clamp(floor(u * width), 0, width - 1)`, or with wrap
//! `floor(u * width)` modulo the width, in single floats; `y` likewise.
//! Bilinear: [`bilinear_taps`] along each axis, then [`bilinear`]. Those
//! are the one filter definition the lowering writes too. How the console
//! snaps a coordinate to its sub-texel grid and rounds its weights is not
//! established, so a shader holding a sample is counted as approximate by
//! the lowering.
//!
//! `image_load`, `image_sample_lz` and `image_gather4_lz` read the T#'s
//! base level, however many follow it: the RDNA 2 ISA guide has a load
//! read the largest level of the view, which its T# table names the base
//! level, and `_LZ` force level 0, which its S# table counts from the base
//! level. Of several levels an S# may still have level 0 be another: it is
//! raised to `MIN_LOD`, and D3D biases a given level too (the spec's
//! §7.18.11), so an S# with one of [`LEVEL_MOVED`] set is then refused.
//! Nothing else of it moves the level: `MAX_LOD` has no sign, so it never
//! lowers one of 0, and at 0 exactly each mip filter takes the base level
//! alone (none always does, point rounds to it, linear gives the next level
//! no weight: §7.18.10). The T#'s own `MIN_LOD` is 0 in every T# the host
//! gives an image for.
//!
//! `image_sample_lz` samples at level of detail 0. An anisotropic S# then
//! takes one tap, as one at a given level does (the D3D11.3 spec's
//! §7.18.11), so no footprint is looked at.
//!
//! `image_gather4_lz` gives one channel, the one its dmask names after the
//! T#'s selects, of the four texels [`bilinear_taps`] names, unblended: to
//! its data VGPRs the lower left, lower right, upper right, then upper left
//! one (the spec's §22.4.2; v grows downwards). The S#'s filter is not
//! looked at.
//!
//! `image_load` and `image_store` take their coordinates as unsigned texel
//! numbers, and no S#. Past the image's edge a load reads 0 in every
//! channel, before the T#'s selects, and a store writes nothing (the spec's
//! §22.4.6 and §22.4.9). The RDNA 2 ISA guide gives neither; that the
//! console does what D3D asks is assumed, not checked on hardware. A store
//! writes a whole texel: the channels its dmask names from its data VGPRs
//! in turn and 0 to the others (the guide's table 41), each made what the
//! format holds of it ([`Kept::stored`]). Like a buffer store it runs only in
//! a wave given writable memory ([`store::READ_ONLY`]), its lanes write in
//! ascending order, and an instruction whose lanes meet at a texel is
//! counted in [`Wave64::lane_order_chosen`]. Only the image the wave was
//! given for the T# changes, not the memory it may lie in.
//!
//! Assumed gathers: `image_gather4_l` and `image_gather4_l_o` of a 2D image,
//! channel x only (dmask 0x1), run in a wave given an assumed result
//! ([`Wave64::gather_assumed`]): each of the four texels gathered is that
//! value, and no image is read ([`ImageGather`]). A cull program gathers
//! from a depth pyramid this way; with no pyramid replayed yet, a compute
//! wave is given [`FAR_DEPTH`], as if the pyramid hid nothing.

use crate::access::first_sgpr;
use crate::fetch::UNORM8_MAX;
use crate::input::{Param, Tag};
use crate::{float, launch, store, Refusal, Wave64, LANES, QUAD_LANES};
use anaconda_rdna::layout::Bits;
use anaconda_rdna::{Instruction, Modifiers, Operand, Value};
use std::collections::BTreeSet;

/// What the interpreter gives an image instruction it does not run:
/// another opcode than [`ImageOp`]'s and the two assumed gathers', another
/// dimension than 2D, an empty dmask, a gather's dmask of several channels,
/// 16-bit addresses or data, a status dword, unnormalized coordinates with
/// a sampler or normalized ones without, a 128-bit resource, a cache
/// modifier, or operands of another shape.
pub const FORM: Refusal = Refusal::Unestablished(
    "an image instruction other than a sample, level-zero sample or gather, load or store of a 2D image with 32-bit addresses and data",
);
/// What it gives a sample through a T# that is not a 2D image of a known
/// format, whose channel selects name a reserved select, or whose last
/// level comes before its base level.
pub const TEXTURE_FORM: Refusal = Refusal::Unestablished(
    "an image descriptor other than a 2D image of a known format with named channel selects and its levels in order",
);
/// What it gives a sample through an S# other than point or bilinear
/// filtering with wrap or clamp-to-last-texel addressing: unnormalized
/// coordinates, a depth compare, a min or max reduction, truncated
/// coordinates, degamma, an anisotropy threshold or bias, another clamp
/// or another filter; and a level-zero read of several levels through one
/// that moves the level ([`LEVEL_MOVED`]).
pub const SAMPLER_FORM: Refusal = Refusal::Unestablished(
    "a sampler other than point or bilinear filtering with wrap or clamp-to-last-texel addressing, or one that moves the level of a level-zero read of several",
);
/// What it gives an `image_store` through a T# of more than one level.
// shortcut: one level, as every image the host binds to store to has; store
// to the base level of several (`image_store`'s entry in the ISA guide) when
// a program is seen to.
pub const LEVELS: Refusal =
    Refusal::Unestablished("an image store to an image of more than one level");
/// What it gives an access with a lane active when the wave holds no
/// image for the T# words named, or one whose size is not that of the
/// T#'s level.
pub const NOT_GIVEN: Refusal =
    Refusal::Unestablished("an image access to an image the wave was not given");
/// What it gives an image gather with a lane active in a wave given no
/// assumed result ([`Wave64::gather_assumed`]): a draw's or a mesh
/// pass's wave.
pub const GATHER_NOT_GIVEN: Refusal =
    Refusal::Unestablished("an image gather in a wave given no assumed result");

/// The bits of +0.0: the far plane of a reversed depth range (near 1.0,
/// far 0.0), what a cleared reversed depth target holds and what the
/// border of a clamp-to-border sampler gives. Every texel a compute
/// wave's gather reads is assumed to hold it, as if the depth pyramid a
/// cull program tests against hid nothing: a box is then culled only by
/// the program's own rules. +0.0, not -0.0: a min of zeros of both signs
/// is refused (`float::SIGNED_ZERO`), and a cull program folds the
/// gathered texels with the +0.0 and 1.0 it already holds.
pub const FAR_DEPTH: u32 = 0;
/// The texels a gather writes, one VGPR each: the 2 by 2 footprint.
pub const GATHER_TEXELS: u8 = 4;

/// What an image access does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageOp {
    /// `image_sample`: filters at the level of detail its lanes' footprint
    /// asks for.
    Sample,
    /// `image_sample_lz`: filters at level 0.
    SampleZero,
    /// `image_gather4_lz`: one channel of the four texels round the
    /// coordinates.
    GatherZero,
    /// `image_load`: the texel the integer coordinates name.
    Load,
    /// `image_store`: writes that texel.
    Store,
}

impl ImageOp {
    /// Whether it reads through an S#, at normalized coordinates.
    pub fn samples(self) -> bool {
        !matches!(self, ImageOp::Load | ImageOp::Store)
    }
}

/// The accesses run.
const OPS: [(&str, ImageOp); 5] = [
    ("image_sample", ImageOp::Sample),
    ("image_sample_lz", ImageOp::SampleZero),
    ("image_gather4_lz", ImageOp::GatherZero),
    ("image_load", ImageOp::Load),
    ("image_store", ImageOp::Store),
];
/// The gathers run, each with its address VGPRs: u, v and the level;
/// the packed offset, then those.
const GATHERS: [(&str, u8); 2] = [("image_gather4_l", 3), ("image_gather4_l_o", 4)];
/// The one channel a gather is run for: x.
const GATHER_DMASK: u8 = 1;
/// The instruction's dim field for a 2D image (`SQ_RSRC_IMG_2D` in the
/// 3-bit field).
const DIM_2D: u8 = 1;
/// SGPRs a T# takes.
const TEXTURE_SGPRS: u8 = 8;
/// SGPRs an S# takes.
const SAMPLER_SGPRS: u8 = 4;
/// Address VGPRs of a 2D access: u, then v.
const ADDRESSES_2D: usize = 2;
/// Channels of a texel and of a result.
pub const CHANNELS: usize = 4;

/// A descriptor field: its dword and its bits there.
pub type Field = (usize, Bits);

/// The value of `field` in descriptor `words`.
fn get(words: &[u32], (word, bits): Field) -> u32 {
    bits.get(words[word])
}

// The T# fields (`SQ_IMG_RSRC_WORD*`, gfx10.3).
/// `BASE_ADDRESS`: the address's bits 39:8.
const BASE_ADDRESS: Field = (0, Bits::at(0, 32));
/// `BASE_ADDRESS_HI`: the address's bits 47:40.
const BASE_ADDRESS_HI: Field = (1, Bits::at(0, 8));
/// The bits `BASE_ADDRESS` drops from the address.
const BASE_ADDRESS_SHIFT: u32 = 8;
/// `FORMAT`; the lowering of a store reads it too.
pub const FORMAT: Field = (1, Bits::at(20, 9));
/// The low bits of the width less one.
const WIDTH_LO: Field = (1, Bits::at(30, 2));
/// The high bits of the width less one, above [`WIDTH_LO`].
const WIDTH_HI: Field = (2, Bits::at(0, 12));
/// The height less one.
const HEIGHT: Field = (2, Bits::at(14, 14));
/// `DST_SEL_X`, `_Y`, `_Z` and `_W`.
const DST_SEL: [Field; CHANNELS] = [
    (3, Bits::at(0, 3)),
    (3, Bits::at(3, 3)),
    (3, Bits::at(6, 3)),
    (3, Bits::at(9, 3)),
];
/// `BASE_LEVEL`; the lowering reads it and [`LAST_LEVEL`] too.
pub const BASE_LEVEL: Field = (3, Bits::at(12, 4));
/// `LAST_LEVEL`, in the dword [`BASE_LEVEL`] is in.
pub const LAST_LEVEL: Field = (BASE_LEVEL.0, Bits::at(16, 4));
const SW_MODE: Field = (3, Bits::at(20, 5));
const TYPE: Field = (3, Bits::at(28, 4));

// The S# fields (`SQ_IMG_SAMP_WORD*`, gfx10.3). The lowering tests the
// public ones too.
/// `CLAMP_X` and `CLAMP_Y`.
pub const CLAMP: [Field; 2] = [(0, Bits::at(0, 3)), (0, Bits::at(3, 3))];
/// `MAX_ANISO_RATIO`.
pub const MAX_ANISO_RATIO: Field = (0, Bits::at(9, 3));
/// `DEPTH_COMPARE_FUNC`.
pub const DEPTH_COMPARE_FUNC: Field = (0, Bits::at(12, 3));
const FORCE_UNNORMALIZED: Field = (0, Bits::bit(15));
const ANISO_THRESHOLD: Field = (0, Bits::at(16, 3));
const MC_COORD_TRUNC: Field = (0, Bits::bit(19));
const FORCE_DEGAMMA: Field = (0, Bits::bit(20));
const ANISO_BIAS: Field = (0, Bits::at(21, 6));
const TRUNC_COORD: Field = (0, Bits::bit(27));
const FILTER_MODE: Field = (0, Bits::at(29, 2));
const MIN_LOD: Field = (1, Bits::at(0, 12));
const LOD_BIAS: Field = (2, Bits::at(0, 14));
const LOD_BIAS_SEC: Field = (2, Bits::at(14, 6));
/// `XY_MAG_FILTER`.
pub const XY_MAG_FILTER: Field = (2, Bits::at(20, 2));
/// `XY_MIN_FILTER`.
pub const XY_MIN_FILTER: Field = (2, Bits::at(22, 2));
const MIP_FILTER: Field = (2, Bits::at(26, 2));
const BORDER_COLOR_TYPE: Field = (3, Bits::at(30, 2));
/// The bits of an S#'s first dword no sample is run with any of set
/// ([`Sampler::check`]).
pub const SAMPLER_NOT_RUN: u32 = FORCE_UNNORMALIZED.1.mask()
    | DEPTH_COMPARE_FUNC.1.mask()
    | FILTER_MODE.1.mask()
    | TRUNC_COORD.1.mask()
    | MC_COORD_TRUNC.1.mask()
    | FORCE_DEGAMMA.1.mask()
    | ANISO_THRESHOLD.1.mask()
    | ANISO_BIAS.1.mask();
/// The dwords of an S#, each with its bits, that may have level of detail 0
/// be another level than the base level: `MIN_LOD`, `LOD_BIAS` and
/// `LOD_BIAS_SEC`.
pub const LEVEL_MOVED: [(usize, u32); 2] = [
    (MIN_LOD.0, MIN_LOD.1.mask()),
    (LOD_BIAS.0, LOD_BIAS.1.mask() | LOD_BIAS_SEC.1.mask()),
];

/// `SQ_RSRC_IMG_2D`.
pub const IMG_2D: u32 = 9;
/// `SQ_SEL_0`.
pub const SEL_0: u32 = 0;
/// `SQ_SEL_1`.
pub const SEL_1: u32 = 1;
/// `SQ_SEL_X`; `SQ_SEL_Y`, `_Z` and `_W` follow it.
pub const SEL_X: u32 = 4;
/// `SQ_SEL_W`.
const SEL_W: u32 = 7;
/// What `SQ_SEL_1` gives: 1.0. Every known format is a float or
/// normalized one.
const ONE: u32 = 0x3f80_0000;
/// `GFX10_FORMAT_8_8_8_8_UNORM`.
pub const FORMAT_8_8_8_8_UNORM: u32 = 56;
/// The image formats a sample is run through: the float and normalized
/// ones of the views served (`anaconda-memory`'s `list::shader_view`,
/// docs/shader-draw-form.md §12.4 step 83), by Mesa's `GFX10_FORMAT_*`
/// values. No store runs to the sRGB and block ones
/// ([`STORED_FORMATS`]).
// shortcut: no integer format, as the host binds a texture of floats and
// an integer one cannot be read through it; add them with a way to read one.
pub const KNOWN_FORMATS: [u32; 23] = [
    1,  // 8_UNORM
    7,  // 16_UNORM
    13, // 16_FLOAT
    14, // 8_8_UNORM
    22, // 32_FLOAT
    23, // 16_16_UNORM
    29, // 16_16_FLOAT
    36, // 10_11_11_FLOAT
    FORMAT_8_8_8_8_UNORM,
    64,  // 32_32_FLOAT
    71,  // 16_16_16_16_FLOAT
    77,  // 32_32_32_32_FLOAT
    130, // 8_8_8_8_SRGB
    169, // BC1_UNORM
    170, // BC1_SRGB
    173, // BC3_UNORM
    174, // BC3_SRGB
    175, // BC4_UNORM
    176, // BC4_SNORM
    177, // BC5_UNORM
    178, // BC5_SNORM
    181, // BC7_UNORM
    182, // BC7_SRGB
];
/// `SQ_TEX_WRAP`.
pub const TEX_WRAP: u32 = 0;
/// `SQ_TEX_CLAMP_LAST_TEXEL`.
pub const TEX_CLAMP_LAST_TEXEL: u32 = 2;
/// `SQ_TEX_XY_FILTER_POINT`.
pub const XY_FILTER_POINT: u32 = 0;
/// `SQ_TEX_XY_FILTER_BILINEAR`.
pub const XY_FILTER_BILINEAR: u32 = 1;
/// `SQ_TEX_XY_FILTER_ANISO_BILINEAR`: bilinear taps, as many as the
/// footprint's anisotropy asks for, up to `MAX_ANISO_RATIO`.
pub const XY_FILTER_ANISO_BILINEAR: u32 = 3;
/// `SQ_TEX_DEPTH_COMPARE_NEVER`: no compare.
pub const DEPTH_COMPARE_NEVER: u32 = 0;
/// `SQ_IMG_FILTER_MODE_BLEND`: no min or max reduction.
const FILTER_MODE_BLEND: u32 = 0;

/// The image one sample reads: the level the host binds for the T#
/// `t`, `width` by `height` texels in rows from the top, each texel's
/// channels as single-float bits.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Image {
    /// The T# words it is bound for.
    pub t: [u32; 8],
    /// Texels in a row.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// The texels, row by row: x, y, z and w channels. Shared, so a
    /// wave cloned per lane does not copy them.
    pub texels: std::sync::Arc<[[u32; CHANNELS]]>,
}

impl Image {
    /// The texel at (`x`, `y`), inside the image.
    fn texel(&self, x: u32, y: u32) -> [u32; CHANNELS] {
        self.texels[(y * self.width + x) as usize]
    }

    /// The texel a load at (`x`, `y`) reads: 0 in every channel past an
    /// edge.
    fn loaded(&self, x: u32, y: u32) -> [u32; CHANNELS] {
        if x < self.width && y < self.height {
            self.texel(x, y)
        } else {
            [0; CHANNELS]
        }
    }

    /// The four texels a gather at coordinates `u` and `v` (single-float
    /// bits) gives by addressing `clamp`, in its result's order: lower left,
    /// lower right, upper right, upper left.
    fn gathered(
        &self,
        u: u32,
        v: u32,
        clamp: [u32; 2],
    ) -> Result<[[u32; CHANNELS]; GATHER_TEXELS as usize], Refusal> {
        let ([left, right], _) = bilinear_taps(u, self.width, clamp[0])?;
        let ([upper, lower], _) = bilinear_taps(v, self.height, clamp[1])?;
        Ok([
            self.texel(left, lower),
            self.texel(right, lower),
            self.texel(right, upper),
            self.texel(left, upper),
        ])
    }
}

/// A T# read: the fields an access looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texture {
    /// The address of the image's first byte.
    pub base: u64,
    /// `IMG_FORMAT` (a `GFX10_FORMAT_*`).
    pub format: u32,
    /// Level 0's width in texels.
    pub width: u32,
    /// Level 0's height in texels.
    pub height: u32,
    /// The select of each result channel (`SQ_SEL_*`).
    pub dst_sel: [u32; CHANNELS],
    /// The first level sampled.
    pub base_level: u32,
    /// The last level sampled.
    pub last_level: u32,
    /// The tiling (swizzle) mode.
    pub sw_mode: u32,
    /// The type (`SQ_RSRC_IMG_*`).
    pub kind: u32,
}

impl Texture {
    /// The fields of T# `words`.
    pub fn of(words: [u32; 8]) -> Texture {
        let base = u64::from(get(&words, BASE_ADDRESS))
            | u64::from(get(&words, BASE_ADDRESS_HI)) << u32::BITS;
        let width_less_one = get(&words, WIDTH_LO) | get(&words, WIDTH_HI) << WIDTH_LO.1.width;
        Texture {
            base: base << BASE_ADDRESS_SHIFT,
            format: get(&words, FORMAT),
            width: width_less_one + 1,
            height: get(&words, HEIGHT) + 1,
            dst_sel: DST_SEL.map(|field| get(&words, field)),
            base_level: get(&words, BASE_LEVEL),
            last_level: get(&words, LAST_LEVEL),
            sw_mode: get(&words, SW_MODE),
            kind: get(&words, TYPE),
        }
    }

    /// The width and height of the base level: each halved per level,
    /// and at least 1.
    pub fn level_size(&self) -> (u32, u32) {
        let at_level = |size: u32| (size >> self.base_level).max(1);
        (at_level(self.width), at_level(self.height))
    }

    /// Why an `image_sample` through this T# is not run: [`TEXTURE_FORM`],
    /// or [`launch::LOD_FROM_QUAD`] for more than one level.
    pub fn check(&self) -> Result<(), Refusal> {
        self.check_op(ImageOp::Sample)
    }

    /// Whether it names more than one level.
    pub fn several_levels(&self) -> bool {
        self.last_level != self.base_level
    }

    /// Why `op` through this T# is not run: [`TEXTURE_FORM`], or for more
    /// than one level [`launch::LOD_FROM_QUAD`] (`image_sample`) or
    /// [`LEVELS`] (`image_store`); for a store also [`TEXTURE_FORM`] for a
    /// format of none of [`STORED_FORMATS`], and [`store::STORE_SELECT`]
    /// unless the select of each channel the format holds is that channel.
    pub fn check_op(&self, op: ImageOp) -> Result<(), Refusal> {
        let named = |sel: &u32| matches!(*sel, SEL_0 | SEL_1 | SEL_X..=SEL_W);
        if self.kind != IMG_2D
            || !KNOWN_FORMATS.contains(&self.format)
            || !self.dst_sel.iter().all(named)
            || self.last_level < self.base_level
        {
            return Err(TEXTURE_FORM);
        }
        if op == ImageOp::Sample && self.several_levels() {
            return Err(launch::LOD_FROM_QUAD);
        }
        if op == ImageOp::Store {
            if self.several_levels() {
                return Err(LEVELS);
            }
            let held = stored_channels(self.format)?.len();
            let in_turn = (SEL_X..).zip(self.dst_sel).take(held);
            if !in_turn.into_iter().all(|(c, sel)| c == sel) {
                return Err(store::STORE_SELECT);
            }
        }
        Ok(())
    }

    /// Channel `channel` of the result for `texel`, by its select.
    fn select(&self, texel: &[u32; CHANNELS], channel: usize) -> u32 {
        match self.dst_sel[channel] {
            SEL_0 => 0,
            SEL_1 => ONE,
            sel => texel[(sel - SEL_X) as usize],
        }
    }
}

/// An S# read: the fields a sample looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampler {
    /// `CLAMP_X` and `CLAMP_Y` (`SQ_TEX_*`).
    pub clamp: [u32; 2],
    /// `XY_MAG_FILTER` (`SQ_TEX_XY_FILTER_*`).
    pub mag_filter: u32,
    /// `XY_MIN_FILTER`.
    pub min_filter: u32,
    /// `MIP_FILTER`.
    pub mip_filter: u32,
    /// `MAX_ANISO_RATIO`: 0 for none (1x), else 2 to the value.
    pub max_aniso_ratio: u32,
    /// `ANISO_THRESHOLD`.
    pub aniso_threshold: u32,
    /// `ANISO_BIAS`.
    pub aniso_bias: u32,
    /// `DEPTH_COMPARE_FUNC`.
    pub depth_compare: u32,
    /// `FORCE_UNNORMALIZED`.
    pub force_unnormalized: bool,
    /// `MC_COORD_TRUNC`.
    pub mc_coord_trunc: bool,
    /// `TRUNC_COORD`.
    pub trunc_coord: bool,
    /// `FORCE_DEGAMMA`.
    pub force_degamma: bool,
    /// `FILTER_MODE`: blend, or a min or max reduction.
    pub filter_mode: u32,
    /// `BORDER_COLOR_TYPE`.
    pub border_color_type: u32,
    /// Whether any of [`LEVEL_MOVED`] is set.
    pub level_moved: bool,
}

impl Sampler {
    /// The fields of S# `words`.
    pub fn of(words: [u32; 4]) -> Sampler {
        let set = |field| get(&words, field) != 0;
        Sampler {
            clamp: CLAMP.map(|field| get(&words, field)),
            mag_filter: get(&words, XY_MAG_FILTER),
            min_filter: get(&words, XY_MIN_FILTER),
            mip_filter: get(&words, MIP_FILTER),
            max_aniso_ratio: get(&words, MAX_ANISO_RATIO),
            aniso_threshold: get(&words, ANISO_THRESHOLD),
            aniso_bias: get(&words, ANISO_BIAS),
            depth_compare: get(&words, DEPTH_COMPARE_FUNC),
            force_unnormalized: set(FORCE_UNNORMALIZED),
            mc_coord_trunc: set(MC_COORD_TRUNC),
            trunc_coord: set(TRUNC_COORD),
            force_degamma: set(FORCE_DEGAMMA),
            filter_mode: get(&words, FILTER_MODE),
            border_color_type: get(&words, BORDER_COLOR_TYPE),
            level_moved: LEVEL_MOVED.iter().any(|&(at, bits)| words[at] & bits != 0),
        }
    }

    /// The filter `op` through this S# runs, given one level, or why it is
    /// not run: [`SAMPLER_FORM`], or for an `image_sample`
    /// [`launch::LOD_FROM_QUAD`] for a magnification filter of another kind
    /// than the minification one. A gather takes a bilinear sample's texels
    /// whatever the filters. An anisotropy ratio other than 1x is checked by
    /// the sample, from the quads ([`Sampler::anisotropic`]).
    pub fn check(&self, op: ImageOp) -> Result<Filter, Refusal> {
        let clamp_run = |clamp: &u32| matches!(*clamp, TEX_WRAP | TEX_CLAMP_LAST_TEXEL);
        // The threshold and bias change how many taps an anisotropic
        // footprint takes, by rules not established: refused, not guessed.
        let not_run = [
            self.force_unnormalized,
            self.depth_compare != DEPTH_COMPARE_NEVER,
            self.filter_mode != FILTER_MODE_BLEND,
            self.trunc_coord,
            self.mc_coord_trunc,
            self.force_degamma,
            self.aniso_threshold != 0,
            self.aniso_bias != 0,
            !self.clamp.iter().all(clamp_run),
        ];
        if not_run.contains(&true) {
            return Err(SAMPLER_FORM);
        }
        if op == ImageOp::GatherZero {
            return Ok(Filter::Bilinear);
        }
        let mag = Filter::of(self.mag_filter).ok_or(SAMPLER_FORM)?;
        let min = Filter::of(self.min_filter).ok_or(SAMPLER_FORM)?;
        match op {
            _ if mag == min => Ok(mag),
            ImageOp::Sample => Err(launch::LOD_FROM_QUAD),
            // Which of the two level 0 itself takes is not established.
            _ => Err(SAMPLER_FORM),
        }
    }

    /// Whether the S# lets an anisotropic footprint take more than one
    /// tap: any ratio other than 1x. Whether the hardware looks at the
    /// ratio for the plain point and bilinear filters too is not
    /// established, so they are held to it as well.
    pub fn anisotropic(&self) -> bool {
        self.max_aniso_ratio != 0
    }
}

/// The filter of a sample that takes one level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// The texel the coordinate falls in ([`point`]).
    Point,
    /// The four texels round it, weighted ([`bilinear`]).
    Bilinear,
}

impl Filter {
    /// The filter of `XY_MAG_FILTER` or `XY_MIN_FILTER` value `xy` on one
    /// level with an isotropic footprint; `None` for the anisotropic
    /// point filter, which is not run.
    fn of(xy: u32) -> Option<Filter> {
        match xy {
            XY_FILTER_POINT => Some(Filter::Point),
            XY_FILTER_BILINEAR | XY_FILTER_ANISO_BILINEAR => Some(Filter::Bilinear),
            _ => None,
        }
    }

    /// The channels of `image` this filter gives at coordinates `u` and
    /// `v` (single-float bits), by addressing `clamp`.
    fn sample(
        self,
        image: &Image,
        u: u32,
        v: u32,
        clamp: [u32; 2],
    ) -> Result<[u32; CHANNELS], Refusal> {
        let texel = |x, y| image.texel(x, y);
        match self {
            Filter::Point => {
                let x = point(u, image.width, clamp[0])?;
                let y = point(v, image.height, clamp[1])?;
                Ok(texel(x, y))
            }
            Filter::Bilinear => {
                let (x, wx) = bilinear_taps(u, image.width, clamp[0])?;
                let (y, wy) = bilinear_taps(v, image.height, clamp[1])?;
                Ok(bilinear(
                    [
                        [texel(x[0], y[0]), texel(x[1], y[0])],
                        [texel(x[0], y[1]), texel(x[1], y[1])],
                    ],
                    wx,
                    wy,
                ))
            }
        }
    }
}

/// What a format keeps of a value stored to one of its channels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kept {
    /// The nearest step of one part in this many, from 0 to 1.
    Step(f32),
    /// A float of 5 exponent bits.
    Small {
        /// Its fraction bits.
        fraction: u32,
        /// Whether it has a sign bit.
        signed: bool,
    },
    /// The single float.
    Single,
}

const UNORM8: Kept = Kept::Step(UNORM8_MAX);
const UNORM16: Kept = Kept::Step(u16::MAX as f32);
const HALF: Kept = Kept::Small {
    fraction: 10,
    signed: true,
};
/// An 11-bit and a 10-bit float.
const SMALL11: Kept = Kept::Small {
    fraction: 6,
    signed: false,
};
const SMALL10: Kept = Kept::Small {
    fraction: 5,
    signed: false,
};

/// The formats an image store is run to, each with its channels: those of
/// [`KNOWN_FORMATS`] Direct3D has an unordered-access view in, which leaves
/// out the sRGB one and the blocks.
pub const STORED_FORMATS: [(u32, &[Kept]); 12] = [
    (1, &[UNORM8]),
    (7, &[UNORM16]),
    (13, &[HALF]),
    (14, &[UNORM8; 2]),
    (22, &[Kept::Single]),
    (23, &[UNORM16; 2]),
    (29, &[HALF; 2]),
    (36, &[SMALL11, SMALL11, SMALL10]),
    (FORMAT_8_8_8_8_UNORM, &[UNORM8; 4]),
    (64, &[Kept::Single; 2]),
    (71, &[HALF; 4]),
    (77, &[Kept::Single; 4]),
];

/// The channels of image format `format` a store writes, or
/// [`TEXTURE_FORM`] for one it is not run to ([`STORED_FORMATS`]).
fn stored_channels(format: u32) -> Result<&'static [Kept], Refusal> {
    let found = STORED_FORMATS.iter().find(|(f, _)| *f == format);
    found.map_or(Err(TEXTURE_FORM), |(_, channels)| Ok(*channels))
}

/// The exponent field of 2^-14, the smallest normal number of a float of 5
/// exponent bits, as single-float bits.
const SMALL_NORMAL: u32 = 0x3880_0000;
/// 2^16, past its largest number, as single-float bits.
const SMALL_LIMIT: u32 = 0x4780_0000;
/// The NaN a store leaves, whichever it is given. D3D keeps that it is a
/// NaN, not its bits, and hosts differ in them.
const STORED_NAN: u32 = 0x7fc0_0000;
const INFINITE: u32 = 0x7f80_0000;

impl Kept {
    /// The single float (bits) a load gives back once `value` is stored.
    ///
    /// The conversions are the D3D11.3 spec's, in single floats, unfused.
    /// A step (§3.2.3.6): a NaN is 0, the value is clamped to 0..=1, scaled
    /// by the steps, 0.5 added and the fraction dropped. The spec lets
    /// hardware be 0.6 of a step off. A small float (§3.2.2): rounded
    /// towards zero, so a number past the largest is the largest, an
    /// infinity and a NaN kept, and with no sign every number below zero 0
    /// (§3.1.6). What the console does is not established: the lowering
    /// counts a store as approximate.
    pub fn stored(self, value: u32) -> u32 {
        let magnitude = value & !float::SIGN;
        match self {
            Kept::Step(steps) => {
                let value = f32::from_bits(value);
                let clamped = if value.is_nan() {
                    0.0
                } else {
                    value.clamp(0.0, 1.0)
                };
                ((clamped * steps + 0.5).floor() / steps).to_bits()
            }
            Kept::Small { .. } if magnitude > INFINITE => STORED_NAN,
            Kept::Small { signed: false, .. } if value != magnitude => 0,
            Kept::Small { fraction, .. } => {
                let dropped = (1 << (f32::MANTISSA_DIGITS - 1 - fraction)) - 1;
                let kept = if magnitude == INFINITE {
                    magnitude
                } else if magnitude >= SMALL_LIMIT {
                    SMALL_LIMIT - 1 - dropped
                } else if magnitude >= SMALL_NORMAL {
                    magnitude & !dropped
                } else {
                    // Below it the numbers are evenly spaced.
                    let steps = f32::from_bits(SMALL_NORMAL).recip() * (1 << fraction) as f32;
                    ((f32::from_bits(magnitude) * steps).floor() / steps).to_bits()
                };
                value & float::SIGN | kept
            }
            Kept::Single => value,
        }
    }
}

/// The texel index along one axis of `size` texels for coordinate
/// `coord` (single-float bits), by addressing `clamp`; [`float::NAN`]
/// for a NaN coordinate, or a wrapped one of [`SNAP_LIMIT`] texels or
/// more, which [`bilinear_taps`] refuses too.
pub fn point(coord: u32, size: u32, clamp: u32) -> Result<u32, Refusal> {
    let size = size as f32;
    let texel = (ftz(f32::from_bits(coord)) * size).floor();
    let wraps = clamp == TEX_WRAP;
    if texel.is_nan() || wraps && texel.abs() >= SNAP_LIMIT {
        return Err(float::NAN);
    }
    Ok(if wraps {
        texel.rem_euclid(size) as u32
    } else {
        texel.clamp(0.0, size - 1.0) as u32
    })
}

/// The bits of fraction a bilinear weight is snapped to: those the D3D11.3
/// functional spec asks of texel addressing (§7.18.16.1,
/// `D3D11_SUBTEXEL_FRACTIONAL_BIT_COUNT`).
pub const SUBTEXEL_BITS: u32 = 8;
/// The sub-texel steps per texel that gives.
const SUBTEXEL_STEPS: f32 = (1 << SUBTEXEL_BITS) as f32;

/// The two texel indices along one axis of `size` texels a bilinear
/// sample at coordinate `coord` (single-float bits) reads, by addressing
/// `clamp`, and the weight of the second; [`float::NAN`] for a NaN
/// coordinate, or a wrapped one too large to snap: a fixed point of
/// magnitude [`SNAP_LIMIT`] or more (infinite included).
///
/// The D3D11.3 functional spec's linear sample addressing (§7.18.8), in
/// this order of single-float operations, none fused: `s = u * size`,
/// then `s - 0.5`; that converted to fixed point with 8 bits of fraction
/// rounding to nearest even (§3.2.4.1's reference conversion),
/// `q = round_ties_even(s * 256)`; the first texel `floor(q / 256)` and
/// the weight `(q - first * 256) / 256`, each step exact. The weight is
/// snapped to 1/256 because the spec's fixed point is what hardware
/// filters with; whether the console keeps more fraction bits is not
/// established. Each index is then wrapped modulo `size` or clamped to
/// `0..size`. With clamping, `s` is first clamped to `-1..=size`: beyond
/// that both texels are the same edge texel whatever the weight, and an
/// infinite coordinate stays finite.
pub fn bilinear_taps(coord: u32, size: u32, clamp: u32) -> Result<([u32; 2], f32), Refusal> {
    let size_f = size as f32;
    let mut scaled = ftz(f32::from_bits(coord)) * size_f - 0.5;
    if clamp != TEX_WRAP {
        // A NaN stays NaN through the clamp.
        scaled = scaled.clamp(-1.0, size_f);
    }
    let fixed = (scaled * SUBTEXEL_STEPS).round_ties_even();
    // Checked after the multiply: a huge wrapped coordinate overflows it.
    // The limit keeps the fixed point a 32-bit integer, so the lowering
    // can snap it in integers.
    if fixed.is_nan() || fixed.abs() >= SNAP_LIMIT {
        return Err(float::NAN);
    }
    let first = (fixed / SUBTEXEL_STEPS).floor();
    let weight = (fixed - first * SUBTEXEL_STEPS) / SUBTEXEL_STEPS;
    let taps = match clamp {
        TEX_WRAP => {
            let x = first.rem_euclid(size_f) as u32;
            [x, (x + 1) % size]
        }
        _ => [first, first + 1.0].map(|t| t.clamp(0.0, size_f - 1.0) as u32),
    };
    Ok((taps, weight))
}

/// The bilinear blend of `texels` (rows top then bottom, each left then
/// right, channels as single-float bits) by weights `wx` of the right
/// and `wy` of the bottom: per channel, `lerp(a, b, w) = a + (b - a) * w`
/// in single floats, unfused, a denormal flushed from each ([`ftz`]; a
/// denormal difference gives a denormal product whatever the weight), along x in each row (`top`, `bottom`),
/// then `lerp(top, bottom, wy)`. That form gives a constant image's
/// finite value exactly (an infinite one gives NaN: `inf - inf`), as the spec's invariants ask (§7.18.16.3); the spec's
/// own sum of four weighted texels need not.
pub fn bilinear(texels: [[[u32; CHANNELS]; 2]; 2], wx: f32, wy: f32) -> [u32; CHANNELS] {
    let lerp = |a: f32, b: f32, w: f32| ftz(ftz(a) + ftz((ftz(b) - ftz(a)) * w));
    let along_x = |row: [[u32; CHANNELS]; 2], c: usize| {
        lerp(f32::from_bits(row[0][c]), f32::from_bits(row[1][c]), wx)
    };
    std::array::from_fn(|c| lerp(along_x(texels[0], c), along_x(texels[1], c), wy).to_bits())
}

/// How far a footprint ratio may be above 1 and still count as
/// isotropic: 2^-10, as the factor [`ISOTROPY_LIMIT`]. It covers the
/// single-float rounding of the coordinates the derivatives are
/// differences of (about 2^-13 of a derivative for a 2048-texel image),
/// and is well inside the 8 bits of fraction the spec asks of a level of
/// detail (§7.18.16.1). How the console rounds its own ratio is not
/// established, so no more is let through. Under the spec's tap count
/// (`ceil` of the ratio) a ratio in (1, 1 + 2^-10] may still take 2 taps
/// on hardware: a near-identical result, within what the lowering already
/// counts as approximate.
pub const ISOTROPY_LIMIT: f32 = 1.0 + 1.0 / 1024.0;

/// The magnitude a bilinear sample's fixed-point coordinate must stay
/// below ([`bilinear_taps`]): 2^31, so it is a 32-bit signed integer.
pub const SNAP_LIMIT: f32 = 2_147_483_648.0;

/// Screen derivatives a wave is given per lane for its barycentrics
/// ([`Wave64::give_barycentric_derivatives`]), in this order: dI/dx,
/// dJ/dx, dI/dy, dJ/dy.
pub const DERIVATIVES: usize = 4;

/// `value` with a denormal flushed to a zero of its sign: what D3D's
/// single-float arithmetic does to every input and result (D3D11.3
/// functional spec §3.1.3.1), so a footprint computed here is the one the
/// lowering's host floats compute.
pub fn ftz(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0f32.copysign(value)
    } else {
        value
    }
}

/// The screen derivative of a coordinate `I * P10 + J * P20 + P0` (a
/// `v_interp_p1_f32` then `v_interp_p2_f32` of one attribute channel)
/// from the barycentrics' derivatives `di` and `dj` along the same
/// screen axis: `P10 * di + P20 * dj`, in single floats, unfused, each
/// input and result flushed ([`ftz`]). The lowering computes it in this
/// order too.
pub fn derivative(p10: f32, p20: f32, di: f32, dj: f32) -> f32 {
    let mul = |a: f32, b: f32| ftz(ftz(a) * ftz(b));
    ftz(mul(p10, di) + mul(p20, dj))
}

/// Whether the footprint with texel-space derivatives `dx` (of u and v
/// along the screen's x) and `dy` is isotropic: by the D3D11.3 functional
/// spec's `ratioOfAnisotropy = squaredLengthMajor / determinant`
/// (§7.18.11), before its clamp to the S#'s maximum, `major <= det *`
/// [`ISOTROPY_LIMIT`], with `major` the larger of the two squared lengths
/// and `det = |dx.u * dy.v - dx.v * dy.u|`. In single floats, unfused, in
/// that order, every input and result flushed ([`ftz`]), so the lowering's
/// host floats give the same answer. The ratio is at least 1, and 1 only
/// for derivatives of equal length at right angles, a circle under any
/// reading of the footprint. A NaN derivative, a zero or NaN determinant
/// and an infinite major length are not isotropic.
pub fn isotropic(dx: [f32; 2], dy: [f32; 2]) -> bool {
    let [dx, dy] = [dx, dy].map(|d| d.map(ftz));
    if dx.iter().chain(&dy).any(|d| d.is_nan()) {
        return false;
    }
    let mul = |a: f32, b: f32| ftz(a * b);
    let squared_length = |d: [f32; 2]| ftz(mul(d[0], d[0]) + mul(d[1], d[1]));
    let major = squared_length(dx).max(squared_length(dy));
    let determinant = ftz(mul(dx[0], dy[1]) - mul(dx[1], dy[0])).abs();
    determinant > 0.0 && major.is_finite() && major <= mul(determinant, ISOTROPY_LIMIT)
}

/// Where an image access's T# is loaded from, when it is one scalar
/// load's run of dwords through a launch SGPR pair: the launch SGPR that
/// holds the address's low half, where the high half comes from, and the
/// byte offset of the T# from the address.
/// The lowering finds it (`anaconda-shader`), and the draw's resolver
/// reads the T# there to bind the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageSite {
    /// The launch SGPR of the address's low half.
    pub sgpr: u8,
    /// Whether the high half is the next launch SGPR; else the program
    /// sets it to 0.
    pub paired: bool,
    /// The T#'s byte offset from that address.
    pub offset: u32,
}

/// One image a program's accesses name: where its T# is loaded from, and
/// how it is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageUse {
    /// Where the T# is loaded from.
    pub site: ImageSite,
    /// Whether the program stores to it, never reads it.
    pub stored: bool,
    /// Whether the program reads it by `image_sample` alone, which runs with
    /// a T# of one mip level ([`Texture::check_op`]).
    pub sampled: bool,
}

/// An image access the interpreter runs: what it does, and where it reads
/// and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageAccess {
    /// What it does.
    pub op: ImageOp,
    /// The first data VGPR: written, or read by a store.
    pub vdata: u8,
    /// The channels read or written, in order, from `vdata` on: bit `c` for
    /// channel `c`. A gather's one bit names the channel gathered.
    pub dmask: u8,
    /// The VGPRs holding u and v, or the texel's x and y.
    pub address: [u8; ADDRESSES_2D],
    /// The T#'s first SGPR.
    pub texture: usize,
    /// The S#'s first SGPR, for an access that samples.
    pub sampler: Option<usize>,
}

impl ImageAccess {
    /// The access of MIMG instruction `inst`, named `name`, or [`FORM`]
    /// when it is not one of a 2D image with a dmask it takes, with no flag
    /// set but, for a load or store, `unorm` (the ISA guide's table 41
    /// has it set for them).
    ///
    /// An empty dmask, 16-bit addresses and a status dword each decode to
    /// operands of another shape than one data VGPR per channel and two
    /// address VGPRs, so the operand checks refuse them; 16-bit data with
    /// one channel does not, so it is refused by its flag.
    pub fn of(inst: &Instruction, name: &str) -> Result<ImageAccess, Refusal> {
        let (_, op) = *OPS.iter().find(|(run, _)| *run == name).ok_or(FORM)?;
        let m = plain_2d(inst, !op.samples())?;
        let (data, address, texture, sampler) = match inst.operands.as_slice() {
            [data, address, texture] if !op.samples() => (data, address, texture, None),
            [data, address, texture, sampler] if op.samples() => {
                (data, address, texture, Some(sgprs(sampler, SAMPLER_SGPRS)?))
            }
            _ => return Err(FORM),
        };
        let channels = m.dmask.count_ones() as u8;
        let data_vgprs = match op {
            ImageOp::GatherZero if channels == 1 => GATHER_TEXELS,
            ImageOp::GatherZero => return Err(FORM),
            _ => channels,
        };
        Ok(ImageAccess {
            op,
            vdata: vgprs(data, data_vgprs)?,
            dmask: m.dmask,
            address: address_2d(address)?,
            texture: sgprs(texture, TEXTURE_SGPRS)?,
            sampler,
        })
    }

    /// The channels its dmask names, in order: the i-th is the i-th data
    /// VGPR's, but for a gather, whose four VGPRs hold the one.
    pub fn channels(&self) -> impl Iterator<Item = usize> {
        let dmask = self.dmask;
        (0..CHANNELS).filter(move |c| dmask >> c & 1 == 1)
    }
}

/// The modifiers of MIMG instruction `inst`, or [`FORM`] unless it is of
/// a 2D image with unnormalized coordinates as `unorm` says and no other
/// flag set: 16-bit data, an LOD warning, a 128-bit resource or a cache
/// modifier.
fn plain_2d(inst: &Instruction, unorm: bool) -> Result<anaconda_rdna::Image, Refusal> {
    let Modifiers::Image(m) = inst.modifiers else {
        return Err(FORM);
    };
    let flags = [m.d16, m.lwe, m.r128, m.glc, m.slc, m.dlc];
    if m.dim != DIM_2D || m.unorm != unorm || flags.contains(&true) {
        return Err(FORM);
    }
    Ok(m)
}

/// The two VGPRs address operand `op` names, in a run or one by one
/// (NSA), else [`FORM`].
fn address_2d(op: &Operand) -> Result<[u8; ADDRESSES_2D], Refusal> {
    match &op.value {
        Value::VgprList(regs) => regs.as_slice().try_into().map_err(|_| FORM),
        _ => {
            // The decoder refuses a run past v255.
            let first = vgprs(op, ADDRESSES_2D as u8)?;
            Ok([first, first + 1])
        }
    }
}

/// The first VGPR of operand `op` when it names `want` in a run, else
/// [`FORM`].
fn vgprs(op: &Operand, want: u8) -> Result<u8, Refusal> {
    match op.value {
        Value::Vgpr { first, count } if count == want => Ok(first),
        _ => Err(FORM),
    }
}

/// The first SGPR of operand `op` when it names `want`, else [`FORM`]
/// (or the alignment's refusal).
fn sgprs(op: &Operand, want: u8) -> Result<usize, Refusal> {
    match op.value {
        Value::Sgpr {
            first,
            count,
            misaligned,
        } if count == want => first_sgpr(first, misaligned),
        _ => Err(FORM),
    }
}

/// An image gather the interpreter runs in a wave given an assumed
/// result: `image_gather4_l` or `image_gather4_l_o` of a 2D image, x
/// only. Only where it writes and its S# are kept: the T#, the
/// coordinates, the level and the offset are not read.
// shortcut: the texels are assumed (`Wave64::gather_assumed`), so the
// gather's texel order, level, offset and border are not modelled; model
// them when the depth pyramid's pass is replayed and its image bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGather {
    /// The first of the [`GATHER_TEXELS`] VGPRs written.
    pub vdata: u8,
    /// The S#'s first SGPR.
    pub sampler: usize,
}

impl ImageGather {
    /// The gather of MIMG instruction `inst`, named `name`, or [`FORM`]
    /// when it is not one of the two run, of a 2D image, with dmask 0x1,
    /// no flag set, four data VGPRs and its address VGPRs in a run. NSA
    /// addresses, 16-bit addresses and a status dword decode to operands
    /// of another shape, so the operand checks refuse them.
    pub fn of(inst: &Instruction, name: &str) -> Result<ImageGather, Refusal> {
        let m = plain_2d(inst, false)?;
        let Some(&(_, addresses)) = GATHERS.iter().find(|(gather, _)| *gather == name) else {
            return Err(FORM);
        };
        if m.dmask != GATHER_DMASK {
            return Err(FORM);
        }
        let [data, address, texture, sampler] = inst.operands.as_slice() else {
            return Err(FORM);
        };
        vgprs(address, addresses)?;
        sgprs(texture, TEXTURE_SGPRS)?;
        Ok(ImageGather {
            vdata: vgprs(data, GATHER_TEXELS)?,
            sampler: sgprs(sampler, SAMPLER_SGPRS)?,
        })
    }
}

/// A texel's place in an image: x, then y.
type Place = [u32; ADDRESSES_2D];

impl Wave64 {
    /// A MIMG instruction: an assumed gather ([`Wave64::image_gather`]),
    /// else an access. A store in a wave whose memory is read-only is
    /// [`store::READ_ONLY`]. With no lane active nothing is read, the
    /// descriptors included. Otherwise the S# is checked, if the access has
    /// one, then that the wave holds the image for the T#, then the T#, then
    /// the S#'s level of detail if the T# has several levels; every active
    /// lane's result is found before any is written, so a refused access
    /// writes nothing.
    pub(crate) fn image_access(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        if let Ok(gather) = ImageGather::of(inst, name) {
            return self.image_gather(&gather);
        }
        let access = ImageAccess::of(inst, name)?;
        if access.op == ImageOp::Store && !self.writable {
            return Err(store::READ_ONLY);
        }
        if self.exec == 0 {
            return Ok(());
        }
        let sampling = match access.sampler {
            None => None,
            Some(at) => {
                let sampler = Sampler::of(std::array::from_fn(|i| self.sgprs[at + i]));
                Some((sampler, sampler.check(access.op)?))
            }
        };
        let t: [u32; 8] = std::array::from_fn(|i| self.sgprs[access.texture + i]);
        let given = self.images.iter().position(|image| image.t == t);
        let given = given.ok_or(NOT_GIVEN)?;
        let image = &self.images[given];
        let texture = Texture::of(t);
        texture.check_op(access.op)?;
        if texture.several_levels() && sampling.is_some_and(|(sampler, _)| sampler.level_moved) {
            return Err(SAMPLER_FORM);
        }
        let (width, height) = (image.width, image.height);
        if (width, height) != texture.level_size()
            || image.texels.len() as u64 != u64::from(width) * u64::from(height)
        {
            return Err(NOT_GIVEN);
        }
        let footprint = |(sampler, _): (Sampler, Filter)| sampler.anisotropic();
        if access.op == ImageOp::Sample && sampling.is_some_and(footprint) {
            self.check_isotropic(access.address, (width, height))?;
        }
        if access.op == ImageOp::Store {
            return self.image_store(&access, given, texture.format);
        }
        let mut written = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let [u, v] = access.address.map(|reg| self.vgpr(reg, lane));
            let results: Vec<u32> = match sampling {
                Some((sampler, _)) if access.op == ImageOp::GatherZero => {
                    let texels = image.gathered(u, v, sampler.clamp)?;
                    let channel = access.channels().next().expect("one channel gathered");
                    let gathered = texels.iter().map(|texel| texture.select(texel, channel));
                    gathered.collect()
                }
                _ => {
                    let texel = match sampling {
                        Some((sampler, filter)) => filter.sample(image, u, v, sampler.clamp)?,
                        None => image.loaded(u, v),
                    };
                    let channels = access.channels();
                    channels.map(|c| texture.select(&texel, c)).collect()
                }
            };
            let results = results.into_iter().enumerate();
            written.extend(results.map(|(i, r)| (access.vdata + i as u8, lane, r)));
        }
        for (reg, lane, value) in written {
            self.set_vgpr(reg, lane, value);
        }
        Ok(())
    }

    /// An `image_store`, `access`, to the wave's image number `given`, its
    /// texels in `format`: every active lane's texel, its channels from the
    /// data VGPRs and 0 where the dmask names none, each as the format holds
    /// it ([`Kept::stored`]), 0 in a channel it lacks; then those inside the image are written, lane 0's
    /// first.
    fn image_store(
        &mut self,
        access: &ImageAccess,
        given: usize,
        format: u32,
    ) -> Result<(), Refusal> {
        let held = stored_channels(format)?;
        let (width, height) = (self.images[given].width, self.images[given].height);
        let mut writes: Vec<(Place, [u32; CHANNELS])> = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let mut texel = [0; CHANNELS];
            for (i, channel) in access.channels().enumerate() {
                texel[channel] = self.vgpr(access.vdata + i as u8, lane);
            }
            for (value, kept) in texel.iter_mut().zip(held) {
                *value = kept.stored(*value);
            }
            texel[held.len()..].fill(0);
            let place @ [x, y] = access.address.map(|reg| self.vgpr(reg, lane));
            if x < width && y < height {
                writes.push((place, texel));
            }
        }
        let places: BTreeSet<Place> = writes.iter().map(|(place, _)| *place).collect();
        self.lane_order_chosen += u64::from(places.len() < writes.len());
        let texels = std::sync::Arc::make_mut(&mut self.images[given].texels);
        for ([x, y], texel) in writes {
            texels[(y * width + x) as usize] = texel;
        }
        Ok(())
    }

    /// An image gather: with no lane active nothing is read. Otherwise an
    /// S# with a depth compare is [`SAMPLER_FORM`] (such a gather gives
    /// each texel's compare result, not the texel), then a wave given no
    /// assumed result is [`GATHER_NOT_GIVEN`]; else each active lane's
    /// four data VGPRs are set to that result. The T#, the coordinates
    /// (a NaN included), the level and the offset are not read.
    fn image_gather(&mut self, gather: &ImageGather) -> Result<(), Refusal> {
        if self.exec == 0 {
            return Ok(());
        }
        let (word, bits) = DEPTH_COMPARE_FUNC;
        if bits.get(self.sgprs[gather.sampler + word]) != DEPTH_COMPARE_NEVER {
            return Err(SAMPLER_FORM);
        }
        let value = self.gather_assumed.ok_or(GATHER_NOT_GIVEN)?;
        let exec = self.exec;
        for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
            for texel in 0..GATHER_TEXELS {
                self.set_vgpr(gather.vdata + texel, lane, value);
            }
        }
        Ok(())
    }
}

impl Wave64 {
    /// [`launch::LOD_FROM_QUAD`] unless the footprint is isotropic
    /// ([`isotropic`]) at every active lane, for coordinates u and v in
    /// VGPRs `address`, on an image of `size` texels: measured
    /// from the lane's quad where the wave holds its lanes, else from the
    /// analytic gradient ([`Wave64::analytic_footprint`]).
    ///
    /// A quad's derivatives are coarse, as Mesa's `ac_build_ddxy` forms
    /// them for the same hardware: along x lane 1 less lane 0, along y
    /// lane 2 less lane 0 (lanes 0, 1, 2 and 3 of a quad are its top
    /// left, top right, bottom left and bottom right pixels), in single
    /// floats, then scaled by the image's width and height. Those lanes
    /// are read whether active or not, as the console reads its helper
    /// lanes. The wave must hold them: a pixel's wave holds the lanes it
    /// was launched with, not its helpers, and a wave that is not a
    /// pixel's has no quads. A held lane outside EXEC holds what the
    /// console's would, since the wave runs its lanes' instructions as the
    /// console does; shortcut: a VGPR never written reads 0 here while the
    /// console's start value is unknown, upgrade by tracking written
    /// lanes if a shader is seen to derive from one.
    fn check_isotropic(
        &self,
        address: [u8; ADDRESSES_2D],
        size: (u32, u32),
    ) -> Result<(), Refusal> {
        let held = if self.pixel_quads {
            self.launched_mask()
        } else {
            0
        };
        let quad_mask = (1 << QUAD_LANES) - 1;
        let quads = (0..LANES).step_by(QUAD_LANES);
        for quad in quads.filter(|quad| self.exec >> quad & quad_mask != 0) {
            let [left, right, below] = [quad, quad + 1, quad + 2];
            let quad_held = [left, right, below]
                .iter()
                .all(|lane| held >> lane & 1 == 1);
            let footprints = if quad_held {
                let coord = |reg: u8, lane: usize| f32::from_bits(self.vgpr(reg, lane));
                let derivative = |lane: usize| {
                    [(address[0], size.0), (address[1], size.1)]
                        .map(|(reg, texels)| (coord(reg, lane) - coord(reg, left)) * texels as f32)
                };
                vec![Some((derivative(right), derivative(below)))]
            } else {
                let active = (quad..quad + QUAD_LANES).filter(|lane| self.exec >> lane & 1 == 1);
                active
                    .map(|lane| self.analytic_footprint(lane, address, size))
                    .collect()
            };
            let all_isotropic = footprints
                .into_iter()
                .all(|footprint| footprint.is_some_and(|(dx, dy)| isotropic(dx, dy)));
            if !all_isotropic {
                return Err(launch::LOD_FROM_QUAD);
            }
        }
        Ok(())
    }

    /// The texel-space derivatives along x and along y of lane `lane`'s
    /// coordinates in VGPRs `address`, on an image of `size` texels, from their analytic gradients ([`derivative`], then
    /// scaled by the size, flushed): `None` unless the wave was given its
    /// barycentrics' derivatives and both registers hold, in that lane, a
    /// p2 result of the p1 chain [`Tag::P2`] names.
    fn analytic_footprint(
        &self,
        lane: usize,
        address: [u8; ADDRESSES_2D],
        size: (u32, u32),
    ) -> Option<([f32; 2], [f32; 2])> {
        let given = self.barycentric_derivatives.as_ref()?[lane].map(f32::from_bits);
        let [di_dx, dj_dx, di_dy, dj_dy] = given;
        let gradient = |reg: u8, texels: u32| {
            let Some(Tag::P2 { attr, chan }) = self.tag(reg, lane) else {
                return None;
            };
            let param = |p| f32::from_bits(self.attribute_param(attr, chan, p, lane));
            let (p10, p20) = (param(Param::P10), param(Param::P20));
            let scaled = |d: f32| ftz(d * texels as f32);
            Some((
                scaled(derivative(p10, p20, di_dx, dj_dx)),
                scaled(derivative(p10, p20, di_dy, dj_dy)),
            ))
        };
        let (u_x, u_y) = gradient(address[0], size.0)?;
        let (v_x, v_y) = gradient(address[1], size.1)?;
        Some(([u_x, v_x], [u_y, v_y]))
    }
}

#[cfg(test)]
mod tests;

/// `RESOURCE_LEVEL` (`SQ_IMG_RSRC_WORD2`), which Mesa sets to 1 for
/// gfx10 and gfx10.3 (`has_desc_resource_level`). The read ignores it.
const RESOURCE_LEVEL: Field = (2, Bits::bit(31));

impl Texture {
    /// The T# words of these fields, at Mesa's gfx10.3 field positions:
    /// [`Texture::of`]'s fields, `RESOURCE_LEVEL` 1, the rest 0 (no
    /// array, no metadata; tuning fields such as `PERF_MOD`, which RADV
    /// sets to 4, left 0, as no hardware reads this T#). A value too wide for its field is cut, so the
    /// words read back as other fields; a caller that must not write such
    /// a T# compares `Texture::of(t.words())` with `t`.
    pub fn words(&self) -> [u32; 8] {
        let mut words = [0; 8];
        let mut put = |(word, bits): Field, value: u32| words[word] = bits.put(words[word], value);
        let base = self.base >> BASE_ADDRESS_SHIFT;
        let width_less_one = self.width.wrapping_sub(1);
        put(BASE_ADDRESS, base as u32);
        put(BASE_ADDRESS_HI, (base >> u32::BITS) as u32);
        put(FORMAT, self.format);
        put(WIDTH_LO, width_less_one);
        put(WIDTH_HI, width_less_one >> WIDTH_LO.1.width);
        put(HEIGHT, self.height.wrapping_sub(1));
        put(RESOURCE_LEVEL, 1);
        for (field, sel) in DST_SEL.into_iter().zip(self.dst_sel) {
            put(field, sel);
        }
        put(BASE_LEVEL, self.base_level);
        put(LAST_LEVEL, self.last_level);
        put(SW_MODE, self.sw_mode);
        put(TYPE, self.kind);
        words
    }
}
