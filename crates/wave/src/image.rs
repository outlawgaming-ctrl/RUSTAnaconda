//! Image samples: `image_sample` of one level of a 2D image, point
//! filtered (the image sample plan's PR 2).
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
//! The wave does not read texels from memory: it is given the one image
//! level the host binds ([`Image`]), its texels already as single floats,
//! for exactly the T# words it was bound for. So no tiling or texel
//! format is modelled; a format only has to be one the table knows
//! ([`KNOWN_FORMATS`]).
//!
//! A sample is run only when the T# and S# fix its result without a level
//! of detail: one level, the same filter for magnification and
//! minification, and no anisotropy. Anything else would take the level of
//! detail from the quad's other lanes ([`launch::LOD_FROM_QUAD`]). Only
//! the point filter is run, with wrap or clamp-to-last-texel addressing:
//! texel `x = clamp(floor(u * width), 0, width - 1)`, or with wrap
//! `floor(u * width)` modulo the width, in single floats; `y` likewise.
//! That is the one filter definition the lowering writes too. How the
//! console snaps a coordinate to its sub-texel grid is not established,
//! so a shader holding a sample is counted as approximate by the lowering.

use crate::access::first_sgpr;
use crate::{float, launch, Refusal, Wave64, LANES};
use anaconda_rdna::layout::Bits;
use anaconda_rdna::{Instruction, Modifiers, Value};

/// What the interpreter gives an image instruction other than a plain
/// `image_sample` of a 2D image: another opcode, NSA addresses, an empty
/// dmask, 16-bit addresses or data, a status dword, unnormalized
/// coordinates, a 128-bit resource, a cache modifier, or operands of
/// another shape.
pub const FORM: Refusal = Refusal::Unestablished(
    "an image instruction other than image_sample of a 2D image with 32-bit addresses and data",
);
/// What it gives a sample through a T# that is not a 2D image of a known
/// format, or whose channel selects name a reserved select.
pub const TEXTURE_FORM: Refusal = Refusal::Unestablished(
    "an image descriptor other than a 2D image of a known format with named channel selects",
);
/// What it gives a sample through an S# other than point filtering with
/// wrap or clamp-to-last-texel addressing: unnormalized coordinates, a
/// depth compare, a min or max reduction, truncated coordinates, degamma,
/// another clamp or another filter.
pub const SAMPLER_FORM: Refusal = Refusal::Unestablished(
    "a sampler other than point filtering with wrap or clamp-to-last-texel addressing",
);
/// What it gives a sample with a lane active when the wave holds no
/// image for the T# words named, or one whose size is not that of the
/// T#'s level.
pub const NOT_GIVEN: Refusal =
    Refusal::Unestablished("an image sample of an image the wave was not given");

/// The opcode run.
const IMAGE_SAMPLE: &str = "image_sample";
/// The instruction's dim field for a 2D image (`SQ_RSRC_IMG_2D` in the
/// 3-bit field).
const DIM_2D: u8 = 1;
/// SGPRs a T# takes.
const TEXTURE_SGPRS: u8 = 8;
/// SGPRs an S# takes.
const SAMPLER_SGPRS: u8 = 4;
/// Address VGPRs of a 2D sample: u, then v.
const ADDRESSES_2D: u8 = 2;
/// Channels of a texel and of a result.
pub const CHANNELS: usize = 4;

/// A descriptor field: its dword and its bits there.
type Field = (usize, Bits);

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
const FORMAT: Field = (1, Bits::at(20, 9));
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
const BASE_LEVEL: Field = (3, Bits::at(12, 4));
const LAST_LEVEL: Field = (3, Bits::at(16, 4));
const SW_MODE: Field = (3, Bits::at(20, 5));
const TYPE: Field = (3, Bits::at(28, 4));

// The S# fields (`SQ_IMG_SAMP_WORD*`, gfx10.3).
/// `CLAMP_X` and `CLAMP_Y`.
const CLAMP: [Field; 2] = [(0, Bits::at(0, 3)), (0, Bits::at(3, 3))];
const MAX_ANISO_RATIO: Field = (0, Bits::at(9, 3));
const DEPTH_COMPARE_FUNC: Field = (0, Bits::at(12, 3));
const FORCE_UNNORMALIZED: Field = (0, Bits::bit(15));
const MC_COORD_TRUNC: Field = (0, Bits::bit(19));
const FORCE_DEGAMMA: Field = (0, Bits::bit(20));
const TRUNC_COORD: Field = (0, Bits::bit(27));
const FILTER_MODE: Field = (0, Bits::at(29, 2));
const XY_MAG_FILTER: Field = (2, Bits::at(20, 2));
const XY_MIN_FILTER: Field = (2, Bits::at(22, 2));
const MIP_FILTER: Field = (2, Bits::at(26, 2));
const BORDER_COLOR_TYPE: Field = (3, Bits::at(30, 2));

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
/// The image formats a sample is run through.
// shortcut: only the common render target format, until the evidence run
// (plan PR 0) records the formats sampled; add each with its Mesa value.
pub const KNOWN_FORMATS: [u32; 1] = [FORMAT_8_8_8_8_UNORM];
/// `SQ_TEX_WRAP`.
pub const TEX_WRAP: u32 = 0;
/// `SQ_TEX_CLAMP_LAST_TEXEL`.
pub const TEX_CLAMP_LAST_TEXEL: u32 = 2;
/// `SQ_TEX_XY_FILTER_POINT`.
pub const XY_FILTER_POINT: u32 = 0;
/// `SQ_TEX_DEPTH_COMPARE_NEVER`.
const DEPTH_COMPARE_NEVER: u32 = 0;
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

/// A T# read: the fields a sample looks at.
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

    /// Why a sample through this T# is not run: [`TEXTURE_FORM`], or
    /// [`launch::LOD_FROM_QUAD`] for more than one level.
    pub fn check(&self) -> Result<(), Refusal> {
        let named = |sel: &u32| matches!(*sel, SEL_0 | SEL_1 | SEL_X..=SEL_W);
        if self.kind != IMG_2D
            || !KNOWN_FORMATS.contains(&self.format)
            || !self.dst_sel.iter().all(named)
        {
            return Err(TEXTURE_FORM);
        }
        if self.last_level != self.base_level {
            return Err(launch::LOD_FROM_QUAD);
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
    /// `MAX_ANISO_RATIO`: 0 for none.
    pub max_aniso_ratio: u32,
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
            depth_compare: get(&words, DEPTH_COMPARE_FUNC),
            force_unnormalized: set(FORCE_UNNORMALIZED),
            mc_coord_trunc: set(MC_COORD_TRUNC),
            trunc_coord: set(TRUNC_COORD),
            force_degamma: set(FORCE_DEGAMMA),
            filter_mode: get(&words, FILTER_MODE),
            border_color_type: get(&words, BORDER_COLOR_TYPE),
        }
    }

    /// Why a sample through this S# is not run: [`launch::LOD_FROM_QUAD`]
    /// when the filter depends on the level of detail, else
    /// [`SAMPLER_FORM`].
    pub fn check(&self) -> Result<(), Refusal> {
        if self.mag_filter != self.min_filter || self.max_aniso_ratio != 0 {
            return Err(launch::LOD_FROM_QUAD);
        }
        let clamp_run = |clamp: &u32| matches!(*clamp, TEX_WRAP | TEX_CLAMP_LAST_TEXEL);
        // shortcut: point only; bilinear comes when the evidence run (plan
        // PR 0) shows a sampled S# uses it.
        let not_run = [
            self.force_unnormalized,
            self.depth_compare != DEPTH_COMPARE_NEVER,
            self.filter_mode != FILTER_MODE_BLEND,
            self.trunc_coord,
            self.mc_coord_trunc,
            self.force_degamma,
            !self.clamp.iter().all(clamp_run),
            self.mag_filter != XY_FILTER_POINT,
        ];
        if not_run.contains(&true) {
            return Err(SAMPLER_FORM);
        }
        Ok(())
    }
}

/// The texel index along one axis of `size` texels for coordinate
/// `coord` (single-float bits), by addressing `clamp`; [`float::NAN`]
/// for a NaN coordinate, or an infinite one wrapped.
pub fn point(coord: u32, size: u32, clamp: u32) -> Result<u32, Refusal> {
    let size = size as f32;
    let texel = (f32::from_bits(coord) * size).floor();
    let index = match clamp {
        TEX_WRAP => texel.rem_euclid(size),
        _ => texel.clamp(0.0, size - 1.0),
    };
    // A NaN coordinate stays NaN through the clamp.
    if index.is_nan() {
        return Err(float::NAN);
    }
    Ok(index as u32)
}

/// An `image_sample` the interpreter runs: where it reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSample {
    /// The first VGPR written.
    pub vdata: u8,
    /// The result channels written, in order, to `vdata` on: bit `c` for
    /// channel `c`.
    pub dmask: u8,
    /// The VGPR holding u; v is the next.
    pub vaddr: u8,
    /// The T#'s first SGPR.
    pub texture: usize,
    /// The S#'s first SGPR.
    pub sampler: usize,
}

impl ImageSample {
    /// The sample of MIMG instruction `inst`, named `name`, or [`FORM`]
    /// when it is not a plain `image_sample` of a 2D image with a
    /// non-empty dmask.
    ///
    /// NSA addresses, an empty dmask, 16-bit addresses and a status dword
    /// each decode to operands of another shape than one data VGPR per
    /// dmask bit and two address VGPRs in a run, so the operand checks
    /// refuse them; 16-bit data with one channel does not, so it is
    /// refused by its flag.
    pub fn of(inst: &Instruction, name: &str) -> Result<ImageSample, Refusal> {
        let Modifiers::Image(m) = inst.modifiers else {
            return Err(FORM);
        };
        let flags = [m.d16, m.lwe, m.unorm, m.r128, m.glc, m.slc, m.dlc];
        if name != IMAGE_SAMPLE || m.dim != DIM_2D || flags.contains(&true) {
            return Err(FORM);
        }
        let [data, address, texture, sampler] = inst.operands.as_slice() else {
            return Err(FORM);
        };
        let vgprs = |op: &anaconda_rdna::Operand, want: u8| match op.value {
            Value::Vgpr { first, count } if count == want => Ok(first),
            _ => Err(FORM),
        };
        let sgprs = |op: &anaconda_rdna::Operand, want: u8| match op.value {
            Value::Sgpr {
                first,
                count,
                misaligned,
            } if count == want => first_sgpr(first, misaligned),
            _ => Err(FORM),
        };
        Ok(ImageSample {
            vdata: vgprs(data, m.dmask.count_ones() as u8)?,
            dmask: m.dmask,
            vaddr: vgprs(address, ADDRESSES_2D)?,
            texture: sgprs(texture, TEXTURE_SGPRS)?,
            sampler: sgprs(sampler, SAMPLER_SGPRS)?,
        })
    }
}

impl Wave64 {
    /// A MIMG instruction. With no lane active nothing is read, the
    /// descriptors included. Otherwise the S# is checked, then that the
    /// wave holds the image for the T#, then the T#; every active lane's
    /// result is found before any is written, so a refused sample writes
    /// nothing.
    pub(crate) fn image_sample(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        let sample = ImageSample::of(inst, name)?;
        if self.exec == 0 {
            return Ok(());
        }
        let sampler = Sampler::of(std::array::from_fn(|i| self.sgprs[sample.sampler + i]));
        sampler.check()?;
        let t: [u32; 8] = std::array::from_fn(|i| self.sgprs[sample.texture + i]);
        let image = self
            .image
            .as_ref()
            .filter(|image| image.t == t)
            .ok_or(NOT_GIVEN)?;
        let texture = Texture::of(t);
        texture.check()?;
        let (width, height) = (image.width, image.height);
        if (width, height) != texture.level_size()
            || image.texels.len() as u64 != u64::from(width) * u64::from(height)
        {
            return Err(NOT_GIVEN);
        }
        let mut written = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let x = point(self.vgpr(sample.vaddr, lane), width, sampler.clamp[0])?;
            let y = point(self.vgpr(sample.vaddr + 1, lane), height, sampler.clamp[1])?;
            let texel = &image.texels[(y * width + x) as usize];
            let channels = (0..CHANNELS).filter(|c| sample.dmask >> c & 1 == 1);
            for (i, channel) in channels.enumerate() {
                written.push((sample.vdata + i as u8, lane, texture.select(texel, channel)));
            }
        }
        for (reg, lane, value) in written {
            self.set_vgpr(reg, lane, value);
        }
        Ok(())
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
