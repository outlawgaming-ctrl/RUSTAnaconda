//! The copies of a list, as pure logic (docs/shader-draw-form.md §9.2).
//!
//! **Buffers**, slot 15 (§9.9 step 11). The slot reads as
//! `CopyBufferRegion(dst, u64 dst offset, src, u64 src
//! offset, u64 bytes)` (run 143 logged 64 calls, every one unserved).
//! Every logged source and destination is a buffer the device made over
//! title memory, so the copy is title memory to title memory: the api side
//! checks a call with [`BufferCopy::checked`] and records it, and the
//! queue makes it on the CPU at the execute, before the replay.
//!
//! **Textures**, slot 86, `CopyResource(dst, src)`, and slot 85,
//! `CopyTextureRegion(dst location, u32 x, y, z, src location, box)`
//! (§12.4 step 128). The texels are in the host's own textures, so replay
//! hands a [`TextureCopy`] to the host in command order, once
//! [`TextureCopy::refusal`] says it is of a form run 334 logged: a whole
//! texture onto one of its size, or one whole subresource onto another.

use super::barrier::{PartCounts, Parts, EVERY_SUBRESOURCE};
use super::replay::{TargetParts, Unresolved};
use super::resolve::resource_description;
use super::shader_view::{family, Viewed};
use super::target::{TargetKind, RESOURCE_TEXTURE1D, RESOURCE_TEXTURE3D};
use super::view::{in_resource, RESOURCE_DESC_BYTES};
use super::{u32_at, u64_at};
use anaconda_texture::Description;
use std::collections::{BTreeSet, HashSet};
use std::fmt;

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

/// The bytes read of a location slot 85 points at, a
/// `D3D12_TEXTURE_COPY_LOCATION`: up to its subresource index.
pub const LOCATION_BYTES: usize = in_location::SUBRESOURCE + 4;

/// Field offsets in a location.
mod in_location {
    pub const RESOURCE: usize = 0x00;
    pub const TYPE: usize = 0x08;
    pub const SUBRESOURCE: usize = 0x10;
}

/// `D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX`.
const SUBRESOURCE_INDEX: u32 = 0;

/// The bytes a recorded copy keeps of each of its two resources: the
/// object's address, its memory's and its description.
const RESOURCE_ENTRY_BYTES: usize = 2 * 8 + RESOURCE_DESC_BYTES;

/// What a copy between two textures copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Copied {
    /// Every subresource (slot 86).
    Whole,
    /// One whole subresource onto another, by D3D12's numbers (slot 85).
    One { dst: u32, src: u32 },
    /// A part no logged call names (slot 85): with a box or an offset, or
    /// a location that is rows in a buffer.
    Part,
}

impl Copied {
    /// What a slot 85 call copies, from its two locations
    /// ([`LOCATION_BYTES`] each), its `x`, `y` and `z`, and whether it
    /// passes a box.
    pub fn region(dst: &[u8], at: [u32; 3], src: &[u8], boxed: bool) -> Copied {
        let index = |location: &[u8]| {
            (u32_at(location, in_location::TYPE) == SUBRESOURCE_INDEX)
                .then(|| u32_at(location, in_location::SUBRESOURCE))
        };
        match (index(dst), index(src)) {
            (Some(dst), Some(src)) if at == [0; 3] && !boxed => Copied::One { dst, src },
            _ => Copied::Part,
        }
    }
}

/// The resource a location names.
pub fn location_resource(location: &[u8]) -> u64 {
    u64_at(location, in_location::RESOURCE)
}

/// A mip level and the slice it is of.
pub type Level = (u32, u32);

/// A copy between two textures, as the list recorded it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureCopy {
    pub dst: Viewed,
    pub src: Viewed,
    pub copied: Copied,
}

/// Why a copy into a texture is not one replay makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyRefusal {
    /// [`Copied::Part`].
    Part,
    /// A resource onto itself, or a subresource onto itself, which D3D12
    /// does not take. One onto another of its resource is taken.
    Itself,
    /// One is a buffer, or the two differ in dimension, samples or, for
    /// what is copied, in size, slices or levels.
    Size,
    /// Their formats are of two families ([`family`]).
    Format,
    /// One only is a depth texture, or one subresource of a depth texture is
    /// copied: it may be one plane of two, and what the host knows of a
    /// level is of both.
    Depth,
    /// A subresource one of them lacks, or one of a second plane.
    Subresource,
}

impl fmt::Display for CopyRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            CopyRefusal::Part => "a box, an offset or rows in a buffer",
            CopyRefusal::Itself => "onto itself",
            CopyRefusal::Size => "the two are not textures of one size",
            CopyRefusal::Format => "their formats are of two families",
            CopyRefusal::Depth => "one only is a depth texture, or a subresource of one is copied",
            CopyRefusal::Subresource => "a subresource out of range or of a second plane",
        })
    }
}

impl TextureCopy {
    /// The bytes a list keeps of a copy into `dst` from `src`; `None` when
    /// `dst` is no texture, as nothing follows what reads a buffer, so the
    /// call is left unserved and marks its list.
    pub fn recorded(dst: &Viewed, src: &Viewed) -> Option<Vec<u8>> {
        is_texture(&resource_description(&dst.desc)).then_some(())?;
        let entry = |of: &Viewed| {
            let words = [of.resource, of.address].map(u64::to_le_bytes);
            [words.as_flattened(), &of.desc].concat()
        };
        Some([entry(dst), entry(src)].concat())
    }

    /// The copy of `copied` between the two resources `entries` keeps
    /// ([`TextureCopy::recorded`]).
    pub fn of(entries: &[u8], copied: Copied) -> Option<TextureCopy> {
        (entries.len() == 2 * RESOURCE_ENTRY_BYTES).then_some(())?;
        let (dst, src) = entries.split_at(RESOURCE_ENTRY_BYTES);
        let of = |entry: &[u8]| {
            Some(Viewed {
                resource: u64_at(entry, 0),
                address: u64_at(entry, 8),
                desc: entry[16..].try_into().ok()?,
            })
        };
        Some(TextureCopy {
            dst: of(dst)?,
            src: of(src)?,
            copied,
        })
    }

    /// Why replay does not make the copy whatever the host holds of the
    /// two, or `None` for one it makes.
    pub fn refusal(&self) -> Option<CopyRefusal> {
        let [dst, src] = self.descriptions();
        let of_both = |of: fn(&Description) -> u32| of(&dst) == of(&src);
        let one_kind = of_both(|d| d.dimension) && of_both(|d| d.samples);
        if self.copied == Copied::Part {
            return Some(CopyRefusal::Part);
        }
        let apart = matches!(self.copied, Copied::One { dst, src } if dst != src);
        if self.dst.resource == self.src.resource && !apart {
            return Some(CopyRefusal::Itself);
        }
        if !is_texture(&src) || !one_kind {
            return Some(CopyRefusal::Size);
        }
        let one_size = match self.copied {
            Copied::One { dst: to, src: from } => {
                if to >= subresources(&dst) || from >= subresources(&src) {
                    return Some(CopyRefusal::Subresource);
                }
                level_size(&dst, to) == level_size(&src, from)
            }
            _ => {
                of_both(Description::mip_count)
                    && of_both(slices)
                    && level_size(&dst, 0) == level_size(&src, 0)
            }
        };
        if !one_size {
            return Some(CopyRefusal::Size);
        }
        if !of_both(|d| family(d.format)) {
            return Some(CopyRefusal::Format);
        }
        let taken = match [self.dst.kind(), self.src.kind()] {
            [TargetKind::Depth, TargetKind::Depth] => self.copied == Copied::Whole,
            [dst, src] => dst == src,
        };
        (!taken).then_some(CopyRefusal::Depth)
    }

    /// The destination's subresources and the source's that a copy with no
    /// [`TextureCopy::refusal`] is of, every plane's for a whole one.
    pub fn parts(&self) -> [TargetParts; 2] {
        let [dst, src] = match self.copied {
            Copied::One { dst, src } => [dst, src],
            Copied::Whole | Copied::Part => [EVERY_SUBRESOURCE; 2],
        };
        let parts = |of: &Viewed, number| {
            let counts = PartCounts::of(&resource_description(&of.desc));
            let parts = counts.and_then(|c| Parts::of_range(c, [number, 0, 0, 0, 0, 0]));
            (of.resource, parts)
        };
        [parts(&self.dst, dst), parts(&self.src, src)]
    }

    /// Each level copied, of the destination and of the source, for a copy
    /// with no [`TextureCopy::refusal`].
    pub fn levels(&self) -> Vec<(Level, Level)> {
        let [dst, src] = self.descriptions();
        let numbers = match self.copied {
            Copied::Whole => (0..subresources(&dst)).map(|n| (n, n)).collect(),
            Copied::One { dst, src } => vec![(dst, src)],
            Copied::Part => Vec::new(),
        };
        let level = |of: &Description, n: u32| (n % of.mip_count(), n / of.mip_count());
        let levels = |(to, from)| (level(&dst, to), level(&src, from));
        numbers.into_iter().map(levels).collect()
    }

    /// The fields of the destination's description and of the source's.
    fn descriptions(&self) -> [Description; 2] {
        [&self.dst, &self.src].map(|of| resource_description(&of.desc))
    }
}

impl fmt::Display for TextureCopy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let said = |of: &Viewed| {
            let d = resource_description(&of.desc);
            let depth = match of.kind() {
                TargetKind::Depth => ", depth",
                TargetKind::RenderTarget => "",
            };
            format!(
                "{:#x} (dimension {}, {}x{}x{}, {} mips, {} samples, format {:#x}{depth})",
                of.resource,
                d.dimension,
                d.width,
                d.height,
                d.depth_or_array,
                d.mip_count(),
                d.samples,
                d.format
            )
        };
        let (dst, src) = (said(&self.dst), said(&self.src));
        write!(f, "{:?} of {src} onto {dst}", self.copied)
    }
}

/// The lines of texture copies a run logs for slot 86, and as many for slot
/// 85, whose calls while loading could leave slot 86's none.
pub const COPIES_LOGGED: usize = 64;

/// The texture copies logged, slot 85's first: each two textures once for
/// each thing that became of a copy between them, as slot 85 copies each
/// level of a chain by a call of its own.
#[derive(Clone, Debug, Default)]
pub struct FirstCopies([HashSet<(Viewed, Viewed, String)>; 2]);

impl FirstCopies {
    /// The line that says what became of `copy`, `made` or refused, when it
    /// is to be logged. One refused as [`Unresolved::Barrier`] says the
    /// legacy states `states` knows what it copies from and onto in.
    pub fn line(
        &mut self,
        copy: &TextureCopy,
        made: Result<(), Unresolved>,
        states: impl Fn(u64, Parts) -> Vec<Option<u32>>,
    ) -> Option<String> {
        let logged = &mut self.0[usize::from(copy.copied == Copied::Whole)];
        if logged.len() >= COPIES_LOGGED {
            return None;
        }
        let said = |(resource, parts): TargetParts| {
            let states = parts.map_or(vec![None], |parts| states(resource, parts));
            let states = BTreeSet::from_iter(states).into_iter();
            let said = states.map(|s| s.map_or("not known".to_string(), |s| format!("{s:#x}")));
            said.collect::<Vec<_>>().join(" and ")
        };
        let why = match (made, copy.refusal()) {
            (Ok(()), _) => "made".to_string(),
            (Err(Unresolved::CopyForm), Some(form)) => format!("refused as CopyForm, {form}"),
            (Err(Unresolved::Barrier), _) => {
                let [dst, src] = copy.parts().map(said);
                format!("refused as Barrier, the source's state {src}, the destination's {dst}")
            }
            (Err(why), _) => format!("refused as {why:?}"),
        };
        let line = format!("a texture copy {why}: {copy}");
        logged.insert((copy.dst, copy.src, why)).then_some(line)
    }
}

/// Whether `d` is a texture's.
fn is_texture(d: &Description) -> bool {
    (RESOURCE_TEXTURE1D..=RESOURCE_TEXTURE3D).contains(&d.dimension)
}

/// The slices whose levels are subresources of their own: a 3D texture's
/// level is one, of every depth.
fn slices(d: &Description) -> u32 {
    if d.is_3d() {
        1
    } else {
        d.depth_or_array.into()
    }
}

/// How many subresources `d` has on its first plane.
fn subresources(d: &Description) -> u32 {
    d.mip_count() * slices(d)
}

/// The texels of `d`'s subresource `n` across, down and deep.
fn level_size(d: &Description, n: u32) -> [u64; 3] {
    let depth = if d.is_3d() { d.depth_or_array } else { 1 };
    let sides = [d.width, d.height.into(), depth.into()];
    sides.map(|side| side.checked_shr(n % d.mip_count()).unwrap_or(0).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::list::target::fixture::{texture_desc, with, with_flags, DEPTH_FORMAT, SIDE};
    use crate::list::target::{ALLOW_DEPTH_STENCIL, RESOURCE_TEXTURE2D};
    use crate::list::view::fixture::resource_desc;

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

    /// `DXGI_FORMAT_R8G8B8A8_UNORM`, its sRGB and its typeless one.
    const RGBA: [u32; 3] = [0x1c, 0x1d, 0x1b];

    /// The resource at `resource`, described by `desc`.
    fn viewed(resource: u64, desc: Vec<u8>) -> Viewed {
        Viewed {
            resource,
            address: resource << 8,
            desc: desc.try_into().unwrap(),
        }
    }

    /// The copy of `copied` into a resource of `dst` from one of `src`.
    fn copy(copied: Copied, dst: Vec<u8>, src: Vec<u8>) -> TextureCopy {
        TextureCopy {
            dst: viewed(0x1000, dst),
            src: viewed(0x2000, src),
            copied,
        }
    }

    /// Why a copy of everything from a texture of `src` to one of `dst` is
    /// refused.
    fn whole(dst: Vec<u8>, src: Vec<u8>) -> Option<CopyRefusal> {
        copy(Copied::Whole, dst, src).refusal()
    }

    /// As [`whole`], of subresource `from` onto `to`.
    fn one(to: u32, from: u32, dst: Vec<u8>, src: Vec<u8>) -> Option<CopyRefusal> {
        copy(Copied::One { dst: to, src: from }, dst, src).refusal()
    }

    /// A location of `kind` on `resource`, its subresource `index`.
    fn location(resource: u64, kind: u32, index: u32) -> Vec<u8> {
        let words = [kind, 0xcccc_cccc, index];
        let words = words.iter().flat_map(|w| w.to_le_bytes());
        resource.to_le_bytes().into_iter().chain(words).collect()
    }

    #[test]
    fn a_region_call_copies_one_subresource_or_a_part() {
        let (dst, src) = (location(0x1000, 0, 7), location(0x2000, 0, 3));
        assert_eq!(
            (dst.len(), location_resource(&dst)),
            (LOCATION_BYTES, 0x1000)
        );
        // Run 334's form: no offset, no box.
        assert_eq!(
            Copied::region(&dst, [0; 3], &src, false),
            Copied::One { dst: 7, src: 3 }
        );
        assert_eq!(Copied::region(&dst, [0; 3], &src, true), Copied::Part);
        for at in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
            assert_eq!(Copied::region(&dst, at, &src, false), Copied::Part);
        }
        // Rows in a buffer, on either side.
        let rows = location(0x3000, 1, 0);
        assert_eq!(Copied::region(&rows, [0; 3], &src, false), Copied::Part);
        assert_eq!(Copied::region(&dst, [0; 3], &rows, false), Copied::Part);
    }

    #[test]
    fn a_copy_reads_back_as_recorded_and_one_into_a_buffer_is_not_recorded() {
        let texture = || texture_desc(RGBA[0], 1, 1);
        let copy = copy(Copied::Whole, texture(), texture_desc(RGBA[1], 2, 3));
        let bytes = TextureCopy::recorded(&copy.dst, &copy.src).unwrap();
        assert_eq!(TextureCopy::of(&bytes, copy.copied), Some(copy));
        assert_eq!(TextureCopy::of(&bytes[1..], copy.copied), None);
        let buffer = viewed(0x5000, resource_desc(0x1000));
        assert_eq!(TextureCopy::recorded(&buffer, &copy.src), None);
        // From one it is, to be refused by name.
        assert!(TextureCopy::recorded(&copy.dst, &buffer).is_some());
        assert_eq!(
            whole(texture(), resource_desc(0x1000)),
            Some(CopyRefusal::Size)
        );
    }

    #[test]
    fn a_whole_copy_is_made_between_two_textures_of_one_size_and_family() {
        let of = |format| texture_desc(format, 2, 3);
        for dst in RGBA {
            for src in RGBA {
                assert_eq!(whole(of(dst), of(src)), None, "{dst:#x} {src:#x}");
            }
        }
        // R16G16_FLOAT has as many bytes, and another family; a format that
        // is not served is its own.
        assert_eq!(whole(of(0x22), of(RGBA[0])), Some(CopyRefusal::Format));
        assert_eq!(whole(of(0x18), of(0x18)), None);
        assert_eq!(whole(of(0x18), of(0x17)), Some(CopyRefusal::Format));
        // Another width, height, slice count, mip count, sample count,
        // dimension or depth.
        let same = of(RGBA[0]);
        let volume = with(same.clone(), in_resource::DIMENSION, RESOURCE_TEXTURE3D);
        let deeper = with(
            texture_desc(RGBA[0], 4, 3),
            in_resource::DIMENSION,
            RESOURCE_TEXTURE3D,
        );
        for (dst, src) in [
            (with(same.clone(), in_resource::WIDTH, SIDE + 1), &same),
            (
                with(same.clone(), in_resource::HEIGHT_DEPTH_MIPS, SIDE + 1),
                &same,
            ),
            (texture_desc(RGBA[0], 1, 3), &same),
            (texture_desc(RGBA[0], 2, 2), &same),
            (with(same.clone(), in_resource::SAMPLE_COUNT, 4), &same),
            (volume.clone(), &same),
            (deeper, &volume),
        ] {
            assert_eq!(whole(dst, src.clone()), Some(CopyRefusal::Size));
        }
        assert_eq!(whole(volume.clone(), volume), None);
        // A 3D texture one texel deep is no 2D one, though as large.
        let flat = || texture_desc(RGBA[0], 1, 1);
        let volume = with(flat(), in_resource::DIMENSION, RESOURCE_TEXTURE3D);
        assert_eq!(whole(volume, flat()), Some(CopyRefusal::Size));
        // A depth texture onto one, and not onto another.
        let depth = || with_flags(texture_desc(DEPTH_FORMAT, 1, 1), ALLOW_DEPTH_STENCIL);
        let plain = || texture_desc(DEPTH_FORMAT, 1, 1);
        assert_eq!(whole(depth(), depth()), None);
        assert_eq!(whole(depth(), plain()), Some(CopyRefusal::Depth));
        assert_eq!(whole(plain(), depth()), Some(CopyRefusal::Depth));
    }

    #[test]
    fn one_subresource_is_copied_onto_another_of_its_size() {
        let chain = || texture_desc(RGBA[0], 2, 3);
        for (to, from) in [(0, 0), (5, 5), (1, 4)] {
            assert_eq!(one(to, from, chain(), chain()), None, "{to} {from}");
        }
        assert_eq!(one(1, 0, chain(), chain()), Some(CopyRefusal::Size));
        // A level of a smaller texture that is as large as the other's.
        let half = with(
            with(chain(), in_resource::WIDTH, SIDE / 2),
            in_resource::HEIGHT_DEPTH_MIPS,
            SIDE / 2,
        );
        assert_eq!(one(0, 1, half.clone(), chain()), None);
        assert_eq!(one(0, 0, half, chain()), Some(CopyRefusal::Size));
        // Past the last of the first plane.
        for (to, from) in [(6, 5), (5, 6)] {
            let refused = one(to, from, chain(), chain());
            assert_eq!(refused, Some(CopyRefusal::Subresource), "{to} {from}");
        }
        // One plane of a depth texture.
        let depth = || with_flags(texture_desc(DEPTH_FORMAT, 1, 1), ALLOW_DEPTH_STENCIL);
        assert_eq!(one(0, 0, depth(), depth()), Some(CopyRefusal::Depth));
        let part = copy(Copied::Part, chain(), chain());
        assert_eq!(part.refusal(), Some(CopyRefusal::Part));
    }

    #[test]
    fn a_copy_onto_what_it_copies_is_refused() {
        let chain = || texture_desc(RGBA[0], 2, 3);
        let one = copy(Copied::One { dst: 3, src: 0 }, chain(), chain());
        assert_eq!(one.refusal(), None);
        // A slice onto another of the same texture, each in its own state.
        let inside = TextureCopy {
            dst: one.src,
            ..one
        };
        assert_eq!(inside.refusal(), None);
        for copied in [Copied::One { dst: 3, src: 3 }, Copied::Whole] {
            let itself = TextureCopy { copied, ..inside };
            assert_eq!(itself.refusal(), Some(CopyRefusal::Itself));
        }
    }

    #[test]
    fn a_copy_is_of_the_subresources_it_names_or_of_all_in_each_plane() {
        let numbers = |copy: TextureCopy| {
            copy.parts().map(|(resource, parts)| {
                let numbers: Vec<_> = parts.unwrap().numbers().collect();
                (resource, numbers)
            })
        };
        let chain = || texture_desc(RGBA[0], 2, 2);
        let one = copy(Copied::One { dst: 3, src: 1 }, chain(), chain());
        assert_eq!(numbers(one), [(0x1000, vec![3]), (0x2000, vec![1])]);
        let depth = || with_flags(texture_desc(DEPTH_FORMAT, 1, 1), ALLOW_DEPTH_STENCIL);
        let stencil = || with(depth(), in_resource::FORMAT, 0x2d);
        for (desc, all) in [
            (chain(), vec![0, 1, 2, 3]),
            (depth(), vec![0]),
            (stencil(), vec![0, 1]),
        ] {
            let whole = copy(Copied::Whole, desc.clone(), desc);
            assert_eq!(numbers(whole), [(0x1000, all.clone()), (0x2000, all)]);
        }
    }

    #[test]
    fn a_copy_names_each_level_it_writes_and_reads() {
        let chain = || texture_desc(RGBA[0], 2, 2);
        let levels = copy(Copied::Whole, chain(), chain()).levels();
        let all = [(0, 0), (1, 0), (0, 1), (1, 1)];
        assert_eq!(levels, all.map(|level| (level, level)));
        // Each by its own texture's levels.
        let one = Copied::One { dst: 1, src: 3 };
        let one = copy(one, texture_desc(RGBA[0], 2, 1), chain());
        assert_eq!(one.levels(), [((0, 1), (1, 1))]);
        // A 3D texture's level is one, whatever its depth.
        let volume = || with(chain(), in_resource::DIMENSION, RESOURCE_TEXTURE3D);
        let levels = copy(Copied::Whole, volume(), volume()).levels();
        assert_eq!(levels, [((0, 0), (0, 0)), ((1, 0), (1, 0))]);
        assert_eq!(copy(Copied::Part, chain(), chain()).levels(), []);
    }

    #[test]
    fn a_copy_is_logged_once_for_its_textures_and_what_became_of_it() {
        let chain = || texture_desc(RGBA[0], 1, 3);
        let of = |copied| copy(copied, chain(), chain());
        let one = |level| {
            of(Copied::One {
                dst: level,
                src: level,
            })
        };
        let none = |_, _: Parts| vec![None];
        let mut first = FirstCopies::default();
        let line = first.line(&one(0), Ok(()), none).unwrap();
        assert_eq!(line, format!("a texture copy made: {}", one(0)));
        assert_eq!(first.line(&one(0), Ok(()), none), None);
        assert_eq!(first.line(&one(1), Ok(()), none), None, "another level");
        let other = TextureCopy {
            src: viewed(0x3000, chain()),
            ..one(0)
        };
        assert!(first.line(&other, Ok(()), none).is_some());
        // Refused since, and for what.
        let marked = Err(Unresolved::Marked);
        let line = first.line(&one(1), marked, none).unwrap();
        assert_eq!(
            line,
            format!("a texture copy refused as Marked: {}", one(1))
        );
        let part = of(Copied::Part);
        let line = first.line(&part, Err(Unresolved::CopyForm), none).unwrap();
        let form = CopyRefusal::Part;
        let said = format!("a texture copy refused as CopyForm, {form}: {part}");
        assert_eq!(line, said);
        // The states say which of the two a barrier is missing for.
        let states = |resource, parts: Parts| {
            let state = |n| (resource == 0x2000).then_some(0x40u32 << (n / 2));
            parts.numbers().map(state).collect()
        };
        for (copy, source) in [(one(2), "0x80"), (of(Copied::Whole), "0x40 and 0x80")] {
            let refused = first.line(&copy, Err(Unresolved::Barrier), states);
            let why = format!("Barrier, the source's state {source}, the destination's not known");
            let said = format!("a texture copy refused as {why}: {copy}");
            assert_eq!(refused, Some(said));
        }
    }

    #[test]
    fn copies_of_one_subresource_leave_the_whole_ones_their_lines() {
        let mut first = FirstCopies::default();
        let mut logged = |copied| {
            let lines = (1..=COPIES_LOGGED as u64 + 1).filter(|&n| {
                let texture = |resource| viewed(resource, texture_desc(RGBA[0], 1, 1));
                let copy = TextureCopy {
                    dst: texture(n << 16),
                    src: texture(0x2000),
                    copied,
                };
                first.line(&copy, Ok(()), |_, _| vec![]).is_some()
            });
            lines.count()
        };
        assert_eq!(logged(Copied::One { dst: 0, src: 0 }), COPIES_LOGGED);
        assert_eq!(logged(Copied::Whole), COPIES_LOGGED);
    }

    #[test]
    fn a_copy_says_what_both_resources_are() {
        let depth = with_flags(texture_desc(DEPTH_FORMAT, 1, 1), ALLOW_DEPTH_STENCIL);
        let copy = copy(
            Copied::One { dst: 2, src: 0 },
            depth,
            texture_desc(0x1c, 2, 3),
        );
        assert_eq!(
            copy.to_string(),
            format!(
                "One {{ dst: 2, src: 0 }} of 0x2000 (dimension {RESOURCE_TEXTURE2D}, \
                 64x64x2, 3 mips, 1 samples, format 0x1c) onto 0x1000 (dimension \
                 {RESOURCE_TEXTURE2D}, 64x64x1, 1 mips, 1 samples, format 0x28, depth)"
            )
        );
    }
}
