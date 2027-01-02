//! Render target and depth views the title makes over a resource (console
//! device methods 20 and 21, the PC's `CreateRenderTargetView` and
//! `CreateDepthStencilView`; docs/shader-draw-form.md §9.2), as pure
//! logic: the checks on the description the title passes against the
//! resource's own, and the 32-byte record the host leaves in the title's
//! descriptor.
//!
//! D3D12 reads a CPU descriptor when a list method is recorded, and the
//! title reuses its descriptor slots for other views, so the record
//! travels in the descriptor's bytes ([`TargetView::from_descriptor`]),
//! as a buffer view's does (`super::view`). Slot 50 and slot 52 copy them
//! at the call, each beside the resource description of its view
//! ([`ENTRY_BYTES`]), so replay sees the view as it was when the list was
//! recorded and the host side never reads an api object. A descriptor the
//! title wrote itself has no tag and names no view.
//!
//! Run 86 logged 256 calls of each method from one call site each. Only
//! the forms with at least four logged calls are taken: a render target
//! view of a 2D texture, and a depth view of a 2D texture or of a 2D
//! texture array; and since §12.4 step 83 such a depth view with its depth,
//! its stencil or both read-only, which run 334's scene depth is bound
//! with. Every other form is refused.

use super::barrier::{PartCounts, Parts};
use super::resolve::resource_description;
use super::view::{in_resource, DESCRIPTOR_BYTES, FORMAT_UNKNOWN, RESOURCE_DESC_BYTES};
use super::{u32_at, u64_at, Recording, RenderTargets, CPU_HANDLE_BYTES};
use anaconda_texture::{Description, DESCRIPTION_BYTES};

/// The bytes of the view description the title passes: a
/// `D3D12_RENDER_TARGET_VIEW_DESC` or a `D3D12_DEPTH_STENCIL_VIEW_DESC`,
/// both 0x18. The bytes past them are the call site's stack.
pub const VIEW_DESC_BYTES: usize = 0x18;

/// The bytes slot 50 and slot 52 copy for one bound target: the 32
/// descriptor bytes behind its handle, then its resource's description,
/// then its resource's title address ([`ADDRESS_BYTES`]; zero when the
/// descriptor names no view).
pub const ENTRY_BYTES: usize = DESCRIPTOR_BYTES + RESOURCE_DESC_BYTES + ADDRESS_BYTES;

/// The bytes of the title address that ends an entry: 0 for a resource
/// not over title memory. A sampled view's T# names its resource by that
/// address (`super::shader_view`), so a resolver finds the target a
/// sample reads by it.
pub const ADDRESS_BYTES: usize = 8;

/// The first dword of a render target view's record: "ARTV" in ASCII,
/// little-endian.
pub const RENDER_TARGET_TAG: u32 = 0x5654_5241;

/// The first dword of a depth view's record: "ADSV" in ASCII,
/// little-endian.
pub const DEPTH_TAG: u32 = 0x5653_4441;

/// `D3D12_RTV_DIMENSION_TEXTURE2D`.
pub const RTV_TEXTURE2D: u32 = 4;
/// `D3D12_DSV_DIMENSION_TEXTURE2D`.
pub const DSV_TEXTURE2D: u32 = 3;
/// `D3D12_DSV_DIMENSION_TEXTURE2DARRAY`.
pub const DSV_TEXTURE2DARRAY: u32 = 4;

/// `D3D12_RESOURCE_DIMENSION_TEXTURE1D`, `_TEXTURE2D` and `_TEXTURE3D`.
pub(super) const RESOURCE_TEXTURE1D: u32 = 2;
pub(super) const RESOURCE_TEXTURE2D: u32 = 3;
pub(super) const RESOURCE_TEXTURE3D: u32 = 4;

/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`. The console's description
/// has the PC's bit: run 334 read it set on all 58 resources whose refused
/// barrier into unordered access it could trace to a description.
pub const ALLOW_UNORDERED_ACCESS: u32 = 4;

/// `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`, the PC's bit too, as the
/// flags run 334 read hold it.
pub const ALLOW_DEPTH_STENCIL: u32 = 2;

/// The typeless DXGI formats a depth view may view in a depth format of
/// their family, as `(resource, view)`: R32G8X24_TYPELESS as
/// D32_FLOAT_S8X24_UINT (run 94 logged it), R32_TYPELESS as D32_FLOAT,
/// R24G8_TYPELESS as D24_UNORM_S8_UINT and R16_TYPELESS as D16_UNORM.
const DEPTH_FAMILIES: [(u32, u32); 4] = [(0x13, 0x14), (0x27, 0x28), (0x2c, 0x2d), (0x35, 0x37)];

/// `D3D12_DSV_FLAG_READ_ONLY_DEPTH` and `D3D12_DSV_FLAG_READ_ONLY_STENCIL`.
pub const READ_ONLY_DEPTH: u32 = 1;
pub const READ_ONLY_STENCIL: u32 = 2;

/// `D3D12_CLEAR_FLAG_DEPTH` and `D3D12_CLEAR_FLAG_STENCIL`.
pub const CLEAR_DEPTH: u8 = 1;
pub const CLEAR_STENCIL: u8 = 2;

/// The depth formats with a stencil: D32_FLOAT_S8X24_UINT,
/// D24_UNORM_S8_UINT and the console's D16_UNORM_S8_UINT.
const STENCIL_FORMATS: [u32; 3] = [0x14, 0x2d, 0x76];

/// Field offsets in a render target view description.
mod in_rtv {
    pub const FORMAT: usize = 0x00;
    pub const DIMENSION: usize = 0x04;
    pub const MIP: usize = 0x08;
    pub const PLANE: usize = 0x0c;
    /// The union's bytes a 2D texture view does not use, zero at the site.
    pub const UNUSED: usize = 0x10;
}

/// Field offsets in a depth view description.
mod in_dsv {
    pub const FORMAT: usize = 0x00;
    pub const DIMENSION: usize = 0x04;
    pub const FLAGS: usize = 0x08;
    pub const MIP: usize = 0x0c;
    /// A 2D texture array view's first slice and slice count; zero, and
    /// unused, for a 2D texture view.
    pub const FIRST_SLICE: usize = 0x10;
    pub const SLICES: usize = 0x14;
}

/// Field offsets in the record.
mod record {
    pub const TAG: usize = 0;
    pub const FORMAT: usize = 4;
    pub const RESOURCE: usize = 8;
    /// The dimension in the low half, the read-only flags in the high one:
    /// the record's 32 bytes are all used.
    pub const DIMENSION: usize = 16;
    pub const MIP: usize = 20;
    pub const FIRST_SLICE: usize = 24;
    pub const SLICES: usize = 28;
}

/// Which view a [`TargetView`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetKind {
    /// A render target view (device method 20).
    RenderTarget,
    /// A depth view (device method 21).
    Depth,
}

impl TargetKind {
    /// The tag of this kind's record.
    fn tag(self) -> u32 {
        match self {
            TargetKind::RenderTarget => RENDER_TARGET_TAG,
            TargetKind::Depth => DEPTH_TAG,
        }
    }
}

/// A render target or depth view over a resource the host made, in one of
/// the taken forms. A plane slice is 0 in every taken form, so it is not
/// kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetView {
    /// Render target or depth.
    pub kind: TargetKind,
    /// The resource object, by its address.
    pub resource: u64,
    /// The view's DXGI format: the resource's own, or for a depth view
    /// a depth format of the resource's typeless family.
    pub format: u32,
    /// The view dimension, as the kind's D3D12 enum numbers it.
    pub dimension: u32,
    /// The mip level, below the resource's mip count.
    pub mip: u32,
    /// The first array slice: 0 for a 2D texture view.
    pub first_slice: u32,
    /// The array slices: 1 for a 2D texture view.
    pub slices: u32,
    /// What a depth view may only read ([`READ_ONLY_DEPTH`],
    /// [`READ_ONLY_STENCIL`]): 0 for a render target view.
    pub read_only: u32,
}

impl TargetView {
    /// The view of `kind` that `view` (the description, [`VIEW_DESC_BYTES`]
    /// long) makes over `resource`, whose description is `resource_desc`,
    /// or `None` when the form is not taken or does not fit the resource.
    pub fn checked(
        kind: TargetKind,
        resource: u64,
        view: &[u8],
        resource_desc: &[u8],
    ) -> Option<TargetView> {
        if view.len() != VIEW_DESC_BYTES || resource_desc.len() != RESOURCE_DESC_BYTES {
            return None;
        }
        let made = match kind {
            TargetKind::RenderTarget => render_target_form(view)?,
            TargetKind::Depth => depth_form(view)?,
        };
        let made = TargetView { resource, ..made };
        (resource != 0 && made.fits(resource_desc)).then_some(made)
    }

    /// Whether the view lies inside the resource `desc` describes: a 2D
    /// texture of one sample in the view's format, the mip and slices in
    /// its range (a mip count of 0 is the full chain), and a 2D texture
    /// view only of a texture of one slice. The resource's flags (allow
    /// render target, allow depth) are not checked. A depth view may
    /// also be its format's typeless family's ([`DEPTH_FAMILIES`]), and its
    /// stencil read-only only in a format that has one.
    // shortcut: a typed render target view of a typeless resource is
    // refused, as no run has logged one; add its family when one does.
    pub fn fits(&self, desc: &[u8]) -> bool {
        let Some(bytes) = desc.get(..DESCRIPTION_BYTES) else {
            return false;
        };
        let d = Description::from_bytes(bytes.try_into().expect("sliced to length"));
        let array = u32::from(d.depth_or_array);
        let slices_end = self.first_slice.checked_add(self.slices);
        d.dimension == RESOURCE_TEXTURE2D
            && (d.format == self.format
                || self.kind == TargetKind::Depth
                    && DEPTH_FAMILIES.contains(&(d.format, self.format)))
            && d.samples == 1
            && self.format != FORMAT_UNKNOWN
            && self.mip < d.mip_count()
            && self.slices != 0
            && slices_end.is_some_and(|end| end <= array)
            && (self.is_array() || array == 1)
            && (self.read_only & READ_ONLY_STENCIL == 0 || STENCIL_FORMATS.contains(&self.format))
    }

    /// The view as logged after `handle`: `handle -> resource, format,
    /// dimension`.
    pub fn line(&self, handle: u64) -> String {
        format!(
            "{handle:#x} -> {:#x}, format {:#x}, dimension {}",
            self.resource, self.format, self.dimension
        )
    }

    /// Whether the view is of a texture array.
    fn is_array(&self) -> bool {
        self.kind == TargetKind::Depth && self.dimension == DSV_TEXTURE2DARRAY
    }

    /// The record the host writes into the title's descriptor.
    pub fn descriptor(&self) -> [u8; DESCRIPTOR_BYTES] {
        let mut bytes = [0; DESCRIPTOR_BYTES];
        let mut put = |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
        put(record::TAG, &self.kind.tag().to_le_bytes());
        put(record::FORMAT, &self.format.to_le_bytes());
        put(record::RESOURCE, &self.resource.to_le_bytes());
        let dimension = self.dimension | self.read_only << u16::BITS;
        put(record::DIMENSION, &dimension.to_le_bytes());
        put(record::MIP, &self.mip.to_le_bytes());
        put(record::FIRST_SLICE, &self.first_slice.to_le_bytes());
        put(record::SLICES, &self.slices.to_le_bytes());
        bytes
    }

    /// The view a descriptor's bytes record, or `None` when the host did
    /// not write them.
    pub fn from_descriptor(bytes: &[u8]) -> Option<TargetView> {
        if bytes.len() != DESCRIPTOR_BYTES {
            return None;
        }
        let kind = match u32_at(bytes, record::TAG) {
            RENDER_TARGET_TAG => TargetKind::RenderTarget,
            DEPTH_TAG => TargetKind::Depth,
            _ => return None,
        };
        let dimension = u32_at(bytes, record::DIMENSION);
        let view = TargetView {
            kind,
            resource: u64_at(bytes, record::RESOURCE),
            format: u32_at(bytes, record::FORMAT),
            dimension: dimension & u32::from(u16::MAX),
            mip: u32_at(bytes, record::MIP),
            first_slice: u32_at(bytes, record::FIRST_SLICE),
            slices: u32_at(bytes, record::SLICES),
            read_only: dimension >> u16::BITS,
        };
        let taken = match kind {
            TargetKind::RenderTarget => view.dimension == RTV_TEXTURE2D && view.read_only == 0,
            TargetKind::Depth => {
                [DSV_TEXTURE2D, DSV_TEXTURE2DARRAY].contains(&view.dimension)
                    && read_only_named(view.read_only)
            }
        };
        let shaped = view.is_array() || (view.first_slice == 0 && view.slices == 1);
        (taken && shaped && view.resource != 0 && view.slices != 0).then_some(view)
    }
}

/// The view a render target description makes, its resource not yet set:
/// a 2D texture view of plane 0 only.
fn render_target_form(view: &[u8]) -> Option<TargetView> {
    let taken = u32_at(view, in_rtv::DIMENSION) == RTV_TEXTURE2D
        && u32_at(view, in_rtv::PLANE) == 0
        && u64_at(view, in_rtv::UNUSED) == 0;
    taken.then(|| TargetView {
        kind: TargetKind::RenderTarget,
        resource: 0,
        format: u32_at(view, in_rtv::FORMAT),
        dimension: RTV_TEXTURE2D,
        mip: u32_at(view, in_rtv::MIP),
        first_slice: 0,
        slices: 1,
        read_only: 0,
    })
}

/// Whether depth view flags `flags` are the read-only ones or none.
fn read_only_named(flags: u32) -> bool {
    flags & !(READ_ONLY_DEPTH | READ_ONLY_STENCIL) == 0
}

/// The view a depth description makes, its resource not yet set: no flag
/// but the read-only ones, and a 2D texture view or a 2D texture array
/// view.
fn depth_form(view: &[u8]) -> Option<TargetView> {
    let read_only = u32_at(view, in_dsv::FLAGS);
    if !read_only_named(read_only) {
        return None;
    }
    let dimension = u32_at(view, in_dsv::DIMENSION);
    let (first_slice, slices) = match dimension {
        DSV_TEXTURE2D if u64_at(view, in_dsv::FIRST_SLICE) == 0 => (0, 1),
        DSV_TEXTURE2DARRAY => (
            u32_at(view, in_dsv::FIRST_SLICE),
            u32_at(view, in_dsv::SLICES),
        ),
        _ => return None,
    };
    Some(TargetView {
        kind: TargetKind::Depth,
        resource: 0,
        format: u32_at(view, in_dsv::FORMAT),
        dimension,
        mip: u32_at(view, in_dsv::MIP),
        first_slice,
        slices,
        read_only,
    })
}

/// A target as a recorded list bound it: the title's handle, the view its
/// descriptor held when the list method was recorded, and the description
/// of that view's resource, copied then too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    /// The CPU descriptor handle, as the title gave it.
    pub handle: u64,
    /// The view.
    pub view: TargetView,
    /// The resource's `D3D12_RESOURCE_DESC`.
    pub resource: [u8; RESOURCE_DESC_BYTES],
    /// The title address of the resource's memory, 0 when it is not over
    /// title memory.
    pub address: u64,
}

impl Target {
    /// The target of `kind` that `entry` ([`ENTRY_BYTES`] copied at the
    /// call) records for `handle`, or `None` when it holds no view of that
    /// kind, or one that does not fit the resource copied beside it: the
    /// descriptor's bytes are the title's to overwrite.
    pub fn bound(handle: u64, entry: Option<&[u8]>, kind: TargetKind) -> Option<Target> {
        let entry = entry.filter(|e| e.len() == ENTRY_BYTES)?;
        let (descriptor, rest) = entry.split_at(DESCRIPTOR_BYTES);
        let (resource, address) = rest.split_at(RESOURCE_DESC_BYTES);
        let view = TargetView::from_descriptor(descriptor)
            .filter(|v| v.kind == kind && v.fits(resource))?;
        Some(Target {
            handle,
            view,
            resource: resource.try_into().ok()?,
            address: u64_at(address, 0),
        })
    }

    /// The subresources the view is of, of every plane, or of those a clear
    /// of the D3D12 flags `cleared` names; a flag of a plane the format has
    /// not says nothing. `None` for a resource no texture has the counts of.
    pub fn parts(&self, cleared: Option<u8>) -> Option<Parts> {
        let desc = resource_description(&self.resource);
        let (plane, planes) = match (cleared, desc.plane_count()) {
            (Some(CLEAR_DEPTH), _) => (0, 1),
            (Some(CLEAR_STENCIL), 2) => (1, 1),
            (_, all) => (0, all),
        };
        let first = [self.view.mip, self.view.first_slice, plane];
        let count = [1, self.view.slices, planes];
        Parts::of(PartCounts::of(&desc)?, first, count)
    }

    /// Whether the title may put the resource in unordered access.
    pub fn allows_unordered_access(&self) -> bool {
        allows(&self.resource, ALLOW_UNORDERED_ACCESS)
    }
}

/// Whether the resource `desc` describes has the resource flag `flag`.
pub(super) fn allows(desc: &[u8; RESOURCE_DESC_BYTES], flag: u32) -> bool {
    u32_at(desc, in_resource::FLAGS) & flag != 0
}

/// The render targets and the depth target `targets` bind in `recording`,
/// each with its view, or `None` when one of them has no view (or its
/// copied bytes are not in the arena). Handles past the first of a single
/// range are not copied; the decode refuses such a range first.
pub fn bound_targets(
    recording: &Recording,
    targets: &RenderTargets,
) -> Option<(Vec<Target>, Option<Target>)> {
    let render = render_targets(recording, targets)?
        .into_iter()
        .map(|(_, target)| target)
        .collect::<Option<Vec<_>>>()?;
    let depth = match targets.depth {
        None => None,
        Some(_) => Some(depth_target(recording, targets)?),
    };
    Some((render, depth))
}

/// Each render target handle `targets` lists, with its target when its
/// copied entry holds a view, or `None` when the handles are not in the
/// arena. No handles listed is none bound.
pub fn render_targets(
    recording: &Recording,
    targets: &RenderTargets,
) -> Option<Vec<(u64, Option<Target>)>> {
    let handles = match targets.handles {
        Some(span) => recording.bytes(span)?,
        None => &[],
    };
    let views = targets.views.and_then(|s| recording.bytes(s));
    let listed = handles.chunks_exact(CPU_HANDLE_BYTES).enumerate();
    Some(
        listed
            .map(|(i, h)| {
                let handle = u64_at(h, 0);
                let entry = views.and_then(|v| v.get(i * ENTRY_BYTES..(i + 1) * ENTRY_BYTES));
                (
                    handle,
                    Target::bound(handle, entry, TargetKind::RenderTarget),
                )
            })
            .collect(),
    )
}

/// The depth target `targets` binds, or `None` when none is bound or its
/// copied entry holds no depth view.
pub fn depth_target(recording: &Recording, targets: &RenderTargets) -> Option<Target> {
    let entry = targets.depth_view.and_then(|s| recording.bytes(s));
    Target::bound(targets.depth?, entry, TargetKind::Depth)
}

/// Descriptions as the two call sites build them, and copied entries, for
/// this crate's tests and the api's: one place holds the layouts.
#[doc(hidden)]
pub mod fixture {
    use super::super::view::fixture;
    use super::super::view::in_resource;
    use super::super::{Command, Recording, RenderTargets, Span};
    use super::{
        in_dsv, in_rtv, TargetView, ENTRY_BYTES, RESOURCE_DESC_BYTES, RESOURCE_TEXTURE2D,
        RTV_TEXTURE2D, VIEW_DESC_BYTES,
    };

    /// A colour format for tests: `DXGI_FORMAT_R10G10B10A2_UNORM`.
    pub const COLOR_FORMAT: u32 = 24;
    /// A depth format for tests: `DXGI_FORMAT_D32_FLOAT`.
    pub const DEPTH_FORMAT: u32 = 40;
    /// The test texture's side in texels.
    pub const SIDE: u32 = 64;

    fn put(bytes: &mut [u8], at: usize, value: u32) {
        fixture::put(bytes, at, &value.to_le_bytes());
    }

    /// `bytes` with the dword at `at` set to `value`.
    pub fn with(mut bytes: Vec<u8>, at: usize, value: u32) -> Vec<u8> {
        put(&mut bytes, at, value);
        bytes
    }

    /// A view description with its dimension set to `dimension`.
    pub fn with_dimension(view: Vec<u8>, dimension: u32) -> Vec<u8> {
        // Both descriptions keep the dimension at the same offset.
        with(view, in_rtv::DIMENSION, dimension)
    }

    /// A 2D texture's description: `format`, `array` slices, `mips` mip
    /// levels, one sample, its padding left stale.
    pub fn texture_desc(format: u32, array: u16, mips: u16) -> Vec<u8> {
        let mut b = vec![0xcc; RESOURCE_DESC_BYTES];
        b[in_resource::ALIGNMENT..in_resource::WIDTH].fill(0);
        fixture::put(&mut b, in_resource::WIDTH, &u64::from(SIDE).to_le_bytes());
        fixture::put(&mut b, in_resource::ARRAY, &array.to_le_bytes());
        fixture::put(&mut b, in_resource::MIPS, &mips.to_le_bytes());
        for (at, value) in [
            (in_resource::DIMENSION, RESOURCE_TEXTURE2D),
            (in_resource::HEIGHT_DEPTH_MIPS, SIDE),
            (in_resource::FORMAT, format),
            (in_resource::SAMPLE_COUNT, 1),
            (in_resource::SAMPLE_QUALITY, 0),
            (in_resource::LAYOUT, 0),
            (in_resource::FLAGS, 0),
        ] {
            put(&mut b, at, value);
        }
        b
    }

    /// `desc`, a resource description, with the resource flags `flags`.
    pub fn with_flags(desc: Vec<u8>, flags: u32) -> Vec<u8> {
        with(desc, in_resource::FLAGS, flags)
    }

    /// A render target view description of mip `mip` as method 20's site
    /// builds it: a 2D texture view, plane 0, the rest zero.
    pub fn render_target_desc(format: u32, mip: u32) -> Vec<u8> {
        let mut b = vec![0; VIEW_DESC_BYTES];
        put(&mut b, in_rtv::FORMAT, format);
        put(&mut b, in_rtv::DIMENSION, RTV_TEXTURE2D);
        put(&mut b, in_rtv::MIP, mip);
        b
    }

    /// A depth view description as method 21's site builds it, with no
    /// flags: `dimension`, `mip`, and for an array `first` and `slices`.
    pub fn depth_desc(format: u32, dimension: u32, mip: u32, first: u32, slices: u32) -> Vec<u8> {
        let mut b = vec![0; VIEW_DESC_BYTES];
        put(&mut b, in_dsv::FORMAT, format);
        put(&mut b, in_dsv::DIMENSION, dimension);
        put(&mut b, in_dsv::MIP, mip);
        put(&mut b, in_dsv::FIRST_SLICE, first);
        put(&mut b, in_dsv::SLICES, slices);
        b
    }

    /// The bytes slot 50 or 52 copies for a target holding `view` over a
    /// resource described by `resource`, not over title memory.
    pub fn entry(view: &TargetView, resource: &[u8]) -> Vec<u8> {
        entry_at(view, resource, 0)
    }

    /// [`entry`] of a resource over title memory at `address`.
    pub fn entry_at(view: &TargetView, resource: &[u8], address: u64) -> Vec<u8> {
        let mut b = view.descriptor().to_vec();
        b.extend_from_slice(resource);
        b.extend_from_slice(&address.to_le_bytes());
        debug_assert_eq!(b.len(), ENTRY_BYTES);
        b
    }

    /// What slot 50 or 52 copies into `r` for a handle holding a render
    /// target view in `format` of the resource object `resource`, a
    /// [`SIDE`]-square 2D texture of one mip.
    pub fn render_target_entry(r: &mut Recording, format: u32, resource: u64) -> Span {
        let desc = texture_desc(format, 1, 1);
        let view = render_target_desc(format, 0);
        let kind = super::TargetKind::RenderTarget;
        let made = TargetView::checked(kind, resource, &view, &desc).expect("a taken form");
        r.copy(&entry(&made, &desc)).expect("the arena holds it")
    }

    /// The recorded command binding the one render target at `handle`,
    /// holding a view as [`render_target_entry`] makes it.
    pub fn bound_render_target(
        r: &mut Recording,
        handle: u64,
        format: u32,
        resource: u64,
    ) -> Command {
        Command::RenderTargets(RenderTargets {
            count: 1,
            handles: Some(r.copy(&handle.to_le_bytes()).expect("the arena holds it")),
            single_range: false,
            depth: None,
            views: Some(render_target_entry(r, format, resource)),
            depth_view: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;

    const RESOURCE: u64 = 0x7000_2000;

    fn render_target(mip: u32) -> Option<TargetView> {
        let desc = texture_desc(COLOR_FORMAT, 1, 2);
        let view = render_target_desc(COLOR_FORMAT, mip);
        TargetView::checked(TargetKind::RenderTarget, RESOURCE, &view, &desc)
    }

    fn depth(view: &[u8], array: u16) -> Option<TargetView> {
        let desc = texture_desc(DEPTH_FORMAT, array, 1);
        TargetView::checked(TargetKind::Depth, RESOURCE, view, &desc)
    }

    #[test]
    fn the_taken_forms_are_made_and_round_trip_through_a_descriptor() {
        let color = render_target(1).unwrap();
        assert_eq!(
            color,
            TargetView {
                kind: TargetKind::RenderTarget,
                resource: RESOURCE,
                format: COLOR_FORMAT,
                dimension: RTV_TEXTURE2D,
                mip: 1,
                first_slice: 0,
                slices: 1,
                read_only: 0,
            }
        );
        let plain = depth(&depth_desc(DEPTH_FORMAT, DSV_TEXTURE2D, 0, 0, 0), 1).unwrap();
        assert_eq!((plain.first_slice, plain.slices), (0, 1));
        let array = depth(&depth_desc(DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, 2, 4), 6).unwrap();
        assert_eq!(
            (array.dimension, array.first_slice, array.slices),
            (4, 2, 4)
        );
        for (made, tag) in [(color, b"ARTV"), (plain, b"ADSV"), (array, b"ADSV")] {
            let descriptor = made.descriptor();
            assert_eq!(&descriptor[..4], tag);
            assert_eq!(TargetView::from_descriptor(&descriptor), Some(made));
        }
    }

    #[test]
    fn each_refused_render_target_form_is_refused() {
        let good = || render_target_desc(COLOR_FORMAT, 0);
        let desc = texture_desc(COLOR_FORMAT, 1, 1);
        let check = |view: &[u8], desc: &[u8]| {
            TargetView::checked(TargetKind::RenderTarget, RESOURCE, view, desc)
        };
        assert!(check(&good(), &desc).is_some());
        for (at, value) in [
            // Dimension 6, multisampled: one logged call.
            (in_rtv::DIMENSION, 6),
            (in_rtv::DIMENSION, 5),
            (in_rtv::PLANE, 1),
            (in_rtv::UNUSED, 1),
            (in_rtv::UNUSED + 4, 1),
            // Another format than the resource's, and none.
            (in_rtv::FORMAT, COLOR_FORMAT + 1),
            (in_rtv::FORMAT, 0),
            // A mip past the resource's.
            (in_rtv::MIP, 1),
        ] {
            assert_eq!(
                check(&with(good(), at, value), &desc),
                None,
                "+{at:#x}={value}"
            );
        }
        assert_eq!(check(&good()[..0x10], &desc), None);
        assert_eq!(
            TargetView::checked(TargetKind::RenderTarget, 0, &good(), &desc),
            None,
            "no resource"
        );
    }

    #[test]
    fn a_resource_the_view_does_not_fit_is_refused() {
        let view = render_target_desc(0, 0);
        let check = |desc: Vec<u8>| {
            let format = u32_at(&desc, in_resource::FORMAT);
            let view = with(view.clone(), in_rtv::FORMAT, format);
            TargetView::checked(TargetKind::RenderTarget, RESOURCE, &view, &desc)
        };
        assert!(check(texture_desc(COLOR_FORMAT, 1, 1)).is_some());
        for (at, value) in [
            (in_resource::DIMENSION, 1),
            (in_resource::DIMENSION, 4),
            (in_resource::SAMPLE_COUNT, 4),
            // A texture array under a 2D texture view.
            (in_resource::ARRAY, 0x0001_0002),
            // An unknown format on both sides.
            (in_resource::FORMAT, 0),
        ] {
            let desc = with(texture_desc(COLOR_FORMAT, 1, 1), at, value);
            assert_eq!(check(desc), None, "+{at:#x}={value}");
        }
        let short = texture_desc(COLOR_FORMAT, 1, 1)[..0x30].to_vec();
        assert_eq!(check(short), None);
    }

    #[test]
    fn a_mip_count_of_zero_is_the_full_chain() {
        let desc = texture_desc(COLOR_FORMAT, 1, 0);
        let chain = SIDE.ilog2() + 1;
        let check = |mip| {
            let view = render_target_desc(COLOR_FORMAT, mip);
            TargetView::checked(TargetKind::RenderTarget, RESOURCE, &view, &desc)
        };
        assert!(check(chain - 1).is_some());
        assert_eq!(check(chain), None);
    }

    #[test]
    fn a_record_the_title_forged_is_checked_against_its_resource() {
        let desc = texture_desc(COLOR_FORMAT, 1, 2);
        let made = render_target(1).unwrap();
        assert!(
            Target::bound(0x40, Some(&entry(&made, &desc)), TargetKind::RenderTarget).is_some()
        );
        for forged in [
            TargetView { mip: 2, ..made },
            TargetView {
                format: COLOR_FORMAT + 1,
                ..made
            },
        ] {
            let entry = entry(&forged, &desc);
            assert_eq!(
                Target::bound(0x40, Some(&entry), TargetKind::RenderTarget),
                None,
                "{forged:?}"
            );
        }
    }

    #[test]
    fn each_refused_depth_form_is_refused() {
        let plain = || depth_desc(DEPTH_FORMAT, DSV_TEXTURE2D, 0, 0, 0);
        let array = || depth_desc(DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, 0, 2);
        assert!(depth(&plain(), 1).is_some());
        assert!(depth(&array(), 2).is_some());
        // Read-only stencil of a format with none, and a flag past the
        // read-only ones; dimension 5, multisampled, has one logged call.
        for flags in [2, 3, 4, 5, 1 << 16] {
            assert_eq!(depth(&with(plain(), in_dsv::FLAGS, flags), 1), None);
            assert_eq!(depth(&with(array(), in_dsv::FLAGS, flags), 2), None);
        }
        for dimension in [0, 1, 2, 5, 6] {
            assert_eq!(depth(&with(plain(), in_dsv::DIMENSION, dimension), 1), None);
        }
        for (at, value) in [
            (in_dsv::FIRST_SLICE, 1),
            (in_dsv::SLICES, 1),
            (in_dsv::MIP, 1),
            (in_dsv::FORMAT, DEPTH_FORMAT + 1),
        ] {
            assert_eq!(
                depth(&with(plain(), at, value), 1),
                None,
                "+{at:#x}={value}"
            );
        }
        // A 2D texture view of an array, and array views past the array.
        assert_eq!(depth(&plain(), 2), None);
        for (first, slices) in [(0, 3), (1, 2), (0, 0), (u32::MAX, 2)] {
            let view = depth_desc(DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, first, slices);
            assert_eq!(depth(&view, 2), None, "{first} {slices}");
        }
        // A typed depth view of its typeless family's resource is taken;
        // another family's, a typeless view and a render target view of
        // such a pair are not.
        let family = |resource: u32, view: u32, kind: TargetKind| {
            let desc = texture_desc(resource, 1, 1);
            let view = match kind {
                TargetKind::Depth => depth_desc(view, DSV_TEXTURE2D, 0, 0, 0),
                TargetKind::RenderTarget => render_target_desc(view, 0),
            };
            TargetView::checked(kind, RESOURCE, &view, &desc).is_some()
        };
        for (resource, view) in DEPTH_FAMILIES {
            assert!(family(resource, view, TargetKind::Depth), "{resource:#x}");
            assert!(!family(resource, view, TargetKind::RenderTarget));
            assert!(!family(view, resource, TargetKind::Depth), "{view:#x}");
        }
        assert!(!family(0x13, 0x28, TargetKind::Depth));
        assert!(!family(0x27, 0x14, TargetKind::Depth));
        // A depth description is no render target's.
        let desc = texture_desc(DEPTH_FORMAT, 1, 1);
        let as_color = TargetView::checked(TargetKind::RenderTarget, RESOURCE, &plain(), &desc);
        assert_eq!(as_color, None);
    }

    #[test]
    fn a_targets_description_says_whether_it_allows_unordered_access() {
        let made = render_target(0).unwrap();
        // Flags as run 334 read them: the low bits are render target, depth
        // and unordered access.
        for (flags, allows) in [
            (0x30_0004, true),
            (0x30_0005, true),
            (0x30_0001, false),
            (0x100_0002, false),
            (0, false),
        ] {
            let desc = with_flags(texture_desc(COLOR_FORMAT, 1, 2), flags);
            let entry = entry(&made, &desc);
            let target = Target::bound(0x40, Some(&entry), TargetKind::RenderTarget).unwrap();
            assert_eq!(target.allows_unordered_access(), allows, "{flags:#x}");
        }
    }

    #[test]
    fn a_target_is_of_its_mip_and_slices_in_the_planes_asked_for() {
        const DEPTH_STENCIL: u32 = 0x14;
        let numbers = |view: TargetView, desc: Vec<u8>, cleared| {
            let target = Target {
                handle: 0,
                view,
                resource: desc.try_into().unwrap(),
                address: 0,
            };
            let parts = target.parts(cleared).unwrap();
            parts.numbers().collect::<Vec<_>>()
        };
        let desc = texture_desc(COLOR_FORMAT, 1, 2);
        assert_eq!(numbers(render_target(1).unwrap(), desc, None), [1]);
        // Slices 2 and 3 of 6, in 2 mips: mip 1 of each, then the stencil's.
        let of = |format, cleared| {
            let desc = texture_desc(format, 6, 2);
            let view = depth_desc(format, DSV_TEXTURE2DARRAY, 1, 2, 2);
            let view = TargetView::checked(TargetKind::Depth, RESOURCE, &view, &desc);
            numbers(view.unwrap(), desc, cleared)
        };
        let (depth, stencil) = ([5, 7], [17, 19]);
        for (cleared, want) in [
            (None, [depth, stencil].concat()),
            (Some(CLEAR_DEPTH), depth.to_vec()),
            (Some(CLEAR_STENCIL), stencil.to_vec()),
            (Some(CLEAR_DEPTH | CLEAR_STENCIL), [depth, stencil].concat()),
        ] {
            assert_eq!(of(DEPTH_STENCIL, cleared), want, "{cleared:?}");
            // Without a stencil its flag names nothing.
            assert_eq!(of(DEPTH_FORMAT, cleared), depth, "{cleared:?}");
        }
    }

    #[test]
    fn a_read_only_depth_view_keeps_its_flags() {
        // The console's 16-bit depth with stencil is a format of its own.
        let forms = [
            (DEPTH_FORMAT, DEPTH_FORMAT, 1..=1),
            (0x13, 0x14, 1..=3),
            (0x2c, 0x2d, 1..=3),
            (0x76, 0x76, 1..=3),
        ];
        for (resource, format, taken) in forms {
            for (dimension, slices) in [(DSV_TEXTURE2D, 0), (DSV_TEXTURE2DARRAY, 1)] {
                for flags in taken.clone() {
                    let desc = texture_desc(resource, 1, 1);
                    let view = depth_desc(format, dimension, 0, 0, slices);
                    let view = with(view, in_dsv::FLAGS, flags);
                    let made = TargetView::checked(TargetKind::Depth, RESOURCE, &view, &desc)
                        .expect("a read-only view");
                    assert_eq!((made.read_only, made.dimension), (flags, dimension));
                    let back = TargetView::from_descriptor(&made.descriptor());
                    assert_eq!(back, Some(made), "the descriptor keeps them");
                }
            }
        }
    }

    #[test]
    fn a_descriptor_the_host_did_not_write_names_no_view() {
        let good = render_target(0).unwrap().descriptor();
        assert_eq!(TargetView::from_descriptor(&[0; DESCRIPTOR_BYTES]), None);
        assert_eq!(TargetView::from_descriptor(&good[..24]), None);
        // A buffer view's tag, the title's own next-index words, no
        // resource, another dimension, and a 2D view with a slice set.
        let changed = |at: usize, value: &[u8]| {
            let mut bad = good;
            bad[at..at + value.len()].copy_from_slice(value);
            bad
        };
        for bad in [
            changed(record::TAG, b"AVBV"),
            changed(record::TAG, &0x10u32.to_le_bytes()),
            changed(record::RESOURCE, &0u64.to_le_bytes()),
            changed(record::DIMENSION, &6u32.to_le_bytes()),
            changed(record::FIRST_SLICE, &1u32.to_le_bytes()),
            changed(record::SLICES, &2u32.to_le_bytes()),
            changed(record::SLICES, &0u32.to_le_bytes()),
            // A read-only render target.
            changed(record::DIMENSION + 2, &[1]),
        ] {
            assert_eq!(TargetView::from_descriptor(&bad), None, "{bad:02x?}");
        }
        // A depth view with a flag past the read-only ones.
        let plain = depth_desc(DEPTH_FORMAT, DSV_TEXTURE2D, 0, 0, 0);
        let mut bad = depth(&plain, 1).unwrap().descriptor();
        bad[record::DIMENSION + 2] = 4;
        assert_eq!(TargetView::from_descriptor(&bad), None);
    }

    #[test]
    fn an_entry_names_a_view_of_its_kind_only() {
        let view = render_target(0).unwrap();
        let desc = texture_desc(COLOR_FORMAT, 1, 2);
        let entry = entry(&view, &desc);
        let bound = Target::bound(0x40, Some(&entry), TargetKind::RenderTarget).unwrap();
        assert_eq!((bound.handle, bound.view), (0x40, view));
        assert_eq!(bound.resource.to_vec(), desc);
        assert_eq!(bound.address, 0);
        let at = Target::bound(
            0x40,
            Some(&entry_at(&view, &desc, 0x1_2300)),
            TargetKind::RenderTarget,
        );
        assert_eq!(at.map(|t| t.address), Some(0x1_2300));
        assert_eq!(Target::bound(0x40, Some(&entry), TargetKind::Depth), None);
        assert_eq!(
            Target::bound(0x40, Some(&entry[1..]), TargetKind::RenderTarget),
            None
        );
        assert_eq!(Target::bound(0x40, None, TargetKind::RenderTarget), None);
        let untagged = [0u8; ENTRY_BYTES];
        assert_eq!(
            Target::bound(0x40, Some(&untagged), TargetKind::RenderTarget),
            None
        );
    }

    /// What a list records for one render target at `handle` when its
    /// descriptor holds `descriptor` at the call.
    fn recorded(
        r: &mut Recording,
        handle: u64,
        descriptor: [u8; DESCRIPTOR_BYTES],
    ) -> RenderTargets {
        let resource = texture_desc(COLOR_FORMAT, 1, 2);
        let mut entry = descriptor.to_vec();
        entry.extend_from_slice(&resource);
        entry.extend_from_slice(&[0; ADDRESS_BYTES]);
        RenderTargets {
            count: 1,
            handles: Some(r.copy(&handle.to_le_bytes()).unwrap()),
            single_range: false,
            depth: None,
            views: Some(r.copy(&entry).unwrap()),
            depth_view: None,
        }
    }

    #[test]
    fn a_reused_handle_names_the_view_its_descriptor_held_when_recorded() {
        const HANDLE: u64 = 0x40;
        let first = render_target(0).unwrap();
        let second = TargetView {
            resource: RESOURCE + 0x1000,
            ..render_target(1).unwrap()
        };
        // The descriptor at `HANDLE` holds the first view; a list records
        // it; then the title makes the second view in the same slot and
        // a later list records that.
        let mut descriptor = first.descriptor();
        let mut before = Recording::new();
        let early = recorded(&mut before, HANDLE, descriptor);
        descriptor = second.descriptor();
        let mut after = Recording::new();
        let late = recorded(&mut after, HANDLE, descriptor);
        let view = |r: &Recording, t: &RenderTargets| bound_targets(r, t).unwrap().0[0].view;
        assert_eq!(view(&before, &early), first);
        assert_eq!(view(&after, &late), second);
        // A slot the title freed and wrote its own words into names none.
        let mut freed = [0u8; DESCRIPTOR_BYTES];
        freed[..4].copy_from_slice(&0x0fu32.to_le_bytes());
        let mut stale = Recording::new();
        let gone = recorded(&mut stale, HANDLE, freed);
        assert_eq!(bound_targets(&stale, &gone), None);
    }

    #[test]
    fn every_bound_target_needs_its_view() {
        let mut r = Recording::new();
        let mut targets = recorded(&mut r, 0x40, render_target(0).unwrap().descriptor());
        assert!(bound_targets(&r, &targets).is_some());
        // No entries copied, or a depth handle with none.
        let unviewed = RenderTargets {
            views: None,
            ..targets
        };
        assert_eq!(bound_targets(&r, &unviewed), None);
        targets.depth = Some(0x80);
        assert_eq!(bound_targets(&r, &targets), None);
        // The depth entry holds a render target's view: refused.
        let wrong = entry(
            &render_target(0).unwrap(),
            &texture_desc(COLOR_FORMAT, 1, 2),
        );
        targets.depth_view = Some(r.copy(&wrong).unwrap());
        assert_eq!(bound_targets(&r, &targets), None);
        let plain = depth(&depth_desc(DEPTH_FORMAT, DSV_TEXTURE2D, 0, 0, 0), 1).unwrap();
        let right = entry(&plain, &texture_desc(DEPTH_FORMAT, 1, 1));
        targets.depth_view = Some(r.copy(&right).unwrap());
        let (render, depth) = bound_targets(&r, &targets).unwrap();
        assert_eq!((render.len(), depth.map(|d| d.view)), (1, Some(plain)));
        // An entry span outside the arena.
        targets.views = Some(super::super::Span {
            start: 1 << 16,
            len: ENTRY_BYTES,
        });
        assert_eq!(bound_targets(&r, &targets), None);
    }
}
