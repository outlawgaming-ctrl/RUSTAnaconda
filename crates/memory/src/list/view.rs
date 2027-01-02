//! Buffer views the title makes over an address, with no resource object
//! (console device method 70; docs/shader-draw-form.md §9.2), as pure
//! logic: the checks on the two descriptions the title passes, and the
//! 32-byte record the host leaves in the title's descriptor.
//!
//! The title copies descriptors into its root tables itself, 32 bytes
//! each, so a host map keyed by the descriptor's address would lose the
//! view at the first copy. The record travels with the bytes instead, and
//! [`BufferView::from_descriptor`] reads it back wherever they end up.
//!
//! The record's first 16 bytes are the buffer descriptor a wave reads
//! through, at the view's full address, as the descriptors the title
//! writes itself hold it (run 123). A raw view is raw dwords bound to its
//! bytes (`anaconda_wave::memory::descriptor`), for byte offsets. A
//! structured or typed view is a structured buffer
//! (`anaconda_wave::memory::indexed`), for an element index: its element's
//! bytes as the stride, its elements as the records, the index alone
//! range-checked, and a typed view's format and channel selects in word
//! 3; so a lane reaching element n reads `base + n * stride`. A
//! byte-offset access (`offen` or the plain form, no `idxen`) through such
//! a record reads it as the hardware does, at index 0: `base + offset`,
//! range-checked as record 0 (`anaconda_wave::memory::lane_buffer`). A
//! view whose element is wider than the
//! descriptor's stride field holds is refused. The rest of the record
//! keeps what the descriptor does not.
//!
//! Run 78 read two call sites, which build two forms: a structured view
//! (no format, a stride) and a raw view of dwords. Every other form is
//! refused.
//!
//! A view of a buffer the host made, with a resource object, is one of
//! three forms: structured, raw or typed. A shader resource view of one (the
//! PC's `CreateShaderResourceView`, docs/shader-draw-form.md §12.4 step
//! 118) is such a record too ([`BufferView::shader_resource`]). An
//! unordered-access view (`CreateUnorderedAccessView`, compute replay plan
//! D) keeps the same record under a second tag, so a dispatch can tell a
//! view it may write from one it may only read ([`BufferView::unordered`]).
//!
//! A view of no resource is Direct3D's null descriptor and no record: a
//! descriptor of no records, or of a texture's shape a T# over one texel of
//! zeros (`docs/shader-draw-form.md` §12.4 step 122, [`NullView`]).

use super::{shader_view, u32_at, u64_at, WORD_BYTES};
use anaconda_wave::image::{null_shape, Shape};
use anaconda_wave::memory::{
    Typed, BASE_HIGH, FORMAT_SHIFT, RAW_BOUNDED, RAW_DWORDS, SELECT_BITS, SELECT_ONE, SELECT_X,
    SELECT_ZERO, STRIDE_BITS, STRIDE_SHIFT, TYPED_FIELDS,
};

/// The bytes of the resource description the title passes: a
/// `D3D12_RESOURCE_DESC`.
pub const RESOURCE_DESC_BYTES: usize = 0x38;

/// The bytes of the view description the title passes: the buffer form of
/// a `D3D12_SHADER_RESOURCE_VIEW_DESC` (0x28 bytes), then the console's
/// fields.
pub const VIEW_DESC_BYTES: usize = 0x40;

/// The bytes of one descriptor of the console's shader-visible view heap,
/// and so of the record.
pub const DESCRIPTOR_BYTES: usize = 32;

/// The record's tag: "AVBV" in ASCII, little-endian, after the buffer
/// descriptor. It tells a descriptor the host filled from one the title
/// left zero or wrote itself.
pub const RECORD_TAG: u32 = 0x5642_5641;

/// The tag of an unordered-access view's record: "AVBW" in ASCII,
/// little-endian, where [`RECORD_TAG`] is.
pub const WRITABLE_TAG: u32 = u32::from_le_bytes(*b"AVBW");

/// The bytes of a `D3D12_UNORDERED_ACCESS_VIEW_DESC`, the buffer form.
pub const UNORDERED_DESC_BYTES: usize = 0x28;

/// `D3D12_UAV_DIMENSION_BUFFER`.
const UNORDERED_DIMENSION_BUFFER: u32 = 1;

/// The typed formats a view of a buffer resource is taken in, by DXGI
/// number, each with the gfx10 buffer format a wave reads it in
/// (`anaconda_wave`'s `TYPED_FORMATS` numbering): one to four channels of 8,
/// 16 or 32 bits in memory order, each a format Direct3D takes for a typed
/// buffer.
// shortcut: no packed, scaled, sRGB or B8G8R8A8 format; add one when a run's
// refused view names it and a wave reads it.
const TYPED_FORMATS: [(u32, u32); 39] = [
    // DXGI_FORMAT_R32G32B32A32_FLOAT, _UINT, _SINT: 32_32_32_32_FLOAT,
    // _UINT, _SINT.
    (2, 77),
    (3, 75),
    (4, 76),
    // DXGI_FORMAT_R32G32B32_FLOAT, _UINT, _SINT: 32_32_32_FLOAT, _UINT,
    // _SINT.
    (6, 74),
    (7, 72),
    (8, 73),
    // DXGI_FORMAT_R16G16B16A16_FLOAT, _UNORM, _UINT, _SNORM, _SINT:
    // 16_16_16_16_FLOAT, _UNORM, _UINT, _SNORM, _SINT.
    (10, 71),
    (11, 65),
    (12, 69),
    (13, 66),
    (14, 70),
    // DXGI_FORMAT_R32G32_FLOAT, _UINT, _SINT: 32_32_FLOAT, _UINT, _SINT.
    (16, 64),
    (17, 62),
    (18, 63),
    // DXGI_FORMAT_R8G8B8A8_UNORM, _UINT, _SNORM, _SINT: 8_8_8_8_UNORM,
    // _UINT, _SNORM, _SINT.
    (28, 56),
    (30, 60),
    (31, 57),
    (32, 61),
    // DXGI_FORMAT_R16G16_FLOAT, _UNORM, _UINT, _SNORM, _SINT: 16_16_FLOAT,
    // _UNORM, _UINT, _SNORM, _SINT.
    (34, 29),
    (35, 23),
    (36, 27),
    (37, 24),
    (38, 28),
    // DXGI_FORMAT_R32_FLOAT, _UINT, _SINT: 32_FLOAT, _UINT, _SINT.
    (41, 22),
    (42, 20),
    (43, 21),
    // DXGI_FORMAT_R8G8_UNORM, _UINT, _SNORM, _SINT: 8_8_UNORM, _UINT,
    // _SNORM, _SINT.
    (49, 14),
    (50, 18),
    (51, 15),
    (52, 19),
    // DXGI_FORMAT_R16_FLOAT, _UNORM, _UINT, _SNORM, _SINT: 16_FLOAT,
    // _UNORM, _UINT, _SNORM, _SINT.
    (54, 13),
    (56, 7),
    (57, 11),
    (58, 8),
    (59, 12),
    // DXGI_FORMAT_R8_UNORM, _UINT, _SNORM, _SINT: 8_UNORM, _UINT, _SNORM,
    // _SINT.
    (61, 1),
    (62, 5),
    (63, 2),
    (64, 6),
];

/// The gfx10 buffer format a typed view in DXGI `format` is read in, and
/// its element, or `None` for a format not in [`TYPED_FORMATS`].
fn typed_format(format: u32) -> Option<(u32, Typed)> {
    let &(_, buffer) = TYPED_FORMATS.iter().find(|&&(f, _)| f == format)?;
    Typed::of(buffer).ok().map(|typed| (buffer, typed))
}

/// The channel selects of a typed view's word 3: the element's channels in
/// order, then Direct3D's defaults for the channels it lacks (0, 0, 1).
fn typed_selects(typed: Typed) -> u32 {
    let last = CHANNEL_SELECTS - 1;
    (0..CHANNEL_SELECTS).fold(0, |selects, c| {
        let select = match c {
            c if c < u32::from(typed.channels) => SELECT_X + c,
            c if c == last => SELECT_ONE,
            _ => SELECT_ZERO,
        };
        selects | select << (c * SELECT_BITS)
    })
}

/// Channels a descriptor's word 3 selects.
const CHANNEL_SELECTS: u32 = 4;

/// `D3D12_RESOURCE_DIMENSION_BUFFER` and `D3D12_SRV_DIMENSION_BUFFER`.
const DIMENSION_BUFFER: u32 = 1;
/// A buffer's height, depth and mip count: 1 (u32), 1 (u16) and 1 (u16),
/// as the one qword they share.
const ONE_ROW_SLICE_AND_MIP: u64 = 0x0001_0001_0000_0001;
/// `DXGI_FORMAT_UNKNOWN`, a buffer's own format and a structured view's.
pub(super) const FORMAT_UNKNOWN: u32 = 0;
/// `DXGI_FORMAT_R32_TYPELESS`, the format D3D12 requires of a raw view.
const FORMAT_R32_TYPELESS: u32 = 39;
/// `D3D12_TEXTURE_LAYOUT_ROW_MAJOR`, a buffer's layout.
const LAYOUT_ROW_MAJOR: u32 = 1;
/// `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING`.
pub(super) const DEFAULT_COMPONENT_MAPPING: u32 = 0x1688;
/// `D3D12_BUFFER_SRV_FLAG_RAW` and `D3D12_BUFFER_UAV_FLAG_RAW`.
const FLAG_RAW: u32 = 1;

/// Field offsets in the resource description (`D3D12_RESOURCE_DESC`). The
/// dwords at 0x04 and 0x34 are padding the title does not write.
pub(super) mod in_resource {
    pub const DIMENSION: usize = 0x00;
    pub const ALIGNMENT: usize = 0x08;
    pub const WIDTH: usize = 0x10;
    pub const HEIGHT_DEPTH_MIPS: usize = 0x18;
    /// The u16 depth or array size, then the u16 mip count.
    pub const ARRAY: usize = 0x1c;
    pub const MIPS: usize = 0x1e;
    pub const FORMAT: usize = 0x20;
    pub const SAMPLE_COUNT: usize = 0x24;
    pub const SAMPLE_QUALITY: usize = 0x28;
    pub const LAYOUT: usize = 0x2c;
    pub const FLAGS: usize = 0x30;
}

/// Field offsets in the view description, a `D3D12_SHADER_RESOURCE_VIEW_DESC`
/// of a buffer up to [`in_view::ADDRESS`]. The dwords at 0x0c and 0x24 are
/// padding the title does not write.
mod in_view {
    pub const FORMAT: usize = 0x00;
    pub const DIMENSION: usize = 0x04;
    pub const COMPONENT_MAPPING: usize = 0x08;
    pub const FIRST_ELEMENT: usize = 0x10;
    pub const ELEMENTS: usize = 0x18;
    pub const STRIDE: usize = 0x1c;
    pub const FLAGS: usize = 0x20;
    /// Console field: the address of the buffer's bytes.
    pub const ADDRESS: usize = 0x28;
    /// Console field: a code the title's own table gives for the format.
    pub const FORMAT_CODE: usize = 0x30;
    /// Console fields the call sites zero: a qword and a dword.
    pub const ZERO_QWORD: usize = 0x34;
    pub const ZERO_DWORD: usize = 0x3c;
}

/// Field offsets in a `D3D12_UNORDERED_ACCESS_VIEW_DESC`'s buffer form.
/// The dword at 0x24 is padding.
mod in_unordered {
    pub const FORMAT: usize = 0x00;
    pub const DIMENSION: usize = 0x04;
    pub const FIRST_ELEMENT: usize = 0x08;
    pub const ELEMENTS: usize = 0x10;
    pub const STRIDE: usize = 0x14;
    pub const COUNTER_OFFSET: usize = 0x18;
    pub const FLAGS: usize = 0x20;
}

/// Field offsets in the record: the buffer descriptor's four words, then
/// what it does not hold. The dword at 24 is reserved, written 0.
pub(super) mod record {
    pub const BASE_LOW: usize = 0;
    pub const BASE_HIGH_AND_STRIDE: usize = 4;
    pub const RECORDS: usize = 8;
    pub const FORMAT: usize = 12;
    pub const TAG: usize = 16;
    pub const FORMAT_CODE: usize = 20;
    pub const STRIDE: usize = 28;
}

/// A buffer view over title memory, in one of the proven forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferView {
    /// The address of the buffer's first byte.
    pub address: u64,
    /// How many elements the view holds, at least 1.
    pub elements: u32,
    /// The bytes of one element of a structured view or of a typed read-only
    /// one, or 0 for a raw view of dwords and for a typed writable one.
    pub stride: u32,
    /// A view at an address's console code for its format: 0 for a
    /// structured view, any value for a raw one. What it means is not known,
    /// so it is kept as the title gave it, and may be a typed format's
    /// number. A view of a resource keeps its DXGI format here instead.
    pub format_code: u32,
    /// An unordered-access view: a dispatch may write through it.
    pub writable: bool,
}

impl BufferView {
    /// The view of the `bytes` at `address` that a V# the title wrote
    /// itself bounds (docs/shader-draw-form.md §12.4 step 41): one-byte
    /// elements, so its bytes are the bound's exactly; not writable as the
    /// host's records count it. `None` for a bound of 0, which no buffer
    /// has.
    pub fn bounded(address: u64, bytes: u32) -> Option<BufferView> {
        (bytes != 0).then_some(BufferView {
            address,
            elements: bytes,
            stride: 1,
            format_code: 0,
            writable: false,
        })
    }

    /// The view the two descriptions name, or `None` when a field is not
    /// what the two proven forms hold. `resource` and `view` are the bytes
    /// the title passed, [`RESOURCE_DESC_BYTES`] and [`VIEW_DESC_BYTES`]
    /// long.
    pub fn checked(resource: &[u8], view: &[u8]) -> Option<BufferView> {
        if resource.len() != RESOURCE_DESC_BYTES || view.len() != VIEW_DESC_BYTES {
            return None;
        }
        let width = buffer_width(resource)?;
        let (format, stride) = (u32_at(view, in_view::FORMAT), u32_at(view, in_view::STRIDE));
        let (flags, format_code) = (
            u32_at(view, in_view::FLAGS),
            u32_at(view, in_view::FORMAT_CODE),
        );
        // The two forms: structured, or raw dwords. Each fixes the flags; a
        // structured view has no console format code. A raw view's code is
        // kept as given, 0 included: a load-time call site leaves it 0
        // (docs/shader-draw-form.md §12.4 step 50), and nothing reads it,
        // since the stride alone tells raw from structured.
        let form_fits = match (format, stride) {
            (FORMAT_UNKNOWN, 1..) => flags == 0 && format_code == 0,
            (FORMAT_R32_TYPELESS, 0) => flags == FLAG_RAW,
            _ => false,
        };
        let fixed_fits = u32_at(view, in_view::DIMENSION) == DIMENSION_BUFFER
            && u32_at(view, in_view::COMPONENT_MAPPING) == DEFAULT_COMPONENT_MAPPING
            && u64_at(view, in_view::FIRST_ELEMENT) == 0
            && u64_at(view, in_view::ZERO_QWORD) == 0
            && u32_at(view, in_view::ZERO_DWORD) == 0;
        let made = BufferView {
            address: u64_at(view, in_view::ADDRESS),
            elements: u32_at(view, in_view::ELEMENTS),
            stride,
            format_code,
            writable: false,
        };
        // The elements fill the buffer exactly: the call sites divide the
        // width by the element size, so anything else is another form.
        let whole = made.bytes() == width && made.expressible();
        (form_fits && fixed_fits && whole).then_some(made)
    }

    /// The shader resource view of the buffer at `resource_address` of
    /// `resource_bytes` bytes that `description` (a
    /// `D3D12_SHADER_RESOURCE_VIEW_DESC`, [`shader_view::VIEW_DESC_BYTES`]
    /// long) names, or `None` when it is not one of the three forms, as
    /// [`BufferView::unordered`], or does not map the channels as they are.
    /// Its padding is the call site's stack (run 334) and is not read.
    pub fn shader_resource(
        resource_address: u64,
        resource_bytes: u64,
        description: &[u8],
    ) -> Option<BufferView> {
        if description.len() != shader_view::VIEW_DESC_BYTES {
            return None;
        }
        let dword = |at| u32_at(description, at);
        if dword(in_view::DIMENSION) != DIMENSION_BUFFER
            || dword(in_view::COMPONENT_MAPPING) != DEFAULT_COMPONENT_MAPPING
        {
            return None;
        }
        let elements = Elements {
            format: dword(in_view::FORMAT),
            first: u64_at(description, in_view::FIRST_ELEMENT),
            count: dword(in_view::ELEMENTS),
            stride: dword(in_view::STRIDE),
            flags: dword(in_view::FLAGS),
        };
        elements.view(resource_address, resource_bytes, false)
    }

    /// The unordered-access view of the buffer at `resource_address` of
    /// `resource_bytes` bytes that `description` (a
    /// `D3D12_UNORDERED_ACCESS_VIEW_DESC`, [`UNORDERED_DESC_BYTES`] long)
    /// names, or `None` when it is not one of three forms: structured (no
    /// format, a stride, no flag), raw (R32 typeless, no stride, the raw
    /// flag) or typed (a format in [`TYPED_FORMATS`], no stride, no flag).
    /// No counter, the elements inside the resource, and a record that
    /// says the view exactly.
    pub fn unordered(
        resource_address: u64,
        resource_bytes: u64,
        description: &[u8],
    ) -> Option<BufferView> {
        if description.len() != UNORDERED_DESC_BYTES {
            return None;
        }
        let dword = |at| u32_at(description, at);
        if dword(in_unordered::DIMENSION) != UNORDERED_DIMENSION_BUFFER
            || u64_at(description, in_unordered::COUNTER_OFFSET) != 0
        {
            return None;
        }
        let elements = Elements {
            format: dword(in_unordered::FORMAT),
            first: u64_at(description, in_unordered::FIRST_ELEMENT),
            count: dword(in_unordered::ELEMENTS),
            stride: dword(in_unordered::STRIDE),
            flags: dword(in_unordered::FLAGS),
        };
        elements.view(resource_address, resource_bytes, true)
    }

    /// Whether the record says the view exactly: some elements at a 48-bit
    /// base other than 0, their bytes within a dword (a scalar load bounds
    /// a strided buffer at its records times its stride), and an element
    /// no wider than the descriptor's stride field holds.
    fn expressible(&self) -> bool {
        self.elements != 0
            && self.address != 0
            && self.address >> 48 == 0
            && u32::try_from(self.bytes()).is_ok()
            && self.element_bytes() <= STRIDE_BITS
    }

    /// A typed view's buffer format and element, else `None`. A read-only
    /// one has its element's bytes as its stride, which tells it from a raw
    /// view at an address whose code is a typed format's number.
    fn typed(&self) -> Option<(u32, Typed)> {
        typed_format(self.format_code)
            .filter(|(_, typed)| self.writable || u64::from(self.stride) == typed.element_bytes())
    }

    /// Whether a wave reaches the view by element index: a structured or
    /// typed view, not a raw one.
    fn indexed(&self) -> bool {
        self.stride != 0 || self.typed().is_some()
    }

    /// The bytes the view spans.
    pub fn bytes(&self) -> u64 {
        u64::from(self.elements) * u64::from(self.element_bytes())
    }

    /// The bytes of one element: the stride, else a typed writable view's
    /// format's, else a dword.
    fn element_bytes(&self) -> u32 {
        match (self.stride, self.typed()) {
            // The table's formats are at most 16 bytes.
            (0, Some((_, typed))) => typed.element_bytes() as u32,
            (0, None) => WORD_BYTES as u32,
            (stride, _) => stride,
        }
    }

    /// The descriptor's stride, records and word 3: a raw view's bytes,
    /// bound in bytes, with no stride; a structured or typed view's
    /// elements of its element's bytes, the index range-checked, a typed
    /// view in its format.
    fn shape(&self) -> (u32, u32, u32) {
        if !self.indexed() {
            return (0, self.bytes() as u32, RAW_BOUNDED);
        }
        let format = match self.typed() {
            Some((buffer, typed)) => {
                RAW_DWORDS & !TYPED_FIELDS | buffer << FORMAT_SHIFT | typed_selects(typed)
            }
            None => RAW_DWORDS,
        };
        (self.element_bytes(), self.elements, format)
    }

    /// The record the host writes into the title's descriptor.
    pub fn descriptor(&self) -> [u8; DESCRIPTOR_BYTES] {
        let mut bytes = [0; DESCRIPTOR_BYTES];
        let mut put = |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
        let (stride, records, format) = self.shape();
        put(record::BASE_LOW, &(self.address as u32).to_le_bytes());
        // The base's bits 47:32, then the stride.
        let high = (self.address >> u32::BITS) as u32 & BASE_HIGH | stride << STRIDE_SHIFT;
        put(record::BASE_HIGH_AND_STRIDE, &high.to_le_bytes());
        put(record::RECORDS, &records.to_le_bytes());
        put(record::FORMAT, &format.to_le_bytes());
        let tag = if self.writable {
            WRITABLE_TAG
        } else {
            RECORD_TAG
        };
        put(record::TAG, &tag.to_le_bytes());
        put(record::FORMAT_CODE, &self.format_code.to_le_bytes());
        put(record::STRIDE, &self.stride.to_le_bytes());
        bytes
    }

    /// The view a descriptor's bytes record, or `None` when the host did
    /// not write them.
    pub fn from_descriptor(bytes: &[u8]) -> Option<BufferView> {
        if bytes.len() != DESCRIPTOR_BYTES {
            return None;
        }
        let tag = u32_at(bytes, record::TAG);
        if tag != RECORD_TAG && tag != WRITABLE_TAG {
            return None;
        }
        let address = u64::from(u32_at(bytes, record::BASE_LOW))
            | u64::from(u32_at(bytes, record::BASE_HIGH_AND_STRIDE) & BASE_HIGH) << u32::BITS;
        let mut view = BufferView {
            format_code: u32_at(bytes, record::FORMAT_CODE),
            address,
            elements: 0,
            stride: u32_at(bytes, record::STRIDE),
            writable: tag == WRITABLE_TAG,
        };
        let records = u32_at(bytes, record::RECORDS);
        view.elements = if view.indexed() {
            records
        } else {
            records / view.element_bytes()
        };
        // The host wrote it only if it writes these bytes again: every
        // field, the reserved dword's zero included.
        (view.expressible() && view.descriptor()[..] == *bytes).then_some(view)
    }
}

/// The dwords of a descriptor as they lie in it.
pub fn descriptor_bytes(words: [u32; DESCRIPTOR_BYTES / WORD_BYTES]) -> [u8; DESCRIPTOR_BYTES] {
    let mut bytes = [0; DESCRIPTOR_BYTES];
    for (to, word) in bytes.chunks_exact_mut(WORD_BYTES).zip(words) {
        to.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// A view of no resource: Direct3D's null descriptor, which a shader reads 0
/// from in every channel and stores nothing through
/// (docs/shader-draw-form.md §12.4 step 122). Only what it is a view of
/// tells one from another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NullView {
    Buffer,
    Image(Shape),
}

/// The buffer descriptor of [`NullView::Buffer`]: no records, so every index
/// and offset is out of range and reads 0, whatever the access. Its one
/// channel is the first and the others are 0, so a typed load gives no
/// channel the 1 that Direct3D has an element without an alpha give. No tag
/// follows it: a record names bytes, which it has none of.
const NULL_BUFFER: [u32; DESCRIPTOR_BYTES / WORD_BYTES] = {
    let first = (1 << SELECT_BITS) - 1;
    let others = ((1 << (CHANNEL_SELECTS * SELECT_BITS)) - 1) & !first;
    [0, 0, 0, RAW_DWORDS & !others, 0, 0, 0, 0]
};

impl NullView {
    /// The eight dwords the host writes into the title's descriptor: a
    /// buffer's, or a shape's T# ([`Shape::null`]).
    pub fn words(self) -> [u32; DESCRIPTOR_BYTES / WORD_BYTES] {
        match self {
            NullView::Buffer => NULL_BUFFER,
            NullView::Image(shape) => shape.null(),
        }
    }

    /// The null view `words` are, by all of them, or `None`.
    pub fn of(words: [u32; DESCRIPTOR_BYTES / WORD_BYTES]) -> Option<NullView> {
        match words {
            NULL_BUFFER => Some(NullView::Buffer),
            _ => null_shape(words).map(NullView::Image),
        }
    }

    /// [`NullView::words`] as they lie in the descriptor.
    pub fn descriptor(self) -> [u8; DESCRIPTOR_BYTES] {
        descriptor_bytes(self.words())
    }
}

impl std::fmt::Display for NullView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NullView::Buffer => "null view of a buffer",
            NullView::Image(Shape::Line) => "null view of a 1D texture",
            NullView::Image(Shape::Plane) => "null view of a 2D texture",
            NullView::Image(Shape::Volume) => "null view of a 3D texture",
            NullView::Image(Shape::Layers) => "null view of a 2D texture array",
        })
    }
}

/// The elements of a buffer resource a view of it names, as both
/// descriptions give them.
struct Elements {
    format: u32,
    first: u64,
    count: u32,
    stride: u32,
    flags: u32,
}

impl Elements {
    /// The view of them in the buffer at `address` of `bytes` bytes, or
    /// `None` when they are not one of the three forms
    /// ([`BufferView::unordered`]), run past the buffer, the buffer has no
    /// address, or no record says the view exactly.
    fn view(&self, address: u64, bytes: u64, writable: bool) -> Option<BufferView> {
        // Each element's bytes, then the stride the record keeps.
        let (element, stride) = match (self.format, self.stride, self.flags) {
            (FORMAT_UNKNOWN, 1.., 0) => (self.stride, self.stride),
            (FORMAT_R32_TYPELESS, 0, FLAG_RAW) => (WORD_BYTES as u32, 0),
            (format, 0, 0) => {
                let element = typed_format(format)?.1.element_bytes() as u32;
                (element, if writable { 0 } else { element })
            }
            _ => return None,
        };
        // Checked: the first element is a u64 from the title.
        let start = self.first.checked_mul(u64::from(element))?;
        let end = start.checked_add(u64::from(self.count) * u64::from(element))?;
        let made = BufferView {
            address: address.checked_add(start)?,
            elements: self.count,
            stride,
            format_code: self.format,
            writable,
        };
        (address != 0 && end <= bytes && made.expressible()).then_some(made)
    }
}

/// What a view description asks for, as the log names a refused one
/// (docs/shader-draw-form.md §12.4 step 118): two views of one form differ
/// in the resource and in what part of it they name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Form {
    dimension: u32,
    format: u32,
    /// The default of an unordered-access view, whose description has none.
    component_mapping: u32,
    /// A buffer's stride and flags, which tell its kind; 0 of a texture,
    /// whose dwords there are other fields or the call site's stack.
    stride: u32,
    flags: u32,
    /// Whether the description is a shader resource view's, which alone may
    /// be of a cube.
    resource: bool,
}

impl Form {
    /// The form of a `D3D12_SHADER_RESOURCE_VIEW_DESC`, alone or at the
    /// start of a method 70 description. `None` for fewer bytes.
    pub fn shader_resource(description: &[u8]) -> Option<Form> {
        let form = Form::read(description, in_view::STRIDE)?;
        let component_mapping = u32_at(description, in_view::COMPONENT_MAPPING);
        Some(Form {
            component_mapping,
            resource: true,
            ..form
        })
    }

    /// The form of a `D3D12_UNORDERED_ACCESS_VIEW_DESC`. `None` for fewer
    /// bytes.
    pub fn unordered(description: &[u8]) -> Option<Form> {
        Form::read(description, in_unordered::STRIDE)
    }

    /// Whether a view of this form is made of some resource, by
    /// [`BufferView::shader_resource`], [`BufferView::unordered`] or the
    /// texture views' checks: what else refuses one is in its other fields or
    /// its resource.
    pub fn taken(&self) -> bool {
        let taken = match self.dimension {
            DIMENSION_BUFFER => {
                let one = Elements {
                    format: self.format,
                    first: 0,
                    count: 1,
                    stride: self.stride,
                    flags: self.flags,
                };
                // Any address but 0, in a buffer that holds any element.
                one.view(1, u64::MAX, false).is_some()
            }
            _ => self.shape().is_some() && shader_view::image_format(self.format).is_some(),
        };
        taken && self.component_mapping == DEFAULT_COMPONENT_MAPPING
    }

    /// The view of no resource a description of this form makes, or `None`
    /// for one of a dimension no T# is made of (a 1D array's, a multisampled
    /// one's), or that does not map the channels as they are, which may have
    /// it give 1. Its format, and a buffer's stride and flags, show in no
    /// access; nor does it that a cube's is given as the array of its faces.
    pub fn null(&self) -> Option<NullView> {
        let view = match self.dimension {
            DIMENSION_BUFFER => NullView::Buffer,
            _ => NullView::Image(self.shape()?),
        };
        (self.component_mapping == DEFAULT_COMPONENT_MAPPING).then_some(view)
    }

    /// The shape of the image a texture view of this form is of.
    fn shape(&self) -> Option<Shape> {
        match self.resource {
            true => shader_view::shape_viewed(self.dimension),
            false => shader_view::shape_of(self.dimension),
        }
    }

    /// The fields both descriptions have, a buffer's stride at `stride`.
    fn read(description: &[u8], stride: usize) -> Option<Form> {
        const _: () = assert!(
            in_view::FORMAT == in_unordered::FORMAT
                && in_view::DIMENSION == in_unordered::DIMENSION
                && in_view::FLAGS == in_unordered::FLAGS
                && DIMENSION_BUFFER == UNORDERED_DIMENSION_BUFFER
                && UNORDERED_DESC_BYTES == shader_view::VIEW_DESC_BYTES
        );
        if description.len() < UNORDERED_DESC_BYTES {
            return None;
        }
        let dimension = u32_at(description, in_view::DIMENSION);
        let of_buffer = |at| match dimension {
            DIMENSION_BUFFER => u32_at(description, at),
            _ => 0,
        };
        Some(Form {
            dimension,
            format: u32_at(description, in_view::FORMAT),
            component_mapping: DEFAULT_COMPONENT_MAPPING,
            stride: of_buffer(stride),
            flags: of_buffer(in_view::FLAGS),
            resource: false,
        })
    }
}

impl std::fmt::Display for Form {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "dimension {}, format {}", self.dimension, self.format)?;
        match (self.dimension, self.stride, self.flags) {
            (DIMENSION_BUFFER, 0, 0) => write!(f, ", typed")?,
            (DIMENSION_BUFFER, 0, FLAG_RAW) => write!(f, ", raw")?,
            (DIMENSION_BUFFER, stride, 0) => write!(f, ", structured of {stride} bytes")?,
            (DIMENSION_BUFFER, stride, flags) => write!(f, ", stride {stride}, flags {flags:#x}")?,
            _ => {}
        }
        match self.component_mapping {
            DEFAULT_COMPONENT_MAPPING => Ok(()),
            mapping => write!(f, ", mapping {mapping:#x}"),
        }
    }
}

/// The width in bytes of the plain buffer `resource` describes, or `None`
/// when it describes anything else.
fn buffer_width(resource: &[u8]) -> Option<u64> {
    let dword = |at| u32_at(resource, at);
    let plain = dword(in_resource::DIMENSION) == DIMENSION_BUFFER
        && u64_at(resource, in_resource::ALIGNMENT) == 0
        && u64_at(resource, in_resource::HEIGHT_DEPTH_MIPS) == ONE_ROW_SLICE_AND_MIP
        && dword(in_resource::FORMAT) == FORMAT_UNKNOWN
        && dword(in_resource::SAMPLE_COUNT) == 1
        && dword(in_resource::SAMPLE_QUALITY) == 0
        && dword(in_resource::LAYOUT) == LAYOUT_ROW_MAJOR
        && dword(in_resource::FLAGS) == 0;
    let width = u64_at(resource, in_resource::WIDTH);
    (plain && width != 0).then_some(width)
}

/// The two descriptions as the call sites build them, for this crate's
/// tests and the handler's: one place holds the layout.
#[doc(hidden)]
pub mod fixture {
    use super::{
        in_resource, in_unordered, in_view, shader_view, DEFAULT_COMPONENT_MAPPING,
        DIMENSION_BUFFER, FLAG_RAW, FORMAT_R32_TYPELESS, FORMAT_UNKNOWN, LAYOUT_ROW_MAJOR,
        ONE_ROW_SLICE_AND_MIP, RESOURCE_DESC_BYTES, UNORDERED_DESC_BYTES,
        UNORDERED_DIMENSION_BUFFER, VIEW_DESC_BYTES,
    };

    /// `DXGI_FORMAT_R32_TYPELESS`, a raw view's format.
    pub const R32_TYPELESS: u32 = FORMAT_R32_TYPELESS;
    /// `D3D12_BUFFER_UAV_FLAG_RAW`.
    pub const UNORDERED_RAW: u32 = FLAG_RAW;

    /// A made-up format code for the raw form.
    pub const FORMAT_CODE: u32 = 9;

    /// Writes `value` at `at` in `bytes`.
    pub fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
        bytes[at..at + value.len()].copy_from_slice(value);
    }

    /// A plain buffer's description of `width` bytes, its padding left stale.
    pub fn resource_desc(width: u64) -> Vec<u8> {
        let mut b = vec![0xcc; RESOURCE_DESC_BYTES];
        for (at, value) in [
            (in_resource::ALIGNMENT, 0u64),
            (in_resource::WIDTH, width),
            (in_resource::HEIGHT_DEPTH_MIPS, ONE_ROW_SLICE_AND_MIP),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        for (at, value) in [
            (in_resource::DIMENSION, DIMENSION_BUFFER),
            (in_resource::FORMAT, FORMAT_UNKNOWN),
            (in_resource::SAMPLE_COUNT, 1),
            (in_resource::SAMPLE_QUALITY, 0),
            (in_resource::LAYOUT, LAYOUT_ROW_MAJOR),
            (in_resource::FLAGS, 0),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        b
    }

    /// A `D3D12_UNORDERED_ACCESS_VIEW_DESC` of the buffer form in `format`
    /// with `flags`: `elements` of `stride` bytes from element `first`, no
    /// counter, its padding left stale.
    pub fn unordered_desc(
        format: u32,
        first: u64,
        elements: u32,
        stride: u32,
        flags: u32,
    ) -> Vec<u8> {
        let mut b = vec![0xcc; UNORDERED_DESC_BYTES];
        for (at, value) in [
            (in_unordered::FORMAT, format),
            (in_unordered::DIMENSION, UNORDERED_DIMENSION_BUFFER),
            (in_unordered::ELEMENTS, elements),
            (in_unordered::STRIDE, stride),
            (in_unordered::FLAGS, flags),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        for (at, value) in [
            (in_unordered::FIRST_ELEMENT, first),
            (in_unordered::COUNTER_OFFSET, 0),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        b
    }

    /// A `D3D12_SHADER_RESOURCE_VIEW_DESC` of the buffer form, as
    /// [`unordered_desc`], the channels mapped as they are.
    pub fn shader_resource_desc(
        format: u32,
        first: u64,
        elements: u32,
        stride: u32,
        flags: u32,
    ) -> Vec<u8> {
        let mut b = vec![0xcc; shader_view::VIEW_DESC_BYTES];
        for (at, value) in [
            (in_view::FORMAT, format),
            (in_view::DIMENSION, DIMENSION_BUFFER),
            (in_view::COMPONENT_MAPPING, DEFAULT_COMPONENT_MAPPING),
            (in_view::ELEMENTS, elements),
            (in_view::STRIDE, stride),
            (in_view::FLAGS, flags),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        put(&mut b, in_view::FIRST_ELEMENT, &first.to_le_bytes());
        b
    }

    /// A view description of `elements` of `stride` bytes (0 for the raw
    /// form) at `address`, its padding left stale.
    pub fn view_desc(elements: u32, stride: u32, address: u64) -> Vec<u8> {
        let raw = stride == 0;
        let mut b = vec![0xcc; VIEW_DESC_BYTES];
        for (at, value) in [
            (
                in_view::FORMAT,
                if raw {
                    FORMAT_R32_TYPELESS
                } else {
                    FORMAT_UNKNOWN
                },
            ),
            (in_view::DIMENSION, DIMENSION_BUFFER),
            (in_view::COMPONENT_MAPPING, DEFAULT_COMPONENT_MAPPING),
            (in_view::ELEMENTS, elements),
            (in_view::STRIDE, stride),
            (in_view::FLAGS, if raw { FLAG_RAW } else { 0 }),
            (in_view::FORMAT_CODE, if raw { FORMAT_CODE } else { 0 }),
            (in_view::ZERO_DWORD, 0),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        for (at, value) in [
            (in_view::FIRST_ELEMENT, 0u64),
            (in_view::ADDRESS, address),
            (in_view::ZERO_QWORD, 0),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::{put, resource_desc, FORMAT_CODE as CODE};
    use super::*;

    const ADDRESS: u64 = 0x7000_1000;

    fn view_desc(elements: u32, stride: u32) -> Vec<u8> {
        fixture::view_desc(elements, stride, ADDRESS)
    }

    #[test]
    fn the_two_proven_forms_are_taken_and_round_trip_through_a_descriptor() {
        let structured = BufferView::checked(&resource_desc(72), &view_desc(3, 24)).unwrap();
        assert_eq!(
            structured,
            BufferView {
                address: ADDRESS,
                elements: 3,
                stride: 24,
                format_code: 0,
                writable: false,
            }
        );
        assert_eq!(structured.bytes(), 72);
        let raw = BufferView::checked(&resource_desc(40), &view_desc(10, 0)).unwrap();
        assert_eq!((raw.stride, raw.format_code, raw.bytes()), (0, CODE, 40));
        // An address above 4 GiB is the descriptor's base whole.
        let high = BufferView {
            address: 0x1_2f34_de20,
            ..raw
        };
        for made in [structured, raw, high] {
            let descriptor = made.descriptor();
            assert_eq!(BufferView::from_descriptor(&descriptor), Some(made));
            assert_eq!(&descriptor[16..20], b"AVBV");
        }
        // The first 16 bytes are the descriptor a wave reads through.
        assert_reaches_raw(&raw.descriptor(), ADDRESS, 40);
        assert_reaches_raw(&high.descriptor(), high.address, 40);
        assert_reaches_elements(&structured.descriptor(), ADDRESS, 24, 3);
    }

    /// The record's first 16 bytes as the four words a wave reads.
    fn words(record: &[u8; DESCRIPTOR_BYTES]) -> [u32; 4] {
        std::array::from_fn(|i| u32_at(record, i * WORD_BYTES))
    }

    /// Asserts a wave reads `record` as a raw view of `bytes` bytes at
    /// `base`: dword n at `base + 4n` by byte offset, none past the bound.
    fn assert_reaches_raw(record: &[u8; DESCRIPTOR_BYTES], base: u64, bytes: u64) {
        let buffer = anaconda_wave::memory::descriptor(words(record)).unwrap();
        assert_eq!(buffer.bound, Some(bytes as u32));
        let dword = WORD_BYTES as u64;
        for n in 0..bytes / dword {
            assert_eq!(buffer.dword_at(n * dword), Ok(base + n * dword));
        }
        assert!(buffer.dword_at(bytes).is_err());
    }

    /// Asserts a wave reads `record` by element index, as an indexed
    /// dword access does: element n at `base + n * stride`, the index
    /// alone range-checked against `elements`.
    fn assert_reaches_elements(
        record: &[u8; DESCRIPTOR_BYTES],
        base: u64,
        stride: u32,
        elements: u32,
    ) {
        use anaconda_wave::memory::{indexed, RangeCheck};
        let buffer = indexed(words(record)).unwrap();
        assert_eq!(
            (buffer.base, buffer.stride, buffer.records, buffer.check),
            (base, stride, elements, RangeCheck::Index)
        );
        for n in [0, 1, elements - 1] {
            let at = base + u64::from(n) * u64::from(stride);
            assert_eq!(buffer.dword(n, 0), Ok(Some(at)), "element {n}");
        }
        assert_eq!(buffer.dword(elements, 0), Ok(None));
    }

    #[test]
    fn a_descriptor_the_host_did_not_write_names_no_view() {
        let made = BufferView::checked(&resource_desc(40), &view_desc(10, 0)).unwrap();
        let good = made.descriptor();
        assert_eq!(BufferView::from_descriptor(&[0; DESCRIPTOR_BYTES]), None);
        assert_eq!(BufferView::from_descriptor(&good[..24]), None);
        // No address, no bytes, bytes not whole elements, a stride, another
        // format, a wrong tag and a reserved dword set.
        let changed = |range: std::ops::Range<usize>, value: u8| {
            let mut bad = good;
            bad[range].fill(value);
            bad
        };
        for bad in [
            changed(0..8, 0),
            changed(8..12, 0),
            changed(8..9, 41),
            changed(6..7, 1),
            changed(12..13, 0),
            changed(16..17, 0),
            changed(24..25, 1),
        ] {
            assert_eq!(BufferView::from_descriptor(&bad), None, "{bad:02x?}");
        }
    }

    /// `resource` or `view` with the dword at `at` set to `value`.
    fn with(mut bytes: Vec<u8>, at: usize, value: u32) -> Vec<u8> {
        put(&mut bytes, at, &value.to_le_bytes());
        bytes
    }

    #[test]
    fn every_resource_field_is_checked() {
        let view = view_desc(10, 0);
        let good = || resource_desc(40);
        assert!(BufferView::checked(&good(), &view).is_some());
        for (at, value) in [
            (in_resource::DIMENSION, 3),
            (in_resource::ALIGNMENT, 0x1000),
            (in_resource::ALIGNMENT + 4, 1),
            (in_resource::WIDTH, 0),
            (in_resource::WIDTH, 44),
            (in_resource::WIDTH + 4, 1),
            (in_resource::HEIGHT_DEPTH_MIPS, 2),
            (in_resource::HEIGHT_DEPTH_MIPS + 4, 0x0002_0001),
            (in_resource::FORMAT, 39),
            (in_resource::SAMPLE_COUNT, 4),
            (in_resource::SAMPLE_QUALITY, 1),
            (in_resource::LAYOUT, 0),
            (in_resource::FLAGS, 4),
        ] {
            let bad = with(good(), at, value);
            assert_eq!(BufferView::checked(&bad, &view), None, "+{at:#x}={value}");
        }
        assert_eq!(BufferView::checked(&good()[..0x30], &view), None);
    }

    #[test]
    fn every_view_field_is_checked() {
        let resource = resource_desc(40);
        let raw = || view_desc(10, 0);
        for (at, value) in [
            (in_view::FORMAT, 41),
            (in_view::FORMAT, 0),
            (in_view::DIMENSION, 4),
            (in_view::COMPONENT_MAPPING, 0x1689),
            (in_view::FIRST_ELEMENT, 1),
            (in_view::FIRST_ELEMENT + 4, 1),
            (in_view::ELEMENTS, 0),
            (in_view::ELEMENTS, 9),
            (in_view::ELEMENTS, 11),
            (in_view::STRIDE, 4),
            (in_view::FLAGS, 0),
            (in_view::FLAGS, 3),
            (in_view::ADDRESS, 0),
            (in_view::ZERO_QWORD, 1),
            (in_view::ZERO_QWORD + 4, 1),
            (in_view::ZERO_DWORD, 1),
        ] {
            let mut bad = with(raw(), at, value);
            if at == in_view::ADDRESS {
                put(&mut bad, at, &0u64.to_le_bytes());
            }
            assert_eq!(
                BufferView::checked(&resource, &bad),
                None,
                "+{at:#x}={value}"
            );
        }
        // The structured form: no format, no flag, no format code, and
        // elements that fill the buffer.
        let structured = || view_desc(5, 8);
        assert!(BufferView::checked(&resource, &structured()).is_some());
        for (at, value) in [
            (in_view::FORMAT, 39),
            (in_view::FLAGS, 1),
            (in_view::FORMAT_CODE, CODE),
            (in_view::STRIDE, 16),
            (in_view::ELEMENTS, 4),
        ] {
            let bad = with(structured(), at, value);
            assert_eq!(
                BufferView::checked(&resource, &bad),
                None,
                "+{at:#x}={value}"
            );
        }
        assert_eq!(BufferView::checked(&resource, &raw()[..0x28]), None);
    }

    #[test]
    fn a_raw_view_with_no_format_code_is_taken_and_keeps_it() {
        let resource = resource_desc(40);
        let raw = with(view_desc(10, 0), in_view::FORMAT_CODE, 0);
        let made = BufferView::checked(&resource, &raw).unwrap();
        assert_eq!((made.stride, made.format_code, made.bytes()), (0, 0, 40));
        assert_eq!(BufferView::from_descriptor(&made.descriptor()), Some(made));
        assert_reaches_raw(&made.descriptor(), ADDRESS, 40);
    }

    #[test]
    fn a_raw_view_whose_format_code_is_a_typed_format_s_number_stays_raw() {
        for (code, _) in TYPED_FORMATS {
            let raw = with(view_desc(10, 0), in_view::FORMAT_CODE, code);
            let made = BufferView::checked(&resource_desc(40), &raw).unwrap();
            assert_eq!((made.stride, made.format_code, made.bytes()), (0, code, 40));
            assert_eq!(BufferView::from_descriptor(&made.descriptor()), Some(made));
            assert_reaches_raw(&made.descriptor(), ADDRESS, 40);
        }
    }

    #[test]
    fn a_view_as_wide_as_a_u32_of_elements_does_not_overflow() {
        let view = BufferView {
            address: ADDRESS,
            elements: u32::MAX,
            stride: u32::MAX,
            format_code: 0,
            writable: false,
        };
        assert_eq!(view.bytes(), u64::from(u32::MAX) * u64::from(u32::MAX));
    }

    use super::fixture::{shader_resource_desc, unordered_desc, R32_TYPELESS, UNORDERED_RAW};
    use anaconda_wave::memory::{Number, FORMAT_BITS};

    /// `DXGI_FORMAT_R32_UINT` and `DXGI_FORMAT_R32G32B32A32_UINT`.
    const R32_UINT: u32 = 42;
    const R32G32B32A32_UINT: u32 = 3;

    /// The bytes every unordered view of the tests below spans.
    const VIEW_BYTES: u64 = 128;

    #[test]
    fn the_three_unordered_forms_are_taken_and_round_trip_writable() {
        let structured = unordered_desc(FORMAT_UNKNOWN, 0, 4, 32, 0);
        let raw = unordered_desc(R32_TYPELESS, 0, 32, 0, UNORDERED_RAW);
        let typed = unordered_desc(R32G32B32A32_UINT, 0, 8, 0, 0);
        let one = unordered_desc(R32_UINT, 0, 32, 0, 0);
        for (desc, stride, format) in [
            (structured, 32, FORMAT_UNKNOWN),
            (raw, 0, R32_TYPELESS),
            (typed, 0, R32G32B32A32_UINT),
            (one, 0, R32_UINT),
        ] {
            let made = BufferView::unordered(ADDRESS, VIEW_BYTES, &desc).unwrap();
            assert_eq!(
                (made.address, made.stride, made.format_code, made.writable),
                (ADDRESS, stride, format, true)
            );
            assert_eq!(made.bytes(), VIEW_BYTES);
            let descriptor = made.descriptor();
            assert_eq!(&descriptor[16..20], b"AVBW");
            assert_eq!(BufferView::from_descriptor(&descriptor), Some(made));
        }
        // A slot 70 record reads back as one the dispatch may not write.
        let read_only = BufferView::checked(&resource_desc(40), &view_desc(10, 0)).unwrap();
        let back = BufferView::from_descriptor(&read_only.descriptor()).unwrap();
        assert!(!back.writable);
    }

    #[test]
    fn a_wave_reaches_each_element_of_a_raw_or_structured_unordered_view() {
        let raw = unordered_desc(R32_TYPELESS, 0, 32, 0, UNORDERED_RAW);
        let made = BufferView::unordered(ADDRESS, VIEW_BYTES, &raw).unwrap();
        assert_reaches_raw(&made.descriptor(), ADDRESS, VIEW_BYTES);
        // Strides of an element of one dword, of two and of the most the
        // descriptor's stride field holds.
        for stride in [4, 32, STRIDE_BITS] {
            let elements = 3;
            let bytes = u64::from(elements * stride);
            let desc = unordered_desc(FORMAT_UNKNOWN, 0, elements, stride, 0);
            let made = BufferView::unordered(ADDRESS, bytes, &desc).unwrap();
            assert_reaches_elements(&made.descriptor(), ADDRESS, stride, elements);
        }
    }

    /// The bytes of the first 16 of a record: what a wave reads through.
    const V_SHARP: std::ops::Range<usize> = 0..record::TAG;

    #[test]
    fn a_shader_view_of_each_logged_form_is_a_read_only_record_of_the_same_elements() {
        const FIRST: u32 = 3;
        const ELEMENTS: u32 = 5;
        // The 18 forms of run 334: each one's format, its stride and flags as
        // described, and its element's bytes.
        let structured = [4, 8, 12, 16, 24, 28, 36, 48, 56, 512];
        let typed = [
            (2, 16),
            (10, 8),
            (36, 4),
            (42, 4),
            (50, 2),
            (57, 2),
            (62, 1),
        ];
        let forms = structured
            .map(|stride| (FORMAT_UNKNOWN, stride, 0, stride))
            .into_iter()
            .chain(typed.map(|(format, element)| (format, 0, 0, element)))
            .chain([(R32_TYPELESS, 0, FLAG_RAW, 4)]);
        for (format, stride, flags, element) in forms {
            let desc = shader_resource_desc(format, FIRST.into(), ELEMENTS, stride, flags);
            let bytes = u64::from((FIRST + ELEMENTS) * element);
            let made = BufferView::shader_resource(ADDRESS, bytes, &desc).unwrap();
            let want = BufferView {
                address: ADDRESS + u64::from(FIRST * element),
                elements: ELEMENTS,
                stride: if flags == FLAG_RAW { 0 } else { element },
                format_code: format,
                writable: false,
            };
            assert_eq!(made, want);
            assert_eq!(made.bytes(), u64::from(ELEMENTS * element));
            let record = made.descriptor();
            assert_eq!(&record[16..20], b"AVBV");
            assert_eq!(BufferView::from_descriptor(&record), Some(made));
            // A wave reaches what it reaches through a writable view of them.
            let desc = unordered_desc(format, FIRST.into(), ELEMENTS, stride, flags);
            let writable = BufferView::unordered(ADDRESS, bytes, &desc).unwrap();
            assert_eq!(record[V_SHARP], writable.descriptor()[V_SHARP]);
        }
    }

    #[test]
    fn every_other_shader_view_of_a_buffer_is_refused() {
        let good = || shader_resource_desc(R32_UINT, 2, 4, 0, 0);
        let made = |desc: &[u8]| BufferView::shader_resource(ADDRESS, 24, desc);
        assert!(made(&good()).is_some());
        for (at, value) in [
            // R10G10B10A2_UNORM, R11G11B10_FLOAT, R8G8B8A8_UNORM_SRGB,
            // B8G8R8A8_UNORM, a typeless format, and raw with no flag.
            (in_view::FORMAT, 24),
            (in_view::FORMAT, 26),
            (in_view::FORMAT, 29),
            (in_view::FORMAT, 87),
            (in_view::FORMAT, 60),
            (in_view::FORMAT, R32_TYPELESS),
            // No format and no stride.
            (in_view::FORMAT, FORMAT_UNKNOWN),
            // A 2D texture's.
            (in_view::DIMENSION, 4),
            // Green first.
            (in_view::COMPONENT_MAPPING, 0x1689),
            // One element past the buffer, its high half too, and none.
            (in_view::FIRST_ELEMENT, 3),
            (in_view::FIRST_ELEMENT + 4, 1),
            // A first element whose bytes wrap to those of element 2.
            (in_view::FIRST_ELEMENT + 4, 1 << 30),
            (in_view::ELEMENTS, 5),
            (in_view::ELEMENTS, 0),
            // A stride and a flag a typed view has not.
            (in_view::STRIDE, 4),
            (in_view::FLAGS, FLAG_RAW),
            (in_view::FLAGS, 2),
        ] {
            assert_eq!(made(&with(good(), at, value)), None, "+{at:#x}={value}");
        }
        for (format, stride, flags) in [
            // A structured or raw view with a flag more, and a raw one with
            // a stride.
            (FORMAT_UNKNOWN, 4, FLAG_RAW),
            (R32_TYPELESS, 0, FLAG_RAW | 2),
            (R32_TYPELESS, 4, FLAG_RAW),
        ] {
            let desc = shader_resource_desc(format, 0, 4, stride, flags);
            assert_eq!(made(&desc), None, "{format} {stride} {flags}");
        }
        // Another length: a method 70 description, and a short one.
        assert_eq!(made(&[good(), vec![0; 0x18]].concat()), None);
        assert_eq!(made(&good()[..0x24]), None);
        // A resource with no address, and one of no bytes (a texture's).
        assert_eq!(BufferView::shader_resource(0, 24, &good()), None);
        assert_eq!(BufferView::shader_resource(ADDRESS, 0, &good()), None);
    }

    #[test]
    fn a_wave_reads_each_typed_view_in_its_format() {
        use Number::{Float, Sint, Snorm, Uint, Unorm};
        // Each DXGI format the views take: its channels, their bytes and
        // how a wave reads each.
        let formats = [
            (2, 4, 4, Float),
            (3, 4, 4, Uint),
            (4, 4, 4, Sint),
            (6, 3, 4, Float),
            (7, 3, 4, Uint),
            (8, 3, 4, Sint),
            (10, 4, 2, Float),
            (11, 4, 2, Unorm),
            (12, 4, 2, Uint),
            (13, 4, 2, Snorm),
            (14, 4, 2, Sint),
            (16, 2, 4, Float),
            (17, 2, 4, Uint),
            (18, 2, 4, Sint),
            (28, 4, 1, Unorm),
            (30, 4, 1, Uint),
            (31, 4, 1, Snorm),
            (32, 4, 1, Sint),
            (34, 2, 2, Float),
            (35, 2, 2, Unorm),
            (36, 2, 2, Uint),
            (37, 2, 2, Snorm),
            (38, 2, 2, Sint),
            (41, 1, 4, Float),
            (42, 1, 4, Uint),
            (43, 1, 4, Sint),
            (49, 2, 1, Unorm),
            (50, 2, 1, Uint),
            (51, 2, 1, Snorm),
            (52, 2, 1, Sint),
            (54, 1, 2, Float),
            (56, 1, 2, Unorm),
            (57, 1, 2, Uint),
            (58, 1, 2, Snorm),
            (59, 1, 2, Sint),
            (61, 1, 1, Unorm),
            (62, 1, 1, Uint),
            (63, 1, 1, Snorm),
            (64, 1, 1, Sint),
        ];
        assert!(TYPED_FORMATS.iter().map(|f| f.0).eq(formats.map(|f| f.0)));
        for (format, channels, bytes, number) in formats {
            let element = u32::from(channels) * u32::from(bytes);
            let elements = VIEW_BYTES as u32 / element;
            let desc = unordered_desc(format, 0, elements, 0, 0);
            let written = BufferView::unordered(ADDRESS, VIEW_BYTES, &desc).unwrap();
            let desc = shader_resource_desc(format, 0, elements, 0, 0);
            let read = BufferView::shader_resource(ADDRESS, VIEW_BYTES, &desc).unwrap();
            assert!(written.writable && !read.writable);
            for made in [written, read] {
                let record = made.descriptor();
                let words = words(&record);
                // A typed access takes its format from word 3.
                let typed = Typed::of(words[3] >> FORMAT_SHIFT & FORMAT_BITS).unwrap();
                assert_eq!(
                    (typed.channels, typed.bytes, typed.number),
                    (channels, bytes, number),
                    "format {format}"
                );
                // The element's channels in order; a load of all four reads
                // the missing ones as Direct3D does.
                let selects: Vec<u32> = anaconda_wave::memory::selects(words[3], 4).collect();
                let (present, missing) = selects.split_at(channels.into());
                let in_order = SELECT_X..SELECT_X + u32::from(channels);
                assert!(present.iter().copied().eq(in_order), "format {format}");
                let defaults = [SELECT_ZERO, SELECT_ZERO, SELECT_ZERO, SELECT_ONE];
                assert_eq!(missing, &defaults[channels.into()..], "format {format}");
                assert_eq!(typed.check_selects(words[3], 4), Ok(()), "format {format}");
                // An indexed typed element n at `base + n * element`, the
                // index range-checked against the elements.
                let buffer = anaconda_wave::memory::indexed(words).unwrap();
                let element_bytes = typed.element_bytes();
                for n in [0, 1, elements - 1] {
                    let at = ADDRESS + u64::from(n) * element_bytes;
                    assert_eq!(buffer.element(n, 0, element_bytes), Ok(Some(at)));
                }
                assert_eq!(buffer.element(elements, 0, element_bytes), Ok(None));
                assert_eq!(BufferView::from_descriptor(&record), Some(made));
            }
        }
    }

    #[test]
    fn a_format_a_texture_view_takes_too_has_the_same_number() {
        let both = TYPED_FORMATS
            .iter()
            .filter_map(|&(format, buffer)| Some((buffer, shader_view::image_format(format)?)));
        let both: Vec<_> = both.collect();
        assert_eq!(both.len(), 14);
        assert!(both.iter().all(|(buffer, image)| buffer == image));
    }

    #[test]
    fn a_form_names_the_dimension_the_format_and_a_buffer_s_kind() {
        let read = |desc: &[u8]| Form::shader_resource(desc).unwrap().to_string();
        let desc = |format, stride, flags| shader_resource_desc(format, 7, 9, stride, flags);
        assert_eq!(read(&desc(24, 0, 0)), "dimension 1, format 24, typed");
        assert_eq!(read(&desc(39, 0, 1)), "dimension 1, format 39, raw");
        assert_eq!(
            read(&desc(0, 16, 0)),
            "dimension 1, format 0, structured of 16 bytes"
        );
        assert_eq!(
            read(&desc(0, 16, 2)),
            "dimension 1, format 0, stride 16, flags 0x2"
        );
        let green_first = with(desc(42, 0, 0), in_view::COMPONENT_MAPPING, 0x1689);
        assert_eq!(
            read(&green_first),
            "dimension 1, format 42, typed, mapping 0x1689"
        );
        // A cube's: no stride or flags, whatever its dwords there.
        let cube = |stride, flags| with(desc(98, stride, flags), in_view::DIMENSION, 9);
        assert_eq!(read(&cube(16, 2)), "dimension 9, format 98");
        assert_eq!(
            Form::shader_resource(&cube(16, 2)),
            Form::shader_resource(&cube(0, 0))
        );
        // The elements are no part of it.
        let other = shader_resource_desc(24, 0, 1, 0, 0);
        assert_eq!(
            Form::shader_resource(&other),
            Form::shader_resource(&desc(24, 0, 0))
        );
        // An unordered view has no mapping, and its stride elsewhere.
        let written = Form::unordered(&unordered_desc(0, 7, 9, 16, 0)).unwrap();
        assert_eq!(
            written.to_string(),
            "dimension 1, format 0, structured of 16 bytes"
        );
        assert_eq!(Form::unordered(&[0; 0x27]), None);
        assert_eq!(Form::shader_resource(&[0; 0x27]), None);
    }

    /// What this proves: a description of no resource makes a null view of its
    /// dimension, whatever its format, but none of a dimension no T# is made
    /// of, or with its channels mapped otherwise; and its dwords are the ones
    /// written out here, which no host record has and each tells apart.
    #[test]
    fn a_null_view_is_of_a_forms_dimension_and_no_record() {
        // `RAW_DWORDS` with its last three selects 0.
        let buffer = [0, 0, 0, 0x1101_4004, 0, 0, 0, 0];
        assert_eq!(NullView::Buffer.words(), buffer);
        let of = |dimension, format| {
            let desc = with(vec![0; 0x28], in_unordered::DIMENSION, dimension);
            let desc = with(desc, in_unordered::FORMAT, format);
            let unordered = Form::unordered(&desc).unwrap().null();
            let desc = with(desc, in_view::COMPONENT_MAPPING, DEFAULT_COMPONENT_MAPPING);
            let read = Form::shader_resource(&desc).unwrap().null();
            // No unordered view is of a cube or of a cube array.
            let cube = matches!(dimension, 9 | 10);
            assert_eq!(unordered, read.filter(|_| !cube), "{dimension}");
            let desc = with(desc, in_view::COMPONENT_MAPPING, 0x1689);
            assert_eq!(Form::shader_resource(&desc).unwrap().null(), None);
            read
        };
        // R32_UINT, as run 334's ten; a format no view of a resource has.
        for format in [R32_UINT, 24] {
            for (dimension, null) in [
                (1, NullView::Buffer),
                (2, NullView::Image(Shape::Line)),
                (4, NullView::Image(Shape::Plane)),
                (5, NullView::Image(Shape::Layers)),
                (8, NullView::Image(Shape::Volume)),
                // A cube and a cube array.
                (9, NullView::Image(Shape::Layers)),
                (10, NullView::Image(Shape::Layers)),
            ] {
                assert_eq!(of(dimension, format), Some(null));
                assert_eq!(NullView::of(null.words()), Some(null));
                let bytes = null.descriptor();
                assert_eq!(BufferView::from_descriptor(&bytes), None);
                assert_eq!(u32_at(&bytes, 12), null.words()[3]);
            }
            // None, a 1D array, a multisampled texture, its array, and none
            // Direct3D has.
            for dimension in [0, 3, 6, 7, 12] {
                assert_eq!(of(dimension, format), None, "{dimension}");
            }
        }
        assert_eq!(NullView::of([0; 8]), None);
        let made = BufferView::bounded(ADDRESS, 8).unwrap().descriptor();
        let made = std::array::from_fn(|i| u32_at(&made, i * WORD_BYTES));
        assert_eq!(NullView::of(made), None);
    }

    /// What this proves: each way a wave reaches through a null buffer's
    /// descriptor is out of range at its first byte, and gives 0 there and in
    /// every channel of a typed load.
    #[test]
    fn a_wave_reaches_nothing_through_a_null_buffer() {
        use anaconda_wave::memory::{descriptor, lane_buffer, scalar_descriptor, typed_descriptor};
        let record = words(&NullView::Buffer.descriptor());
        let scalar = scalar_descriptor(record).unwrap();
        assert_eq!(scalar.scalar_dword_at(0), Ok(None));
        for raw in [descriptor, typed_descriptor] {
            for indexed in [false, true] {
                let buffer = lane_buffer(record, indexed, raw).unwrap();
                for (index, offset) in [(0, 0), (1, 0), (0, 4), (u32::MAX, 0)] {
                    assert_eq!(buffer.dword(index, offset), Ok(None));
                    assert_eq!(buffer.element(index, offset, 4), Ok(None));
                }
                assert!((0..4).all(|i| buffer.out_of_range_dword(i) == Ok(0)));
            }
        }
        let typed = Typed::of(record[3] >> FORMAT_SHIFT & FORMAT_BITS).unwrap();
        assert_eq!(typed.check_selects(record[3], 4), Ok(()));
        let mut selects = anaconda_wave::memory::selects(record[3], 4);
        assert!(selects.all(|select| typed.selected(select, &[0; 4]) == 0));
    }

    #[test]
    fn a_form_is_taken_when_some_view_of_it_is() {
        let buffer = |format, stride, flags| {
            // Elements past every buffer are no part of the form.
            let desc = shader_resource_desc(format, u64::MAX, 0, stride, flags);
            Form::shader_resource(&desc).unwrap().taken()
        };
        assert!(buffer(R32_UINT, 0, 0) && buffer(FORMAT_UNKNOWN, STRIDE_BITS, 0));
        assert!(buffer(R32_TYPELESS, 0, FLAG_RAW));
        // R10G10B10A2_UNORM, no format, a typeless one, raw of no flag, a
        // flag more, and a stride past the descriptor's field.
        assert!(!buffer(24, 0, 0) && !buffer(FORMAT_UNKNOWN, 0, 0));
        assert!(!buffer(60, 0, 0) && !buffer(R32_TYPELESS, 0, 0));
        assert!(!buffer(FORMAT_UNKNOWN, 16, 2));
        assert!(!buffer(FORMAT_UNKNOWN, STRIDE_BITS + 1, 0));
        // A texture's: each dimension and format that is served, and a
        // multisampled one, a 1D array, R10G10B10A2_UNORM and a typeless
        // format.
        let texture = |dimension, format| {
            let desc = with(vec![0; 0x28], in_unordered::DIMENSION, dimension);
            let desc = with(desc, in_unordered::FORMAT, format);
            Form::unordered(&desc).unwrap().taken()
        };
        assert!([2, 4, 5, 8].iter().all(|&dimension| texture(dimension, 98)));
        // A cube and a cube array, which a shader resource view alone is of.
        for dimension in [9, 10] {
            let desc = with(vec![0; 0x28], in_view::DIMENSION, dimension);
            let desc = with(desc, in_view::FORMAT, 98);
            let desc = with(desc, in_view::COMPONENT_MAPPING, DEFAULT_COMPONENT_MAPPING);
            assert!(Form::shader_resource(&desc).unwrap().taken());
            assert!(!texture(dimension, 98), "{dimension}");
        }
        assert!(!texture(3, 98) && !texture(6, 98) && !texture(4, 24) && !texture(4, 97));
        // Green first, of a buffer and of a texture.
        for dimension in [DIMENSION_BUFFER, 4] {
            let desc = with(vec![0; 0x28], in_view::DIMENSION, dimension);
            let desc = with(desc, in_view::FORMAT, R32_UINT);
            let mapped = |mapping| {
                let desc = with(desc.clone(), in_view::COMPONENT_MAPPING, mapping);
                Form::shader_resource(&desc).unwrap().taken()
            };
            assert!(mapped(DEFAULT_COMPONENT_MAPPING) && !mapped(0x1689));
        }
    }

    #[test]
    fn a_stride_past_the_descriptor_field_is_refused() {
        let wide = STRIDE_BITS + 1;
        let desc = unordered_desc(FORMAT_UNKNOWN, 0, 1, wide, 0);
        assert_eq!(BufferView::unordered(ADDRESS, u64::from(wide), &desc), None);
        let width = u64::from(wide);
        let view = fixture::view_desc(1, wide, ADDRESS);
        assert_eq!(BufferView::checked(&resource_desc(width), &view), None);
    }

    #[test]
    fn a_first_element_moves_the_address_by_whole_elements() {
        let desc = unordered_desc(FORMAT_UNKNOWN, 3, 2, 32, 0);
        let made = BufferView::unordered(ADDRESS, 5 * 32, &desc).unwrap();
        assert_eq!(made.address, ADDRESS + 96);
        assert_eq!(made.bytes(), 64);
        // One element further ends past the resource.
        let past = unordered_desc(FORMAT_UNKNOWN, 4, 2, 32, 0);
        assert_eq!(BufferView::unordered(ADDRESS, 5 * 32, &past), None);
    }

    #[test]
    fn every_other_unordered_form_is_refused() {
        let good = || unordered_desc(FORMAT_UNKNOWN, 0, 4, 32, 0);
        assert!(BufferView::unordered(ADDRESS, 128, &good()).is_some());
        for (at, value) in [
            // A texture's dimension, a counter, a flag on a structured view.
            (in_unordered::DIMENSION, 4),
            (in_unordered::COUNTER_OFFSET, 16),
            (in_unordered::FLAGS, UNORDERED_RAW),
            // A first element whose bytes wrap to 0.
            (in_unordered::FIRST_ELEMENT + 4, 1 << 27),
            // Elements past the resource, and none.
            (in_unordered::ELEMENTS, 5),
            (in_unordered::ELEMENTS, 0),
            // A typed form whose format is not in the table.
            (in_unordered::STRIDE, 0),
        ] {
            let mut bad = good();
            put(&mut bad, at, &value.to_le_bytes());
            assert_eq!(
                BufferView::unordered(ADDRESS, 128, &bad),
                None,
                "+{at:#x}={value}"
            );
        }
        for bad in [
            // A format not in the table, raw without its flag, R32 typeless
            // with a stride.
            unordered_desc(0x1a, 0, 4, 0, 0),
            unordered_desc(R32_TYPELESS, 0, 4, 0, 0),
            unordered_desc(R32_TYPELESS, 0, 4, 4, UNORDERED_RAW),
            // A first element whose bytes overflow.
            unordered_desc(FORMAT_UNKNOWN, u64::MAX / 2, 1, 32, 0),
        ] {
            assert_eq!(BufferView::unordered(ADDRESS, 128, &bad), None);
        }
        // A short description, none at all, a resource with no address or
        // past 48 bits, and one with no bytes.
        assert_eq!(BufferView::unordered(ADDRESS, 128, &good()[..0x20]), None);
        assert_eq!(BufferView::unordered(ADDRESS, 128, &[]), None);
        assert_eq!(BufferView::unordered(0, 128, &good()), None);
        assert_eq!(BufferView::unordered(1 << 48, 128, &good()), None);
        assert_eq!(BufferView::unordered(ADDRESS, 0, &good()), None);
        let second = unordered_desc(FORMAT_UNKNOWN, 1, 1, 32, 0);
        assert_eq!(BufferView::unordered(0, 128, &second), None);
    }
}
