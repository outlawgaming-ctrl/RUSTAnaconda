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
//! Unordered-access views of a buffer the host made (the PC's
//! `CreateUnorderedAccessView`, compute replay plan D) keep the same
//! record under a second tag, so a dispatch can tell a view it may write
//! from one it may only read ([`BufferView::unordered`]).

use super::{u32_at, u64_at, WORD_BYTES};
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
/// `D3D12_BUFFER_UAV_FLAG_RAW`.
const UNORDERED_FLAG_RAW: u32 = 1;

/// The typed formats an unordered-access buffer view is taken in, each
/// with the gfx10 buffer format a wave reads it in (`anaconda_wave`'s
/// `TYPED_FORMATS` numbering): the 32-bit one-channel formats and the
/// four-channel ones. Another format is added by name when a run shows it.
const TYPED_FORMATS: [(u32, u32); 12] = [
    // DXGI_FORMAT_R32G32B32A32_FLOAT, _UINT, _SINT: 32_32_32_32_FLOAT,
    // _UINT, _SINT.
    (2, 77),
    (3, 75),
    (4, 76),
    // DXGI_FORMAT_R16G16B16A16_FLOAT, _UINT, _SINT: 16_16_16_16_FLOAT,
    // _UINT, _SINT.
    (10, 71),
    (12, 69),
    (14, 70),
    // DXGI_FORMAT_R8G8B8A8_UNORM, _UINT, _SINT: 8_8_8_8_UNORM, _UINT, _SINT.
    (28, 56),
    (30, 60),
    (32, 61),
    // DXGI_FORMAT_R32_FLOAT, _UINT, _SINT: 32_FLOAT, _UINT, _SINT.
    (41, 22),
    (42, 20),
    (43, 21),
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
/// `D3D12_BUFFER_SRV_FLAG_RAW`.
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

/// Field offsets in the view description. The dwords at 0x0c and 0x24 are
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
    /// The bytes of one element of a structured view, or 0 for a raw view
    /// of dwords.
    pub stride: u32,
    /// The console's code for the view's format: 0 for a structured view,
    /// any value for a raw one. What it means is not known, so it is kept as
    /// the title gave it. An unordered-access view keeps its DXGI format
    /// here instead.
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
        let (format, stride) = (dword(in_unordered::FORMAT), dword(in_unordered::STRIDE));
        let element = match (format, stride, dword(in_unordered::FLAGS)) {
            (FORMAT_UNKNOWN, 1.., 0) => stride,
            (FORMAT_R32_TYPELESS, 0, UNORDERED_FLAG_RAW) => WORD_BYTES as u32,
            (_, 0, 0) => typed_format(format)?.1.element_bytes() as u32,
            _ => return None,
        };
        let fixed_fits = dword(in_unordered::DIMENSION) == UNORDERED_DIMENSION_BUFFER
            && u64_at(description, in_unordered::COUNTER_OFFSET) == 0;
        let elements = dword(in_unordered::ELEMENTS);
        // Checked: the first element is a u64 from the title.
        let start =
            u64_at(description, in_unordered::FIRST_ELEMENT).checked_mul(u64::from(element))?;
        let bytes = u64::from(elements) * u64::from(element);
        let made = BufferView {
            address: resource_address.checked_add(start)?,
            elements,
            stride,
            format_code: format,
            writable: true,
        };
        let inside = start.checked_add(bytes)? <= resource_bytes;
        (fixed_fits && inside && made.expressible()).then_some(made)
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

    /// A typed writable view's buffer format and element, else `None`.
    fn typed(&self) -> Option<(u32, Typed)> {
        self.writable
            .then(|| typed_format(self.format_code))
            .flatten()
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
        in_resource, in_unordered, in_view, DEFAULT_COMPONENT_MAPPING, DIMENSION_BUFFER, FLAG_RAW,
        FORMAT_R32_TYPELESS, FORMAT_UNKNOWN, LAYOUT_ROW_MAJOR, ONE_ROW_SLICE_AND_MIP,
        RESOURCE_DESC_BYTES, UNORDERED_DESC_BYTES, UNORDERED_DIMENSION_BUFFER, VIEW_DESC_BYTES,
    };

    /// `DXGI_FORMAT_R32_TYPELESS`, a raw view's format.
    pub const R32_TYPELESS: u32 = FORMAT_R32_TYPELESS;
    /// `D3D12_BUFFER_UAV_FLAG_RAW`.
    pub const UNORDERED_RAW: u32 = super::UNORDERED_FLAG_RAW;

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

    use super::fixture::{unordered_desc, R32_TYPELESS, UNORDERED_RAW};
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

    #[test]
    fn a_wave_reads_each_typed_unordered_view_in_its_format() {
        // Each DXGI format the views take: its channels, their bytes and
        // how a wave reads each.
        let formats = [
            (2, 4, 4, Number::Float),
            (3, 4, 4, Number::Uint),
            (4, 4, 4, Number::Sint),
            (10, 4, 2, Number::Float),
            (12, 4, 2, Number::Uint),
            (14, 4, 2, Number::Sint),
            (28, 4, 1, Number::Unorm),
            (30, 4, 1, Number::Uint),
            (32, 4, 1, Number::Sint),
            (41, 1, 4, Number::Float),
            (42, 1, 4, Number::Uint),
            (43, 1, 4, Number::Sint),
        ];
        assert_eq!(formats.len(), TYPED_FORMATS.len());
        for (format, channels, bytes, number) in formats {
            let element = u32::from(channels) * u32::from(bytes);
            let elements = VIEW_BYTES as u32 / element;
            let desc = unordered_desc(format, 0, elements, 0, 0);
            let made = BufferView::unordered(ADDRESS, VIEW_BYTES, &desc).unwrap();
            let record = made.descriptor();
            let words = words(&record);
            // A typed access takes its format from word 3.
            let typed = Typed::of(words[3] >> FORMAT_SHIFT & FORMAT_BITS).unwrap();
            assert_eq!(
                (typed.channels, typed.bytes, typed.number),
                (channels, bytes, number),
                "format {format}"
            );
            // A typed store's channels in order; a load of all four reads
            // the missing ones as Direct3D does.
            let selects: Vec<u32> = anaconda_wave::memory::selects(words[3], 4).collect();
            let present = SELECT_X..SELECT_X + u32::from(channels);
            assert!(selects.iter().copied().take(channels.into()).eq(present));
            assert_eq!(typed.check_selects(words[3], 4), Ok(()), "format {format}");
            if channels == 1 {
                assert_eq!(selects[1..], [SELECT_ZERO, SELECT_ZERO, SELECT_ONE]);
            }
            // An indexed typed element n at `base + n * element`, the index
            // range-checked against the elements.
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
    }
}
