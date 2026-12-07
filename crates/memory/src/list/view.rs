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
//! through (`anaconda_wave::memory::descriptor`): the view's bytes at its
//! full address, as the descriptors the title writes itself hold them
//! (run 123), raw dwords, bound to its size. The rest keeps what the
//! descriptor does not.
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
use anaconda_wave::memory::{BASE_HIGH, RAW_BOUNDED};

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

/// The typed formats an unordered-access buffer view is taken in, with
/// the bytes of one element: the 32-bit one-channel formats and the
/// four-channel ones. Another format is added by name when a run shows it.
const TYPED_FORMATS: [(u32, u32); 12] = [
    // DXGI_FORMAT_R32G32B32A32_FLOAT, _UINT, _SINT.
    (2, 16),
    (3, 16),
    (4, 16),
    // DXGI_FORMAT_R16G16B16A16_FLOAT, _UINT, _SINT.
    (10, 8),
    (12, 8),
    (14, 8),
    // DXGI_FORMAT_R8G8B8A8_UNORM, _UINT, _SINT.
    (28, 4),
    (30, 4),
    (32, 4),
    // DXGI_FORMAT_R32_FLOAT, _UINT, _SINT.
    (41, 4),
    (42, 4),
    (43, 4),
];

/// The bytes of one element of a typed view in `format`, or `None` for a
/// format not in [`TYPED_FORMATS`].
fn typed_element_bytes(format: u32) -> Option<u32> {
    TYPED_FORMATS
        .iter()
        .find(|&&(f, _)| f == format)
        .map(|&(_, bytes)| bytes)
}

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
/// what it does not hold.
mod record {
    pub const BASE_LOW: usize = 0;
    pub const BASE_HIGH_AND_STRIDE: usize = 4;
    pub const RECORDS: usize = 8;
    pub const FORMAT: usize = 12;
    pub const TAG: usize = 16;
    pub const FORMAT_CODE: usize = 20;
    pub const RESERVED: usize = 24;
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
    /// not 0 for a raw one. What it means is not known, so it is kept as
    /// the title gave it. An unordered-access view keeps its DXGI format
    /// here instead.
    pub format_code: u32,
    /// An unordered-access view: a dispatch may write through it.
    pub writable: bool,
}

impl BufferView {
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
        // The two forms: structured, or raw dwords. Each fixes the flags
        // and whether the console's format code is set.
        let form_fits = match (format, stride) {
            (FORMAT_UNKNOWN, 1..) => flags == 0 && format_code == 0,
            (FORMAT_R32_TYPELESS, 0) => flags == FLAG_RAW && format_code != 0,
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
        // The descriptor holds a 48-bit base and bounds the view in a
        // dword of bytes.
        let whole = made.elements != 0
            && made.address != 0
            && made.address >> 48 == 0
            && made.bytes() == width
            && u32::try_from(width).is_ok();
        (form_fits && fixed_fits && whole).then_some(made)
    }

    /// The unordered-access view of the buffer at `resource_address` of
    /// `resource_bytes` bytes that `description` (a
    /// `D3D12_UNORDERED_ACCESS_VIEW_DESC`, [`UNORDERED_DESC_BYTES`] long)
    /// names, or `None` when it is not one of three forms: structured (no
    /// format, a stride, no flag), raw (R32 typeless, no stride, the raw
    /// flag) or typed (a format in [`TYPED_FORMATS`], no stride, no flag).
    /// No counter, and the elements inside the resource.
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
            (_, 0, 0) => typed_element_bytes(format)?,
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
        // As a proven view: a 48-bit base, bound in a dword of bytes.
        let inside = elements != 0
            && start.checked_add(bytes)? <= resource_bytes
            && made.address != 0
            && made.address >> 48 == 0
            && u32::try_from(bytes).is_ok();
        (fixed_fits && inside).then_some(made)
    }

    /// The bytes the view spans.
    pub fn bytes(&self) -> u64 {
        u64::from(self.elements) * u64::from(self.element_bytes())
    }

    /// The bytes of one element: the stride, else a typed writable view's
    /// format's, else a dword.
    fn element_bytes(&self) -> u32 {
        let typed = self.writable.then(|| typed_element_bytes(self.format_code));
        match (self.stride, typed.flatten()) {
            (0, Some(bytes)) => bytes,
            (0, None) => WORD_BYTES as u32,
            (stride, _) => stride,
        }
    }

    /// The record the host writes into the title's descriptor.
    pub fn descriptor(&self) -> [u8; DESCRIPTOR_BYTES] {
        let mut bytes = [0; DESCRIPTOR_BYTES];
        let mut put = |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
        put(record::BASE_LOW, &(self.address as u32).to_le_bytes());
        // The base's bits 47:32 and a stride of 0: bound in bytes.
        let high = (self.address >> u32::BITS) as u32 & BASE_HIGH;
        put(record::BASE_HIGH_AND_STRIDE, &high.to_le_bytes());
        put(record::RECORDS, &(self.bytes() as u32).to_le_bytes());
        put(record::FORMAT, &RAW_BOUNDED.to_le_bytes());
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
        let recorded = (tag == RECORD_TAG || tag == WRITABLE_TAG)
            && u32_at(bytes, record::BASE_HIGH_AND_STRIDE) & !BASE_HIGH == 0
            && u32_at(bytes, record::FORMAT) == RAW_BOUNDED
            && u32_at(bytes, record::RESERVED) == 0;
        if !recorded {
            return None;
        }
        let address = u64::from(u32_at(bytes, record::BASE_LOW))
            | u64::from(u32_at(bytes, record::BASE_HIGH_AND_STRIDE)) << u32::BITS;
        let mut view = BufferView {
            format_code: u32_at(bytes, record::FORMAT_CODE),
            address,
            elements: 0,
            stride: u32_at(bytes, record::STRIDE),
            writable: tag == WRITABLE_TAG,
        };
        let element = view.element_bytes();
        let bytes_viewed = u32_at(bytes, record::RECORDS);
        view.elements = bytes_viewed / element;
        let whole = bytes_viewed % element == 0;
        (whole && view.elements != 0 && view.address != 0).then_some(view)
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
            // The first 16 bytes are the descriptor a wave reads through.
            let words = std::array::from_fn(|i| u32_at(&descriptor, i * 4));
            let buffer = anaconda_wave::memory::descriptor(words).unwrap();
            assert_eq!(buffer.base, made.address);
            assert_eq!(buffer.bound, Some(made.bytes() as u32));
        }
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
            (in_view::FORMAT_CODE, 0),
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

    /// `DXGI_FORMAT_R32_UINT` and `DXGI_FORMAT_R32G32B32A32_UINT`.
    const R32_UINT: u32 = 42;
    const R32G32B32A32_UINT: u32 = 3;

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
            let made = BufferView::unordered(ADDRESS, 128, &desc).unwrap();
            assert_eq!(
                (made.address, made.stride, made.format_code, made.writable),
                (ADDRESS, stride, format, true)
            );
            assert_eq!(made.bytes(), 128);
            let descriptor = made.descriptor();
            assert_eq!(&descriptor[16..20], b"AVBW");
            assert_eq!(BufferView::from_descriptor(&descriptor), Some(made));
            let words = std::array::from_fn(|i| u32_at(&descriptor, i * 4));
            let buffer = anaconda_wave::memory::descriptor(words).unwrap();
            assert_eq!((buffer.base, buffer.bound), (ADDRESS, Some(128)));
        }
        // A slot 70 record reads back as one the dispatch may not write.
        let read_only = BufferView::checked(&resource_desc(40), &view_desc(10, 0)).unwrap();
        let back = BufferView::from_descriptor(&read_only.descriptor()).unwrap();
        assert!(!back.writable);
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
