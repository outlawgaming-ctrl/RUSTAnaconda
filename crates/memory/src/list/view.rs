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
//! through (`anaconda_wave::memory::descriptor`): the view's bytes, raw
//! dwords, bound to its size. Its base is the low half of the address:
//! the title's shaders address title memory by low halves (run 108's
//! survey; `list::resolve::low_window`), so the wave is given its memory
//! there. The rest keeps what the descriptor does not.
//!
//! Run 78 read two call sites, which build two forms: a structured view
//! (no format, a stride) and a raw view of dwords. Every other form is
//! refused.

use super::{u32_at, u64_at, WORD_BYTES};
use anaconda_wave::memory::RAW_BOUNDED;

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
const DEFAULT_COMPONENT_MAPPING: u32 = 0x1688;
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

/// Field offsets in the record: the buffer descriptor's four words, then
/// what it does not hold.
mod record {
    pub const BASE_LOW: usize = 0;
    pub const BASE_HIGH_AND_STRIDE: usize = 4;
    pub const RECORDS: usize = 8;
    pub const FORMAT: usize = 12;
    pub const TAG: usize = 16;
    pub const FORMAT_CODE: usize = 20;
    pub const ADDRESS_HIGH: usize = 24;
    pub const STRIDE: usize = 28;
}

/// A buffer view over title memory, in one of the two proven forms.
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
    /// the title gave it.
    pub format_code: u32,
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
        };
        // The elements fill the buffer exactly: the call sites divide the
        // width by the element size, so anything else is another form.
        // The descriptor bounds the view in a dword of bytes.
        let whole = made.elements != 0
            && made.address != 0
            && made.bytes() == width
            && u32::try_from(width).is_ok();
        (form_fits && fixed_fits && whole).then_some(made)
    }

    /// The bytes the view spans.
    pub fn bytes(&self) -> u64 {
        let element = match self.stride {
            0 => WORD_BYTES as u64,
            stride => u64::from(stride),
        };
        u64::from(self.elements) * element
    }

    /// The record the host writes into the title's descriptor.
    pub fn descriptor(&self) -> [u8; DESCRIPTOR_BYTES] {
        let mut bytes = [0; DESCRIPTOR_BYTES];
        let mut put = |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
        put(record::BASE_LOW, &(self.address as u32).to_le_bytes());
        // A base high half of 0 and a stride of 0: bound in bytes.
        put(record::BASE_HIGH_AND_STRIDE, &0u32.to_le_bytes());
        put(record::RECORDS, &(self.bytes() as u32).to_le_bytes());
        put(record::FORMAT, &RAW_BOUNDED.to_le_bytes());
        put(record::TAG, &RECORD_TAG.to_le_bytes());
        put(record::FORMAT_CODE, &self.format_code.to_le_bytes());
        put(
            record::ADDRESS_HIGH,
            &((self.address >> u32::BITS) as u32).to_le_bytes(),
        );
        put(record::STRIDE, &self.stride.to_le_bytes());
        bytes
    }

    /// The view a descriptor's bytes record, or `None` when the host did
    /// not write them.
    pub fn from_descriptor(bytes: &[u8]) -> Option<BufferView> {
        let recorded = bytes.len() == DESCRIPTOR_BYTES
            && u32_at(bytes, record::TAG) == RECORD_TAG
            && u32_at(bytes, record::BASE_HIGH_AND_STRIDE) == 0
            && u32_at(bytes, record::FORMAT) == RAW_BOUNDED;
        if !recorded {
            return None;
        }
        let address = u64::from(u32_at(bytes, record::BASE_LOW))
            | u64::from(u32_at(bytes, record::ADDRESS_HIGH)) << u32::BITS;
        let stride = u32_at(bytes, record::STRIDE);
        let element = if stride == 0 {
            WORD_BYTES as u32
        } else {
            stride
        };
        let bytes_viewed = u32_at(bytes, record::RECORDS);
        let view = BufferView {
            format_code: u32_at(bytes, record::FORMAT_CODE),
            address,
            elements: bytes_viewed / element,
            stride,
        };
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
        in_resource, in_view, DEFAULT_COMPONENT_MAPPING, DIMENSION_BUFFER, FLAG_RAW,
        FORMAT_R32_TYPELESS, FORMAT_UNKNOWN, LAYOUT_ROW_MAJOR, ONE_ROW_SLICE_AND_MIP,
        RESOURCE_DESC_BYTES, VIEW_DESC_BYTES,
    };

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
            }
        );
        assert_eq!(structured.bytes(), 72);
        let raw = BufferView::checked(&resource_desc(40), &view_desc(10, 0)).unwrap();
        assert_eq!((raw.stride, raw.format_code, raw.bytes()), (0, CODE, 40));
        // An address above 4 GiB keeps its high half in the record.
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
            assert_eq!(buffer.base, made.address & 0xffff_ffff);
            assert_eq!(buffer.bound, Some(made.bytes() as u32));
        }
    }

    #[test]
    fn a_descriptor_the_host_did_not_write_names_no_view() {
        let made = BufferView::checked(&resource_desc(40), &view_desc(10, 0)).unwrap();
        let good = made.descriptor();
        assert_eq!(BufferView::from_descriptor(&[0; DESCRIPTOR_BYTES]), None);
        assert_eq!(BufferView::from_descriptor(&good[..24]), None);
        // No address, no bytes, bytes not whole elements, a base high half
        // or stride, another format, and a wrong tag.
        let changed = |range: std::ops::Range<usize>, value: u8| {
            let mut bad = good;
            bad[range].fill(value);
            bad
        };
        let mut no_address = changed(0..4, 0);
        no_address[24..28].fill(0);
        for bad in [
            no_address,
            changed(8..12, 0),
            changed(8..9, 41),
            changed(4..5, 1),
            changed(6..7, 1),
            changed(12..13, 0),
            changed(16..17, 0),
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
        };
        assert_eq!(view.bytes(), u64::from(u32::MAX) * u64::from(u32::MAX));
    }
}
