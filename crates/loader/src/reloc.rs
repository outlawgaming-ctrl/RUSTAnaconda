//! Base relocations: the 64-bit addresses to adjust when the image is
//! placed somewhere other than its preferred base.

use crate::pe::{dir, Executable};
use crate::LoadError;

pub(crate) const BLOCK_HEADER_SIZE: usize = 8;
/// Offset of the block size in a block header, after the page RVA.
pub(crate) const BLOCK_SIZE_FIELD: usize = 4;
pub(crate) const ENTRY_SIZE: usize = 2;
pub(crate) const TYPE_SHIFT: u16 = 12;
const OFFSET_MASK: u16 = 0x0fff;
/// A block covers one 4 KiB page, and its page RVA is aligned to one.
const PAGE_SIZE: u32 = 0x1000;
/// IMAGE_REL_BASED_ABSOLUTE: padding, no fix-up.
pub(crate) const REL_ABSOLUTE: u16 = 0;
/// IMAGE_REL_BASED_DIR64: a 64-bit address.
pub(crate) const REL_DIR64: u16 = 10;
/// Bytes a DIR64 fix-up rewrites.
const DIR64_SIZE: u32 = 8;

const WHAT: &str = "relocation table";

/// RVAs of every 64-bit address to adjust, in table order. Each is checked
/// to lie inside the image, so applying them cannot go out of bounds.
pub(crate) fn read(exe: &Executable) -> Result<Vec<u32>, LoadError> {
    let Some(d) = exe.directory(dir::BASE_RELOC) else {
        return Ok(Vec::new());
    };
    let table = exe.file_slice_at_rva(d.rva, d.size as usize, WHAT)?;
    let mut fixups = Vec::new();
    let mut at = 0usize;
    while at + BLOCK_HEADER_SIZE <= table.len() {
        let field =
            |off: usize| u32::from_le_bytes(table[off..off + 4].try_into().expect("4 bytes"));
        let page = field(at);
        let block_size = field(at + BLOCK_SIZE_FIELD) as usize;
        let block_rva = d.rva as usize + at;
        if block_size < BLOCK_HEADER_SIZE
            || block_size > table.len() - at
            || block_size % ENTRY_SIZE != 0
        {
            return Err(malformed(format!(
                "block at {block_rva:#x} has size {block_size:#x}"
            )));
        }
        if page % PAGE_SIZE != 0 || page >= exe.size_of_image {
            return Err(malformed(format!(
                "block at {block_rva:#x} names page {page:#x}, not an aligned page of the image"
            )));
        }
        for entry in table[at + BLOCK_HEADER_SIZE..at + block_size].chunks_exact(ENTRY_SIZE) {
            let entry = u16::from_le_bytes([entry[0], entry[1]]);
            match entry >> TYPE_SHIFT {
                REL_ABSOLUTE => {}
                REL_DIR64 => {
                    // The page is below size_of_image (a u32), so no overflow.
                    let rva = page + u32::from(entry & OFFSET_MASK);
                    if rva + DIR64_SIZE > exe.size_of_image {
                        return Err(malformed(format!("fix-up at {rva:#x} runs past the image")));
                    }
                    fixups.push(rva);
                }
                other => {
                    return Err(LoadError::Unsupported {
                        what: WHAT,
                        detail: format!("relocation type {other} on page {page:#x}"),
                    })
                }
            }
        }
        at += block_size;
    }
    Ok(fixups)
}

fn malformed(detail: String) -> LoadError {
    LoadError::Malformed { what: WHAT, detail }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testpe::{self, put16, put32, TestPe};

    fn parse_err(f: &[u8]) -> LoadError {
        Executable::parse(f).unwrap_err()
    }

    #[test]
    fn reads_dir64_fixups_and_skips_padding() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        assert_eq!(exe.relocations, [TestPe::DATA_RVA, TestPe::DATA_RVA + 8]);
    }

    #[test]
    fn unknown_type_is_refused() {
        let file = TestPe::new().reloc_type(3).build();
        assert!(matches!(
            parse_err(&file),
            LoadError::Unsupported { what: WHAT, .. }
        ));
    }

    #[test]
    fn bad_block_sizes_are_refused() {
        // Under the header size, odd, and past the directory's end.
        for size in [4, 0xb, 0x18] {
            let file = TestPe::new().reloc_block_size(size).build();
            let e = parse_err(&file);
            assert!(e.to_string().contains("has size"), "{size:#x}: {e}");
        }
    }

    #[test]
    fn hostile_pages_are_refused() {
        // Near the top of the address space, unaligned, past the image.
        for page in [0xffff_f000, TestPe::DATA_RVA + 4, TestPe::SIZE_OF_IMAGE] {
            let mut f = TestPe::new().build();
            put32(&mut f, testpe::RELOC_FILE, page);
            let e = parse_err(&f);
            assert!(
                e.to_string().contains("not an aligned page"),
                "{page:#x}: {e}"
            );
        }
    }

    #[test]
    fn fixup_running_past_the_image_is_refused() {
        // Last page of the image, offset 0xffc: 4 of its 8 bytes are outside.
        let mut f = TestPe::new().build();
        put32(
            &mut f,
            testpe::RELOC_FILE,
            TestPe::SIZE_OF_IMAGE - PAGE_SIZE,
        );
        put16(
            &mut f,
            testpe::RELOC_FILE + BLOCK_HEADER_SIZE,
            REL_DIR64 << TYPE_SHIFT | 0xffc,
        );
        assert!(parse_err(&f).to_string().contains("runs past the image"));
    }

    #[test]
    fn padding_only_block_has_no_fixups() {
        let mut f = TestPe::new().build();
        put16(&mut f, testpe::RELOC_FILE + BLOCK_HEADER_SIZE, REL_ABSOLUTE);
        put16(
            &mut f,
            testpe::RELOC_FILE + BLOCK_HEADER_SIZE + ENTRY_SIZE,
            REL_ABSOLUTE,
        );
        assert!(Executable::parse(&f).unwrap().relocations.is_empty());
    }

    #[test]
    fn several_blocks_are_read_in_order() {
        let mut f = TestPe::new().build();
        // A second block for .rdata's page, after the first 16-byte block.
        let second = testpe::RELOC_FILE + 16;
        put32(&mut f, second, TestPe::RDATA_RVA);
        put32(&mut f, second + BLOCK_SIZE_FIELD, 12);
        put16(
            &mut f,
            second + BLOCK_HEADER_SIZE,
            REL_DIR64 << TYPE_SHIFT | 0x10,
        );
        testpe::set_directory(&mut f, dir::BASE_RELOC, TestPe::RELOC_RVA, 28);
        let exe = Executable::parse(&f).unwrap();
        assert_eq!(
            exe.relocations,
            [
                TestPe::DATA_RVA,
                TestPe::DATA_RVA + 8,
                TestPe::RDATA_RVA + 0x10
            ]
        );
    }
}
