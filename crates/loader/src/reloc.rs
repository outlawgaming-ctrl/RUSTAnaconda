//! Base relocations: the 64-bit addresses to adjust when the image is
//! placed somewhere other than its preferred base.

use crate::pe::{dir, Executable};
use crate::LoadError;

const BLOCK_HEADER_SIZE: usize = 8;
const ENTRY_SIZE: usize = 2;
const TYPE_SHIFT: u16 = 12;
const OFFSET_MASK: u16 = 0x0fff;
/// IMAGE_REL_BASED_ABSOLUTE: padding, no fix-up.
const REL_ABSOLUTE: u16 = 0;
/// IMAGE_REL_BASED_DIR64: a 64-bit address.
const REL_DIR64: u16 = 10;

const WHAT: &str = "relocation table";

/// RVAs of every 64-bit address to adjust, in table order.
pub(crate) fn read(exe: &Executable) -> Result<Vec<u32>, LoadError> {
    let Some(d) = exe.directory(dir::BASE_RELOC) else {
        return Ok(Vec::new());
    };
    let b = exe.bytes();
    let start = exe.at_rva(d.rva, WHAT)?;
    let table = b.slice(start, d.size as usize, WHAT)?;
    let mut fixups = Vec::new();
    let mut at = 0usize;
    while at + BLOCK_HEADER_SIZE <= table.len() {
        let page = u32::from_le_bytes(table[at..at + 4].try_into().unwrap());
        let block_size = u32::from_le_bytes(table[at + 4..at + 8].try_into().unwrap()) as usize;
        if block_size < BLOCK_HEADER_SIZE
            || at + block_size > table.len()
            || block_size % ENTRY_SIZE != 0
        {
            return Err(LoadError::Malformed {
                what: WHAT,
                detail: format!(
                    "block at {:#x} has size {block_size:#x}",
                    d.rva as usize + at
                ),
            });
        }
        for entry in table[at + BLOCK_HEADER_SIZE..at + block_size].chunks_exact(ENTRY_SIZE) {
            let entry = u16::from_le_bytes([entry[0], entry[1]]);
            match entry >> TYPE_SHIFT {
                REL_ABSOLUTE => {}
                REL_DIR64 => fixups.push(page + (entry & OFFSET_MASK) as u32),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testpe::TestPe;

    #[test]
    fn reads_dir64_fixups_and_skips_padding() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        assert_eq!(exe.relocations, [TestPe::DATA_RVA, TestPe::DATA_RVA + 8]);
    }

    #[test]
    fn unknown_type_is_refused() {
        let file = TestPe::new().reloc_type(3).build();
        let e = Executable::parse(&file).unwrap_err();
        assert!(
            matches!(e, LoadError::Unsupported { what: WHAT, .. }),
            "{e}"
        );
    }

    #[test]
    fn bad_block_size_is_refused() {
        let file = TestPe::new().reloc_block_size(4).build();
        assert!(matches!(
            Executable::parse(&file),
            Err(LoadError::Malformed { what: WHAT, .. })
        ));
    }
}
