//! PE32+ headers and sections.

use crate::bytes::Bytes;
use crate::imports::{self, ImportDll};
use crate::reloc;
use crate::tls::{self, Tls};
use crate::LoadError;

const DOS_MAGIC: u16 = 0x5a4d; // "MZ"
const DOS_LFANEW_OFFSET: usize = 0x3c;
const PE_SIGNATURE: &[u8; 4] = b"PE\0\0";
/// IMAGE_FILE_MACHINE_AMD64: the console's CPU.
pub const MACHINE_X86_64: u16 = 0x8664;
const PE32_PLUS_MAGIC: u16 = 0x20b;
const COFF_HEADER_SIZE: usize = 20;
const SECTION_HEADER_SIZE: usize = 40;
const SECTION_NAME_SIZE: usize = 8;
const DATA_DIRECTORY_SIZE: usize = 8;
/// More than this many sections is not a real executable.
const MAX_SECTIONS: u16 = 96;
/// The format defines 16 data directories; more is malformed.
const MAX_DATA_DIRECTORIES: u32 = 16;

// Offsets in the PE32+ optional header.
const OPT_MAGIC: usize = 0x00;
const OPT_ENTRY_POINT: usize = 0x10;
const OPT_IMAGE_BASE: usize = 0x18;
const OPT_SECTION_ALIGNMENT: usize = 0x20;
const OPT_FILE_ALIGNMENT: usize = 0x24;
const OPT_SIZE_OF_IMAGE: usize = 0x38;
const OPT_SIZE_OF_HEADERS: usize = 0x3c;
const OPT_SUBSYSTEM: usize = 0x44;
const OPT_NUMBER_OF_RVA_AND_SIZES: usize = 0x6c;
const OPT_DATA_DIRECTORIES: usize = 0x70;

/// Indexes of the data directories this loader reads.
pub mod dir {
    pub const IMPORT: usize = 1;
    pub const BASE_RELOC: usize = 5;
    pub const TLS: usize = 9;
    pub const DELAY_IMPORT: usize = 13;
}

/// Section characteristics bits.
pub mod scn {
    pub const CODE: u32 = 0x0000_0020;
    pub const UNINITIALIZED_DATA: u32 = 0x0000_0080;
    pub const MEM_EXECUTE: u32 = 0x2000_0000;
    pub const MEM_READ: u32 = 0x4000_0000;
    pub const MEM_WRITE: u32 = 0x8000_0000;
}

/// One section of the image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub virtual_address: u32,
    pub virtual_size: u32,
    pub raw_offset: u32,
    pub raw_size: u32,
    pub characteristics: u32,
}

impl Section {
    /// Bytes the section takes in memory (raw data may be larger than the
    /// virtual size when padded to the file alignment).
    pub fn memory_size(&self) -> u32 {
        self.virtual_size.max(self.raw_size)
    }

    /// The RVA range the section covers in memory.
    pub fn rva_range(&self) -> std::ops::Range<u64> {
        let start = self.virtual_address as u64;
        start..start + self.memory_size() as u64
    }

    pub fn is_executable(&self) -> bool {
        self.characteristics & scn::MEM_EXECUTE != 0
    }
}

/// One data directory: an RVA range holding a table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DataDirectory {
    pub rva: u32,
    pub size: u32,
}

/// A parsed executable. Borrows the file's bytes.
#[derive(Clone, Debug)]
pub struct Executable<'a> {
    pub(crate) file: &'a [u8],
    pub machine: u16,
    pub entry_rva: u32,
    /// Where the image asks to be placed; relocations move it elsewhere.
    pub image_base: u64,
    pub section_alignment: u32,
    pub file_alignment: u32,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub subsystem: u16,
    pub directories: Vec<DataDirectory>,
    pub sections: Vec<Section>,
    pub imports: Vec<ImportDll>,
    pub delay_imports: Vec<ImportDll>,
    /// RVAs of the 64-bit addresses to adjust when the image moves.
    pub relocations: Vec<u32>,
    pub tls: Option<Tls>,
}

impl<'a> Executable<'a> {
    /// Reads every header and table of `file`.
    pub fn parse(file: &'a [u8]) -> Result<Executable<'a>, LoadError> {
        let b = Bytes(file);
        if b.u16(0, "DOS header")? != DOS_MAGIC {
            return Err(LoadError::Malformed {
                what: "DOS header",
                detail: "no MZ signature".into(),
            });
        }
        let pe = b.u32(DOS_LFANEW_OFFSET, "DOS header")? as usize;
        if b.slice(pe, PE_SIGNATURE.len(), "PE signature")? != PE_SIGNATURE {
            return Err(LoadError::Malformed {
                what: "PE signature",
                detail: format!("no PE signature at {pe:#x}"),
            });
        }
        let coff = pe + PE_SIGNATURE.len();
        let machine = b.u16(coff, "COFF header")?;
        if machine != MACHINE_X86_64 {
            return Err(LoadError::Unsupported {
                what: "COFF header",
                detail: format!("machine {machine:#06x}, expected x86-64"),
            });
        }
        let section_count = b.u16(coff + 2, "COFF header")?;
        if section_count > MAX_SECTIONS {
            return Err(LoadError::Malformed {
                what: "COFF header",
                detail: format!("{section_count} sections"),
            });
        }
        let optional_size = b.u16(coff + 16, "COFF header")? as usize;
        let opt = coff + COFF_HEADER_SIZE;
        let magic = b.u16(opt + OPT_MAGIC, "optional header")?;
        if magic != PE32_PLUS_MAGIC {
            return Err(LoadError::Unsupported {
                what: "optional header",
                detail: format!("magic {magic:#x}, expected PE32+"),
            });
        }
        let dir_count = b.u32(opt + OPT_NUMBER_OF_RVA_AND_SIZES, "optional header")?;
        if dir_count > MAX_DATA_DIRECTORIES
            || OPT_DATA_DIRECTORIES + dir_count as usize * DATA_DIRECTORY_SIZE > optional_size
        {
            return Err(LoadError::Malformed {
                what: "optional header",
                detail: format!(
                    "{dir_count} data directories do not fit its {optional_size} bytes"
                ),
            });
        }
        let directories = (0..dir_count as usize)
            .map(|i| {
                let at = opt + OPT_DATA_DIRECTORIES + i * DATA_DIRECTORY_SIZE;
                Ok(DataDirectory {
                    rva: b.u32(at, "data directory")?,
                    size: b.u32(at + 4, "data directory")?,
                })
            })
            .collect::<Result<Vec<_>, LoadError>>()?;
        let sections = (0..section_count as usize)
            .map(|i| read_section(b, opt + optional_size + i * SECTION_HEADER_SIZE))
            .collect::<Result<Vec<_>, _>>()?;

        let mut exe = Executable {
            file,
            machine,
            entry_rva: b.u32(opt + OPT_ENTRY_POINT, "optional header")?,
            image_base: b.u64(opt + OPT_IMAGE_BASE, "optional header")?,
            section_alignment: b.u32(opt + OPT_SECTION_ALIGNMENT, "optional header")?,
            file_alignment: b.u32(opt + OPT_FILE_ALIGNMENT, "optional header")?,
            size_of_image: b.u32(opt + OPT_SIZE_OF_IMAGE, "optional header")?,
            size_of_headers: b.u32(opt + OPT_SIZE_OF_HEADERS, "optional header")?,
            subsystem: b.u16(opt + OPT_SUBSYSTEM, "optional header")?,
            directories,
            sections,
            imports: Vec::new(),
            delay_imports: Vec::new(),
            relocations: Vec::new(),
            tls: None,
        };
        exe.check_sections()?;
        exe.imports = imports::read_imports(&exe)?;
        exe.delay_imports = imports::read_delay_imports(&exe)?;
        exe.relocations = reloc::read(&exe)?;
        exe.tls = tls::read(&exe)?;
        Ok(exe)
    }

    /// The data directory `index`, if present and non-empty.
    pub fn directory(&self, index: usize) -> Option<DataDirectory> {
        self.directories
            .get(index)
            .copied()
            .filter(|d| d.rva != 0 && d.size != 0)
    }

    /// The file offset holding `rva`, if a section's raw data covers it.
    pub fn rva_to_offset(&self, rva: u32) -> Option<usize> {
        if rva < self.size_of_headers {
            return Some(rva as usize);
        }
        self.sections.iter().find_map(|s| {
            let into = rva.checked_sub(s.virtual_address)?;
            (into < s.raw_size.min(s.memory_size())).then(|| s.raw_offset as usize + into as usize)
        })
    }

    /// Reads at `rva` through the file, with the structure's name for errors.
    pub(crate) fn at_rva(&self, rva: u32, what: &'static str) -> Result<usize, LoadError> {
        self.rva_to_offset(rva).ok_or(LoadError::Malformed {
            what,
            detail: format!("RVA {rva:#x} is in no section's file data"),
        })
    }

    pub(crate) fn bytes(&self) -> Bytes<'a> {
        Bytes(self.file)
    }

    /// The section holding `rva` in memory.
    pub fn section_of(&self, rva: u32) -> Option<&Section> {
        self.sections
            .iter()
            .find(|s| s.rva_range().contains(&(rva as u64)))
    }

    fn check_sections(&self) -> Result<(), LoadError> {
        let bad = |detail: String| LoadError::Malformed {
            what: "section table",
            detail,
        };
        let mut previous_end = self.size_of_headers as u64;
        for s in &self.sections {
            let range = s.rva_range();
            if range.start < previous_end {
                return Err(bad(format!(
                    "{} overlaps the section or headers before it",
                    s.name
                )));
            }
            if range.end > self.size_of_image as u64 {
                return Err(bad(format!("{} ends past the image size", s.name)));
            }
            if s.raw_size != 0 {
                Bytes(self.file).slice(
                    s.raw_offset as usize,
                    s.raw_size as usize,
                    "section data",
                )?;
            }
            previous_end = range.end;
        }
        if !self
            .sections
            .iter()
            .any(|s| s.rva_range().contains(&(self.entry_rva as u64)) && s.is_executable())
        {
            return Err(bad(format!(
                "entry point {:#x} is in no executable section",
                self.entry_rva
            )));
        }
        Ok(())
    }
}

fn read_section(b: Bytes, at: usize) -> Result<Section, LoadError> {
    let raw_name = b.slice(at, SECTION_NAME_SIZE, "section header")?;
    let len = raw_name
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(SECTION_NAME_SIZE);
    Ok(Section {
        name: String::from_utf8_lossy(&raw_name[..len]).into_owned(),
        virtual_size: b.u32(at + 8, "section header")?,
        virtual_address: b.u32(at + 12, "section header")?,
        raw_size: b.u32(at + 16, "section header")?,
        raw_offset: b.u32(at + 20, "section header")?,
        characteristics: b.u32(at + 36, "section header")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testpe::TestPe;

    #[test]
    fn reads_headers_and_sections() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        assert_eq!(exe.machine, MACHINE_X86_64);
        assert_eq!(exe.image_base, TestPe::IMAGE_BASE);
        assert_eq!(exe.entry_rva, TestPe::TEXT_RVA);
        let names: Vec<_> = exe.sections.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, [".text", ".rdata", ".data", ".reloc"]);
        assert!(exe.sections[0].is_executable());
        assert_eq!(exe.section_of(TestPe::TEXT_RVA + 1).unwrap().name, ".text");
        assert_eq!(exe.section_of(0x10), None);
    }

    #[test]
    fn rva_to_offset_maps_through_sections() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let text = &exe.sections[0];
        assert_eq!(
            exe.rva_to_offset(text.virtual_address + 4),
            Some(text.raw_offset as usize + 4)
        );
        assert_eq!(exe.rva_to_offset(0x3c), Some(0x3c));
        assert_eq!(exe.rva_to_offset(0x7fff_0000), None);
    }

    #[test]
    fn refuses_wrong_files() {
        assert!(matches!(
            Executable::parse(b"MZ"),
            Err(LoadError::Truncated { .. })
        ));
        assert!(matches!(
            Executable::parse(&[0u8; 256]),
            Err(LoadError::Malformed {
                what: "DOS header",
                ..
            })
        ));
        let mut arm = TestPe::new().build();
        let coff = u32::from_le_bytes(arm[0x3c..0x40].try_into().unwrap()) as usize + 4;
        arm[coff..coff + 2].copy_from_slice(&0xaa64u16.to_le_bytes());
        assert!(matches!(
            Executable::parse(&arm),
            Err(LoadError::Unsupported {
                what: "COFF header",
                ..
            })
        ));
    }

    #[test]
    fn every_truncation_is_an_error_not_a_panic() {
        let file = TestPe::new().with_imports().with_tls().build();
        for len in 0..file.len() {
            assert!(
                Executable::parse(&file[..len]).is_err(),
                "parsed with only {len} bytes"
            );
        }
    }

    #[test]
    fn entry_outside_code_is_refused() {
        let file = TestPe::new().entry(TestPe::DATA_RVA).build();
        let e = Executable::parse(&file).unwrap_err();
        assert!(e.to_string().contains("entry point"), "{e}");
    }

    #[test]
    fn overlapping_sections_are_refused() {
        let file = TestPe::new().overlap_data_with_rdata().build();
        let e = Executable::parse(&file).unwrap_err();
        assert!(e.to_string().contains("overlaps"), "{e}");
    }
}
