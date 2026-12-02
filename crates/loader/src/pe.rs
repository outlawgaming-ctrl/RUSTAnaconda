//! PE32+ headers and sections, and reads by RVA through the image's layout.

use crate::bytes::Bytes;
use crate::imports::{self, ImportDll};
use crate::loadcfg::{self, LoadConfig};
use crate::pdata::{self, RuntimeFunction};
use crate::reloc;
use crate::tls::{self, Tls};
use crate::LoadError;

pub(crate) const DOS_MAGIC: u16 = 0x5a4d; // "MZ"
pub(crate) const DOS_LFANEW: usize = 0x3c;
pub(crate) const PE_SIGNATURE: &[u8; 4] = b"PE\0\0";
/// IMAGE_FILE_MACHINE_AMD64: the console's CPU.
pub const MACHINE_X86_64: u16 = 0x8664;
pub(crate) const PE32_PLUS_MAGIC: u16 = 0x20b;
pub(crate) const COFF_HEADER_SIZE: usize = 20;
pub(crate) const SECTION_HEADER_SIZE: usize = 40;
const SECTION_NAME_SIZE: usize = 8;
pub(crate) const DATA_DIRECTORY_SIZE: usize = 8;
/// More than this many sections is not a real executable.
pub(crate) const MAX_SECTIONS: u16 = 96;
/// The format defines 16 data directories; more is malformed.
pub(crate) const MAX_DATA_DIRECTORIES: u32 = 16;
/// Largest image the loader lays out. Real titles are a few hundred MB in
/// memory; the cap stops a hostile header from making us allocate 4 GiB.
pub const MAX_SIZE_OF_IMAGE: u32 = 1 << 30;
/// The system loader places images on 64 KiB boundaries (its allocation
/// granularity), so a preferred base must be aligned to it.
pub(crate) const IMAGE_BASE_ALIGNMENT: u64 = 0x1_0000;

/// Field offsets in the COFF file header.
pub(crate) mod coff {
    pub const MACHINE: usize = 0;
    pub const NUMBER_OF_SECTIONS: usize = 2;
    pub const SIZE_OF_OPTIONAL_HEADER: usize = 16;
}

/// Field offsets in the PE32+ optional header.
pub(crate) mod opt {
    pub const MAGIC: usize = 0x00;
    pub const ENTRY_POINT: usize = 0x10;
    pub const IMAGE_BASE: usize = 0x18;
    pub const SECTION_ALIGNMENT: usize = 0x20;
    pub const FILE_ALIGNMENT: usize = 0x24;
    pub const SIZE_OF_IMAGE: usize = 0x38;
    pub const SIZE_OF_HEADERS: usize = 0x3c;
    pub const SIZE_OF_STACK_RESERVE: usize = 0x48;
    pub const SUBSYSTEM: usize = 0x44;
    pub const NUMBER_OF_RVA_AND_SIZES: usize = 0x6c;
    pub const DATA_DIRECTORIES: usize = 0x70;
}

/// Field offsets in a data directory entry.
pub(crate) mod dd {
    pub const RVA: usize = 0;
    pub const SIZE: usize = 4;
}

/// Field offsets in a section header.
pub(crate) mod sec {
    pub const VIRTUAL_SIZE: usize = 8;
    pub const VIRTUAL_ADDRESS: usize = 12;
    pub const RAW_SIZE: usize = 16;
    pub const RAW_OFFSET: usize = 20;
    pub const CHARACTERISTICS: usize = 36;
}

/// Indexes of the data directories this loader reads.
pub mod dir {
    /// The import table.
    pub const IMPORT: usize = 1;
    /// The exception table (`.pdata`): RUNTIME_FUNCTION entries.
    pub const EXCEPTION: usize = 3;
    /// The base relocation table.
    pub const BASE_RELOC: usize = 5;
    /// The TLS directory.
    pub const TLS: usize = 9;
    /// The load configuration directory.
    pub const LOAD_CONFIG: usize = 10;
    /// The import address table: the slots of the import table, which a
    /// DVRT import fix-up names by index.
    pub const IAT: usize = 12;
    /// The delay-load import table.
    pub const DELAY_IMPORT: usize = 13;
}

/// Section characteristics bits.
pub mod scn {
    /// The section holds code.
    pub const CODE: u32 = 0x0000_0020;
    /// The section holds uninitialised data.
    pub const UNINITIALIZED_DATA: u32 = 0x0000_0080;
    /// The section's memory may run as code.
    pub const MEM_EXECUTE: u32 = 0x2000_0000;
    /// The section's memory may be read.
    pub const MEM_READ: u32 = 0x4000_0000;
    /// The section's memory may be written.
    pub const MEM_WRITE: u32 = 0x8000_0000;
}

/// One section of the image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    /// Up to 8 bytes of name, such as `.text`.
    pub name: String,
    /// RVA where the section starts in memory.
    pub virtual_address: u32,
    /// Bytes the section takes in memory (0 means `raw_size`).
    pub virtual_size: u32,
    /// File offset of the section's data.
    pub raw_offset: u32,
    /// Bytes of data in the file, padded to the file alignment.
    pub raw_size: u32,
    /// `scn` flags.
    pub characteristics: u32,
}

impl Section {
    /// Bytes the section takes in memory: its virtual size, or its raw size
    /// when the virtual size is 0 (as the system loader does).
    pub fn memory_size(&self) -> u32 {
        if self.virtual_size == 0 {
            self.raw_size
        } else {
            self.virtual_size
        }
    }

    /// Bytes of file data that land in memory. Raw data past the memory size
    /// is file-alignment padding and is not loaded; memory past it is zero.
    pub fn file_backed_size(&self) -> u32 {
        self.raw_size.min(self.memory_size())
    }

    /// The RVA range the section covers in memory.
    pub fn rva_range(&self) -> std::ops::Range<u64> {
        let start = self.virtual_address as u64;
        start..start + self.memory_size() as u64
    }

    /// Whether the section's memory may run as code.
    pub fn is_executable(&self) -> bool {
        self.characteristics & scn::MEM_EXECUTE != 0
    }

    /// The page protection the section's memory gets once it is laid out.
    ///
    /// Memory that may be both written and run (W+X) is refused: no title
    /// has been shown to need it, and the census reports it first.
    pub fn protection(&self) -> Result<Protection, LoadError> {
        let flag = |bit: u32| self.characteristics & bit != 0;
        match (
            flag(scn::MEM_READ),
            flag(scn::MEM_WRITE),
            flag(scn::MEM_EXECUTE),
        ) {
            (_, true, true) => Err(LoadError::Unsupported {
                what: "section table",
                detail: format!("{} is writable and executable (W+X)", self.name),
            }),
            // x86-64 pages that run can always be read.
            (_, false, true) => Ok(Protection::ReadExecute),
            // x86-64 pages that can be written can always be read.
            (_, true, false) => Ok(Protection::ReadWrite),
            (true, false, false) => Ok(Protection::ReadOnly),
            (false, false, false) => Ok(Protection::NoAccess),
        }
    }
}

/// How a range of the laid-out image may be used, as the system loader
/// sets it from the section flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    /// No access at all.
    NoAccess,
    /// Read only (constants, import names, the headers).
    ReadOnly,
    /// Read and write (data).
    ReadWrite,
    /// Read and run (code).
    ReadExecute,
}

impl std::fmt::Display for Protection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Protection::NoAccess => "-",
            Protection::ReadOnly => "R",
            Protection::ReadWrite => "RW",
            Protection::ReadExecute => "RX",
        })
    }
}

/// One data directory: an RVA range holding a table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DataDirectory {
    /// RVA of the table.
    pub rva: u32,
    /// Size of the table in bytes.
    pub size: u32,
}

/// A parsed executable. Borrows the file's bytes.
#[derive(Clone, Debug)]
pub struct Executable<'a> {
    pub(crate) file: &'a [u8],
    /// COFF machine type; always [`MACHINE_X86_64`].
    pub machine: u16,
    /// RVA of the entry point.
    pub entry_rva: u32,
    /// Where the image asks to be placed; relocations move it elsewhere.
    pub image_base: u64,
    /// Alignment of sections in memory.
    pub section_alignment: u32,
    /// Alignment of section data in the file.
    pub file_alignment: u32,
    /// Bytes the whole image takes in memory.
    pub size_of_image: u32,
    /// Bytes of headers at the start of the file and the image.
    pub size_of_headers: u32,
    /// Windows subsystem number.
    pub subsystem: u16,
    /// Bytes of stack the main thread reserves.
    pub stack_reserve: u64,
    /// The data directories present in the header.
    pub directories: Vec<DataDirectory>,
    /// The sections, in header order.
    pub sections: Vec<Section>,
    /// Functions imported at load time, by DLL.
    pub imports: Vec<ImportDll>,
    /// Functions imported on first call, by DLL.
    pub delay_imports: Vec<ImportDll>,
    /// RVAs of the 64-bit addresses to adjust when the image moves.
    pub relocations: Vec<u32>,
    /// The TLS directory, if any.
    pub tls: Option<Tls>,
    /// The exception table's functions, sorted by start RVA.
    pub functions: Vec<RuntimeFunction>,
    /// The load configuration directory, if any.
    pub load_config: Option<LoadConfig>,
}

impl<'a> Executable<'a> {
    /// Reads every header and table of `file`.
    pub fn parse(file: &'a [u8]) -> Result<Executable<'a>, LoadError> {
        let b = Bytes(file);
        if b.u16(0, "DOS header")? != DOS_MAGIC {
            return Err(malformed("DOS header", "no MZ signature".into()));
        }
        let pe = b.u32(DOS_LFANEW, "DOS header")? as usize;
        if b.slice(pe, PE_SIGNATURE.len(), "PE signature")? != PE_SIGNATURE {
            return Err(malformed(
                "PE signature",
                format!("no PE signature at {pe:#x}"),
            ));
        }
        let coff_at = pe + PE_SIGNATURE.len();
        let machine = b.u16(coff_at + coff::MACHINE, "COFF header")?;
        if machine != MACHINE_X86_64 {
            return Err(LoadError::Unsupported {
                what: "COFF header",
                detail: format!("machine {machine:#06x}, expected x86-64"),
            });
        }
        let section_count = b.u16(coff_at + coff::NUMBER_OF_SECTIONS, "COFF header")?;
        if section_count > MAX_SECTIONS {
            return Err(malformed(
                "COFF header",
                format!("{section_count} sections"),
            ));
        }
        let optional_size = b.u16(coff_at + coff::SIZE_OF_OPTIONAL_HEADER, "COFF header")? as usize;
        let opt_at = coff_at + COFF_HEADER_SIZE;
        let magic = b.u16(opt_at + opt::MAGIC, "optional header")?;
        if magic != PE32_PLUS_MAGIC {
            return Err(LoadError::Unsupported {
                what: "optional header",
                detail: format!("magic {magic:#x}, expected PE32+"),
            });
        }
        let directories = read_directories(b, opt_at, optional_size)?;
        let sections = (0..section_count as usize)
            .map(|i| read_section(b, opt_at + optional_size + i * SECTION_HEADER_SIZE))
            .collect::<Result<Vec<_>, _>>()?;
        let field32 = |at: usize| b.u32(opt_at + at, "optional header");

        let mut exe = Executable {
            file,
            machine,
            entry_rva: field32(opt::ENTRY_POINT)?,
            image_base: b.u64(opt_at + opt::IMAGE_BASE, "optional header")?,
            section_alignment: field32(opt::SECTION_ALIGNMENT)?,
            file_alignment: field32(opt::FILE_ALIGNMENT)?,
            size_of_image: field32(opt::SIZE_OF_IMAGE)?,
            size_of_headers: field32(opt::SIZE_OF_HEADERS)?,
            subsystem: b.u16(opt_at + opt::SUBSYSTEM, "optional header")?,
            stack_reserve: b.u64(opt_at + opt::SIZE_OF_STACK_RESERVE, "optional header")?,
            directories,
            sections,
            imports: Vec::new(),
            delay_imports: Vec::new(),
            relocations: Vec::new(),
            tls: None,
            functions: Vec::new(),
            load_config: None,
        };
        exe.check_layout()?;
        let mut budget = imports::Budget::default();
        exe.imports = imports::read_imports(&exe, &mut budget)?;
        exe.delay_imports = imports::read_delay_imports(&exe, &mut budget)?;
        exe.relocations = reloc::read(&exe)?;
        exe.tls = tls::read(&exe)?;
        exe.functions = pdata::read(&exe, pdata::MAX_FUNCTIONS)?;
        exe.load_config = loadcfg::read(&exe, &loadcfg::Caps::default())?;
        Ok(exe)
    }

    /// The whole file this executable was parsed from: what a per-title
    /// plan names by its SHA-256.
    pub fn file(&self) -> &'a [u8] {
        self.file
    }

    /// The data directory `index`, if present and non-empty.
    pub fn directory(&self, index: usize) -> Option<DataDirectory> {
        self.directories
            .get(index)
            .copied()
            .filter(|d| d.rva != 0 && d.size != 0)
    }

    /// The file offset holding `rva`, if file data backs it.
    pub fn rva_to_offset(&self, rva: u32) -> Option<usize> {
        if rva < self.size_of_headers {
            return Some(rva as usize).filter(|&o| o < self.file.len());
        }
        self.sections.iter().find_map(|s| {
            let into = rva.checked_sub(s.virtual_address)?;
            (into < s.file_backed_size()).then(|| s.raw_offset as usize + into as usize)
        })
    }

    /// An address at the preferred base, as an RVA inside the image.
    pub(crate) fn va_to_rva(&self, va: u64, what: &'static str) -> Result<u32, LoadError> {
        va.checked_sub(self.image_base)
            .filter(|&rva| rva < u64::from(self.size_of_image))
            .map(|rva| rva as u32)
            .ok_or_else(|| malformed(what, format!("address {va:#x} is outside the image")))
    }

    /// The file data of `section`: the bytes that land at the start of its
    /// memory. Memory past them is zero.
    pub fn section_data(&self, section: &Section) -> &'a [u8] {
        let start = section.raw_offset as usize;
        let len = section.file_backed_size() as usize;
        // check_layout proved every section's file data is inside the file;
        // a section not from this executable gets what is in the file.
        let start = start.min(self.file.len());
        &self.file[start..(start + len).min(self.file.len())]
    }

    /// The section holding `rva` in memory.
    pub fn section_of(&self, rva: u32) -> Option<&Section> {
        self.sections
            .iter()
            .find(|s| s.rva_range().contains(&(rva as u64)))
    }

    /// The image's memory from `rva` to the end of its region (the headers or
    /// one section): the file-backed bytes, then how many zero bytes follow.
    fn region_at(&self, rva: u32) -> Option<(&'a [u8], u64)> {
        if rva < self.size_of_headers {
            let file_end = (self.size_of_headers as usize).min(self.file.len());
            let backed = self.file.get(rva as usize..file_end).unwrap_or(&[]);
            return Some((
                backed,
                (self.size_of_headers - rva) as u64 - backed.len() as u64,
            ));
        }
        let s = self.section_of(rva)?;
        let into = rva - s.virtual_address;
        let backed_len = s.file_backed_size().saturating_sub(into) as usize;
        let start = s.raw_offset as usize + into as usize;
        // check_layout proved the section's file data is inside the file.
        let backed = &self.file[start.min(self.file.len())..][..backed_len];
        Some((backed, (s.memory_size() - into) as u64 - backed_len as u64))
    }

    /// Reads `N` bytes of the image at `rva`, as the system loader would lay
    /// them out: file data, or zeros past a section's file data.
    ///
    /// shortcut: a read must stay inside one section (or the headers). Real
    /// tables never span sections; if one does, read across them here.
    pub(crate) fn read_rva<const N: usize>(
        &self,
        rva: u32,
        what: &'static str,
    ) -> Result<[u8; N], LoadError> {
        let (backed, zeros) = self.region_at(rva).ok_or_else(|| outside(what, rva))?;
        if (N as u64) > backed.len() as u64 + zeros {
            return Err(malformed(
                what,
                format!("{N} bytes at RVA {rva:#x} run past the end of its section"),
            ));
        }
        let mut out = [0u8; N];
        let n = N.min(backed.len());
        out[..n].copy_from_slice(&backed[..n]);
        Ok(out)
    }

    pub(crate) fn u32_at_rva(&self, rva: u32, what: &'static str) -> Result<u32, LoadError> {
        Ok(u32::from_le_bytes(self.read_rva(rva, what)?))
    }

    /// The 8 bytes at `rva` as a little-endian u64, as the laid-out image
    /// holds them: inside one section, zeros past its file data. `what`
    /// names the structure in the error.
    pub fn u64_at_rva(&self, rva: u32, what: &'static str) -> Result<u64, LoadError> {
        Ok(u64::from_le_bytes(self.read_rva(rva, what)?))
    }

    /// A NUL-terminated ASCII string at `rva`, of at most `max` bytes.
    pub(crate) fn c_str_at_rva(
        &self,
        rva: u32,
        max: usize,
        what: &'static str,
    ) -> Result<String, LoadError> {
        let (backed, zeros) = self.region_at(rva).ok_or_else(|| outside(what, rva))?;
        let window = &backed[..backed.len().min(max)];
        let end = match window.iter().position(|&b| b == 0) {
            Some(end) => end,
            // Memory past the file data is zero, so the string ends there.
            None if window.len() == backed.len() && zeros > 0 => backed.len(),
            None => {
                return Err(malformed(
                    what,
                    format!("no terminator within {max} bytes at RVA {rva:#x}"),
                ))
            }
        };
        let s = &window[..end];
        if !s.is_ascii() {
            return Err(malformed(what, format!("non-ASCII name at RVA {rva:#x}")));
        }
        Ok(String::from_utf8(s.to_vec()).expect("ASCII is UTF-8"))
    }

    /// `len` bytes of file data at `rva`, all inside one region's file data.
    /// `what` names the structure in the error.
    pub fn file_slice_at_rva(
        &self,
        rva: u32,
        len: usize,
        what: &'static str,
    ) -> Result<&'a [u8], LoadError> {
        let (backed, _) = self.region_at(rva).ok_or_else(|| outside(what, rva))?;
        backed.get(..len).ok_or_else(|| {
            malformed(
                what,
                format!("{len:#x} bytes at RVA {rva:#x} run past its file data"),
            )
        })
    }

    /// `rva` as a u32, checked that `len` bytes from it lie inside the image:
    /// the host writes there (an import slot, the TLS index, a fix-up) or
    /// copies from there (the TLS template). Callers add RVAs and offsets in
    /// u64, so nothing wraps before the check.
    pub(crate) fn check_span(
        &self,
        rva: u64,
        len: u64,
        what: &'static str,
    ) -> Result<u32, LoadError> {
        // Saturating: an end past u64::MAX is past the image all the same.
        if rva.saturating_add(len) > u64::from(self.size_of_image) {
            return Err(malformed(
                what,
                format!(
                    "{len:#x} bytes at RVA {rva:#x} run outside the image ({:#x} bytes)",
                    self.size_of_image
                ),
            ));
        }
        Ok(rva as u32)
    }

    fn check_layout(&self) -> Result<(), LoadError> {
        let bad = |detail: String| malformed("section table", detail);
        if !self.section_alignment.is_power_of_two() {
            return Err(malformed(
                "optional header",
                format!("section alignment {:#x}", self.section_alignment),
            ));
        }
        if self.size_of_image == 0
            || self.size_of_image > MAX_SIZE_OF_IMAGE
            || self.size_of_image % self.section_alignment != 0
            || self.size_of_headers > self.size_of_image
        {
            return Err(malformed(
                "optional header",
                format!(
                    "image size {:#x} (headers {:#x}) must be a multiple of {:#x} up to {MAX_SIZE_OF_IMAGE:#x}",
                    self.size_of_image, self.size_of_headers, self.section_alignment
                ),
            ));
        }
        if self.image_base % IMAGE_BASE_ALIGNMENT != 0
            || self
                .image_base
                .checked_add(u64::from(self.size_of_image))
                .is_none()
        {
            return Err(malformed(
                "optional header",
                format!(
                    "image base {:#x} must be {IMAGE_BASE_ALIGNMENT:#x}-aligned with room for {:#x} bytes below 2^64",
                    self.image_base, self.size_of_image
                ),
            ));
        }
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
            let backed = s.file_backed_size();
            // usize is 64 bits here, so two u32s cannot overflow it.
            if backed != 0 && s.raw_offset as usize + backed as usize > self.file.len() {
                return Err(bad(format!(
                    "{} raw data {:#x}+{backed:#x} runs past the file ({:#x} bytes)",
                    s.name,
                    s.raw_offset,
                    self.file.len()
                )));
            }
            previous_end = range.end;
        }
        let entry_in_code = self
            .section_of(self.entry_rva)
            .is_some_and(Section::is_executable);
        if !entry_in_code {
            return Err(bad(format!(
                "entry point {:#x} is in no executable section",
                self.entry_rva
            )));
        }
        Ok(())
    }
}

pub(crate) fn malformed(what: &'static str, detail: String) -> LoadError {
    LoadError::Malformed { what, detail }
}

/// `base + offset` as an RVA, with overflow as an error.
pub(crate) fn rva_plus(base: u32, offset: u32, what: &'static str) -> Result<u32, LoadError> {
    base.checked_add(offset)
        .ok_or_else(|| malformed(what, format!("RVA {base:#x} + {offset:#x} overflows")))
}

fn outside(what: &'static str, rva: u32) -> LoadError {
    malformed(what, format!("RVA {rva:#x} is in no section"))
}

fn read_directories(
    b: Bytes,
    opt_at: usize,
    optional_size: usize,
) -> Result<Vec<DataDirectory>, LoadError> {
    let count = b.u32(opt_at + opt::NUMBER_OF_RVA_AND_SIZES, "optional header")?;
    if count > MAX_DATA_DIRECTORIES {
        return Err(malformed(
            "optional header",
            format!("{count} data directories, more than the format's {MAX_DATA_DIRECTORIES}"),
        ));
    }
    if opt::DATA_DIRECTORIES + count as usize * DATA_DIRECTORY_SIZE > optional_size {
        return Err(malformed(
            "optional header",
            format!("{count} data directories do not fit its {optional_size} bytes"),
        ));
    }
    (0..count as usize)
        .map(|i| {
            let at = opt_at + opt::DATA_DIRECTORIES + i * DATA_DIRECTORY_SIZE;
            Ok(DataDirectory {
                rva: b.u32(at + dd::RVA, "data directory")?,
                size: b.u32(at + dd::SIZE, "data directory")?,
            })
        })
        .collect()
}

fn read_section(b: Bytes, at: usize) -> Result<Section, LoadError> {
    const WHAT: &str = "section header";
    let raw_name = b.slice(at, SECTION_NAME_SIZE, WHAT)?;
    let len = raw_name
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(SECTION_NAME_SIZE);
    Ok(Section {
        name: String::from_utf8_lossy(&raw_name[..len]).into_owned(),
        virtual_size: b.u32(at + sec::VIRTUAL_SIZE, WHAT)?,
        virtual_address: b.u32(at + sec::VIRTUAL_ADDRESS, WHAT)?,
        raw_size: b.u32(at + sec::RAW_SIZE, WHAT)?,
        raw_offset: b.u32(at + sec::RAW_OFFSET, WHAT)?,
        characteristics: b.u32(at + sec::CHARACTERISTICS, WHAT)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testpe::{self, put16, put32, TestPe};

    fn parse_err(f: &[u8]) -> LoadError {
        Executable::parse(f).unwrap_err()
    }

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
    fn reads_the_stack_reserve() {
        let mut file = TestPe::new().build();
        assert_eq!(
            Executable::parse(&file).unwrap().stack_reserve,
            TestPe::STACK_RESERVE
        );
        const EIGHT_MIB: u64 = 0x80_0000;
        testpe::put64(
            &mut file,
            testpe::OPT + opt::SIZE_OF_STACK_RESERVE,
            EIGHT_MIB,
        );
        assert_eq!(Executable::parse(&file).unwrap().stack_reserve, EIGHT_MIB);
    }

    #[test]
    fn section_flags_map_to_protection() {
        let with = |characteristics: u32| Section {
            name: ".s".into(),
            virtual_address: TestPe::TEXT_RVA,
            virtual_size: 0,
            raw_offset: 0,
            raw_size: 0,
            characteristics,
        };
        let (r, w, x) = (scn::MEM_READ, scn::MEM_WRITE, scn::MEM_EXECUTE);
        let cases = [
            (r | x | scn::CODE, Protection::ReadExecute),
            (x, Protection::ReadExecute),
            (r, Protection::ReadOnly),
            (r | w, Protection::ReadWrite),
            (w, Protection::ReadWrite),
            (scn::UNINITIALIZED_DATA, Protection::NoAccess),
        ];
        for (flags, want) in cases {
            assert_eq!(with(flags).protection(), Ok(want), "flags {flags:#x}");
        }
        for wx in [w | x, r | w | x] {
            let e = with(wx).protection().unwrap_err();
            assert!(
                matches!(e, LoadError::Unsupported { .. }) && e.to_string().contains("W+X"),
                "{e}"
            );
        }
    }

    #[test]
    fn section_data_is_the_file_backed_bytes() {
        let code = [0x90, 0x90, 0xc3];
        let mut file = TestPe::new().with_code(&code).build();
        // .text keeps 0x100 bytes of file data and 0x200 of memory.
        put32(
            &mut file,
            testpe::section_header(testpe::TEXT_SECTION) + sec::RAW_SIZE,
            0x100,
        );
        let exe = Executable::parse(&file).unwrap();
        let text = exe.section_data(&exe.sections[testpe::TEXT_SECTION]);
        assert_eq!(text.len(), 0x100);
        assert_eq!(&text[..code.len()], code);
        assert_eq!(
            text.as_ptr(),
            file[testpe::text_file(TestPe::TEXT_RVA)..].as_ptr()
        );
    }

    #[test]
    fn test_file_sections_are_rx_r_rw_r() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let got: Vec<_> = exe
            .sections
            .iter()
            .map(|s| s.protection().unwrap())
            .collect();
        assert_eq!(
            got,
            [
                Protection::ReadExecute,
                Protection::ReadOnly,
                Protection::ReadWrite,
                Protection::ReadOnly
            ]
        );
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
            parse_err(&[0u8; 256]),
            LoadError::Malformed {
                what: "DOS header",
                ..
            }
        ));
        let mut arm = TestPe::new().build();
        put16(&mut arm, testpe::COFF + coff::MACHINE, 0xaa64);
        assert!(matches!(
            parse_err(&arm),
            LoadError::Unsupported {
                what: "COFF header",
                ..
            }
        ));
    }

    #[test]
    fn truncation_error_says_what_was_needed() {
        let e = Executable::parse(b"MZ").unwrap_err();
        assert_eq!(
            e,
            LoadError::Truncated {
                what: "DOS header",
                offset: DOS_LFANEW,
                len: 4
            }
        );
        assert!(
            e.to_string().contains("needs 0x4 bytes at offset 0x3c"),
            "{e}"
        );
    }

    #[test]
    fn every_truncation_is_an_error_not_a_panic() {
        let file = TestPe::new()
            .with_imports()
            .with_tls()
            .with_pdata()
            .with_load_config()
            .build();
        for len in 0..file.len() {
            assert!(
                Executable::parse(&file[..len]).is_err(),
                "parsed with only {len} bytes"
            );
        }
    }

    #[test]
    fn corrupt_exception_and_load_config_bytes_never_panic() {
        // Every byte of the exception table, unwind info, load config,
        // guard table and DVRT set to each of a few values: parsing and the
        // unwind census give a result or an error, never a panic.
        let file = TestPe::new()
            .with_imports()
            .with_pdata()
            .with_load_config()
            .build();
        for off in testpe::PDATA..testpe::RDATA_SIZE {
            for value in [0x00, 0x01, 0x7f, 0x80, 0xff] {
                let mut f = file.clone();
                f[testpe::rdata_file(off)] = value;
                if let Ok(exe) = Executable::parse(&f) {
                    let _ =
                        crate::unwind::census(&exe, &exe.functions, crate::unwind::MAX_CHAIN_DEPTH);
                }
            }
        }
    }

    #[test]
    fn entry_outside_code_is_refused() {
        let file = TestPe::new().entry(TestPe::DATA_RVA).build();
        assert!(parse_err(&file).to_string().contains("entry point"));
    }

    #[test]
    fn overlapping_sections_are_refused() {
        let file = TestPe::new().overlap_data_with_rdata().build();
        assert!(parse_err(&file).to_string().contains("overlaps"));
    }

    #[test]
    fn section_past_image_size_is_refused() {
        let mut f = TestPe::new().build();
        put32(&mut f, testpe::OPT + opt::SIZE_OF_IMAGE, TestPe::RELOC_RVA);
        assert!(parse_err(&f)
            .to_string()
            .contains("ends past the image size"));
    }

    #[test]
    fn image_size_is_capped_and_aligned() {
        for size in [0, MAX_SIZE_OF_IMAGE + 0x1000, TestPe::SIZE_OF_IMAGE + 1] {
            let mut f = TestPe::new().build();
            put32(&mut f, testpe::OPT + opt::SIZE_OF_IMAGE, size);
            assert!(
                matches!(
                    parse_err(&f),
                    LoadError::Malformed {
                        what: "optional header",
                        ..
                    }
                ),
                "{size:#x}"
            );
        }
    }

    #[test]
    fn section_and_directory_counts_are_capped() {
        let mut f = TestPe::new().build();
        put16(
            &mut f,
            testpe::COFF + coff::NUMBER_OF_SECTIONS,
            MAX_SECTIONS + 1,
        );
        assert!(matches!(
            parse_err(&f),
            LoadError::Malformed {
                what: "COFF header",
                ..
            }
        ));

        let mut f = TestPe::new().build();
        put32(
            &mut f,
            testpe::OPT + opt::NUMBER_OF_RVA_AND_SIZES,
            MAX_DATA_DIRECTORIES + 1,
        );
        assert!(matches!(
            parse_err(&f),
            LoadError::Malformed {
                what: "optional header",
                ..
            }
        ));

        // Directories that do not fit the optional header's declared size.
        let mut f = TestPe::new().build();
        put16(
            &mut f,
            testpe::COFF + coff::SIZE_OF_OPTIONAL_HEADER,
            opt::DATA_DIRECTORIES as u16,
        );
        assert!(matches!(
            parse_err(&f),
            LoadError::Malformed {
                what: "optional header",
                ..
            }
        ));
    }

    #[test]
    fn raw_data_past_virtual_size_is_padding() {
        // .data: 0x10 bytes in memory, 0x200 in the file, a marker in the padding.
        let mut f = TestPe::new().build();
        let data_header = testpe::section_header(testpe::DATA_SECTION);
        put32(&mut f, data_header + sec::VIRTUAL_SIZE, 0x10);
        f[testpe::DATA_FILE + 0x100] = 0xab;
        let exe = Executable::parse(&f).unwrap();
        assert_eq!(exe.sections[2].memory_size(), 0x10);
        assert_eq!(exe.rva_to_offset(TestPe::DATA_RVA + 0x100), None);
        let image = exe.map(TestPe::IMAGE_BASE).unwrap();
        assert_eq!(image.bytes[(TestPe::DATA_RVA + 0x100) as usize], 0);
    }

    #[test]
    fn raw_data_reaching_the_next_section_is_not_an_overlap() {
        // .text: 0x10 bytes in memory, raw data longer than its whole page.
        let mut f = TestPe::new().build();
        let text_header = testpe::section_header(testpe::TEXT_SECTION);
        put32(&mut f, text_header + sec::VIRTUAL_SIZE, 0x10);
        put32(&mut f, text_header + sec::RAW_SIZE, 0x1200);
        let exe = Executable::parse(&f).unwrap();
        assert_eq!(
            exe.sections[0].rva_range(),
            TestPe::TEXT_RVA as u64..TestPe::TEXT_RVA as u64 + 0x10
        );
    }

    #[test]
    fn zero_virtual_size_means_raw_size() {
        let mut f = TestPe::new().build();
        put32(
            &mut f,
            testpe::section_header(testpe::DATA_SECTION) + sec::VIRTUAL_SIZE,
            0,
        );
        let exe = Executable::parse(&f).unwrap();
        assert_eq!(exe.sections[2].memory_size(), exe.sections[2].raw_size);
    }

    #[test]
    fn section_without_file_data_ignores_its_file_offset() {
        // A .bss-style section: no raw data and a bogus raw offset.
        let mut f = TestPe::new().build();
        let h = testpe::section_header(testpe::DATA_SECTION);
        put32(&mut f, h + sec::RAW_SIZE, 0);
        put32(&mut f, h + sec::RAW_OFFSET, 0x10_0000);
        let exe = Executable::parse(&f).unwrap();
        let image = exe.map(TestPe::IMAGE_BASE).unwrap();
        // Relocations add the base delta (0 here) to zeros.
        assert_eq!(image.u64_at(TestPe::DATA_RVA), Some(0));
    }

    #[test]
    fn reads_by_rva_zero_fill_and_stop_at_the_section_end() {
        let mut f = TestPe::new().build();
        put32(
            &mut f,
            testpe::section_header(testpe::DATA_SECTION) + sec::RAW_SIZE,
            0x10,
        );
        put32(
            &mut f,
            testpe::section_header(testpe::DATA_SECTION) + sec::VIRTUAL_SIZE,
            0x200,
        );
        let exe = Executable::parse(&f).unwrap();
        // Inside the file data, then straddling into the zero fill.
        assert_eq!(
            exe.u64_at_rva(TestPe::DATA_RVA, "t").unwrap(),
            TestPe::IMAGE_BASE + TestPe::TEXT_RVA as u64
        );
        assert_eq!(
            exe.u64_at_rva(TestPe::DATA_RVA + 0xc, "t").unwrap(),
            (TestPe::IMAGE_BASE >> 32) & 0xffff_ffff
        );
        assert_eq!(exe.u64_at_rva(TestPe::DATA_RVA + 0x100, "t").unwrap(), 0);
        // Past the section's memory, and outside every section.
        assert!(exe.u64_at_rva(TestPe::DATA_RVA + 0x1fc, "t").is_err());
        assert!(exe.u32_at_rva(0x7fff_0000, "t").is_err());
    }

    #[test]
    fn missing_pe_signature_is_refused() {
        let mut f = TestPe::new().build();
        f[testpe::COFF - PE_SIGNATURE.len()] = b'X';
        assert!(matches!(
            parse_err(&f),
            LoadError::Malformed {
                what: "PE signature",
                ..
            }
        ));
    }

    #[test]
    fn pe32_optional_header_is_unsupported() {
        const PE32_MAGIC: u16 = 0x10b;
        let mut f = TestPe::new().build();
        put16(&mut f, testpe::OPT + opt::MAGIC, PE32_MAGIC);
        assert!(matches!(
            parse_err(&f),
            LoadError::Unsupported {
                what: "optional header",
                ..
            }
        ));
    }

    #[test]
    fn section_count_at_the_cap_passes_the_coff_check() {
        // The table then runs off the file, but the count itself is allowed.
        let mut f = TestPe::new().build();
        put16(
            &mut f,
            testpe::COFF + coff::NUMBER_OF_SECTIONS,
            MAX_SECTIONS,
        );
        let e = parse_err(&f);
        assert!(
            !matches!(
                e,
                LoadError::Malformed {
                    what: "COFF header",
                    ..
                }
            ),
            "{e}"
        );
    }

    #[test]
    fn directory_with_zero_rva_or_size_is_absent() {
        for (rva, size) in [(0, 16), (TestPe::RELOC_RVA, 0)] {
            let mut f = TestPe::new().build();
            testpe::set_directory(&mut f, dir::BASE_RELOC, rva, size);
            let exe = Executable::parse(&f).unwrap();
            assert_eq!(exe.directory(dir::BASE_RELOC), None, "{rva:#x}+{size:#x}");
        }
    }

    /// The test file with .data holding `raw` bytes of file data and
    /// `virtual_size` bytes of memory.
    fn data_section(raw: u32, virtual_size: u32) -> Vec<u8> {
        let mut f = TestPe::new().build();
        let h = testpe::section_header(testpe::DATA_SECTION);
        put32(&mut f, h + sec::RAW_SIZE, raw);
        put32(&mut f, h + sec::VIRTUAL_SIZE, virtual_size);
        f
    }

    #[test]
    fn rva_to_offset_and_file_slices_stop_at_file_data() {
        let f = data_section(0x10, 0x200);
        let exe = Executable::parse(&f).unwrap();
        assert_eq!(
            exe.rva_to_offset(TestPe::DATA_RVA + 0xf),
            Some(testpe::DATA_FILE + 0xf)
        );
        assert_eq!(exe.rva_to_offset(TestPe::DATA_RVA + 0x10), None);
        assert_eq!(exe.rva_to_offset(TestPe::DATA_RVA + 0x100), None);
        assert!(exe.file_slice_at_rva(TestPe::DATA_RVA, 0x10, "t").is_ok());
        assert!(exe.file_slice_at_rva(TestPe::DATA_RVA, 0x11, "t").is_err());
    }

    #[test]
    fn headers_past_the_file_end_read_as_zero() {
        const FILE_LEN: usize = 0x300;
        const HEADERS: u32 = 0x400;
        let mut f = TestPe::new().build();
        for i in 0..4 {
            put32(&mut f, testpe::section_header(i) + sec::RAW_SIZE, 0);
        }
        testpe::set_directory(&mut f, dir::BASE_RELOC, 0, 0);
        f.truncate(FILE_LEN);
        let exe = Executable::parse(&f).unwrap();
        let last = FILE_LEN as u32 - 1;
        assert_eq!(exe.rva_to_offset(last), Some(last as usize));
        assert_eq!(exe.rva_to_offset(FILE_LEN as u32), None);
        assert_eq!(exe.u32_at_rva(FILE_LEN as u32, "t").unwrap(), 0);
        // A read ending exactly at the headers' end, then one straddling it.
        assert_eq!(exe.u32_at_rva(HEADERS - 4, "t").unwrap(), 0);
        assert!(exe.u32_at_rva(HEADERS - 2, "t").is_err());
        let name = testpe::section_header(0) as u32;
        assert_eq!(
            exe.u64_at_rva(name, "t").unwrap().to_le_bytes(),
            *b".text\0\0\0"
        );
        let image = exe.map(TestPe::IMAGE_BASE).unwrap();
        assert_eq!(image.bytes[..FILE_LEN], f[..]);
        assert!(image.bytes[FILE_LEN..HEADERS as usize]
            .iter()
            .all(|&b| b == 0));
    }

    #[test]
    fn reads_by_rva_in_the_headers() {
        let f = TestPe::new().build();
        let exe = Executable::parse(&f).unwrap();
        assert_eq!(
            exe.u32_at_rva(DOS_LFANEW as u32, "t").unwrap() as usize,
            testpe::COFF - PE_SIGNATURE.len()
        );
    }

    #[test]
    fn read_ending_at_a_section_end_is_allowed() {
        let f = TestPe::new().build();
        let exe = Executable::parse(&f).unwrap();
        assert!(exe.u64_at_rva(TestPe::DATA_RVA + 0x1f8, "t").is_ok());
        assert!(exe.u64_at_rva(TestPe::DATA_RVA + 0x1f9, "t").is_err());
    }

    #[test]
    fn c_str_needs_a_terminator_within_its_limit() {
        // No zero fill after the file data: no terminator, an error.
        let mut f = data_section(0x200, 0x10);
        f[testpe::DATA_FILE..testpe::DATA_FILE + 0x10].fill(b'A');
        let exe = Executable::parse(&f).unwrap();
        assert!(exe.c_str_at_rva(TestPe::DATA_RVA, 0x40, "t").is_err());

        // Zero fill after the file data ends the string, unless the limit
        // comes first.
        let mut f = data_section(0x10, 0x200);
        f[testpe::DATA_FILE..testpe::DATA_FILE + 0x10].fill(b'A');
        let exe = Executable::parse(&f).unwrap();
        assert_eq!(
            exe.c_str_at_rva(TestPe::DATA_RVA, 0x40, "t").unwrap(),
            "A".repeat(0x10)
        );
        assert!(exe.c_str_at_rva(TestPe::DATA_RVA, 4, "t").is_err());
    }

    #[test]
    fn section_without_file_data_reads_as_zero_by_rva() {
        let mut f = data_section(0, 0x200);
        put32(
            &mut f,
            testpe::section_header(testpe::DATA_SECTION) + sec::RAW_OFFSET,
            0x10_0000,
        );
        let exe = Executable::parse(&f).unwrap();
        assert_eq!(exe.u64_at_rva(TestPe::DATA_RVA, "t").unwrap(), 0);
    }

    #[test]
    fn raw_padding_is_not_read_by_rva() {
        let f = data_section(0x200, 0x10);
        let exe = Executable::parse(&f).unwrap();
        assert!(exe.u64_at_rva(TestPe::DATA_RVA + 0xc, "t").is_err());
        assert!(exe.file_slice_at_rva(TestPe::DATA_RVA, 0x11, "t").is_err());
    }

    #[test]
    fn section_alignment_must_be_a_power_of_two() {
        for a in [0, 0x1800] {
            let mut f = TestPe::new().build();
            put32(&mut f, testpe::OPT + opt::SECTION_ALIGNMENT, a);
            let e = parse_err(&f);
            assert!(e.to_string().contains("section alignment"), "{a:#x}: {e}");
        }
    }

    fn is_optional_header_error(e: &LoadError) -> bool {
        matches!(
            e,
            LoadError::Malformed {
                what: "optional header",
                ..
            }
        )
    }

    #[test]
    fn image_size_bounds() {
        let mut f = TestPe::new().build();
        put32(&mut f, testpe::OPT + opt::SIZE_OF_IMAGE, 0);
        put32(&mut f, testpe::OPT + opt::SIZE_OF_HEADERS, 0);
        assert!(is_optional_header_error(&parse_err(&f)));

        let mut f = TestPe::new().build();
        put32(&mut f, testpe::OPT + opt::SIZE_OF_IMAGE, MAX_SIZE_OF_IMAGE);
        assert!(Executable::parse(&f).is_ok());

        let mut f = TestPe::new().build();
        put32(
            &mut f,
            testpe::OPT + opt::SIZE_OF_HEADERS,
            TestPe::SIZE_OF_IMAGE + 0x1000,
        );
        assert!(is_optional_header_error(&parse_err(&f)));
    }

    #[test]
    fn image_base_must_be_aligned_and_fit() {
        // Unaligned; then aligned, but the largest image would wrap past 2^64.
        for (base, size) in [
            (TestPe::IMAGE_BASE + 0x1000, TestPe::SIZE_OF_IMAGE),
            (u64::MAX - (IMAGE_BASE_ALIGNMENT - 1), MAX_SIZE_OF_IMAGE),
        ] {
            let mut f = TestPe::new().build();
            testpe::put64(&mut f, testpe::OPT + opt::IMAGE_BASE, base);
            put32(&mut f, testpe::OPT + opt::SIZE_OF_IMAGE, size);
            let e = parse_err(&f);
            assert!(e.to_string().contains("image base"), "{base:#x}: {e}");
        }
    }

    #[test]
    fn section_overlapping_the_headers_is_refused() {
        for headers in [TestPe::TEXT_RVA + 0x200, TestPe::SIZE_OF_IMAGE] {
            let mut f = TestPe::new().build();
            put32(&mut f, testpe::OPT + opt::SIZE_OF_HEADERS, headers);
            let e = parse_err(&f);
            assert!(e.to_string().contains("overlaps"), "{headers:#x}: {e}");
        }
    }

    #[test]
    fn adjacent_sections_are_not_an_overlap() {
        let mut f = TestPe::new().build();
        put32(
            &mut f,
            testpe::section_header(testpe::TEXT_SECTION) + sec::VIRTUAL_SIZE,
            0x1000,
        );
        put32(&mut f, testpe::OPT + opt::SIZE_OF_HEADERS, TestPe::TEXT_RVA);
        assert!(Executable::parse(&f).is_ok());
    }

    #[test]
    fn section_zero_fill_must_end_inside_the_image() {
        // .reloc's memory ends exactly at the image's end, then past it.
        let at = testpe::section_header(testpe::RELOC_SECTION) + sec::VIRTUAL_SIZE;
        let mut f = TestPe::new().build();
        put32(&mut f, at, 0x1000);
        assert!(Executable::parse(&f).is_ok());
        put32(&mut f, at, 0x2000);
        assert!(parse_err(&f)
            .to_string()
            .contains("ends past the image size"));
    }

    #[test]
    fn section_data_past_the_file_names_the_section() {
        let mut f = TestPe::new().build();
        f.pop();
        let e = parse_err(&f);
        assert!(e.to_string().contains(".reloc raw data"), "{e}");
    }

    #[test]
    fn directory_count_is_capped_even_when_it_fits() {
        let mut f = TestPe::new().build();
        let size_at = testpe::COFF + coff::SIZE_OF_OPTIONAL_HEADER;
        let size = u16::from_le_bytes([f[size_at], f[size_at + 1]]);
        put16(&mut f, size_at, size + DATA_DIRECTORY_SIZE as u16);
        put32(
            &mut f,
            testpe::OPT + opt::NUMBER_OF_RVA_AND_SIZES,
            MAX_DATA_DIRECTORIES + 1,
        );
        let e = parse_err(&f);
        assert!(e.to_string().contains("more than the format's"), "{e}");
    }
}
