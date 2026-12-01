//! Builds small x86-64 PE32+ files by hand for tests. No game bytes: every
//! byte here is written below. Tests change single fields of a built file
//! with the `put*` helpers and the offsets exported here.
//!
//! The loader's own tests use it, and other crates' tests reuse this one
//! builder through the `testpe` cargo feature instead of copying it.
//!
//! | Section | RVA    | File   | Holds |
//! |---------|--------|--------|-------|
//! | .text   | 0x1000 | 0x400  | `CODE`, the entry point, a TLS callback at +0x10 |
//! | .rdata  | 0x2000 | 0x600  | import, delay-import and TLS tables |
//! | .data   | 0x3000 | 0xa00  | two relocated pointers, import slots, TLS data |
//! | .reloc  | 0x4000 | 0xc00  | one 16-byte relocation block for .data |

use crate::imports::{delay, desc, HINT_SIZE, ORDINAL_FLAG, THUNK_SIZE};
use crate::pe::{
    coff, dd, dir, opt, scn, sec, COFF_HEADER_SIZE, DATA_DIRECTORY_SIZE, DOS_LFANEW, DOS_MAGIC,
    MACHINE_X86_64, MAX_DATA_DIRECTORIES, PE32_PLUS_MAGIC, PE_SIGNATURE, SECTION_HEADER_SIZE,
};
use crate::reloc::{BLOCK_HEADER_SIZE, BLOCK_SIZE_FIELD, ENTRY_SIZE, REL_DIR64, TYPE_SHIFT};
use crate::tls::field as tls_field;

const FILE_ALIGNMENT: u32 = 0x200;
const SECTION_ALIGNMENT: u32 = 0x1000;
const PE_OFFSET: usize = 0x80;
/// File offset of the COFF header.
pub const COFF: usize = PE_OFFSET + PE_SIGNATURE.len();
/// File offset of the optional header.
pub const OPT: usize = COFF + COFF_HEADER_SIZE;
const OPT_SIZE: usize = opt::DATA_DIRECTORIES + MAX_DATA_DIRECTORIES as usize * DATA_DIRECTORY_SIZE;
const SECTION_TABLE: usize = OPT + OPT_SIZE;
const HEADERS_SIZE: u32 = 0x400;
const SECTION_SIZE: u32 = 0x200;
/// Size of .rdata in the file and in memory.
pub const RDATA_SIZE: u32 = 0x400;
const WINDOWS_GUI_SUBSYSTEM: u16 = 2;

/// Header index of .text.
pub const TEXT_SECTION: usize = 0;
/// Header index of .rdata.
pub const RDATA_SECTION: usize = 1;
/// Header index of .data.
pub const DATA_SECTION: usize = 2;
/// Header index of .reloc.
pub const RELOC_SECTION: usize = 3;
const SECTION_COUNT: u16 = 4;

const TEXT_FILE: usize = 0x400;
const RDATA_FILE: usize = 0x600;
/// File offset of .data's raw data.
pub const DATA_FILE: usize = 0xa00;
/// File offset of .reloc's raw data: the relocation block.
pub const RELOC_FILE: usize = 0xc00;
const FILE_SIZE: usize = RELOC_FILE + SECTION_SIZE as usize;
const RELOC_BLOCK_SIZE: u32 = 16;

// Offsets inside .rdata.
/// Offset in .rdata of the import descriptors.
pub const IMPORT_DESCRIPTORS: u32 = 0x000;
/// Offset in .rdata of the name `xmem.dll`.
pub const NAME_XMEM: u32 = 0x080;
const NAME_ORDINALS: u32 = 0x090;
const NAME_LATE: u32 = 0x0a0;
/// Offset in .rdata of xmem.dll's lookup table.
pub const LOOKUP_XMEM: u32 = 0x100;
/// Offset in .rdata of Ordinals.dll's lookup table.
pub const LOOKUP_ORDINALS: u32 = 0x140;
const LOOKUP_LATE: u32 = 0x160;
/// Offset in .rdata of the hint and name `XMemAlloc`.
pub const HINT_ALLOC: u32 = 0x180;
/// Offset in .rdata of the hint and name `XMemFree`.
pub const HINT_FREE: u32 = 0x1a0;
const HINT_LATE: u32 = 0x1c0;
/// Offset in .rdata of the delay-import descriptors.
pub const DELAY_DESCRIPTORS: u32 = 0x200;
/// Offset in .rdata of the TLS directory.
pub const TLS_DIRECTORY: u32 = 0x300;
/// Offset in .rdata of the TLS callback list.
pub const TLS_CALLBACKS: u32 = 0x340;
const ORDINAL: u64 = 7;

// Offsets inside .data.
/// Offset in .data of Ordinals.dll's address slot.
pub const ORDINAL_SLOTS: u32 = 0x60;
/// Offset in .data of Late.dll's delay-import address slot.
pub const DELAY_SLOTS: u32 = 0x80;
const DELAY_MODULE_HANDLE: u32 = 0x90;
/// Offset of the module-handle RVA in a delay descriptor (the loader does not read it).
const DELAY_MODULE_HANDLE_FIELD: usize = 8;
const TLS_TEMPLATE: u32 = 0x100;
const TLS_TEMPLATE_SIZE: u32 = 0x10;
const TLS_INDEX: u32 = 0x120;
const TLS_ZERO_FILL: u32 = 0x20;
const TLS_CALLBACK_IN_TEXT: u32 = 0x10;

/// Options for one test file; `new()` gives the plain layout above.
pub struct TestPe {
    entry: u32,
    code: Vec<u8>,
    imports: bool,
    tls: bool,
    relocations: bool,
    overlap: bool,
    corrupt_name: bool,
    reloc_type: u16,
    reloc_block_size: u32,
}

impl Default for TestPe {
    fn default() -> Self {
        Self::new()
    }
}

impl TestPe {
    /// The preferred base.
    pub const IMAGE_BASE: u64 = 0x1_4000_0000;
    /// RVA of .text, which is also the default entry point.
    pub const TEXT_RVA: u32 = 0x1000;
    /// RVA of .rdata.
    pub const RDATA_RVA: u32 = 0x2000;
    /// RVA of .data.
    pub const DATA_RVA: u32 = 0x3000;
    /// RVA of .reloc.
    pub const RELOC_RVA: u32 = 0x4000;
    /// Bytes the image takes in memory.
    pub const SIZE_OF_IMAGE: u32 = 0x5000;
    /// Most bytes of code [`Self::with_code`] takes: the size of .text.
    pub const MAX_CODE: usize = SECTION_SIZE as usize;
    /// RVA of xmem.dll's first address slot (`XMemAlloc`; `XMemFree`
    /// follows it).
    pub const SLOTS_RVA: u32 = Self::DATA_RVA + 0x40;
    /// RVA of Ordinals.dll's address slot (`#7`).
    pub const ORDINAL_SLOT_RVA: u32 = Self::DATA_RVA + ORDINAL_SLOTS;
    /// RVA of Late.dll's delay-import address slot (`LateCall`).
    pub const DELAY_SLOT_RVA: u32 = Self::DATA_RVA + DELAY_SLOTS;
    /// `ret` then padding: the code unless [`Self::with_code`] replaces it.
    pub const CODE: [u8; 4] = [0xc3, 0xcc, 0xcc, 0xcc];

    /// The plain layout: four sections, relocations, no imports or TLS.
    pub fn new() -> Self {
        TestPe {
            entry: Self::TEXT_RVA,
            code: Self::CODE.to_vec(),
            imports: false,
            tls: false,
            relocations: true,
            overlap: false,
            corrupt_name: false,
            reloc_type: REL_DIR64,
            reloc_block_size: RELOC_BLOCK_SIZE,
        }
    }

    /// Adds the import tables: xmem.dll (`XMemAlloc`, `XMemFree`),
    /// Ordinals.dll (`#7`) and the delay-loaded Late.dll (`LateCall`).
    pub fn with_imports(mut self) -> Self {
        self.imports = true;
        self
    }
    /// Adds a TLS directory with one callback at .text + 0x10.
    pub fn with_tls(mut self) -> Self {
        self.tls = true;
        self
    }
    /// Puts `code` at the start of .text, in place of [`Self::CODE`].
    ///
    /// # Panics
    ///
    /// When `code` is longer than [`Self::MAX_CODE`]: a bug in the test.
    pub fn with_code(mut self, code: &[u8]) -> Self {
        assert!(
            code.len() <= Self::MAX_CODE,
            "{} bytes of code do not fit in .text ({} bytes)",
            code.len(),
            Self::MAX_CODE
        );
        self.code = code.to_vec();
        self
    }
    /// Leaves the relocation directory out.
    pub fn without_relocations(mut self) -> Self {
        self.relocations = false;
        self
    }
    /// Sets the entry point RVA.
    pub fn entry(mut self, rva: u32) -> Self {
        self.entry = rva;
        self
    }
    /// Starts .data inside .rdata, an overlap the loader refuses.
    pub fn overlap_data_with_rdata(mut self) -> Self {
        self.overlap = true;
        self
    }
    /// Puts a non-ASCII byte in the name `xmem.dll`.
    pub fn corrupt_import_name(mut self) -> Self {
        self.corrupt_name = true;
        self
    }
    /// Sets the type of the first relocation entry.
    pub fn reloc_type(mut self, t: u16) -> Self {
        self.reloc_type = t;
        self
    }
    /// Sets the size field of the relocation block.
    pub fn reloc_block_size(mut self, size: u32) -> Self {
        self.reloc_block_size = size;
        self
    }

    /// The file.
    pub fn build(&self) -> Vec<u8> {
        let mut f = vec![0u8; FILE_SIZE];
        put16(&mut f, 0, DOS_MAGIC);
        put32(&mut f, DOS_LFANEW, PE_OFFSET as u32);
        f[PE_OFFSET..COFF].copy_from_slice(PE_SIGNATURE);
        put16(&mut f, COFF + coff::MACHINE, MACHINE_X86_64);
        put16(&mut f, COFF + coff::NUMBER_OF_SECTIONS, SECTION_COUNT);
        put16(
            &mut f,
            COFF + coff::SIZE_OF_OPTIONAL_HEADER,
            OPT_SIZE as u16,
        );
        put16(&mut f, OPT + opt::MAGIC, PE32_PLUS_MAGIC);
        put32(&mut f, OPT + opt::ENTRY_POINT, self.entry);
        put64(&mut f, OPT + opt::IMAGE_BASE, Self::IMAGE_BASE);
        put32(&mut f, OPT + opt::SECTION_ALIGNMENT, SECTION_ALIGNMENT);
        put32(&mut f, OPT + opt::FILE_ALIGNMENT, FILE_ALIGNMENT);
        put32(&mut f, OPT + opt::SIZE_OF_IMAGE, Self::SIZE_OF_IMAGE);
        put32(&mut f, OPT + opt::SIZE_OF_HEADERS, HEADERS_SIZE);
        put16(&mut f, OPT + opt::SUBSYSTEM, WINDOWS_GUI_SUBSYSTEM);
        put32(
            &mut f,
            OPT + opt::NUMBER_OF_RVA_AND_SIZES,
            MAX_DATA_DIRECTORIES,
        );

        let data_rva = if self.overlap {
            Self::RDATA_RVA + 0x200
        } else {
            Self::DATA_RVA
        };
        let sections = [
            (
                ".text",
                Self::TEXT_RVA,
                TEXT_FILE,
                SECTION_SIZE,
                scn::CODE | scn::MEM_EXECUTE | scn::MEM_READ,
            ),
            (
                ".rdata",
                Self::RDATA_RVA,
                RDATA_FILE,
                RDATA_SIZE,
                scn::MEM_READ,
            ),
            (
                ".data",
                data_rva,
                DATA_FILE,
                SECTION_SIZE,
                scn::MEM_READ | scn::MEM_WRITE,
            ),
            (
                ".reloc",
                Self::RELOC_RVA,
                RELOC_FILE,
                SECTION_SIZE,
                scn::MEM_READ,
            ),
        ];
        for (i, (name, rva, raw, size, flags)) in sections.into_iter().enumerate() {
            let at = section_header(i);
            f[at..at + name.len()].copy_from_slice(name.as_bytes());
            put32(&mut f, at + sec::VIRTUAL_SIZE, size);
            put32(&mut f, at + sec::VIRTUAL_ADDRESS, rva);
            put32(&mut f, at + sec::RAW_SIZE, size);
            put32(&mut f, at + sec::RAW_OFFSET, raw as u32);
            put32(&mut f, at + sec::CHARACTERISTICS, flags);
        }

        f[TEXT_FILE..TEXT_FILE + self.code.len()].copy_from_slice(&self.code);
        put64(&mut f, DATA_FILE, Self::IMAGE_BASE + Self::TEXT_RVA as u64);
        put64(
            &mut f,
            DATA_FILE + 8,
            Self::IMAGE_BASE + Self::DATA_RVA as u64,
        );

        if self.relocations {
            put32(&mut f, RELOC_FILE, Self::DATA_RVA);
            put32(&mut f, RELOC_FILE + BLOCK_SIZE_FIELD, self.reloc_block_size);
            put16(
                &mut f,
                RELOC_FILE + BLOCK_HEADER_SIZE,
                self.reloc_type << TYPE_SHIFT,
            );
            put16(
                &mut f,
                RELOC_FILE + BLOCK_HEADER_SIZE + ENTRY_SIZE,
                REL_DIR64 << TYPE_SHIFT | 8,
            );
            // The block's last two entries stay 0: padding.
            set_directory(&mut f, dir::BASE_RELOC, Self::RELOC_RVA, RELOC_BLOCK_SIZE);
        }
        if self.imports {
            self.write_imports(&mut f);
        }
        if self.tls {
            write_tls(&mut f);
        }
        f
    }

    fn write_imports(&self, f: &mut [u8]) {
        let slots = Self::SLOTS_RVA;
        let d0 = rdata_file(IMPORT_DESCRIPTORS);
        let d1 = d0 + desc::SIZE as usize;
        put32(f, d0 + desc::LOOKUP as usize, rdata_rva(LOOKUP_XMEM));
        put32(f, d0 + desc::NAME as usize, rdata_rva(NAME_XMEM));
        put32(f, d0 + desc::SLOTS as usize, slots);
        put32(f, d1 + desc::LOOKUP as usize, rdata_rva(LOOKUP_ORDINALS));
        put32(f, d1 + desc::NAME as usize, rdata_rva(NAME_ORDINALS));
        put32(f, d1 + desc::SLOTS as usize, Self::DATA_RVA + ORDINAL_SLOTS);
        let xmem: &[u8] = if self.corrupt_name {
            b"xm\xffm.dll\0"
        } else {
            b"xmem.dll\0"
        };
        f[rdata_file(NAME_XMEM)..][..xmem.len()].copy_from_slice(xmem);
        put_str(f, rdata_file(NAME_ORDINALS), "Ordinals.dll");
        put_str(f, rdata_file(NAME_LATE), "Late.dll");
        put_str(f, rdata_file(HINT_ALLOC + HINT_SIZE), "XMemAlloc");
        put_str(f, rdata_file(HINT_FREE + HINT_SIZE), "XMemFree");
        put_str(f, rdata_file(HINT_LATE + HINT_SIZE), "LateCall");
        put64(f, rdata_file(LOOKUP_XMEM), rdata_rva(HINT_ALLOC) as u64);
        put64(
            f,
            rdata_file(LOOKUP_XMEM + THUNK_SIZE),
            rdata_rva(HINT_FREE) as u64,
        );
        put64(f, rdata_file(LOOKUP_ORDINALS), ORDINAL_FLAG | ORDINAL);
        put64(f, rdata_file(LOOKUP_LATE), rdata_rva(HINT_LATE) as u64);
        // Two descriptors and the all-zero terminator.
        set_directory(
            f,
            dir::IMPORT,
            rdata_rva(IMPORT_DESCRIPTORS),
            3 * desc::SIZE,
        );

        let dd = rdata_file(DELAY_DESCRIPTORS);
        put32(f, dd + delay::ATTRIBUTES as usize, delay::RVA_BASED);
        put32(f, dd + delay::NAME as usize, rdata_rva(NAME_LATE));
        put32(
            f,
            dd + DELAY_MODULE_HANDLE_FIELD,
            Self::DATA_RVA + DELAY_MODULE_HANDLE,
        );
        put32(f, dd + delay::SLOTS as usize, Self::DATA_RVA + DELAY_SLOTS);
        put32(f, dd + delay::LOOKUP as usize, rdata_rva(LOOKUP_LATE));
        set_directory(
            f,
            dir::DELAY_IMPORT,
            rdata_rva(DELAY_DESCRIPTORS),
            2 * delay::SIZE,
        );
    }
}

fn write_tls(f: &mut [u8]) {
    let va = |rva: u32| TestPe::IMAGE_BASE + rva as u64;
    let t = rdata_file(TLS_DIRECTORY);
    put64(
        f,
        t + tls_field::START as usize,
        va(TestPe::DATA_RVA + TLS_TEMPLATE),
    );
    put64(
        f,
        t + tls_field::END as usize,
        va(TestPe::DATA_RVA + TLS_TEMPLATE + TLS_TEMPLATE_SIZE),
    );
    put64(
        f,
        t + tls_field::INDEX as usize,
        va(TestPe::DATA_RVA + TLS_INDEX),
    );
    put64(
        f,
        t + tls_field::CALLBACKS as usize,
        va(rdata_rva(TLS_CALLBACKS)),
    );
    put32(f, t + tls_field::ZERO_FILL as usize, TLS_ZERO_FILL);
    put64(
        f,
        rdata_file(TLS_CALLBACKS),
        va(TestPe::TEXT_RVA + TLS_CALLBACK_IN_TEXT),
    );
    set_directory(
        f,
        dir::TLS,
        rdata_rva(TLS_DIRECTORY),
        tls_field::DIRECTORY_SIZE,
    );
}

/// Grows .reloc, the last section, by `len` zeroed bytes of file data and
/// the image to match. Returns the RVA and file offset of the new bytes.
pub fn grow_last_section(f: &mut Vec<u8>, len: u32) -> (u32, usize) {
    let h = section_header(RELOC_SECTION);
    let size = SECTION_SIZE + len;
    put32(f, h + sec::VIRTUAL_SIZE, size);
    put32(f, h + sec::RAW_SIZE, size);
    put32(
        f,
        OPT + opt::SIZE_OF_IMAGE,
        TestPe::RELOC_RVA + size.next_multiple_of(SECTION_ALIGNMENT),
    );
    f.resize(FILE_SIZE + len as usize, 0);
    (TestPe::RELOC_RVA + SECTION_SIZE, FILE_SIZE)
}

/// File offset of section header `index`.
pub fn section_header(index: usize) -> usize {
    SECTION_TABLE + index * SECTION_HEADER_SIZE
}

/// File offset of `.rdata` + `off`.
pub fn rdata_file(off: u32) -> usize {
    RDATA_FILE + off as usize
}

/// RVA of `.rdata` + `off`.
pub fn rdata_rva(off: u32) -> u32 {
    TestPe::RDATA_RVA + off
}

/// File offset of an RVA inside `.data`.
pub fn data_file(rva: u32) -> usize {
    DATA_FILE + (rva - TestPe::DATA_RVA) as usize
}

/// Points data directory `index` at `rva`, `size` bytes long.
pub fn set_directory(f: &mut [u8], index: usize, rva: u32, size: u32) {
    let at = OPT + opt::DATA_DIRECTORIES + index * DATA_DIRECTORY_SIZE;
    put32(f, at + dd::RVA, rva);
    put32(f, at + dd::SIZE, size);
}

/// Writes `v` little-endian at file offset `at`.
pub fn put16(f: &mut [u8], at: usize, v: u16) {
    f[at..at + 2].copy_from_slice(&v.to_le_bytes());
}
/// Writes `v` little-endian at file offset `at`.
pub fn put32(f: &mut [u8], at: usize, v: u32) {
    f[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
/// Writes `v` little-endian at file offset `at`.
pub fn put64(f: &mut [u8], at: usize, v: u64) {
    f[at..at + 8].copy_from_slice(&v.to_le_bytes());
}
fn put_str(f: &mut [u8], at: usize, s: &str) {
    f[at..at + s.len()].copy_from_slice(s.as_bytes());
}
