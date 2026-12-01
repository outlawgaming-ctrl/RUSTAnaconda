//! Builds small x86-64 PE32+ files by hand for the loader's tests. No game
//! bytes: every byte here is written below.
//!
//! Layout (RVA = file offset + 0xc00 for sections):
//!
//! | Section | RVA    | File   | Holds |
//! |---------|--------|--------|-------|
//! | .text   | 0x1000 | 0x400  | `CODE`, the entry point, a TLS callback at +0x10 |
//! | .rdata  | 0x2000 | 0x600  | import, delay-import and TLS tables |
//! | .data   | 0x3000 | 0xa00  | two relocated pointers, import slots, TLS data |
//! | .reloc  | 0x4000 | 0xc00  | one relocation block for .data |

const FILE_ALIGNMENT: u32 = 0x200;
const SECTION_ALIGNMENT: u32 = 0x1000;
const PE_OFFSET: usize = 0x80;
const COFF: usize = PE_OFFSET + 4;
const OPT: usize = COFF + 20;
const OPT_SIZE: usize = 0x70 + 16 * 8;
const SECTIONS: usize = OPT + OPT_SIZE;
const HEADERS_SIZE: u32 = 0x400;
const SECTION_RAW_SIZE: u32 = 0x200;
const RDATA_RAW_SIZE: u32 = 0x400;
const SIZE_OF_IMAGE: u32 = 0x5000;

const RDATA_RVA: u32 = 0x2000;
const RELOC_RVA: u32 = 0x4000;
const ORDINAL_FLAG: u64 = 1 << 63;
const REL_DIR64: u16 = 10;

// Offsets inside .rdata.
const IMPORT_DESCRIPTORS: u32 = 0x000;
const NAME_XMEM: u32 = 0x080;
const NAME_ORDINALS: u32 = 0x090;
const NAME_LATE: u32 = 0x0a0;
const LOOKUP_XMEM: u32 = 0x100;
const LOOKUP_ORDINALS: u32 = 0x140;
const LOOKUP_LATE: u32 = 0x160;
const HINT_ALLOC: u32 = 0x180;
const HINT_FREE: u32 = 0x1a0;
const HINT_LATE: u32 = 0x1c0;
const DELAY_DESCRIPTORS: u32 = 0x200;
const TLS_DIRECTORY: u32 = 0x300;
const TLS_CALLBACKS: u32 = 0x340;

pub(crate) struct TestPe {
    entry: u32,
    imports: bool,
    tls: bool,
    relocations: bool,
    overlap: bool,
    corrupt_name: bool,
    reloc_type: u16,
    reloc_block_size: Option<u32>,
}

impl TestPe {
    pub const IMAGE_BASE: u64 = 0x1_4000_0000;
    pub const TEXT_RVA: u32 = 0x1000;
    pub const DATA_RVA: u32 = 0x3000;
    /// `ret` then padding.
    pub const CODE: [u8; 4] = [0xc3, 0xcc, 0xcc, 0xcc];

    pub fn new() -> Self {
        TestPe {
            entry: Self::TEXT_RVA,
            imports: false,
            tls: false,
            relocations: true,
            overlap: false,
            corrupt_name: false,
            reloc_type: REL_DIR64,
            reloc_block_size: None,
        }
    }

    pub fn with_imports(mut self) -> Self {
        self.imports = true;
        self
    }
    pub fn with_tls(mut self) -> Self {
        self.tls = true;
        self
    }
    pub fn without_relocations(mut self) -> Self {
        self.relocations = false;
        self
    }
    pub fn entry(mut self, rva: u32) -> Self {
        self.entry = rva;
        self
    }
    pub fn overlap_data_with_rdata(mut self) -> Self {
        self.overlap = true;
        self
    }
    pub fn corrupt_import_name(mut self) -> Self {
        self.corrupt_name = true;
        self
    }
    pub fn reloc_type(mut self, t: u16) -> Self {
        self.reloc_type = t;
        self
    }
    pub fn reloc_block_size(mut self, size: u32) -> Self {
        self.reloc_block_size = Some(size);
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let mut f = vec![0u8; (0xc00 + SECTION_RAW_SIZE) as usize];
        put16(&mut f, 0, 0x5a4d);
        put32(&mut f, 0x3c, PE_OFFSET as u32);
        f[PE_OFFSET..PE_OFFSET + 4].copy_from_slice(b"PE\0\0");
        put16(&mut f, COFF, 0x8664);
        put16(&mut f, COFF + 2, 4);
        put16(&mut f, COFF + 16, OPT_SIZE as u16);
        put16(&mut f, OPT, 0x20b);
        put32(&mut f, OPT + 0x10, self.entry);
        put64(&mut f, OPT + 0x18, Self::IMAGE_BASE);
        put32(&mut f, OPT + 0x20, SECTION_ALIGNMENT);
        put32(&mut f, OPT + 0x24, FILE_ALIGNMENT);
        put32(&mut f, OPT + 0x38, SIZE_OF_IMAGE);
        put32(&mut f, OPT + 0x3c, HEADERS_SIZE);
        put16(&mut f, OPT + 0x44, 2);
        put32(&mut f, OPT + 0x6c, 16);

        use crate::pe::scn::*;
        let data_rva = if self.overlap {
            RDATA_RVA + 0x200
        } else {
            Self::DATA_RVA
        };
        let sections = [
            (
                ".text",
                Self::TEXT_RVA,
                0x400,
                SECTION_RAW_SIZE,
                CODE | MEM_EXECUTE | MEM_READ,
            ),
            (".rdata", RDATA_RVA, 0x600, RDATA_RAW_SIZE, MEM_READ),
            (
                ".data",
                data_rva,
                0xa00,
                SECTION_RAW_SIZE,
                MEM_READ | MEM_WRITE,
            ),
            (".reloc", RELOC_RVA, 0xc00, SECTION_RAW_SIZE, MEM_READ),
        ];
        for (i, (name, rva, raw, size, flags)) in sections.into_iter().enumerate() {
            let at = SECTIONS + i * 40;
            f[at..at + name.len()].copy_from_slice(name.as_bytes());
            put32(&mut f, at + 8, size);
            put32(&mut f, at + 12, rva);
            put32(&mut f, at + 16, size);
            put32(&mut f, at + 20, raw);
            put32(&mut f, at + 36, flags);
        }

        f[0x400..0x404].copy_from_slice(&Self::CODE);
        let data = 0xa00;
        put64(&mut f, data, Self::IMAGE_BASE + Self::TEXT_RVA as u64);
        put64(&mut f, data + 8, Self::IMAGE_BASE + Self::DATA_RVA as u64);

        if self.relocations {
            let block = self.reloc_block_size.unwrap_or(16);
            put32(&mut f, 0xc00, Self::DATA_RVA);
            put32(&mut f, 0xc04, block);
            put16(&mut f, 0xc08, self.reloc_type << 12);
            put16(&mut f, 0xc0a, (REL_DIR64 << 12) | 8);
            // Two padding entries (type 0) end the block.
            directory(&mut f, 5, RELOC_RVA, 16);
        }
        if self.imports {
            self.write_imports(&mut f);
        }
        if self.tls {
            self.write_tls(&mut f);
        }
        f
    }

    fn write_imports(&self, f: &mut [u8]) {
        let r = |off: u32| 0x600 + off as usize;
        let rva = |off: u32| RDATA_RVA + off;
        let slots = Self::DATA_RVA + 0x40;
        // Import descriptors: lookup, time, forwarder, name, slots.
        let d0 = r(IMPORT_DESCRIPTORS);
        put32(f, d0, rva(LOOKUP_XMEM));
        put32(f, d0 + 12, rva(NAME_XMEM));
        put32(f, d0 + 16, slots);
        put32(f, d0 + 20, rva(LOOKUP_ORDINALS));
        put32(f, d0 + 32, rva(NAME_ORDINALS));
        put32(f, d0 + 36, slots + 0x20);
        let xmem: &[u8] = if self.corrupt_name {
            b"xm\xffm.dll\0"
        } else {
            b"xmem.dll\0"
        };
        f[r(NAME_XMEM)..r(NAME_XMEM) + xmem.len()].copy_from_slice(xmem);
        put_str(f, r(NAME_ORDINALS), "Ordinals.dll");
        put_str(f, r(NAME_LATE), "Late.dll");
        put_str(f, r(HINT_ALLOC) + 2, "XMemAlloc");
        put_str(f, r(HINT_FREE) + 2, "XMemFree");
        put_str(f, r(HINT_LATE) + 2, "LateCall");
        put64(f, r(LOOKUP_XMEM), rva(HINT_ALLOC) as u64);
        put64(f, r(LOOKUP_XMEM) + 8, rva(HINT_FREE) as u64);
        put64(f, r(LOOKUP_ORDINALS), ORDINAL_FLAG | 7);
        put64(f, r(LOOKUP_LATE), rva(HINT_LATE) as u64);
        directory(f, 1, rva(IMPORT_DESCRIPTORS), 60);

        // Delay descriptor: attributes, name, module handle, slots, names.
        let dd = r(DELAY_DESCRIPTORS);
        put32(f, dd, 1);
        put32(f, dd + 4, rva(NAME_LATE));
        put32(f, dd + 8, Self::DATA_RVA + 0x90);
        put32(f, dd + 12, Self::DATA_RVA + 0x80);
        put32(f, dd + 16, rva(LOOKUP_LATE));
        directory(f, 13, rva(DELAY_DESCRIPTORS), 64);
    }

    fn write_tls(&self, f: &mut [u8]) {
        let r = |off: u32| 0x600 + off as usize;
        let va = |rva: u32| Self::IMAGE_BASE + rva as u64;
        let t = r(TLS_DIRECTORY);
        put64(f, t, va(Self::DATA_RVA + 0x100));
        put64(f, t + 8, va(Self::DATA_RVA + 0x110));
        put64(f, t + 16, va(Self::DATA_RVA + 0x120));
        put64(f, t + 24, va(RDATA_RVA + TLS_CALLBACKS));
        put32(f, t + 32, 0x20);
        put64(f, r(TLS_CALLBACKS), va(Self::TEXT_RVA + 0x10));
        directory(f, 9, RDATA_RVA + TLS_DIRECTORY, 40);
    }
}

fn directory(f: &mut [u8], index: usize, rva: u32, size: u32) {
    let at = OPT + 0x70 + index * 8;
    put32(f, at, rva);
    put32(f, at + 4, size);
}

fn put16(f: &mut [u8], at: usize, v: u16) {
    f[at..at + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(f: &mut [u8], at: usize, v: u32) {
    f[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(f: &mut [u8], at: usize, v: u64) {
    f[at..at + 8].copy_from_slice(&v.to_le_bytes());
}
fn put_str(f: &mut [u8], at: usize, s: &str) {
    f[at..at + s.len()].copy_from_slice(s.as_bytes());
}
