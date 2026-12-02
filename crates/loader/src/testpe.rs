//! Builds small x86-64 PE32+ files by hand for tests. No game bytes: every
//! byte here is written below. Tests change single fields of a built file
//! with the `put*` helpers and the offsets exported here.
//!
//! The loader's own tests use it, and other crates' tests reuse this one
//! builder through the `testpe` cargo feature instead of copying it.
//!
//! | Section | RVA    | File   | Holds |
//! |---------|--------|--------|-------|
//! | .text   | 0x1000 | 0x400  | `CODE`, the entry point, a TLS callback at +0x10, a handler thunk at +0x1f0 |
//! | .rdata  | 0x2000 | 0x600  | import, delay-import and TLS tables; exception table, unwind info, load config, guard table, DVRT |
//! | .data   | 0x3000 | 0xe00  | two relocated pointers, import slots, TLS data, cookie and CFG pointers |
//! | .reloc  | 0x4000 | 0x1000 | one 16-byte relocation block for .data |

use crate::imports::{
    delay, desc, HINT_SIZE, JMP_RIP_INDIRECT, JMP_RIP_INDIRECT_SIZE, ORDINAL_FLAG, THUNK_SIZE,
};
use crate::loadcfg::{
    dvrt_symbol, field as lc_field, guard_flag, DVRT_HEADER_SIZE, DVRT_SIZE_FIELD, DVRT_VERSION,
    NEWEST_KNOWN_SIZE, SWITCH_REGISTER_SHIFT,
};
use crate::pdata::{field as pdata_field, RuntimeFunction};
use crate::pe::{
    coff, dd, dir, opt, scn, sec, COFF_HEADER_SIZE, DATA_DIRECTORY_SIZE, DOS_LFANEW, DOS_MAGIC,
    MACHINE_X86_64, MAX_DATA_DIRECTORIES, PE32_PLUS_MAGIC, PE_SIGNATURE, SECTION_HEADER_SIZE,
};
use crate::reloc::{BLOCK_HEADER_SIZE, BLOCK_SIZE_FIELD, ENTRY_SIZE, REL_DIR64, TYPE_SHIFT};
use crate::tls::field as tls_field;
use crate::unwind::{
    field as unwind_field, flag as unwind_flag, op as unwind_op, CODE_SIZE, FLAGS_SHIFT,
    HANDLER_SIZE,
};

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
pub const RDATA_SIZE: u32 = 0x800;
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
pub const DATA_FILE: usize = RDATA_FILE + RDATA_SIZE as usize;
/// File offset of .reloc's raw data: the relocation block.
pub const RELOC_FILE: usize = DATA_FILE + SECTION_SIZE as usize;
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
/// File offset of `SizeOfStackReserve`, which [`TestPe::build`] sets to
/// [`TestPe::STACK_RESERVE`].
pub const STACK_RESERVE_AT: usize = OPT + opt::SIZE_OF_STACK_RESERVE;
/// Offset in .rdata of the TLS directory.
pub const TLS_DIRECTORY: u32 = 0x300;
/// Offset in .rdata of the TLS directory's pointer to its callback list.
pub const TLS_CALLBACKS_POINTER: u32 = TLS_DIRECTORY + tls_field::CALLBACKS;
/// Offset in .rdata of the TLS callback list.
pub const TLS_CALLBACKS: u32 = 0x340;
/// Offset in .rdata of the exception table: [`TestPe::functions`].
pub const PDATA: u32 = 0x400;
/// Offset in .rdata of function 0's unwind info: `push rbx; sub rsp, 0x28`.
pub const UNWIND_PLAIN: u32 = 0x440;
/// Offset in .rdata of function 1's unwind info: `sub rsp, 0x28`, with an
/// exception and termination handler ([`TestPe::HANDLER_THUNK_RVA`]).
pub const UNWIND_HANDLER: u32 = 0x460;
/// Offset in .rdata of function 2's unwind info: no codes, chained to
/// function 0. Its parent entry follows the 4-byte header.
pub const UNWIND_CHAINED: u32 = 0x480;
/// Offset in .rdata of 0x40 zero bytes that tests fill with unwind info.
pub const UNWIND_SCRATCH: u32 = 0x4c0;
/// Offset in .rdata of the load config.
pub const LOAD_CONFIG: u32 = 0x500;
/// Offset in .rdata of the guard function table: two 5-byte entries.
pub const GUARD_FUNCTIONS: u32 = 0x640;
/// Offset in .rdata of the DVRT.
pub const DVRT: u32 = 0x680;
const ORDINAL: u64 = 7;

// Offsets inside .data.
/// Offset in .data of Ordinals.dll's address slot.
pub const ORDINAL_SLOTS: u32 = 0x60;
/// Offset in .data of Late.dll's delay-import address slot.
pub const DELAY_SLOTS: u32 = 0x80;
/// Bytes of the import address table directory: xmem.dll's slots and
/// Ordinals.dll's, each list ending in a null slot (not the delay slots).
const IAT_SIZE: u32 = TestPe::DATA_RVA + ORDINAL_SLOTS + 2 * THUNK_SIZE - TestPe::SLOTS_RVA;
const DELAY_MODULE_HANDLE: u32 = 0x90;
/// Offset of the module-handle RVA in a delay descriptor (the loader does not read it).
const DELAY_MODULE_HANDLE_FIELD: usize = 8;
/// Offset in .data of the TLS template ([`TestPe::with_tls`]).
pub const TLS_TEMPLATE: u32 = 0x100;
/// Bytes of the TLS template.
pub const TLS_TEMPLATE_SIZE: u32 = 0x10;
/// Offset in .data of the TLS index slot.
pub const TLS_INDEX: u32 = 0x120;
/// Bytes of zeros after the TLS template.
pub const TLS_ZERO_FILL: u32 = 0x20;
/// Offset in .text of the one TLS callback.
pub const TLS_CALLBACK_IN_TEXT: u32 = 0x10;
const SECURITY_COOKIE: u32 = 0x180;
const GUARD_CHECK_POINTER: u32 = 0x190;
const GUARD_DISPATCH_POINTER: u32 = 0x198;
/// The extra bytes per guard table entry the test load config declares.
pub const GUARD_ENTRY_EXTRA: u32 = 1;
const GUARD_FUNCTION_COUNT: u64 = 2;
const LOAD_CONFIG_SIZE: u32 = NEWEST_KNOWN_SIZE;
/// x86-64 register numbers in unwind codes.
const RBX: u16 = 3;
const RSP_ALLOC_0X28: u16 = 4; // ALLOC_SMALL op info: (0x28 - 8) / 8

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
    pdata: bool,
    /// The language handler function 1 names, if not the thunk.
    handler: Option<u32>,
    /// Where each function ends, the first starting at .text and each
    /// other where the one before ends ([`Self::with_functions`]).
    function_ends: Option<Vec<u32>>,
    load_config: bool,
}

impl Default for TestPe {
    fn default() -> Self {
        Self::new()
    }
}

impl TestPe {
    /// The preferred base.
    pub const IMAGE_BASE: u64 = 0x1_4000_0000;
    /// The main thread's stack reserve: the Windows linker default.
    pub const STACK_RESERVE: u64 = 0x10_0000;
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
    /// RVA of the import thunk [`Self::with_pdata`] writes as function 1's
    /// handler: a jump through xmem.dll's `XMemAlloc` slot.
    pub const HANDLER_THUNK_RVA: u32 = Self::TEXT_RVA + 0x1f0;
    /// RVA of the security cookie [`Self::with_load_config`] points at.
    pub const SECURITY_COOKIE_RVA: u32 = Self::DATA_RVA + SECURITY_COOKIE;
    /// RVA of the CFG check function pointer.
    pub const GUARD_CHECK_RVA: u32 = Self::DATA_RVA + GUARD_CHECK_POINTER;
    /// RVA of the CFG dispatch function pointer.
    pub const GUARD_DISPATCH_RVA: u32 = Self::DATA_RVA + GUARD_DISPATCH_POINTER;
    /// The DVRT's records, by symbol: (symbol, records, fix-up entries).
    /// Two import transfer records, of two fix-ups and one; one switchable
    /// branch padded to two slots; one RF prologue record, whose layout is
    /// not read.
    pub const DVRT_COUNTS: [(u64, usize, Option<u64>); 3] = [
        (dvrt_symbol::GUARD_RF_PROLOGUE, 1, None),
        (dvrt_symbol::IMPORT_CONTROL_TRANSFER, 2, Some(3)),
        (dvrt_symbol::SWITCHABLE_BRANCH, 1, Some(1)),
    ];
    /// Offsets in .text of the DVRT's import transfer fix-ups: the first
    /// record holds the first two, the second record the third. Each is a
    /// jump (the call bit is clear) through import slot index 0.
    pub const DVRT_IMPORT_SITES: [u32; 3] = [0x10, 0x20, 0x30];
    /// Offset in .text of the DVRT's one switchable branch fix-up, and the
    /// register (by x64 number, 1 is rcx) it names.
    pub const DVRT_SWITCH_SITE: (u32, u8) = (0x50, 1);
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
            pdata: false,
            handler: None,
            function_ends: None,
            load_config: false,
        }
    }

    /// Adds the exception table ([`Self::functions`]) with its unwind
    /// info, and the handler thunk at [`Self::HANDLER_THUNK_RVA`], which
    /// overwrites the last bytes of [`Self::with_code`]'s room.
    pub fn with_pdata(mut self) -> Self {
        self.pdata = true;
        self
    }

    /// Makes function 1's language handler the code at `rva` instead of the
    /// thunk at [`Self::HANDLER_THUNK_RVA`] (with [`Self::with_pdata`]).
    pub fn with_handler(mut self, rva: u32) -> Self {
        self.handler = Some(rva);
        self
    }

    /// Adds an exception table of one function: function 0 of
    /// [`Self::functions`], from the start of .text to `end` (an RVA), with
    /// its unwind info; for code that needs a function longer than 0x10
    /// bytes.
    pub fn with_one_function(self, end: u32) -> Self {
        self.with_functions(&[end])
    }

    /// Adds an exception table of functions one after another from the
    /// start of .text, each ending at the next of `ends` (RVAs), all with
    /// function 0's unwind info.
    pub fn with_functions(mut self, ends: &[u32]) -> Self {
        self.pdata = true;
        self.function_ends = Some(ends.to_vec());
        self
    }

    /// Adds a load config of the newest known size: a security cookie, CFG
    /// pointers, a two-entry guard function table with
    /// [`GUARD_ENTRY_EXTRA`] extra bytes per entry, and a DVRT (see
    /// [`Self::DVRT_COUNTS`]).
    pub fn with_load_config(mut self) -> Self {
        self.load_config = true;
        self
    }

    /// The exception table [`Self::with_pdata`] writes: three functions at
    /// the start of .text, the second with a handler, the third chained to
    /// the first.
    pub fn functions() -> [RuntimeFunction; 3] {
        let f = |n: u32, info: u32| RuntimeFunction {
            begin: Self::TEXT_RVA + n * 0x10,
            end: Self::TEXT_RVA + (n + 1) * 0x10,
            unwind_info: rdata_rva(info),
        };
        [
            f(0, UNWIND_PLAIN),
            f(1, UNWIND_HANDLER),
            f(2, UNWIND_CHAINED),
        ]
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
        put64(
            &mut f,
            OPT + opt::SIZE_OF_STACK_RESERVE,
            Self::STACK_RESERVE,
        );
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
        if self.pdata {
            write_pdata(
                &mut f,
                self.function_ends.as_deref(),
                self.handler.unwrap_or(Self::HANDLER_THUNK_RVA),
            );
        }
        if self.load_config {
            write_load_config(&mut f);
        }
        f
    }

    fn write_imports(&self, f: &mut [u8]) {
        let slots = Self::SLOTS_RVA;
        set_directory(f, dir::IAT, slots, IAT_SIZE);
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

fn write_pdata(f: &mut [u8], function_ends: Option<&[u32]>, handler_rva: u32) {
    let all = TestPe::functions();
    let listed: Vec<RuntimeFunction> = match function_ends {
        Some(ends) => {
            let begins = std::iter::once(TestPe::TEXT_RVA).chain(ends.iter().copied());
            begins
                .zip(ends)
                .map(|(begin, &end)| RuntimeFunction {
                    begin,
                    end,
                    ..all[0]
                })
                .collect()
        }
        None => all.to_vec(),
    };
    for (i, func) in listed.iter().enumerate() {
        let at = rdata_file(PDATA) + i * pdata_field::ENTRY_SIZE;
        write_entry(f, at, func);
    }
    set_directory(
        f,
        dir::EXCEPTION,
        rdata_rva(PDATA),
        (listed.len() * pdata_field::ENTRY_SIZE) as u32,
    );
    let version_1 = |flags: u8| 1 | flags << FLAGS_SHIFT;
    let codes = unwind_field::CODES as usize;
    let code = |offset: u16, op: u8, info: u16| offset | u16::from(op) << 8 | info << 12;

    // push rbx (ends at 1); sub rsp, 0x28 (ends at 5).
    let at = rdata_file(UNWIND_PLAIN);
    f[at..at + codes].copy_from_slice(&[version_1(0), 5, 2, 0]);
    put16(
        f,
        at + codes,
        code(5, unwind_op::ALLOC_SMALL, RSP_ALLOC_0X28),
    );
    put16(
        f,
        at + codes + CODE_SIZE as usize,
        code(1, unwind_op::PUSH_NONVOL, RBX),
    );

    // sub rsp, 0x28 (ends at 4); one code padded to two slots, then the
    // handler RVA and 4 bytes of language data.
    let at = rdata_file(UNWIND_HANDLER);
    let handlers = unwind_flag::EXCEPTION_HANDLER | unwind_flag::TERMINATION_HANDLER;
    f[at..at + codes].copy_from_slice(&[version_1(handlers), 4, 1, 0]);
    put16(
        f,
        at + codes,
        code(4, unwind_op::ALLOC_SMALL, RSP_ALLOC_0X28),
    );
    let handler = at + codes + 2 * CODE_SIZE as usize;
    put32(f, handler, handler_rva);
    put32(f, handler + HANDLER_SIZE as usize, 0x1234_5678);

    let at = rdata_file(UNWIND_CHAINED);
    f[at..at + codes].copy_from_slice(&[version_1(unwind_flag::CHAINED), 0, 0, 0]);
    write_entry(f, at + codes, &listed[0]);

    let thunk = text_file(TestPe::HANDLER_THUNK_RVA);
    f[thunk..thunk + 2].copy_from_slice(&JMP_RIP_INDIRECT);
    let next = TestPe::HANDLER_THUNK_RVA + JMP_RIP_INDIRECT_SIZE;
    put32(f, thunk + 2, TestPe::SLOTS_RVA.wrapping_sub(next));
}

fn write_entry(f: &mut [u8], at: usize, func: &RuntimeFunction) {
    put32(f, at + pdata_field::BEGIN, func.begin);
    put32(f, at + pdata_field::END, func.end);
    put32(f, at + pdata_field::UNWIND_INFO, func.unwind_info);
}

fn write_load_config(f: &mut [u8]) {
    let va = |rva: u32| TestPe::IMAGE_BASE + u64::from(rva);
    let at = |off: u32| rdata_file(LOAD_CONFIG) + off as usize;
    put32(f, at(lc_field::SIZE), LOAD_CONFIG_SIZE);
    put64(
        f,
        at(lc_field::SECURITY_COOKIE),
        va(TestPe::SECURITY_COOKIE_RVA),
    );
    put64(
        f,
        at(lc_field::GUARD_CF_CHECK_FUNCTION),
        va(TestPe::GUARD_CHECK_RVA),
    );
    put64(
        f,
        at(lc_field::GUARD_CF_DISPATCH_FUNCTION),
        va(TestPe::GUARD_DISPATCH_RVA),
    );
    put64(
        f,
        at(lc_field::GUARD_CF_FUNCTION_TABLE),
        va(rdata_rva(GUARD_FUNCTIONS)),
    );
    put64(
        f,
        at(lc_field::GUARD_CF_FUNCTION_COUNT),
        GUARD_FUNCTION_COUNT,
    );
    put32(
        f,
        at(lc_field::GUARD_FLAGS),
        guard_flag::CF_INSTRUMENTED | GUARD_ENTRY_EXTRA << guard_flag::TABLE_ENTRY_EXTRA_SHIFT,
    );
    put32(f, at(lc_field::DVRT_OFFSET), DVRT);
    put16(f, at(lc_field::DVRT_SECTION), RDATA_SECTION as u16 + 1);
    set_directory(
        f,
        dir::LOAD_CONFIG,
        rdata_rva(LOAD_CONFIG),
        LOAD_CONFIG_SIZE,
    );

    let stride = 4 + GUARD_ENTRY_EXTRA as usize;
    put32(f, rdata_file(GUARD_FUNCTIONS), TestPe::TEXT_RVA);
    put32(
        f,
        rdata_file(GUARD_FUNCTIONS) + stride,
        TestPe::TEXT_RVA + 0x10,
    );

    write_dvrt(f);
}

/// The DVRT: a version 1 header, then (symbol, fix-up bytes) records.
fn write_dvrt(f: &mut [u8]) {
    let mut records = Vec::new();
    let mut record = |symbol: u64, fixups: &[u8]| {
        records.extend_from_slice(&symbol.to_le_bytes());
        records.extend_from_slice(&(fixups.len() as u32).to_le_bytes());
        records.extend_from_slice(fixups);
    };
    let block = |entries: &[u8]| {
        let mut b = TestPe::TEXT_RVA.to_le_bytes().to_vec();
        b.extend_from_slice(&((BLOCK_HEADER_SIZE + entries.len()) as u32).to_le_bytes());
        b.extend_from_slice(entries);
        b
    };
    let [first, second, third] = TestPe::DVRT_IMPORT_SITES;
    // Two 4-byte import transfer fix-ups.
    let imports: Vec<u8> = [first, second]
        .iter()
        .flat_map(|e| e.to_le_bytes())
        .collect();
    record(dvrt_symbol::IMPORT_CONTROL_TRANSFER, &block(&imports));
    // A second import record, so counts add up across records: one more
    // fix-up.
    record(
        dvrt_symbol::IMPORT_CONTROL_TRANSFER,
        &block(&third.to_le_bytes()),
    );
    // One 2-byte switchable branch and a zero pad.
    let (site, register) = TestPe::DVRT_SWITCH_SITE;
    let switch = site as u16 | u16::from(register) << SWITCH_REGISTER_SHIFT;
    let mut switch = switch.to_le_bytes().to_vec();
    switch.extend_from_slice(&[0, 0]);
    record(dvrt_symbol::SWITCHABLE_BRANCH, &block(&switch));
    // An RF prologue record: a byte count and its bytes, not read.
    record(dvrt_symbol::GUARD_RF_PROLOGUE, &[3, 0x90, 0x90, 0x90]);

    let at = rdata_file(DVRT);
    put32(f, at, DVRT_VERSION);
    put32(f, at + DVRT_SIZE_FIELD as usize, records.len() as u32);
    let records_at = at + DVRT_HEADER_SIZE as usize;
    f[records_at..records_at + records.len()].copy_from_slice(&records);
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

/// File offset of an RVA inside `.text`.
pub fn text_file(rva: u32) -> usize {
    TEXT_FILE + (rva - TestPe::TEXT_RVA) as usize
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
