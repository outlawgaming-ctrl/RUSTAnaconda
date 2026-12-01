//! The import and delay-import tables, and binding imports to host
//! functions or loud stubs.

use crate::pe::{dir, malformed, rva_plus, Executable};
use crate::LoadError;
use std::collections::BTreeMap;
use std::fmt;

/// Field offsets of an import descriptor (IMAGE_IMPORT_DESCRIPTOR).
pub(crate) mod desc {
    pub const SIZE: u32 = 20;
    pub const LOOKUP: u32 = 0;
    pub const NAME: u32 = 12;
    pub const SLOTS: u32 = 16;
}

/// Field offsets of a delay-load descriptor (IMAGE_DELAYLOAD_DESCRIPTOR).
pub(crate) mod delay {
    pub const SIZE: u32 = 32;
    pub const ATTRIBUTES: u32 = 0;
    pub const NAME: u32 = 4;
    pub const SLOTS: u32 = 12;
    pub const LOOKUP: u32 = 16;
    /// Attribute bit: the descriptor holds RVAs, not addresses.
    pub const RVA_BASED: u32 = 1;
}

pub(crate) const THUNK_SIZE: u32 = 8;
/// Bit 63 of a 64-bit thunk: import by ordinal, not by name.
pub(crate) const ORDINAL_FLAG: u64 = 1 << 63;
const ORDINAL_MASK: u64 = 0xffff;
/// Bits 16 to 62 of an ordinal thunk, which the format requires to be zero.
const ORDINAL_RESERVED: u64 = !(ORDINAL_FLAG | ORDINAL_MASK);
/// The two-byte hint before each imported name.
pub(crate) const HINT_SIZE: u32 = 2;
/// Longest DLL or function name read. Mangled C++ names run long.
const MAX_NAME_LEN: usize = 4096;
/// Most DLLs in one table, most functions across both tables, and most
/// bytes of DLL and function names across both. Real titles import a few
/// thousand functions from under a hundred DLLs, with well under 1 MiB of
/// names; the caps keep a small hostile file from producing millions of
/// entries or hundreds of MiB of names.
const MAX_DLLS: u32 = 4096;
pub(crate) const MAX_TOTAL_IMPORTS: usize = 65536;
const MAX_NAME_BYTES: usize = 16 << 20;

/// How a function is imported.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Symbol {
    /// By name.
    Name(String),
    /// By ordinal number in the DLL's export table.
    Ordinal(u16),
}

impl fmt::Display for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Symbol::Name(n) => f.write_str(n),
            Symbol::Ordinal(o) => write!(f, "#{o}"),
        }
    }
}

/// One imported function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Import {
    /// How the function is named.
    pub symbol: Symbol,
    /// RVA of the 8-byte address slot the loader fills for this function.
    pub slot_rva: u32,
}

/// The functions imported from one DLL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportDll {
    /// The DLL's name as the executable spells it.
    pub dll: String,
    /// The functions, in table order.
    pub functions: Vec<Import>,
}

/// What the import tables of one executable may still hold. Passed in, so
/// tests can lower each cap.
pub(crate) struct Budget {
    /// Imported functions left, across both tables.
    imports: usize,
    /// Bytes of DLL and function names left, across both tables.
    name_bytes: usize,
    /// Most DLLs in one table.
    max_dlls: u32,
}

impl Default for Budget {
    fn default() -> Self {
        Budget {
            imports: MAX_TOTAL_IMPORTS,
            name_bytes: MAX_NAME_BYTES,
            max_dlls: MAX_DLLS,
        }
    }
}

/// Where one descriptor's tables are.
struct Descriptor {
    name: u32,
    lookup: u32,
    slots: u32,
}

/// The stub name of an import, as `anaconda-stub` logs it: `dll!function`.
pub fn stub_name(dll: &str, symbol: &Symbol) -> String {
    format!("{}!{symbol}", dll.to_ascii_lowercase())
}

pub(crate) fn read_imports(
    exe: &Executable,
    budget: &mut Budget,
) -> Result<Vec<ImportDll>, LoadError> {
    const WHAT: &str = "import table";
    let Some(d) = exe.directory(dir::IMPORT) else {
        return Ok(Vec::new());
    };
    read_table(exe, budget, d.rva, desc::SIZE, WHAT, |at| {
        // LOOKUP, at offset 0, is read first; once it is inside the image
        // (under 2^30 bytes), the later field offsets cannot overflow.
        let field = |off: u32| exe.u32_at_rva(at + off, WHAT);
        let lookup = field(desc::LOOKUP)?;
        let (name, slots) = (field(desc::NAME)?, field(desc::SLOTS)?);
        if lookup == 0 && name == 0 && slots == 0 {
            return Ok(None);
        }
        // Some linkers leave the lookup table out; the slots then hold it.
        let lookup = if lookup != 0 { lookup } else { slots };
        Ok(Some(Descriptor {
            name,
            lookup,
            slots,
        }))
    })
}

pub(crate) fn read_delay_imports(
    exe: &Executable,
    budget: &mut Budget,
) -> Result<Vec<ImportDll>, LoadError> {
    const WHAT: &str = "delay import table";
    let Some(d) = exe.directory(dir::DELAY_IMPORT) else {
        return Ok(Vec::new());
    };
    read_table(exe, budget, d.rva, delay::SIZE, WHAT, |at| {
        let field = |off: u32| exe.u32_at_rva(rva_plus(at, off, WHAT)?, WHAT);
        let name = field(delay::NAME)?;
        if name == 0 {
            return Ok(None);
        }
        if field(delay::ATTRIBUTES)? & delay::RVA_BASED == 0 {
            return Err(LoadError::Unsupported {
                what: WHAT,
                detail: "address-based delay descriptors (pre-VC7 linkers)".into(),
            });
        }
        Ok(Some(Descriptor {
            name,
            lookup: field(delay::LOOKUP)?,
            slots: field(delay::SLOTS)?,
        }))
    })
}

/// Walks descriptors of `size` bytes from `start` until `next` returns
/// `None`, reading each one's DLL name and functions.
fn read_table(
    exe: &Executable,
    budget: &mut Budget,
    start: u32,
    size: u32,
    what: &'static str,
    next: impl Fn(u32) -> Result<Option<Descriptor>, LoadError>,
) -> Result<Vec<ImportDll>, LoadError> {
    let mut dlls = Vec::new();
    loop {
        // At most the DLL cap, checked below before each push.
        let i = dlls.len() as u32;
        let in_descriptor = |e: LoadError| e.in_context(format_args!("descriptor {i}"));
        // Descriptor i - 1 was read inside the image (under 2^30 bytes) and
        // i is at most the DLL cap, so this cannot overflow.
        let at = start + i * size;
        let Some(d) = next(at).map_err(in_descriptor)? else {
            return Ok(dlls);
        };
        if i == budget.max_dlls {
            return Err(malformed(
                what,
                format!("more than {} DLLs or no terminating entry", budget.max_dlls),
            ));
        }
        // The system loader stops at a descriptor without a name or slots;
        // anything but the all-zero terminator like that is a corrupt table.
        if d.name == 0 {
            return Err(malformed(what, format!("descriptor {i} has no DLL name")));
        }
        let dll = read_name(exe, budget, d.name, what).map_err(in_descriptor)?;
        if d.slots == 0 {
            return Err(malformed(
                what,
                format!("descriptor {i} ({dll}) has no address slots"),
            ));
        }
        let functions = read_thunks(exe, budget, &d, what)
            .map_err(|e| e.in_context(format_args!("descriptor {i} ({dll})")))?;
        dlls.push(ImportDll { dll, functions });
    }
}

/// A DLL or function name at `rva`, charged to the name budget. An empty
/// name cannot be imported, so it is a corrupt table.
fn read_name(
    exe: &Executable,
    budget: &mut Budget,
    rva: u32,
    what: &'static str,
) -> Result<String, LoadError> {
    let name = exe.c_str_at_rva(rva, MAX_NAME_LEN, what)?;
    if name.is_empty() {
        return Err(malformed(what, format!("empty name at RVA {rva:#x}")));
    }
    budget.name_bytes = budget.name_bytes.checked_sub(name.len()).ok_or_else(|| {
        malformed(
            what,
            format!("more than {MAX_NAME_BYTES} bytes of names, at RVA {rva:#x}"),
        )
    })?;
    Ok(name)
}

fn read_thunks(
    exe: &Executable,
    budget: &mut Budget,
    d: &Descriptor,
    what: &'static str,
) -> Result<Vec<Import>, LoadError> {
    let mut functions = Vec::new();
    // Stepping offsets, not multiplying an index, so nothing can overflow.
    for offset in (0..=u32::MAX).step_by(THUNK_SIZE as usize) {
        // Thunk `offset - 8` was read inside the image (under 2^30 bytes),
        // so this cannot overflow.
        let thunk = exe.u64_at_rva(d.lookup + offset, what)?;
        if thunk == 0 {
            return Ok(functions);
        }
        budget.imports = budget.imports.checked_sub(1).ok_or_else(|| {
            malformed(
                what,
                format!("more than {MAX_TOTAL_IMPORTS} imported functions"),
            )
        })?;
        functions.push(Import {
            symbol: symbol(exe, budget, thunk, what)?,
            slot_rva: slot_rva(exe, d.slots, offset, what)?,
        });
    }
    unreachable!("the import budget ends the walk long before 2^29 thunks")
}

fn symbol(
    exe: &Executable,
    budget: &mut Budget,
    thunk: u64,
    what: &'static str,
) -> Result<Symbol, LoadError> {
    if thunk & ORDINAL_FLAG != 0 {
        if thunk & ORDINAL_RESERVED != 0 {
            return Err(malformed(
                what,
                format!("ordinal thunk {thunk:#x} has reserved bits set"),
            ));
        }
        return Ok(Symbol::Ordinal((thunk & ORDINAL_MASK) as u16));
    }
    let hint_name = u32::try_from(thunk)
        .map_err(|_| malformed(what, format!("name thunk {thunk:#x} is not an RVA")))?;
    let name_rva = rva_plus(hint_name, HINT_SIZE, what)?;
    Ok(Symbol::Name(read_name(exe, budget, name_rva, what)?))
}

/// The address slot `offset` bytes into a slot table, checked to lie inside
/// one section: the host writes a function address there, so it must not
/// land in the headers, a gap between sections or past the image.
fn slot_rva(
    exe: &Executable,
    slots: u32,
    offset: u32,
    what: &'static str,
) -> Result<u32, LoadError> {
    let slot = exe.check_span(
        u64::from(slots) + u64::from(offset),
        u64::from(THUNK_SIZE),
        what,
    )?;
    let in_one_section = exe
        .section_of(slot)
        .is_some_and(|s| s.rva_range().end >= u64::from(slot) + u64::from(THUNK_SIZE));
    if !in_one_section {
        return Err(malformed(
            what,
            format!("address slot at {slot:#x} is not inside one section"),
        ));
    }
    Ok(slot)
}

/// How the imports of an executable are served.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Binding {
    /// `dll!function` names the host implements.
    pub implemented: Vec<String>,
    /// `dll!function` names that become loud stubs, grouped by DLL.
    pub stubbed: BTreeMap<String, Vec<String>>,
}

impl Binding {
    /// Number of imports that become stubs, across all DLLs.
    pub fn stub_count(&self) -> usize {
        self.stubbed.values().map(Vec::len).sum()
    }
}

/// One import address slot: the function it is for and where the host
/// writes that function's address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportSlot<'a> {
    /// The DLL as the executable spells it.
    pub dll: &'a str,
    /// The `dll!function` key, as [`stub_name`] gives it: the stub log, the
    /// census and the host table all use it.
    pub name: String,
    /// RVA of the 8-byte address slot.
    pub slot_rva: u32,
}

/// Every address slot of `dlls`, in table order. The one loop over the
/// imports: [`bind`] and the host's slot plan are both built on it.
pub fn slots<'a>(
    dlls: impl IntoIterator<Item = &'a ImportDll>,
) -> impl Iterator<Item = ImportSlot<'a>> {
    dlls.into_iter().flat_map(|d| {
        d.functions.iter().map(move |f| ImportSlot {
            dll: &d.dll,
            name: stub_name(&d.dll, &f.symbol),
            slot_rva: f.slot_rva,
        })
    })
}

/// Splits `dlls` into imports `implemented` says the host has and the rest,
/// which are loud stubs. DLL names compare without case, as Windows does.
pub fn bind<'a>(
    dlls: impl IntoIterator<Item = &'a ImportDll>,
    implemented: &dyn Fn(&str) -> bool,
) -> Binding {
    let mut binding = Binding::default();
    for slot in slots(dlls) {
        if implemented(&slot.name) {
            binding.implemented.push(slot.name);
        } else {
            binding
                .stubbed
                .entry(slot.dll.to_ascii_lowercase())
                .or_default()
                .push(slot.name);
        }
    }
    binding
}

/// `jmp qword ptr [rip+rel32]`, the import thunk linkers emit: these
/// opcode bytes, then the rel32 from the next instruction to the slot.
pub(crate) const JMP_RIP_INDIRECT: [u8; 2] = [0xff, 0x25];
/// Bytes of the thunk instruction.
pub(crate) const JMP_RIP_INDIRECT_SIZE: u32 = 6;

/// The address slot that the code at `rva` jumps through, when it is an
/// import thunk (`jmp qword ptr [rip+rel32]`) whose slot lies in the image.
/// `None` for any other code, and for an `rva` that cannot be read.
pub fn thunk_slot(exe: &Executable, rva: u32) -> Option<u32> {
    let bytes: [u8; JMP_RIP_INDIRECT_SIZE as usize] = exe.read_rva(rva, "import thunk").ok()?;
    let (opcode, rel) = bytes.split_at(JMP_RIP_INDIRECT.len());
    if opcode != JMP_RIP_INDIRECT {
        return None;
    }
    let rel = i32::from_le_bytes(rel.try_into().expect("4 bytes"));
    let slot = i64::from(rva) + i64::from(JMP_RIP_INDIRECT_SIZE) + i64::from(rel);
    u32::try_from(slot)
        .ok()
        .filter(|&slot| slot < exe.size_of_image)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe::sec;
    use crate::testpe::{self, put32, put64, TestPe};

    fn parse(f: &[u8]) -> Result<Executable<'_>, LoadError> {
        Executable::parse(f)
    }

    #[test]
    fn reads_imports_by_name_and_ordinal() {
        let file = TestPe::new().with_imports().build();
        let exe = parse(&file).unwrap();
        assert_eq!(exe.imports.len(), 2);
        assert_eq!(exe.imports[0].dll, "xmem.dll");
        let syms: Vec<_> = exe.imports[0]
            .functions
            .iter()
            .map(|f| f.symbol.clone())
            .collect();
        assert_eq!(
            syms,
            [
                Symbol::Name("XMemAlloc".into()),
                Symbol::Name("XMemFree".into())
            ]
        );
        assert_eq!(exe.imports[1].functions[0].symbol, Symbol::Ordinal(7));
        let slots: Vec<_> = exe.imports[0]
            .functions
            .iter()
            .map(|f| f.slot_rva)
            .collect();
        assert_eq!(slots, [TestPe::SLOTS_RVA, TestPe::SLOTS_RVA + THUNK_SIZE]);
    }

    #[test]
    fn reads_delay_imports() {
        let file = TestPe::new().with_imports().build();
        let exe = parse(&file).unwrap();
        assert_eq!(exe.delay_imports.len(), 1);
        assert_eq!(exe.delay_imports[0].dll, "Late.dll");
        assert_eq!(
            exe.delay_imports[0].functions[0].symbol,
            Symbol::Name("LateCall".into())
        );
    }

    #[test]
    fn no_import_directory_means_no_imports() {
        let exe_file = TestPe::new().build();
        let exe = parse(&exe_file).unwrap();
        assert!(exe.imports.is_empty() && exe.delay_imports.is_empty());
    }

    #[test]
    fn non_ascii_name_is_an_error() {
        let file = TestPe::new().with_imports().corrupt_import_name().build();
        assert!(matches!(
            parse(&file),
            Err(LoadError::Malformed {
                what: "import table",
                ..
            })
        ));
    }

    #[test]
    fn missing_lookup_table_falls_back_to_the_slots() {
        let mut f = TestPe::new().with_imports().build();
        // Descriptor 0 without a lookup table; its slots hold the name thunks.
        put32(
            &mut f,
            testpe::rdata_file(testpe::IMPORT_DESCRIPTORS) + desc::LOOKUP as usize,
            0,
        );
        let slots = testpe::data_file(TestPe::SLOTS_RVA);
        put64(&mut f, slots, testpe::rdata_rva(testpe::HINT_ALLOC) as u64);
        put64(
            &mut f,
            slots + 8,
            testpe::rdata_rva(testpe::HINT_FREE) as u64,
        );
        let exe = parse(&f).unwrap();
        assert_eq!(exe.imports[0].functions.len(), 2);
        assert_eq!(
            exe.imports[0].functions[1].symbol,
            Symbol::Name("XMemFree".into())
        );
    }

    #[test]
    fn address_based_delay_descriptor_is_unsupported() {
        let mut f = TestPe::new().with_imports().build();
        put32(
            &mut f,
            testpe::rdata_file(testpe::DELAY_DESCRIPTORS) + delay::ATTRIBUTES as usize,
            0,
        );
        assert!(matches!(
            parse(&f),
            Err(LoadError::Unsupported {
                what: "delay import table",
                ..
            })
        ));
    }

    #[test]
    fn ordinal_with_reserved_bits_is_refused() {
        let mut f = TestPe::new().with_imports().build();
        put64(
            &mut f,
            testpe::rdata_file(testpe::LOOKUP_ORDINALS),
            ORDINAL_FLAG | 1 << 20 | 7,
        );
        let e = parse(&f).unwrap_err();
        assert!(e.to_string().contains("reserved bits"), "{e}");
    }

    #[test]
    fn slots_outside_the_image_are_refused() {
        for slots in [u32::MAX - 4, TestPe::SIZE_OF_IMAGE - 4] {
            let mut f = TestPe::new().with_imports().build();
            put32(
                &mut f,
                testpe::rdata_file(testpe::IMPORT_DESCRIPTORS) + desc::SLOTS as usize,
                slots,
            );
            let e = parse(&f).unwrap_err();
            assert!(
                e.to_string().contains("outside the image"),
                "{slots:#x}: {e}"
            );
        }
    }

    #[test]
    fn descriptor_table_running_off_its_section_is_refused() {
        // The import directory starts 2 bytes before the end of .rdata, so
        // its first field straddles the section's end.
        let mut f = TestPe::new().with_imports().build();
        testpe::set_directory(
            &mut f,
            dir::IMPORT,
            TestPe::RDATA_RVA + testpe::RDATA_SIZE - 2,
            desc::SIZE,
        );
        let e = parse(&f).unwrap_err();
        assert!(e.to_string().contains("past the end of its section"), "{e}");
    }

    #[test]
    fn total_imports_are_capped() {
        // The file has 4 imports; with room for only 1 the walk must stop.
        let file = TestPe::new().with_imports().build();
        let exe = parse(&file).unwrap();
        let mut budget = Budget {
            imports: 1,
            ..Budget::default()
        };
        let e = read_imports(&exe, &mut budget).unwrap_err();
        assert!(e.to_string().contains("imported functions"), "{e}");
        // The default budget covers the file, delay imports included.
        let mut budget = Budget::default();
        read_imports(&exe, &mut budget).unwrap();
        read_delay_imports(&exe, &mut budget).unwrap();
        assert_eq!(budget.imports, MAX_TOTAL_IMPORTS - 4);
    }

    #[test]
    fn bind_splits_implemented_from_stubs() {
        let file = TestPe::new().with_imports().build();
        let exe = parse(&file).unwrap();
        let b = bind(exe.imports.iter().chain(&exe.delay_imports), &|n| {
            n == "xmem.dll!XMemAlloc"
        });
        assert_eq!(b.implemented, ["xmem.dll!XMemAlloc"]);
        assert_eq!(b.stub_count(), 3);
        assert_eq!(b.stubbed["xmem.dll"], ["xmem.dll!XMemFree"]);
        assert_eq!(b.stubbed["ordinals.dll"], ["ordinals.dll!#7"]);
        assert_eq!(b.stubbed["late.dll"], ["late.dll!LateCall"]);
    }

    #[test]
    fn slots_list_every_function_with_its_key_and_slot() {
        let file = TestPe::new().with_imports().build();
        let exe = parse(&file).unwrap();
        let got: Vec<_> = slots(exe.imports.iter().chain(&exe.delay_imports))
            .map(|s| (s.dll, s.name, s.slot_rva))
            .collect();
        let want = [
            ("xmem.dll", "xmem.dll!XMemAlloc", TestPe::SLOTS_RVA),
            (
                "xmem.dll",
                "xmem.dll!XMemFree",
                TestPe::SLOTS_RVA + THUNK_SIZE,
            ),
            ("Ordinals.dll", "ordinals.dll!#7", TestPe::ORDINAL_SLOT_RVA),
            ("Late.dll", "late.dll!LateCall", TestPe::DELAY_SLOT_RVA),
        ];
        let want: Vec<_> = want
            .into_iter()
            .map(|(d, n, r)| (d, n.to_string(), r))
            .collect();
        assert_eq!(got, want);
    }

    /// File offset of field `off` of import descriptor `index`.
    fn descriptor(index: u32, off: u32) -> usize {
        testpe::rdata_file(testpe::IMPORT_DESCRIPTORS + index * desc::SIZE + off)
    }

    fn import_err(patch: impl FnOnce(&mut Vec<u8>)) -> String {
        let mut f = TestPe::new().with_imports().build();
        patch(&mut f);
        parse(&f).unwrap_err().to_string()
    }

    #[test]
    fn descriptor_without_a_name_is_refused() {
        let e = import_err(|f| put32(f, descriptor(1, desc::NAME), 0));
        assert!(e.contains("descriptor 1 has no DLL name"), "{e}");
    }

    #[test]
    fn descriptor_without_slots_is_refused() {
        // Without slots, then without slots or a lookup table: only an
        // all-zero descriptor ends the table.
        let e = import_err(|f| put32(f, descriptor(1, desc::SLOTS), 0));
        assert!(
            e.contains("descriptor 1 (Ordinals.dll) has no address slots"),
            "{e}"
        );
        let e = import_err(|f| {
            put32(f, descriptor(1, desc::SLOTS), 0);
            put32(f, descriptor(1, desc::LOOKUP), 0);
        });
        assert!(
            e.contains("descriptor 1 (Ordinals.dll) has no address slots"),
            "{e}"
        );
    }

    #[test]
    fn slots_must_lie_inside_one_section() {
        // In the headers, and straddling the end of .data into a gap.
        for slots in [0x100, TestPe::DATA_RVA + 0x1fc] {
            let e = import_err(|f| put32(f, descriptor(1, desc::SLOTS), slots));
            assert!(e.contains("not inside one section"), "{slots:#x}: {e}");
        }
    }

    #[test]
    fn single_slot_outside_the_image_is_refused() {
        for slots in [u32::MAX - 4, TestPe::SIZE_OF_IMAGE - 4] {
            let e = import_err(|f| put32(f, descriptor(1, desc::SLOTS), slots));
            assert!(e.contains("outside the image"), "{slots:#x}: {e}");
        }
    }

    #[test]
    fn slot_ending_at_the_image_end_is_accepted() {
        let mut f = TestPe::new().with_imports().build();
        // .reloc's memory reaches the image's end, so the slot is in a section.
        put32(
            &mut f,
            testpe::section_header(testpe::RELOC_SECTION) + sec::VIRTUAL_SIZE,
            0x1000,
        );
        let last = TestPe::SIZE_OF_IMAGE - THUNK_SIZE;
        put32(&mut f, descriptor(1, desc::SLOTS), last);
        let exe = parse(&f).unwrap();
        assert_eq!(exe.imports[1].functions[0].slot_rva, last);
    }

    #[test]
    fn hint_rva_overflow_is_refused() {
        let e = import_err(|f| {
            put64(
                f,
                testpe::rdata_file(testpe::LOOKUP_XMEM),
                u64::from(u32::MAX - 1),
            )
        });
        assert!(e.contains("overflows"), "{e}");
    }

    #[test]
    fn delay_descriptor_field_overflow_is_refused() {
        let mut f = TestPe::new().with_imports().build();
        testpe::set_directory(&mut f, dir::DELAY_IMPORT, u32::MAX - 1, delay::SIZE);
        let e = parse(&f).unwrap_err().to_string();
        assert!(e.contains("overflows"), "{e}");
    }

    #[test]
    fn name_thunk_above_u32_is_refused() {
        let e = import_err(|f| {
            put64(
                f,
                testpe::rdata_file(testpe::LOOKUP_XMEM),
                1 << 32 | u64::from(testpe::rdata_rva(testpe::HINT_ALLOC)),
            )
        });
        assert!(e.contains("not an RVA"), "{e}");
    }

    #[test]
    fn ordinal_reserved_bits_are_checked_across_bits_16_to_62() {
        for bit in [16, 40, 62] {
            let e = import_err(|f| {
                put64(
                    f,
                    testpe::rdata_file(testpe::LOOKUP_ORDINALS),
                    ORDINAL_FLAG | 1 << bit | 7,
                )
            });
            assert!(e.contains("reserved bits"), "bit {bit}: {e}");
        }
    }

    #[test]
    fn ordinal_uses_all_16_bits() {
        const WIDE_ORDINAL: u16 = 0xfffe;
        let mut f = TestPe::new().with_imports().build();
        put64(
            &mut f,
            testpe::rdata_file(testpe::LOOKUP_ORDINALS),
            ORDINAL_FLAG | u64::from(WIDE_ORDINAL),
        );
        let exe = parse(&f).unwrap();
        assert_eq!(
            exe.imports[1].functions[0].symbol,
            Symbol::Ordinal(WIDE_ORDINAL)
        );
    }

    #[test]
    fn thunk_errors_name_the_descriptor_and_dll() {
        let e = import_err(|f| {
            put64(
                f,
                testpe::rdata_file(testpe::LOOKUP_ORDINALS),
                ORDINAL_FLAG | 1 << 20 | 7,
            )
        });
        assert!(e.contains("descriptor 1 (Ordinals.dll): "), "{e}");
    }

    #[test]
    fn dll_count_is_capped() {
        let file = TestPe::new().with_imports().build();
        let exe = parse(&file).unwrap();
        let mut budget = Budget {
            max_dlls: 2,
            ..Budget::default()
        };
        assert_eq!(read_imports(&exe, &mut budget).unwrap().len(), 2);
        let mut budget = Budget {
            max_dlls: 1,
            ..Budget::default()
        };
        let e = read_imports(&exe, &mut budget).unwrap_err();
        assert!(e.to_string().contains("more than 1 DLLs"), "{e}");
    }

    #[test]
    fn name_bytes_are_capped() {
        // Every name of the import table, then one byte less.
        let names = ["xmem.dll", "XMemAlloc", "XMemFree", "Ordinals.dll"];
        let total: usize = names.iter().map(|n| n.len()).sum();
        let file = TestPe::new().with_imports().build();
        let exe = parse(&file).unwrap();
        let mut budget = Budget {
            name_bytes: total,
            ..Budget::default()
        };
        read_imports(&exe, &mut budget).unwrap();
        assert_eq!(budget.name_bytes, 0);
        let mut budget = Budget {
            name_bytes: total - 1,
            ..Budget::default()
        };
        let e = read_imports(&exe, &mut budget).unwrap_err();
        assert!(e.to_string().contains("bytes of names"), "{e}");
    }

    /// The import test file with .rdata's memory twice its file data, so
    /// RVAs from `RDATA_SIZE` on are zero fill.
    fn rdata_with_zero_fill() -> Vec<u8> {
        let mut f = TestPe::new().with_imports().build();
        put32(
            &mut f,
            testpe::section_header(testpe::RDATA_SECTION) + sec::VIRTUAL_SIZE,
            2 * testpe::RDATA_SIZE,
        );
        f
    }

    #[test]
    fn name_ending_in_zero_fill_is_read() {
        const NAME: &str = "Zero.dll";
        let mut f = rdata_with_zero_fill();
        // No terminator in the file: the zero fill after it ends the name.
        let at = testpe::RDATA_SIZE - NAME.len() as u32;
        f[testpe::rdata_file(at)..][..NAME.len()].copy_from_slice(NAME.as_bytes());
        put32(&mut f, descriptor(1, desc::NAME), testpe::rdata_rva(at));
        assert_eq!(parse(&f).unwrap().imports[1].dll, NAME);
    }

    #[test]
    fn empty_names_are_refused() {
        let in_zero_fill = testpe::rdata_rva(testpe::RDATA_SIZE + 0x100);
        let mut f = rdata_with_zero_fill();
        put32(&mut f, descriptor(1, desc::NAME), in_zero_fill);
        let e = parse(&f).unwrap_err().to_string();
        assert!(
            e.contains("descriptor 1: ") && e.contains("empty name"),
            "{e}"
        );

        let mut f = rdata_with_zero_fill();
        put64(
            &mut f,
            testpe::rdata_file(testpe::LOOKUP_XMEM),
            u64::from(in_zero_fill),
        );
        let e = parse(&f).unwrap_err().to_string();
        assert!(e.contains("empty name"), "{e}");
    }

    #[test]
    fn descriptor_with_only_a_lookup_table_or_only_slots_is_refused() {
        for kept in [desc::LOOKUP, desc::SLOTS] {
            let e = import_err(|f| {
                for off in [desc::LOOKUP, desc::NAME, desc::SLOTS] {
                    if off != kept {
                        put32(f, descriptor(1, off), 0);
                    }
                }
            });
            assert!(e.contains("descriptor 1 has no DLL name"), "{kept}: {e}");
        }
    }

    #[test]
    fn unsupported_descriptor_names_the_descriptor() {
        let mut f = TestPe::new().with_imports().build();
        put32(
            &mut f,
            testpe::rdata_file(testpe::DELAY_DESCRIPTORS) + delay::ATTRIBUTES as usize,
            0,
        );
        let e = parse(&f).unwrap_err().to_string();
        assert!(e.contains("descriptor 0: "), "{e}");
    }

    /// The import test file grown by `len` bytes; the RVA and file offset
    /// of the new bytes.
    fn imports_with_room(len: u32) -> (Vec<u8>, u32, usize) {
        let mut f = TestPe::new().with_imports().build();
        let (rva, at) = testpe::grow_last_section(&mut f, len);
        (f, rva, at)
    }

    #[test]
    fn default_dll_cap_is_max_dlls() {
        let count = MAX_DLLS + 1;
        let (mut f, rva, at) = imports_with_room(count * desc::SIZE);
        let d0 = descriptor(0, 0);
        let first = f[d0..d0 + desc::SIZE as usize].to_vec();
        for chunk in f[at..].chunks_exact_mut(desc::SIZE as usize) {
            chunk.copy_from_slice(&first);
        }
        testpe::set_directory(&mut f, dir::IMPORT, rva, count * desc::SIZE);
        let e = parse(&f).unwrap_err().to_string();
        assert!(e.contains(&format!("more than {MAX_DLLS} DLLs")), "{e}");
    }

    #[test]
    fn default_name_byte_cap_is_max_name_bytes() {
        // Descriptor 0 imports the longest readable name, enough times to
        // pass the cap; its lookup table and slots are one table, followed
        // by the hint/name entry, in the grown last section.
        let len = MAX_NAME_LEN - 1;
        let count = (MAX_NAME_BYTES / len + 1) as u32;
        let table = (count + 1) * THUNK_SIZE;
        let (mut f, rva, at) = imports_with_room(table + HINT_SIZE + len as u32 + 1);
        let hint_name = rva + table;
        for i in 0..count as usize {
            put64(&mut f, at + i * THUNK_SIZE as usize, u64::from(hint_name));
        }
        let name = at + (table + HINT_SIZE) as usize;
        f[name..name + len].fill(b'A');
        put32(&mut f, descriptor(0, desc::LOOKUP), rva);
        put32(&mut f, descriptor(0, desc::SLOTS), rva);
        let e = parse(&f).unwrap_err().to_string();
        assert!(e.contains("bytes of names"), "{e}");
    }

    #[test]
    fn names_are_read_up_to_max_name_len() {
        // A name one byte under the limit is read; one at it is not.
        for (len, fits) in [(MAX_NAME_LEN - 1, true), (MAX_NAME_LEN, false)] {
            let (mut f, rva, at) = imports_with_room(len as u32 + 1);
            f[at..at + len].fill(b'A');
            put32(&mut f, descriptor(1, desc::NAME), rva);
            assert_eq!(parse(&f).is_ok(), fits, "{len}");
        }
    }

    #[test]
    fn thunk_slot_finds_the_slot_a_jump_goes_through() {
        let file = TestPe::new().with_imports().with_pdata().build();
        let exe = parse(&file).unwrap();
        assert_eq!(
            thunk_slot(&exe, TestPe::HANDLER_THUNK_RVA),
            Some(TestPe::SLOTS_RVA)
        );
        // `ret`, and an RVA in no section.
        assert_eq!(thunk_slot(&exe, TestPe::TEXT_RVA), None);
        assert_eq!(thunk_slot(&exe, TestPe::SIZE_OF_IMAGE), None);
    }

    #[test]
    fn thunk_slot_outside_the_image_is_none() {
        let rel_at = |rva: u32| testpe::text_file(rva) + JMP_RIP_INDIRECT.len();
        let next = TestPe::HANDLER_THUNK_RVA + JMP_RIP_INDIRECT_SIZE;
        for target in [-1i64, i64::from(TestPe::SIZE_OF_IMAGE)] {
            let mut file = TestPe::new().with_pdata().build();
            let rel = (target - i64::from(next)) as i32;
            put32(&mut file, rel_at(TestPe::HANDLER_THUNK_RVA), rel as u32);
            let exe = parse(&file).unwrap();
            assert_eq!(
                thunk_slot(&exe, TestPe::HANDLER_THUNK_RVA),
                None,
                "{target}"
            );
        }
        // The last slot inside the image.
        let mut file = TestPe::new().with_pdata().build();
        let last = TestPe::SIZE_OF_IMAGE - 1;
        put32(
            &mut file,
            rel_at(TestPe::HANDLER_THUNK_RVA),
            last.wrapping_sub(next),
        );
        let exe = parse(&file).unwrap();
        assert_eq!(thunk_slot(&exe, TestPe::HANDLER_THUNK_RVA), Some(last));
    }
}
