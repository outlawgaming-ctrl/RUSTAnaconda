//! The import and delay-import tables, and binding imports to host
//! functions or loud stubs.

use crate::pe::{dir, Executable};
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
/// Most DLLs in one table, and most functions across both tables. Real
/// titles import a few thousand functions from under a hundred DLLs; the
/// caps keep a small hostile file from producing millions of entries.
const MAX_DLLS: u32 = 4096;
pub(crate) const MAX_TOTAL_IMPORTS: usize = 65536;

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

/// Imports still allowed across both tables of one executable.
pub(crate) struct Budget(usize);

impl Default for Budget {
    fn default() -> Self {
        Budget(MAX_TOTAL_IMPORTS)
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
        let field = |off: u32| exe.u32_at_rva(entry_field(at, off, WHAT)?, WHAT);
        let (lookup, name, slots) = (
            field(desc::LOOKUP)?,
            field(desc::NAME)?,
            field(desc::SLOTS)?,
        );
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
        let field = |off: u32| exe.u32_at_rva(entry_field(at, off, WHAT)?, WHAT);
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
    for i in 0..MAX_DLLS {
        let at = entry_field(start, i * size, what)?;
        let Some(d) = next(at)? else {
            return Ok(dlls);
        };
        dlls.push(ImportDll {
            dll: exe.c_str_at_rva(d.name, MAX_NAME_LEN, what)?,
            functions: read_thunks(exe, budget, &d, what)?,
        });
    }
    Err(LoadError::Malformed {
        what,
        detail: format!("more than {MAX_DLLS} DLLs or no terminating entry"),
    })
}

fn read_thunks(
    exe: &Executable,
    budget: &mut Budget,
    d: &Descriptor,
    what: &'static str,
) -> Result<Vec<Import>, LoadError> {
    let mut functions = Vec::new();
    for i in 0.. {
        let offset = entry_offset(i, what)?;
        let thunk = exe.u64_at_rva(entry_field(d.lookup, offset, what)?, what)?;
        if thunk == 0 {
            return Ok(functions);
        }
        budget.0 = budget
            .0
            .checked_sub(1)
            .ok_or_else(|| LoadError::Malformed {
                what,
                detail: format!("more than {MAX_TOTAL_IMPORTS} imported functions"),
            })?;
        functions.push(Import {
            symbol: symbol(exe, thunk, what)?,
            slot_rva: slot_rva(exe, d.slots, offset, what)?,
        });
    }
    unreachable!("the loop returns or errors before i overflows")
}

fn symbol(exe: &Executable, thunk: u64, what: &'static str) -> Result<Symbol, LoadError> {
    if thunk & ORDINAL_FLAG != 0 {
        if thunk & ORDINAL_RESERVED != 0 {
            return Err(LoadError::Malformed {
                what,
                detail: format!("ordinal thunk {thunk:#x} has reserved bits set"),
            });
        }
        return Ok(Symbol::Ordinal((thunk & ORDINAL_MASK) as u16));
    }
    let hint_name = u32::try_from(thunk).map_err(|_| LoadError::Malformed {
        what,
        detail: format!("name thunk {thunk:#x} is not an RVA"),
    })?;
    let name_rva = entry_field(hint_name, HINT_SIZE, what)?;
    Ok(Symbol::Name(exe.c_str_at_rva(
        name_rva,
        MAX_NAME_LEN,
        what,
    )?))
}

/// The address slot `offset` bytes into a slot table, checked to lie inside
/// the image: the host writes a function address there.
fn slot_rva(
    exe: &Executable,
    slots: u32,
    offset: u32,
    what: &'static str,
) -> Result<u32, LoadError> {
    slots
        .checked_add(offset)
        .filter(|s| {
            s.checked_add(THUNK_SIZE)
                .is_some_and(|end| end <= exe.size_of_image)
        })
        .ok_or_else(|| LoadError::Malformed {
            what,
            detail: format!("address slot at {slots:#x} + {offset:#x} is outside the image"),
        })
}

/// Byte offset of thunk `i`, with overflow as an error.
fn entry_offset(i: u32, what: &'static str) -> Result<u32, LoadError> {
    i.checked_mul(THUNK_SIZE)
        .ok_or_else(|| LoadError::Malformed {
            what,
            detail: "thunk table without end".into(),
        })
}

/// `base + offset` as an RVA, with overflow as an error.
fn entry_field(base: u32, offset: u32, what: &'static str) -> Result<u32, LoadError> {
    base.checked_add(offset)
        .ok_or_else(|| LoadError::Malformed {
            what,
            detail: format!("RVA {base:#x} + {offset:#x} overflows"),
        })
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

/// Splits `dlls` into imports `implemented` says the host has and the rest,
/// which are loud stubs. DLL names compare without case, as Windows does.
pub fn bind<'a>(
    dlls: impl IntoIterator<Item = &'a ImportDll>,
    implemented: &dyn Fn(&str) -> bool,
) -> Binding {
    let mut binding = Binding::default();
    for d in dlls {
        for f in &d.functions {
            let name = stub_name(&d.dll, &f.symbol);
            if implemented(&name) {
                binding.implemented.push(name);
            } else {
                binding
                    .stubbed
                    .entry(d.dll.to_ascii_lowercase())
                    .or_default()
                    .push(name);
            }
        }
    }
    binding
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let mut budget = Budget(1);
        let e = read_imports(&exe, &mut budget).unwrap_err();
        assert!(e.to_string().contains("imported functions"), "{e}");
        // The default budget covers the file, delay imports included.
        let mut budget = Budget::default();
        read_imports(&exe, &mut budget).unwrap();
        read_delay_imports(&exe, &mut budget).unwrap();
        assert_eq!(budget.0, MAX_TOTAL_IMPORTS - 4);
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
}
