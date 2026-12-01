//! The import and delay-import tables, and binding imports to host
//! functions or loud stubs.

use crate::pe::{dir, Executable};
use crate::LoadError;
use std::collections::BTreeMap;
use std::fmt;

const IMPORT_DESCRIPTOR_SIZE: usize = 20;
const DELAY_DESCRIPTOR_SIZE: usize = 32;
const THUNK_SIZE: usize = 8;
/// Bit 63 of a 64-bit thunk: import by ordinal, not by name.
const ORDINAL_FLAG: u64 = 1 << 63;
const ORDINAL_MASK: u64 = 0xffff;
/// Longest DLL or function name read. Mangled C++ names run long.
const MAX_NAME_LEN: usize = 4096;
/// More descriptors or thunks than this is a corrupt table, not a program.
const MAX_DLLS: usize = 4096;
const MAX_THUNKS_PER_DLL: usize = 65536;
/// Delay-load attribute: the descriptor holds RVAs, not addresses.
const DELAY_RVA_BASED: u32 = 1;

/// How a function is imported.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Symbol {
    Name(String),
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
    pub symbol: Symbol,
    /// RVA of the address slot the loader fills for this function.
    pub slot_rva: u32,
}

/// The functions imported from one DLL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportDll {
    pub dll: String,
    pub functions: Vec<Import>,
}

/// The stub name of an import, as `anaconda-stub` logs it: `dll!function`.
pub fn stub_name(dll: &str, symbol: &Symbol) -> String {
    format!("{}!{symbol}", dll.to_ascii_lowercase())
}

pub(crate) fn read_imports(exe: &Executable) -> Result<Vec<ImportDll>, LoadError> {
    const WHAT: &str = "import table";
    let Some(d) = exe.directory(dir::IMPORT) else {
        return Ok(Vec::new());
    };
    let b = exe.bytes();
    let start = exe.at_rva(d.rva, WHAT)?;
    let mut dlls = Vec::new();
    for i in 0..MAX_DLLS {
        let at = start + i * IMPORT_DESCRIPTOR_SIZE;
        let lookup = b.u32(at, WHAT)?;
        let name_rva = b.u32(at + 12, WHAT)?;
        let slots = b.u32(at + 16, WHAT)?;
        if lookup == 0 && name_rva == 0 && slots == 0 {
            return Ok(dlls);
        }
        let dll = b.c_str(exe.at_rva(name_rva, WHAT)?, MAX_NAME_LEN, WHAT)?;
        // Some linkers leave the lookup table out; the slots then hold it.
        let names = if lookup != 0 { lookup } else { slots };
        dlls.push(ImportDll {
            functions: read_thunks(exe, names, slots, WHAT)?,
            dll,
        });
    }
    Err(LoadError::Malformed {
        what: WHAT,
        detail: format!("more than {MAX_DLLS} DLLs or no terminating entry"),
    })
}

pub(crate) fn read_delay_imports(exe: &Executable) -> Result<Vec<ImportDll>, LoadError> {
    const WHAT: &str = "delay import table";
    let Some(d) = exe.directory(dir::DELAY_IMPORT) else {
        return Ok(Vec::new());
    };
    let b = exe.bytes();
    let start = exe.at_rva(d.rva, WHAT)?;
    let mut dlls = Vec::new();
    for i in 0..MAX_DLLS {
        let at = start + i * DELAY_DESCRIPTOR_SIZE;
        let attributes = b.u32(at, WHAT)?;
        let name_rva = b.u32(at + 4, WHAT)?;
        let slots = b.u32(at + 12, WHAT)?;
        let names = b.u32(at + 16, WHAT)?;
        if name_rva == 0 {
            return Ok(dlls);
        }
        if attributes & DELAY_RVA_BASED == 0 {
            return Err(LoadError::Unsupported {
                what: WHAT,
                detail: "address-based delay descriptors (pre-VC7 linkers)".into(),
            });
        }
        let dll = b.c_str(exe.at_rva(name_rva, WHAT)?, MAX_NAME_LEN, WHAT)?;
        dlls.push(ImportDll {
            functions: read_thunks(exe, names, slots, WHAT)?,
            dll,
        });
    }
    Err(LoadError::Malformed {
        what: WHAT,
        detail: format!("more than {MAX_DLLS} DLLs or no terminating entry"),
    })
}

fn read_thunks(
    exe: &Executable,
    names_rva: u32,
    slots_rva: u32,
    what: &'static str,
) -> Result<Vec<Import>, LoadError> {
    let b = exe.bytes();
    let start = exe.at_rva(names_rva, what)?;
    let mut functions = Vec::new();
    for i in 0..MAX_THUNKS_PER_DLL {
        let thunk = b.u64(start + i * THUNK_SIZE, what)?;
        if thunk == 0 {
            return Ok(functions);
        }
        let symbol = if thunk & ORDINAL_FLAG != 0 {
            Symbol::Ordinal((thunk & ORDINAL_MASK) as u16)
        } else {
            let hint_name = u32::try_from(thunk).map_err(|_| LoadError::Malformed {
                what,
                detail: format!("name thunk {thunk:#x} is not an RVA"),
            })?;
            // Two bytes of hint, then the name.
            Symbol::Name(b.c_str(exe.at_rva(hint_name, what)? + 2, MAX_NAME_LEN, what)?)
        };
        functions.push(Import {
            symbol,
            slot_rva: slots_rva + (i * THUNK_SIZE) as u32,
        });
    }
    Err(LoadError::Malformed {
        what,
        detail: format!("more than {MAX_THUNKS_PER_DLL} functions from one DLL"),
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
    use crate::testpe::TestPe;

    #[test]
    fn reads_imports_by_name_and_ordinal() {
        let file = TestPe::new().with_imports().build();
        let exe = Executable::parse(&file).unwrap();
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
        // Slots are consecutive 8-byte entries of the address table.
        let slots: Vec<_> = exe.imports[0]
            .functions
            .iter()
            .map(|f| f.slot_rva)
            .collect();
        assert_eq!(slots[1], slots[0] + 8);
    }

    #[test]
    fn reads_delay_imports() {
        let file = TestPe::new().with_imports().build();
        let exe = Executable::parse(&file).unwrap();
        assert_eq!(exe.delay_imports.len(), 1);
        assert_eq!(exe.delay_imports[0].dll, "Late.dll");
        assert_eq!(
            exe.delay_imports[0].functions[0].symbol,
            Symbol::Name("LateCall".into())
        );
    }

    #[test]
    fn no_import_directory_means_no_imports() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        assert!(exe.imports.is_empty() && exe.delay_imports.is_empty());
    }

    #[test]
    fn non_ascii_name_is_an_error() {
        let file = TestPe::new().with_imports().corrupt_import_name().build();
        let e = Executable::parse(&file).unwrap_err();
        assert!(
            matches!(
                e,
                LoadError::Malformed {
                    what: "import table",
                    ..
                }
            ),
            "{e}"
        );
    }

    #[test]
    fn bind_splits_implemented_from_stubs() {
        let file = TestPe::new().with_imports().build();
        let exe = Executable::parse(&file).unwrap();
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
