//! The load configuration directory (IMAGE_LOAD_CONFIG_DIRECTORY64): the
//! security cookie, the control-flow guard (CFG) pointers, tables and
//! flags, and the dynamic value relocation table (DVRT).
//!
//! The structure has grown over the years; its own `Size` field says which
//! fields a file has. A field that ends past `Size` is absent. The host
//! leaves CFG pointers at their compiled defaults and the cookie to the
//! CRT, so this module checks they point into the image and counts the
//! rest for the census.

use crate::pe::{malformed as malformed_in, Executable};
use crate::reloc;
use crate::LoadError;
use std::collections::BTreeMap;

const WHAT: &str = "load config";
const DVRT_WHAT: &str = "dynamic value relocation table";

/// Field offsets of IMAGE_LOAD_CONFIG_DIRECTORY64.
pub(crate) mod field {
    pub const SIZE: u32 = 0x00;
    pub const SECURITY_COOKIE: u32 = 0x58;
    pub const GUARD_CF_CHECK_FUNCTION: u32 = 0x70;
    pub const GUARD_CF_DISPATCH_FUNCTION: u32 = 0x78;
    pub const GUARD_CF_FUNCTION_TABLE: u32 = 0x80;
    pub const GUARD_CF_FUNCTION_COUNT: u32 = 0x88;
    pub const GUARD_FLAGS: u32 = 0x90;
    pub const GUARD_IAT_TABLE: u32 = 0xa0;
    pub const GUARD_IAT_COUNT: u32 = 0xa8;
    pub const GUARD_LONG_JUMP_TABLE: u32 = 0xb0;
    pub const GUARD_LONG_JUMP_COUNT: u32 = 0xb8;
    /// The DVRT's address, used when the section and offset below are 0.
    pub const DVRT: u32 = 0xc0;
    pub const DVRT_OFFSET: u32 = 0xe0;
    /// 1-based section index; 0 means none.
    pub const DVRT_SECTION: u32 = 0xe4;
    pub const GUARD_EH_CONTINUATION_TABLE: u32 = 0x108;
    pub const GUARD_EH_CONTINUATION_COUNT: u32 = 0x110;
}

/// The size of the newest layout this module knows. A larger `Size` is a
/// newer layout whose extra fields are not read.
pub const NEWEST_KNOWN_SIZE: u32 = 0x140;

/// GuardFlags bits.
pub mod guard_flag {
    /// IMAGE_GUARD_CF_INSTRUMENTED: the code makes CFG checks.
    pub const CF_INSTRUMENTED: u32 = 0x0000_0100;
    /// IMAGE_GUARD_RETPOLINE_PRESENT: the image has retpoline sites.
    pub const RETPOLINE_PRESENT: u32 = 0x0010_0000;
    /// IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK: extra bytes per guard
    /// table entry, after its 4-byte RVA.
    pub(crate) const TABLE_ENTRY_EXTRA_MASK: u32 = 0xf000_0000;
    pub(crate) const TABLE_ENTRY_EXTRA_SHIFT: u32 = 28;
}

/// DVRT symbols (IMAGE_DYNAMIC_RELOCATION_*): what a record's fix-ups are.
pub mod dvrt_symbol {
    /// Return-flow guard prologue sites.
    pub const GUARD_RF_PROLOGUE: u64 = 1;
    /// Return-flow guard epilogue sites.
    pub const GUARD_RF_EPILOGUE: u64 = 2;
    /// `call/jmp [rip+X]` through an import slot.
    pub const IMPORT_CONTROL_TRANSFER: u64 = 3;
    /// Indirect calls and jumps through a register.
    pub const INDIR_CONTROL_TRANSFER: u64 = 4;
    /// Switchable branches.
    pub const SWITCHABLE_BRANCH: u64 = 5;
}

/// The name of a DVRT symbol, if this module knows it.
pub fn dvrt_symbol_name(symbol: u64) -> Option<&'static str> {
    Some(match symbol {
        dvrt_symbol::GUARD_RF_PROLOGUE => "GUARD_RF_PROLOGUE",
        dvrt_symbol::GUARD_RF_EPILOGUE => "GUARD_RF_EPILOGUE",
        dvrt_symbol::IMPORT_CONTROL_TRANSFER => "IMPORT_CONTROL_TRANSFER",
        dvrt_symbol::INDIR_CONTROL_TRANSFER => "INDIR_CONTROL_TRANSFER",
        dvrt_symbol::SWITCHABLE_BRANCH => "SWITCHABLE_BRANCH",
        _ => return None,
    })
}

/// Bytes of the `Size` field, the least a load config can hold.
const SIZE_FIELD_SIZE: u32 = 4;
/// Bytes of a pointer field's target (the cookie, a CFG function pointer).
const POINTER_SIZE: u64 = 8;
/// Bytes of a guard table entry before its extra bytes.
const GUARD_ENTRY_RVA_SIZE: u64 = 4;
/// The only DVRT version whose records this module reads.
pub(crate) const DVRT_VERSION: u32 = 1;
/// Bytes of the DVRT header: version, then size of the records.
pub(crate) const DVRT_HEADER_SIZE: u32 = 8;
/// Offset in the DVRT header of the size of the records, after the version.
pub(crate) const DVRT_SIZE_FIELD: u32 = 4;
/// Bytes of a version 1 record header: a u64 symbol, then the size of its
/// fix-up blocks.
const DVRT_RECORD_HEADER_SIZE: usize = 12;
/// Bytes of a record's symbol, which starts the record header.
const DVRT_SYMBOL_SIZE: usize = 8;
const DVRT_RECORD_SIZE_FIELD: usize = DVRT_SYMBOL_SIZE;
/// Bytes of an IMPORT_CONTROL_TRANSFER fix-up.
const IMPORT_FIXUP_SIZE: usize = 4;
/// Bytes of an INDIR_CONTROL_TRANSFER or SWITCHABLE_BRANCH fix-up.
const SHORT_FIXUP_SIZE: usize = 2;

/// Most entries in one guard table, and most bytes of DVRT records. Passed
/// in, so tests can lower them. Real titles list well under a million
/// guard entries and a few MiB of DVRT; the caps stop a hostile count from
/// claiming most of the image.
pub(crate) struct Caps {
    /// Most entries in one guard table.
    pub guard_entries: u64,
    /// Most bytes of DVRT records.
    pub dvrt_bytes: u32,
}

impl Default for Caps {
    fn default() -> Self {
        Caps {
            guard_entries: 1 << 24,
            dvrt_bytes: 64 << 20,
        }
    }
}

/// The load configuration, with addresses turned into RVAs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadConfig {
    /// The structure's own `Size` field: which fields it has.
    pub size: u32,
    /// The data directory's size, which may differ from `size`.
    pub directory_size: u32,
    /// RVA of the security cookie, if set.
    pub security_cookie: Option<u32>,
    /// The CFG fields.
    pub guard: Guard,
    /// The DVRT, if any.
    pub dvrt: Option<Dvrt>,
}

/// The control-flow guard fields. Counts are 0 when the field is absent.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Guard {
    /// [`guard_flag`] bits.
    pub flags: u32,
    /// RVA of the pointer the code calls to check an indirect call target.
    pub check_function_pointer: Option<u32>,
    /// RVA of the pointer the code calls to check and dispatch one.
    pub dispatch_function_pointer: Option<u32>,
    /// Entries of the valid call target table.
    pub functions: u64,
    /// Entries of the address-taken import slot table.
    pub address_taken_iat_entries: u64,
    /// Entries of the long jump target table.
    pub long_jump_targets: u64,
    /// Entries of the EH continuation target table.
    pub eh_continuations: u64,
}

impl Guard {
    /// Whether the code was compiled with CFG checks.
    pub fn instrumented(&self) -> bool {
        self.flags & guard_flag::CF_INSTRUMENTED != 0
    }

    /// Bytes of each guard table entry.
    fn entry_size(&self) -> u64 {
        let extra = (self.flags & guard_flag::TABLE_ENTRY_EXTRA_MASK)
            >> guard_flag::TABLE_ENTRY_EXTRA_SHIFT;
        GUARD_ENTRY_RVA_SIZE + u64::from(extra)
    }
}

/// The DVRT's records, counted by symbol.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dvrt {
    /// RVA of the table (its header).
    pub rva: u32,
    /// The table's version.
    pub version: u32,
    /// Bytes of the records, as the header gives them. Checked against the
    /// cap when the table was read, so each later walk of the records
    /// ([`import_transfers`] ...) reads these bytes and keeps that cap.
    pub records_size: u32,
    /// Records and fix-ups, by [`dvrt_symbol`].
    pub symbols: BTreeMap<u64, DvrtCount>,
}

/// Counts for one DVRT symbol.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DvrtCount {
    /// Records with this symbol.
    pub records: usize,
    /// Fix-up entries across them, for symbols whose records are fix-up
    /// blocks; `None` for the others, whose layout this module does not
    /// read.
    pub entries: Option<u64>,
}

/// The load configuration, if the directory is present.
pub(crate) fn read(exe: &Executable, caps: &Caps) -> Result<Option<LoadConfig>, LoadError> {
    let Some(d) = exe.directory(crate::pe::dir::LOAD_CONFIG) else {
        return Ok(None);
    };
    let size = exe.u32_at_rva(d.rva + field::SIZE, WHAT)?;
    if size < SIZE_FIELD_SIZE {
        return Err(malformed(format!(
            "size {size:#x} does not cover its own size field"
        )));
    }
    exe.check_span(u64::from(d.rva), u64::from(size), WHAT)?;
    // The size field was read, so d.rva is inside the image (under 2^30
    // bytes) and the field offsets cannot overflow.
    let fields = Fields {
        exe,
        at: d.rva,
        size,
    };
    let flags = fields.u32(field::GUARD_FLAGS)?.unwrap_or(0);
    let mut guard = Guard {
        flags,
        check_function_pointer: fields.pointer(field::GUARD_CF_CHECK_FUNCTION)?,
        dispatch_function_pointer: fields.pointer(field::GUARD_CF_DISPATCH_FUNCTION)?,
        ..Guard::default()
    };
    let tables = [
        (
            field::GUARD_CF_FUNCTION_TABLE,
            field::GUARD_CF_FUNCTION_COUNT,
        ),
        (field::GUARD_IAT_TABLE, field::GUARD_IAT_COUNT),
        (field::GUARD_LONG_JUMP_TABLE, field::GUARD_LONG_JUMP_COUNT),
        (
            field::GUARD_EH_CONTINUATION_TABLE,
            field::GUARD_EH_CONTINUATION_COUNT,
        ),
    ];
    let mut counts = [0u64; 4];
    for (count, (table, count_field)) in counts.iter_mut().zip(tables) {
        *count = fields
            .guard_table(table, count_field, guard.entry_size(), caps.guard_entries)
            .map_err(|e| e.in_context(format_args!("guard table at field {table:#x}")))?;
    }
    [
        guard.functions,
        guard.address_taken_iat_entries,
        guard.long_jump_targets,
        guard.eh_continuations,
    ] = counts;
    let dvrt = match dvrt_rva(exe, &fields)? {
        Some(rva) => Some(read_dvrt(exe, rva, caps.dvrt_bytes)?),
        None => None,
    };
    Ok(Some(LoadConfig {
        size,
        directory_size: d.size,
        security_cookie: fields.pointer(field::SECURITY_COOKIE)?,
        guard,
        dvrt,
    }))
}

/// Reads fields of one load config, `None` past its size.
struct Fields<'e, 'a> {
    exe: &'e Executable<'a>,
    at: u32,
    size: u32,
}

impl Fields<'_, '_> {
    fn has(&self, off: u32, len: u32) -> bool {
        off + len <= self.size
    }

    fn u16(&self, off: u32) -> Result<Option<u16>, LoadError> {
        self.has(off, 2)
            .then(|| Ok(u16::from_le_bytes(self.exe.read_rva(self.at + off, WHAT)?)))
            .transpose()
    }

    fn u32(&self, off: u32) -> Result<Option<u32>, LoadError> {
        self.has(off, 4)
            .then(|| self.exe.u32_at_rva(self.at + off, WHAT))
            .transpose()
    }

    fn u64(&self, off: u32) -> Result<Option<u64>, LoadError> {
        self.has(off, 8)
            .then(|| self.exe.u64_at_rva(self.at + off, WHAT))
            .transpose()
    }

    /// A non-zero address field, as the RVA of 8 bytes inside the image.
    fn pointer(&self, off: u32) -> Result<Option<u32>, LoadError> {
        let Some(va) = self.u64(off)?.filter(|&va| va != 0) else {
            return Ok(None);
        };
        self.exe
            .va_to_rva(va, WHAT)
            .and_then(|rva| self.exe.check_span(u64::from(rva), POINTER_SIZE, WHAT))
            .map(Some)
            .map_err(|e| e.in_context(format_args!("field {off:#x}")))
    }

    /// The entry count of the guard table at field `table`, checked to fit
    /// in the image with `entry_size`-byte entries and under `cap`.
    fn guard_table(
        &self,
        table: u32,
        count_field: u32,
        entry_size: u64,
        cap: u64,
    ) -> Result<u64, LoadError> {
        let count = self.u64(count_field)?.unwrap_or(0);
        if count == 0 {
            return Ok(0);
        }
        if count > cap {
            return Err(malformed(format!("{count} entries, more than {cap}")));
        }
        let va = self.u64(table)?.unwrap_or(0);
        if va == 0 {
            return Err(malformed(format!("{count} entries but no table")));
        }
        let rva = self.exe.va_to_rva(va, WHAT)?;
        // count is capped, so this cannot overflow.
        self.exe
            .check_span(u64::from(rva), count * entry_size, WHAT)?;
        Ok(count)
    }
}

/// Where the DVRT is: by section and offset, or else by address.
fn dvrt_rva(exe: &Executable, fields: &Fields) -> Result<Option<u32>, LoadError> {
    let section = fields.u16(field::DVRT_SECTION)?.unwrap_or(0);
    if section != 0 {
        let offset = fields.u32(field::DVRT_OFFSET)?.unwrap_or(0);
        let s = exe.sections.get(usize::from(section) - 1).ok_or_else(|| {
            malformed(format!("DVRT section {section} of {}", exe.sections.len()))
        })?;
        if offset >= s.memory_size() {
            return Err(malformed(format!(
                "DVRT offset {offset:#x} is past the end of {}",
                s.name
            )));
        }
        // Both fit in the image, under 2^30 bytes.
        return Ok(Some(s.virtual_address + offset));
    }
    match fields.u64(field::DVRT)?.filter(|&va| va != 0) {
        Some(va) => exe
            .va_to_rva(va, WHAT)
            .map(Some)
            .map_err(|e| e.in_context("DVRT address")),
        None => Ok(None),
    }
}

/// One DVRT record: its symbol and its fix-up bytes.
struct Record<'t> {
    symbol: u64,
    /// RVA of the record header.
    rva: u32,
    /// The bytes after the record header.
    fixups: &'t [u8],
}

impl Record<'_> {
    /// RVA of the bytes after the record header.
    fn fixups_rva(&self) -> u32 {
        // Inside the records, which were read inside the image.
        self.rva + DVRT_RECORD_HEADER_SIZE as u32
    }
}

/// Gives each record of the DVRT at `rva` to `visit`, in table order, and
/// returns the table's version and the bytes of its records, which are at
/// most `max_bytes`.
/// Each record is visited before the next is read, so the first error in
/// table order is the one returned.
fn for_each_record<'a>(
    exe: &Executable<'a>,
    rva: u32,
    max_bytes: u32,
    mut visit: impl FnMut(Record<'a>) -> Result<(), LoadError>,
) -> Result<(u32, u32), LoadError> {
    let version = exe.u32_at_rva(rva, DVRT_WHAT)?;
    // The version was read, so rva is inside the image and this cannot
    // overflow.
    let size = exe.u32_at_rva(rva + DVRT_SIZE_FIELD, DVRT_WHAT)?;
    if version != DVRT_VERSION {
        return Err(LoadError::Unsupported {
            what: DVRT_WHAT,
            detail: format!("version {version} at {rva:#x}"),
        });
    }
    if size > max_bytes {
        return Err(dvrt_malformed(format!(
            "{size:#x} bytes of records, more than {max_bytes:#x}"
        )));
    }
    let records_at = rva + DVRT_HEADER_SIZE;
    let bytes = exe.file_slice_at_rva(records_at, size as usize, DVRT_WHAT)?;
    let mut at = 0;
    while at < bytes.len() {
        // Inside the records, which were read inside the image.
        let record_rva = records_at + at as u32;
        let rest = &bytes[at..];
        if rest.len() < DVRT_RECORD_HEADER_SIZE {
            return Err(dvrt_malformed(format!(
                "{:#x} trailing bytes at {record_rva:#x}, too few for a record",
                rest.len()
            )));
        }
        let symbol = u64::from_le_bytes(
            rest[..DVRT_SYMBOL_SIZE]
                .try_into()
                .expect("DVRT_SYMBOL_SIZE bytes"),
        );
        let size_field = &rest[DVRT_RECORD_SIZE_FIELD..DVRT_RECORD_HEADER_SIZE];
        let fixups_size =
            u32::from_le_bytes(size_field.try_into().expect("4 bytes of size")) as usize;
        let fixups = rest[DVRT_RECORD_HEADER_SIZE..]
            .get(..fixups_size)
            .ok_or_else(|| {
                dvrt_malformed(format!(
                    "record at {record_rva:#x} claims {fixups_size:#x} bytes, past the table"
                ))
            })?;
        visit(Record {
            symbol,
            rva: record_rva,
            fixups,
        })?;
        at += DVRT_RECORD_HEADER_SIZE + fixups_size;
    }
    Ok((version, size))
}

/// The DVRT at `rva`, its records at most `max_bytes` long.
fn read_dvrt(exe: &Executable, rva: u32, max_bytes: u32) -> Result<Dvrt, LoadError> {
    let mut symbols = BTreeMap::new();
    let (version, records_size) = for_each_record(exe, rva, max_bytes, |record| {
        let entries = match fixup_size(record.symbol) {
            Some(entry_size) => Some(
                count_fixups(exe, record.fixups, record.fixups_rva(), entry_size)
                    .map_err(|e| e.in_context(format_args!("record at {:#x}", record.rva)))?,
            ),
            None => None,
        };
        let count: &mut DvrtCount = symbols.entry(record.symbol).or_default();
        count.records += 1;
        if let Some(n) = entries {
            *count.entries.get_or_insert(0) += n;
        }
        Ok(())
    })?;
    Ok(Dvrt {
        rva,
        version,
        records_size,
        symbols,
    })
}

/// The site's offset in its page: the low bits of every fix-up entry.
const FIXUP_PAGE_OFFSET_MASK: u32 = 0xfff;

/// Bit layout of an IMPORT_CONTROL_TRANSFER fix-up
/// (IMAGE_IMPORT_CONTROL_TRANSFER_DYNAMIC_RELOCATION).
mod import_fixup {
    /// Set for a `call`, clear for a `jmp`.
    pub const INDIRECT_CALL_BIT: u32 = 1 << 12;
    /// The import slot's index in the import address table, above the bits
    /// before it.
    pub const IAT_INDEX_SHIFT: u32 = 13;
}

/// One IMPORT_CONTROL_TRANSFER fix-up: a site the linker says transfers
/// control through an import slot (`call/jmp [rip+X]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportTransfer {
    /// RVA of the site, checked to lie inside the image.
    pub rva: u32,
    /// Whether the site is a call (else a jump).
    pub call: bool,
    /// Index of the slot in the import address table.
    pub iat_index: u32,
}

/// Every IMPORT_CONTROL_TRANSFER fix-up of `dvrt`, in table order: the
/// scan's independent list of import call sites. `dvrt` is the one
/// [`Executable::parse`] read from `exe`, so its records were checked.
pub fn import_transfers(exe: &Executable, dvrt: &Dvrt) -> Result<Vec<ImportTransfer>, LoadError> {
    fixups(
        exe,
        dvrt,
        dvrt_symbol::IMPORT_CONTROL_TRANSFER,
        |rva, entry| ImportTransfer {
            rva,
            call: entry & import_fixup::INDIRECT_CALL_BIT != 0,
            iat_index: entry >> import_fixup::IAT_INDEX_SHIFT,
        },
    )
}

/// Bit layout of an INDIR_CONTROL_TRANSFER fix-up
/// (IMAGE_INDIR_CONTROL_TRANSFER_DYNAMIC_RELOCATION), above the page offset.
mod indirect_fixup {
    /// Set for a `call`, clear for a `jmp`.
    pub const CALL_BIT: u32 = 1 << 12;
    /// The instruction has a REX.W prefix.
    pub const REX_W_BIT: u32 = 1 << 13;
    /// The site is a CFG check.
    pub const CFG_CHECK_BIT: u32 = 1 << 14;
}

/// One INDIR_CONTROL_TRANSFER fix-up: a call or jump through a register or
/// memory that is not an import slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndirectTransfer {
    /// RVA of the site, checked to lie inside the image.
    pub rva: u32,
    /// Whether the site is a call (else a jump).
    pub call: bool,
    /// Whether the instruction has a REX.W prefix.
    pub rex_w: bool,
    /// Whether the site is a CFG check.
    pub cfg_check: bool,
}

/// Every INDIR_CONTROL_TRANSFER fix-up of `dvrt`, in table order.
pub fn indirect_transfers(
    exe: &Executable,
    dvrt: &Dvrt,
) -> Result<Vec<IndirectTransfer>, LoadError> {
    fixups(
        exe,
        dvrt,
        dvrt_symbol::INDIR_CONTROL_TRANSFER,
        |rva, entry| IndirectTransfer {
            rva,
            call: entry & indirect_fixup::CALL_BIT != 0,
            rex_w: entry & indirect_fixup::REX_W_BIT != 0,
            cfg_check: entry & indirect_fixup::CFG_CHECK_BIT != 0,
        },
    )
}

/// The register number of a SWITCHABLE_BRANCH fix-up
/// (IMAGE_SWITCHTABLE_BRANCH_DYNAMIC_RELOCATION), above the page offset.
pub(crate) const SWITCH_REGISTER_SHIFT: u32 = 12;

/// One SWITCHABLE_BRANCH fix-up: the `jmp reg` of a switch's jump table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwitchBranch {
    /// RVA of the site, checked to lie inside the image.
    pub rva: u32,
    /// The register jumped through, by x64 encoding number (0 is rax).
    pub register: u8,
}

/// Every SWITCHABLE_BRANCH fix-up of `dvrt`, in table order.
pub fn switch_branches(exe: &Executable, dvrt: &Dvrt) -> Result<Vec<SwitchBranch>, LoadError> {
    fixups(exe, dvrt, dvrt_symbol::SWITCHABLE_BRANCH, |rva, entry| {
        SwitchBranch {
            rva,
            // Four bits above the shift: a register number.
            register: (entry >> SWITCH_REGISTER_SHIFT) as u8,
        }
    })
}

/// Every fix-up of `dvrt`'s records with `symbol`, in table order, made by
/// `make` from the site's RVA and the whole entry. `symbol` is one whose
/// records are fix-up blocks ([`fixup_size`]).
fn fixups<T>(
    exe: &Executable,
    dvrt: &Dvrt,
    symbol: u64,
    make: impl Fn(u32, u32) -> T,
) -> Result<Vec<T>, LoadError> {
    let entry_size = fixup_size(symbol).expect("a symbol whose records are fix-up blocks");
    let mut out = Vec::new();
    for_each_record(exe, dvrt.rva, dvrt.records_size, |record| {
        if record.symbol != symbol {
            return Ok(());
        }
        let in_record = |e: LoadError| e.in_context(format_args!("record at {:#x}", record.rva));
        let blocks = reloc::blocks(
            exe,
            record.fixups,
            record.fixups_rva(),
            entry_size,
            DVRT_WHAT,
        )
        .map_err(in_record)?;
        for block in blocks {
            for entry in block_entries(block.entries, entry_size) {
                let rva = u64::from(block.page) + u64::from(entry & FIXUP_PAGE_OFFSET_MASK);
                let rva = exe.check_span(rva, 1, DVRT_WHAT).map_err(in_record)?;
                out.push(make(rva, entry));
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// The entries of one fix-up block, little-endian, `entry_size` bytes each.
/// Blocks stay 4-byte aligned, so a block of an even number of 2-byte
/// entries may end in one zero entry of padding, which is left out.
///
/// A real 2-byte fix-up of 0 (page offset 0, and register 0 for a
/// switchable branch) has the same bytes as that padding. Read as padding,
/// it is lost only if the block lists it last; with entries in ascending
/// offset order, as linkers write them, an offset-0 entry comes first, so a
/// last one would mean every entry is at offset 0, and one instruction
/// holds at most one fix-up. A zero entry anywhere else is kept.
fn block_entries(entries: &[u8], entry_size: usize) -> impl Iterator<Item = u32> + '_ {
    let mut n = entries.len() / entry_size;
    let padded =
        entry_size == SHORT_FIXUP_SIZE && n % 2 == 0 && entries.ends_with(&[0; SHORT_FIXUP_SIZE]);
    if padded {
        n -= 1;
    }
    entries.chunks_exact(entry_size).take(n).map(|e| {
        let mut wide = [0u8; std::mem::size_of::<u32>()];
        wide[..e.len()].copy_from_slice(e);
        u32::from_le_bytes(wide)
    })
}

/// Bytes of one fix-up for symbols whose records are fix-up blocks.
fn fixup_size(symbol: u64) -> Option<usize> {
    match symbol {
        dvrt_symbol::IMPORT_CONTROL_TRANSFER => Some(IMPORT_FIXUP_SIZE),
        dvrt_symbol::INDIR_CONTROL_TRANSFER | dvrt_symbol::SWITCHABLE_BRANCH => {
            Some(SHORT_FIXUP_SIZE)
        }
        _ => None,
    }
}

/// The fix-ups in `blocks`, which start at `blocks_rva` and are laid out
/// like base relocation blocks with `entry_size`-byte entries (padding left
/// out, see [`block_entries`]).
fn count_fixups(
    exe: &Executable,
    blocks: &[u8],
    blocks_rva: u32,
    entry_size: usize,
) -> Result<u64, LoadError> {
    let mut count = 0u64;
    for block in reloc::blocks(exe, blocks, blocks_rva, entry_size, DVRT_WHAT)? {
        count += block_entries(block.entries, entry_size).count() as u64;
    }
    Ok(count)
}

fn malformed(detail: String) -> LoadError {
    malformed_in(WHAT, detail)
}

fn dvrt_malformed(detail: String) -> LoadError {
    malformed_in(DVRT_WHAT, detail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe::dir;
    use crate::reloc::{BLOCK_HEADER_SIZE, BLOCK_SIZE_FIELD};
    use crate::testpe::{self, put16, put32, put64, TestPe};

    fn config_file(patch: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut f = TestPe::new().with_load_config().build();
        patch(&mut f);
        f
    }

    /// File offset of load config field `off`.
    fn at(off: u32) -> usize {
        testpe::rdata_file(testpe::LOAD_CONFIG + off)
    }

    /// Offset in the DVRT of its records' size field.
    const SIZE_AT: usize = DVRT_SIZE_FIELD as usize;

    /// The DVRT's records size field in file `f`.
    fn records_size(f: &[u8]) -> u32 {
        u32::from_le_bytes(f[dvrt_at(SIZE_AT)..][..4].try_into().unwrap())
    }

    /// File offset of byte `off` of the DVRT.
    fn dvrt_at(off: usize) -> usize {
        testpe::rdata_file(testpe::DVRT) + off
    }

    fn va(rva: u32) -> u64 {
        TestPe::IMAGE_BASE + u64::from(rva)
    }

    fn err(patch: impl FnOnce(&mut Vec<u8>)) -> String {
        Executable::parse(&config_file(patch))
            .unwrap_err()
            .to_string()
    }

    fn config(f: &[u8]) -> LoadConfig {
        Executable::parse(f).unwrap().load_config.unwrap()
    }

    #[test]
    fn reads_cookie_guard_and_dvrt() {
        let lc = config(&TestPe::new().with_load_config().build());
        assert_eq!(lc.size, NEWEST_KNOWN_SIZE);
        assert_eq!(lc.directory_size, NEWEST_KNOWN_SIZE);
        assert_eq!(lc.security_cookie, Some(TestPe::SECURITY_COOKIE_RVA));
        assert!(lc.guard.instrumented());
        assert_eq!(
            lc.guard.check_function_pointer,
            Some(TestPe::GUARD_CHECK_RVA)
        );
        assert_eq!(
            lc.guard.dispatch_function_pointer,
            Some(TestPe::GUARD_DISPATCH_RVA)
        );
        assert_eq!(lc.guard.functions, 2);
        assert_eq!(
            lc.guard.entry_size(),
            4 + u64::from(testpe::GUARD_ENTRY_EXTRA)
        );
        let dvrt = lc.dvrt.unwrap();
        assert_eq!(dvrt.version, 1);
        let got: Vec<_> = dvrt
            .symbols
            .iter()
            .map(|(&s, c)| (s, c.records, c.entries))
            .collect();
        assert_eq!(got, TestPe::DVRT_COUNTS);
    }

    #[test]
    fn absent_without_directory() {
        let f = TestPe::new().build();
        assert_eq!(Executable::parse(&f).unwrap().load_config, None);
    }

    #[test]
    fn fields_past_the_size_are_absent() {
        // Ends just before the guard function table: the CFG pointers are
        // read, the flags, tables and DVRT are not.
        let lc = config(&config_file(|f| {
            put32(f, at(field::SIZE), field::GUARD_CF_FUNCTION_TABLE)
        }));
        assert_eq!(lc.guard.flags, 0);
        assert_eq!(lc.guard.functions, 0);
        assert_eq!(
            lc.guard.check_function_pointer,
            Some(TestPe::GUARD_CHECK_RVA)
        );
        // The dispatch pointer ends exactly at Size, so it is present.
        assert_eq!(
            lc.guard.dispatch_function_pointer,
            Some(TestPe::GUARD_DISPATCH_RVA)
        );
        assert_eq!(lc.dvrt, None);
        // Ends one byte into the cookie: no cookie.
        let lc = config(&config_file(|f| {
            put32(f, at(field::SIZE), field::SECURITY_COOKIE + 1)
        }));
        assert_eq!(lc.security_cookie, None);
        assert_eq!(lc.guard, Guard::default());
    }

    #[test]
    fn size_must_cover_its_own_field_and_fit_the_image() {
        let e = err(|f| put32(f, at(field::SIZE), SIZE_FIELD_SIZE - 1));
        assert!(e.contains("does not cover its own size field"), "{e}");
        let past = TestPe::SIZE_OF_IMAGE;
        let e = err(|f| put32(f, at(field::SIZE), past));
        assert!(e.contains("outside the image"), "{e}");
        // Larger than the newest layout but inside the image: accepted.
        let lc = config(&config_file(|f| {
            put32(f, at(field::SIZE), NEWEST_KNOWN_SIZE + 0x40)
        }));
        assert_eq!(lc.size, NEWEST_KNOWN_SIZE + 0x40);
    }

    #[test]
    fn pointers_must_point_into_the_image() {
        for off in [
            field::SECURITY_COOKIE,
            field::GUARD_CF_CHECK_FUNCTION,
            field::GUARD_CF_DISPATCH_FUNCTION,
        ] {
            let field = format!("field {off:#x}");
            let e = err(|f| put64(f, at(off), va(TestPe::SIZE_OF_IMAGE)));
            assert!(
                e.contains("outside the image") && e.contains(&field),
                "{off:#x}: {e}"
            );
            // Below the image base.
            let e = err(|f| put64(f, at(off), 1));
            assert!(
                e.contains("outside the image") && e.contains(&field),
                "{off:#x}: {e}"
            );
            // The last 8 bytes of the image are fine; 4 bytes before the end are not.
            let ok = config_file(|f| put64(f, at(off), va(TestPe::SIZE_OF_IMAGE - 8)));
            assert!(Executable::parse(&ok).is_ok(), "{off:#x}");
            let e = err(|f| put64(f, at(off), va(TestPe::SIZE_OF_IMAGE - 4)));
            assert!(
                e.contains("outside the image") && e.contains(&field),
                "{off:#x}: {e}"
            );
        }
    }

    #[test]
    fn zero_pointers_are_absent() {
        let lc = config(&config_file(|f| put64(f, at(field::SECURITY_COOKIE), 0)));
        assert_eq!(lc.security_cookie, None);
        let lc = config(&config_file(|f| {
            put64(f, at(field::GUARD_CF_CHECK_FUNCTION), 0)
        }));
        assert_eq!(lc.guard.check_function_pointer, None);
        let lc = config(&config_file(|f| {
            put64(f, at(field::GUARD_CF_DISPATCH_FUNCTION), 0)
        }));
        assert_eq!(lc.guard.dispatch_function_pointer, None);
    }

    #[test]
    fn guard_tables_are_checked() {
        let table = field::GUARD_CF_FUNCTION_TABLE;
        let e = err(|f| put64(f, at(table), 0));
        assert!(e.contains("2 entries but no table"), "{e}");
        // The table's last entry runs one byte past the image.
        let stride = 4 + testpe::GUARD_ENTRY_EXTRA;
        let e = err(|f| put64(f, at(table), va(TestPe::SIZE_OF_IMAGE - 2 * stride + 1)));
        assert!(e.contains("outside the image"), "{e}");
        let ok = config_file(|f| put64(f, at(table), va(TestPe::SIZE_OF_IMAGE - 2 * stride)));
        assert!(Executable::parse(&ok).is_ok());
        // Every table is checked, not only the function table.
        for (t, c) in [
            (field::GUARD_IAT_TABLE, field::GUARD_IAT_COUNT),
            (field::GUARD_LONG_JUMP_TABLE, field::GUARD_LONG_JUMP_COUNT),
            (
                field::GUARD_EH_CONTINUATION_TABLE,
                field::GUARD_EH_CONTINUATION_COUNT,
            ),
        ] {
            let e = err(|f| put64(f, at(c), 1));
            assert!(e.contains("1 entries but no table"), "{t:#x}: {e}");
            let f = config_file(|f| {
                put64(f, at(c), 3);
                put64(f, at(t), va(TestPe::DATA_RVA));
            });
            assert!(Executable::parse(&f).is_ok(), "{t:#x}");
        }
    }

    #[test]
    fn guard_table_count_is_capped() {
        let f = TestPe::new().with_load_config().build();
        let exe = Executable::parse(&f).unwrap();
        let caps = |guard_entries| Caps {
            guard_entries,
            ..Caps::default()
        };
        assert!(read(&exe, &caps(2)).is_ok());
        let e = read(&exe, &caps(1)).unwrap_err().to_string();
        assert!(e.contains("2 entries, more than 1"), "{e}");
    }

    #[test]
    fn dvrt_section_and_offset_are_checked() {
        let e = err(|f| put16(f, at(field::DVRT_SECTION), 5));
        assert!(e.contains("DVRT section 5 of 4"), "{e}");
        let e = err(|f| put32(f, at(field::DVRT_OFFSET), testpe::RDATA_SIZE));
        assert!(e.contains("past the end of .rdata"), "{e}");
    }

    #[test]
    fn dvrt_found_by_address_without_a_section() {
        let lc = config(&config_file(|f| {
            put16(f, at(field::DVRT_SECTION), 0);
            put64(f, at(field::DVRT), va(testpe::rdata_rva(testpe::DVRT)));
        }));
        assert_eq!(lc.dvrt.unwrap().symbols.len(), TestPe::DVRT_COUNTS.len());
        let lc = config(&config_file(|f| put16(f, at(field::DVRT_SECTION), 0)));
        assert_eq!(lc.dvrt, None);
        // An address outside the image names the DVRT.
        let e = err(|f| {
            put16(f, at(field::DVRT_SECTION), 0);
            put64(f, at(field::DVRT), va(TestPe::SIZE_OF_IMAGE));
        });
        assert!(
            e.contains("DVRT address") && e.contains("outside the image"),
            "{e}"
        );
    }

    #[test]
    fn dvrt_version_must_be_1() {
        let f = config_file(|f| put32(f, dvrt_at(0), 2));
        let e = Executable::parse(&f).unwrap_err();
        assert!(
            matches!(
                e,
                LoadError::Unsupported {
                    what: DVRT_WHAT,
                    ..
                }
            ),
            "{e}"
        );
    }

    #[test]
    fn dvrt_size_is_capped_and_checked() {
        let f = TestPe::new().with_load_config().build();
        let exe = Executable::parse(&f).unwrap();
        let size = records_size(&f);
        let rva = testpe::rdata_rva(testpe::DVRT);
        assert!(read_dvrt(&exe, rva, size).is_ok());
        let e = read_dvrt(&exe, rva, size - 1).unwrap_err().to_string();
        assert!(e.contains("more than"), "{e}");
        // Records running past the end of .rdata's file data.
        let e = err(|f| put32(f, dvrt_at(SIZE_AT), testpe::RDATA_SIZE));
        assert!(e.contains("run past its file data"), "{e}");
    }

    /// The first record's fix-up size field, and its first block's fields.
    const RECORD_SIZE: usize = DVRT_HEADER_SIZE as usize + DVRT_RECORD_SIZE_FIELD;
    const BLOCK_PAGE: usize = DVRT_HEADER_SIZE as usize + DVRT_RECORD_HEADER_SIZE;
    const BLOCK_SIZE: usize = BLOCK_PAGE + BLOCK_SIZE_FIELD;

    #[test]
    fn dvrt_records_must_fit_the_table() {
        // A record claiming more bytes than the table holds.
        let e = err(|f| put32(f, dvrt_at(RECORD_SIZE), 0x1000));
        assert!(e.contains("past the table"), "{e}");
        // A table ending inside a record header.
        let e = err(|f| {
            let size = records_size(f);
            put32(f, dvrt_at(SIZE_AT), size + 4);
        });
        assert!(e.contains("too few for a record"), "{e}");
    }

    #[test]
    fn dvrt_blocks_are_checked() {
        // Under the header, not whole entries, past the record.
        let header = BLOCK_HEADER_SIZE as u32;
        for size in [4, header + 3, header + 12] {
            let e = err(|f| put32(f, dvrt_at(BLOCK_SIZE), size));
            assert!(e.contains("has size"), "{size}: {e}");
        }
        // A record ending inside a block header.
        let e = err(|f| put32(f, dvrt_at(RECORD_SIZE), 4));
        assert!(e.contains("too few for a block header"), "{e}");
        // Pages that are unaligned or outside the image.
        for page in [TestPe::TEXT_RVA + 4, TestPe::SIZE_OF_IMAGE] {
            let e = err(|f| put32(f, dvrt_at(BLOCK_PAGE), page));
            assert!(
                e.contains("not an aligned page of the image"),
                "{page:#x}: {e}"
            );
        }
    }

    #[test]
    fn short_fixup_padding_is_not_counted() {
        let f = TestPe::new().with_load_config().build();
        let exe = Executable::parse(&f).unwrap();
        let block = |entries: &[u16]| {
            let mut b = TestPe::TEXT_RVA.to_le_bytes().to_vec();
            b.extend_from_slice(&((BLOCK_HEADER_SIZE + 2 * entries.len()) as u32).to_le_bytes());
            b.extend(entries.iter().flat_map(|e| e.to_le_bytes()));
            b
        };
        let count = |entries: &[u16]| {
            count_fixups(&exe, &block(entries), TestPe::TEXT_RVA, SHORT_FIXUP_SIZE).unwrap()
        };
        assert_eq!(count(&[0x12, 0]), 1);
        assert_eq!(count(&[0x12, 0x14]), 2);
        assert_eq!(count(&[0x12, 0x14, 0x16, 0]), 3);
        assert_eq!(count(&[]), 0);
        // Three entries keep the block aligned: a zero at the end is not padding.
        assert_eq!(count(&[0x12, 0x14, 0]), 3);
        // Import fix-ups are 4 bytes: no padding, a zero entry counts.
        let wide = [0x10u32, 0]
            .iter()
            .flat_map(|e| e.to_le_bytes())
            .collect::<Vec<_>>();
        let mut b = TestPe::TEXT_RVA.to_le_bytes().to_vec();
        b.extend_from_slice(&((BLOCK_HEADER_SIZE + wide.len()) as u32).to_le_bytes());
        b.extend_from_slice(&wide);
        assert_eq!(
            count_fixups(&exe, &b, TestPe::TEXT_RVA, IMPORT_FIXUP_SIZE).unwrap(),
            2
        );
    }

    /// File offset of the first import transfer fix-up.
    const FIRST_IMPORT_FIXUP: usize = BLOCK_PAGE + BLOCK_HEADER_SIZE;

    fn transfers(f: &[u8]) -> Result<Vec<ImportTransfer>, LoadError> {
        let exe = Executable::parse(f).unwrap();
        import_transfers(
            &exe,
            exe.load_config.as_ref().unwrap().dvrt.as_ref().unwrap(),
        )
    }

    #[test]
    fn import_transfers_list_every_fixup_of_every_record() {
        let got = transfers(&TestPe::new().with_load_config().build()).unwrap();
        let want: Vec<_> = TestPe::DVRT_IMPORT_SITES
            .iter()
            .map(|&off| ImportTransfer {
                rva: TestPe::TEXT_RVA + off,
                call: false,
                iat_index: 0,
            })
            .collect();
        assert_eq!(got, want);
        // The switchable branch and RF prologue records are not listed.
        let lc = config(&TestPe::new().with_load_config().build());
        let dvrt = lc.dvrt.unwrap();
        assert_eq!(dvrt.rva, testpe::rdata_rva(testpe::DVRT));
    }

    #[test]
    fn import_transfer_bits_are_split() {
        let index = 0x7_ffff;
        let entry =
            0x123 | import_fixup::INDIRECT_CALL_BIT | index << import_fixup::IAT_INDEX_SHIFT;
        let f = config_file(|f| put32(f, dvrt_at(FIRST_IMPORT_FIXUP), entry));
        let got = transfers(&f).unwrap()[0];
        assert_eq!(
            got,
            ImportTransfer {
                rva: TestPe::TEXT_RVA + 0x123,
                call: true,
                iat_index: index,
            }
        );
    }

    /// Offset in the DVRT of the switchable branch record: after the
    /// header and the two import records (two fix-ups, then one).
    const SWITCH_RECORD: usize = DVRT_HEADER_SIZE as usize
        + (DVRT_RECORD_HEADER_SIZE + BLOCK_HEADER_SIZE + 2 * IMPORT_FIXUP_SIZE)
        + (DVRT_RECORD_HEADER_SIZE + BLOCK_HEADER_SIZE + IMPORT_FIXUP_SIZE);

    fn dvrt_of(exe: &Executable) -> Dvrt {
        exe.load_config.as_ref().unwrap().dvrt.clone().unwrap()
    }

    #[test]
    fn switch_branches_and_indirect_transfers_are_listed() {
        let f = TestPe::new().with_load_config().build();
        let exe = Executable::parse(&f).unwrap();
        let dvrt = dvrt_of(&exe);
        // The one switchable branch; the zero entry after it is padding.
        let (site, register) = TestPe::DVRT_SWITCH_SITE;
        assert_eq!(
            switch_branches(&exe, &dvrt).unwrap(),
            [SwitchBranch {
                rva: TestPe::TEXT_RVA + site,
                register,
            }]
        );
        assert!(indirect_transfers(&exe, &dvrt).unwrap().is_empty());
        // The same record read as an indirect transfer: register 1's bit
        // is the call bit, with no REX.W and no CFG check.
        let f = config_file(|f| {
            put64(
                f,
                dvrt_at(SWITCH_RECORD),
                dvrt_symbol::INDIR_CONTROL_TRANSFER,
            )
        });
        let exe = Executable::parse(&f).unwrap();
        let dvrt = dvrt_of(&exe);
        assert_eq!(
            indirect_transfers(&exe, &dvrt).unwrap(),
            [IndirectTransfer {
                rva: TestPe::TEXT_RVA + site,
                call: true,
                rex_w: false,
                cfg_check: false,
            }]
        );
        assert!(switch_branches(&exe, &dvrt).unwrap().is_empty());
    }

    #[test]
    fn indirect_transfer_bits_are_split() {
        let entry = 0x345 | indirect_fixup::REX_W_BIT | indirect_fixup::CFG_CHECK_BIT;
        let f = config_file(|f| {
            put64(
                f,
                dvrt_at(SWITCH_RECORD),
                dvrt_symbol::INDIR_CONTROL_TRANSFER,
            );
            put16(
                f,
                dvrt_at(SWITCH_RECORD + DVRT_RECORD_HEADER_SIZE + BLOCK_HEADER_SIZE),
                entry as u16,
            );
        });
        let exe = Executable::parse(&f).unwrap();
        assert_eq!(
            indirect_transfers(&exe, &dvrt_of(&exe)).unwrap(),
            [IndirectTransfer {
                rva: TestPe::TEXT_RVA + 0x345,
                call: false,
                rex_w: true,
                cfg_check: true,
            }]
        );
    }

    #[test]
    fn a_rewalk_keeps_the_records_size_the_table_was_read_with() {
        let f = TestPe::new().with_load_config().build();
        let exe = Executable::parse(&f).unwrap();
        let mut dvrt = dvrt_of(&exe);
        assert_eq!(dvrt.records_size, records_size(&f));
        // A table read under a lower cap: every walk of it keeps that cap.
        dvrt.records_size -= 1;
        for e in [
            import_transfers(&exe, &dvrt).map(drop),
            indirect_transfers(&exe, &dvrt).map(drop),
            switch_branches(&exe, &dvrt).map(drop),
        ] {
            let e = e.unwrap_err().to_string();
            assert!(e.contains("more than"), "{e}");
        }
    }

    #[test]
    fn import_transfer_sites_must_be_inside_the_image() {
        // With 0x200-byte section alignment the image can end mid-page:
        // .reloc's page is in the image, offset 0x300 of it is not.
        let f = config_file(|f| {
            put32(f, testpe::OPT + crate::pe::opt::SECTION_ALIGNMENT, 0x200);
            put32(f, testpe::OPT + crate::pe::opt::SIZE_OF_IMAGE, 0x4200);
            put32(f, dvrt_at(BLOCK_PAGE), TestPe::RELOC_RVA);
            put32(f, dvrt_at(FIRST_IMPORT_FIXUP), 0x1ff);
        });
        assert_eq!(transfers(&f).unwrap()[0].rva, TestPe::RELOC_RVA + 0x1ff);
        let f = config_file(|f| {
            put32(f, testpe::OPT + crate::pe::opt::SECTION_ALIGNMENT, 0x200);
            put32(f, testpe::OPT + crate::pe::opt::SIZE_OF_IMAGE, 0x4200);
            put32(f, dvrt_at(BLOCK_PAGE), TestPe::RELOC_RVA);
            put32(f, dvrt_at(FIRST_IMPORT_FIXUP), 0x300);
        });
        let e = transfers(&f).unwrap_err().to_string();
        assert!(
            e.contains("outside the image") && e.contains("record at"),
            "{e}"
        );
    }

    #[test]
    fn short_directory_still_uses_the_size_field() {
        // The directory says 0x40 bytes; the structure's own size wins.
        let f = config_file(|f| {
            testpe::set_directory(
                f,
                dir::LOAD_CONFIG,
                testpe::rdata_rva(testpe::LOAD_CONFIG),
                0x40,
            )
        });
        let lc = config(&f);
        assert_eq!((lc.directory_size, lc.size), (0x40, NEWEST_KNOWN_SIZE));
        assert!(lc.dvrt.is_some());
    }
}
