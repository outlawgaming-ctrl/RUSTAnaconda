//! A vertex shader's inputs as its container gives them (design
//! vertex-fetch.md F1, F2): the stage record's input record and the input
//! signature (`ISG1`). Headless; nothing outside tests reads them yet.
//!
//! A vertex shader with an input that is not a system value starts with a
//! call to a fetch the console runtime builds; the code of that fetch is in
//! no container. What the host has in its place is the input record: up to
//! [`MAX_INPUTS`] five-byte entries at [`INPUT_RECORD_AT`], each naming an
//! input register, the components the shader uses and the VGPRs they land
//! in (v4 for the first, four more for each next one), their count at
//! [`INPUT_COUNT_AT`], and at [`INPUT_VGPRS_AT`] the mask of every VGPR the
//! fetch hands back: the entries' VGPRs, plus v0 for `SV_VertexID` and v3
//! for `SV_InstanceID`.
//!
//! The data was read off the title's records; the meaning of each field is
//! inferred from 338 of them and their signatures (static 112), not read
//! from code. So [`input_record`] takes a record only where it holds every
//! rule those records held, and refuses by name ([`InputRefusal`]) where it
//! does not: a refusal in the game census says a rule is wrong.
//!
//! The signature is decoded by the standard layout (a count, the offset of
//! the elements, then eight dwords for each). [`signature_differs`] checks
//! the record against it; the census counts it and nothing refuses on it.

use crate::container::u32_at;
use std::fmt;

/// Where a stage record keeps its input entries.
pub const INPUT_RECORD_AT: usize = 0x78;
/// The bytes of an entry: tag, input register, used mask, first VGPR and
/// last component.
pub const INPUT_ENTRY_BYTES: usize = 5;
/// The entry slots, used or not.
pub const INPUT_SLOTS: usize = 32;
/// Where a stage record keeps the number of entries in use.
pub const INPUT_COUNT_AT: usize = 0x118;
/// Where a stage record keeps the mask of the VGPRs the fetch hands back.
pub const INPUT_VGPRS_AT: usize = 0x220;
/// The first byte of every entry in use.
pub const INPUT_TAG: u8 = 6;
/// The first VGPR of the first entry.
pub const FIRST_INPUT_VGPR: u8 = 4;
/// The VGPRs between one entry's first VGPR and the next's.
pub const INPUT_VGPR_STEP: u8 = 4;
/// The VGPR that holds `SV_VertexID`.
pub const VERTEX_ID_VGPR: u32 = 0;
/// The VGPR that holds `SV_InstanceID`.
pub const INSTANCE_ID_VGPR: u32 = 3;

/// The bytes a record needs: up to the end of its VGPR mask.
const RECORD_END: usize = INPUT_VGPRS_AT + DWORD;
/// The bits of the VGPR mask.
const MASK_BITS: u32 = u32::BITS;
/// The most entries whose VGPRs fit in the mask: the next would start at
/// v32.
pub const MAX_INPUTS: usize =
    (MASK_BITS as usize - FIRST_INPUT_VGPR as usize) / INPUT_VGPR_STEP as usize;
/// The used mask of an input with all four components.
const ALL_COMPONENTS: u8 = 0xf;
/// The bits of the VGPR mask that name system values, not entries.
const SYSTEM_VALUE_VGPRS: u32 = 1 << VERTEX_ID_VGPR | 1 << INSTANCE_ID_VGPR;
/// Where an entry keeps each of its fields.
const ENTRY_TAG: usize = 0;
const ENTRY_REGISTER: usize = 1;
const ENTRY_USED: usize = 2;
const ENTRY_FIRST_VGPR: usize = 3;
const ENTRY_LAST: usize = 4;

/// Bytes in a dword.
const DWORD: usize = 4;
/// Where a signature keeps its element count, and the offset of its first
/// element from the part's first byte.
const SIGNATURE_COUNT_AT: usize = 0;
const SIGNATURE_ELEMENTS_AT: usize = 4;
/// The bytes of a signature element: stream, name offset, semantic index,
/// system value, component type, register, mask and used mask, precision.
const SIGNATURE_ELEMENT_BYTES: usize = 8 * DWORD;
/// Where an element keeps each field read.
const ELEMENT_NAME_AT: usize = 4;
const ELEMENT_INDEX_AT: usize = 8;
const ELEMENT_SYSTEM_VALUE_AT: usize = 12;
const ELEMENT_REGISTER_AT: usize = 20;
/// The dword whose low byte is the declared mask and next byte the used
/// mask.
const ELEMENT_MASKS_AT: usize = 24;
/// The system value of an input that is not one (`D3D_NAME_UNDEFINED`).
pub const NOT_A_SYSTEM_VALUE: u32 = 0;
/// The system value of `SV_VertexID` (`D3D_NAME_VERTEX_ID`).
pub const VERTEX_ID: u32 = 6;
/// The system value of `SV_InstanceID` (`D3D_NAME_INSTANCE_ID`).
pub const INSTANCE_ID: u32 = 8;

/// One input the fetch hands back: VGPR `first_vgpr` plus each set bit of
/// `used` holds that component of input register `register`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputEntry {
    /// The input register, as the signature numbers it.
    pub register: u8,
    /// The components the shader uses, x in bit 0.
    pub used: u8,
    /// The VGPR of component x.
    pub first_vgpr: u8,
}

/// What a vertex shader takes from its fetch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputRecord {
    /// The inputs, in signature order.
    pub entries: Vec<InputEntry>,
    /// Whether v0 holds `SV_VertexID`.
    pub vertex_id: bool,
    /// Whether v3 holds `SV_InstanceID`.
    pub instance_id: bool,
}

/// An input element of the signature (`ISG1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignatureElement {
    /// The semantic name, as the part spells it.
    pub name: String,
    /// The semantic index.
    pub index: u32,
    /// The system value, in D3D's numbering ([`NOT_A_SYSTEM_VALUE`] for
    /// none).
    pub system_value: u32,
    /// The input register.
    pub register: u32,
    /// The components declared, x in bit 0.
    pub mask: u8,
    /// The components the shader reads.
    pub used: u8,
}

/// Why an input record or signature is not taken: a rule every record seen
/// held does not hold. Entries are counted from 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputRefusal {
    /// The record ends before its VGPR mask does.
    Short {
        /// The record's bytes.
        len: usize,
    },
    /// More entries than [`MAX_INPUTS`].
    Count(u32),
    /// An entry in use whose first byte is not [`INPUT_TAG`].
    Tag {
        /// The entry.
        entry: usize,
        /// Its first byte.
        tag: u8,
    },
    /// An entry's used mask is none or more than four components.
    Used {
        /// The entry.
        entry: usize,
        /// Its used mask.
        used: u8,
    },
    /// An entry's first VGPR is not its place in the sequence, or its last
    /// is not below the record's VGPR count.
    Vgpr {
        /// The entry.
        entry: usize,
        /// Its first VGPR.
        first: u8,
        /// The record's VGPR count.
        vgprs: u16,
    },
    /// An entry's last component is not its used mask's highest bit.
    Last {
        /// The entry.
        entry: usize,
        /// Its last component.
        last: u8,
    },
    /// Two entries name one input register.
    Register {
        /// The second entry.
        entry: usize,
        /// The register.
        register: u8,
    },
    /// A byte of a slot past the count is not 0.
    Tail {
        /// The slot.
        slot: usize,
    },
    /// The VGPR mask is not the entries' VGPRs plus system values, or
    /// names VGPRs with no entry.
    VgprMask {
        /// The mask.
        found: u32,
        /// The entries' VGPRs.
        entries: u32,
    },
    /// The signature part ends before its header or an element does.
    Signature {
        /// The part's bytes.
        len: usize,
    },
    /// A signature element's name starts outside the part or has no end.
    SignatureName {
        /// The element.
        element: usize,
    },
    /// The signature has more elements than [`INPUT_SLOTS`].
    SignatureCount(u32),
}

impl InputRefusal {
    /// The refusal's name, the same for every value it carries.
    pub fn name(&self) -> &'static str {
        match self {
            InputRefusal::Short { .. } => "Short",
            InputRefusal::Count(_) => "Count",
            InputRefusal::Tag { .. } => "Tag",
            InputRefusal::Used { .. } => "Used",
            InputRefusal::Vgpr { .. } => "Vgpr",
            InputRefusal::Last { .. } => "Last",
            InputRefusal::Register { .. } => "Register",
            InputRefusal::Tail { .. } => "Tail",
            InputRefusal::VgprMask { .. } => "VgprMask",
            InputRefusal::Signature { .. } => "Signature",
            InputRefusal::SignatureName { .. } => "SignatureName",
            InputRefusal::SignatureCount(_) => "SignatureCount",
        }
    }
}

impl fmt::Display for InputRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.name();
        match self {
            InputRefusal::Short { len } => {
                write!(
                    f,
                    "{name}: the record is {len:#x} bytes, short of {RECORD_END:#x}"
                )
            }
            InputRefusal::Count(count) => {
                write!(f, "{name}: {count} entries, above {MAX_INPUTS}")
            }
            InputRefusal::Tag { entry, tag } => write!(f, "{name}: entry {entry} has tag {tag}"),
            InputRefusal::Used { entry, used } => {
                write!(f, "{name}: entry {entry} uses components {used:#x}")
            }
            InputRefusal::Vgpr {
                entry,
                first,
                vgprs,
            } => write!(
                f,
                "{name}: entry {entry} starts at v{first} with {vgprs} VGPRs"
            ),
            InputRefusal::Last { entry, last } => {
                write!(
                    f,
                    "{name}: entry {entry} gives its last component as {last}"
                )
            }
            InputRefusal::Register { entry, register } => write!(
                f,
                "{name}: entry {entry} names input register {register} again"
            ),
            InputRefusal::Tail { slot } => write!(f, "{name}: slot {slot} past the count is set"),
            InputRefusal::VgprMask { found, entries } => write!(
                f,
                "{name}: the VGPR mask is {found:#x}, the entries' VGPRs {entries:#x}"
            ),
            InputRefusal::Signature { len } => {
                write!(f, "{name}: the part is {len:#x} bytes, too short")
            }
            InputRefusal::SignatureName { element } => {
                write!(f, "{name}: element {element}'s name is not in the part")
            }
            InputRefusal::SignatureCount(count) => {
                write!(f, "{name}: {count} elements, above {INPUT_SLOTS}")
            }
        }
    }
}

impl std::error::Error for InputRefusal {}

/// The input record of the stage `record` (from its code offset on), whose
/// VGPR count is `vgprs`: none when it has no entry and hands back no VGPR,
/// so the shader has no fetch.
pub fn input_record(record: &[u8], vgprs: u16) -> Result<Option<InputRecord>, InputRefusal> {
    let short = InputRefusal::Short { len: record.len() };
    if record.len() < RECORD_END {
        return Err(short);
    }
    let dword = |at: usize| u32_at(record, at as u64, "input record").map_err(|_| short.clone());
    let count = dword(INPUT_COUNT_AT)?;
    let mask = dword(INPUT_VGPRS_AT)?;
    let slots = &record[INPUT_RECORD_AT..INPUT_RECORD_AT + INPUT_SLOTS * INPUT_ENTRY_BYTES];
    let slots: Vec<&[u8]> = slots.chunks_exact(INPUT_ENTRY_BYTES).collect();
    let count = usize::try_from(count)
        .ok()
        .filter(|&count| count <= MAX_INPUTS)
        .ok_or(InputRefusal::Count(count))?;
    if let Some(slot) = (count..INPUT_SLOTS).find(|&slot| slots[slot].iter().any(|&b| b != 0)) {
        return Err(InputRefusal::Tail { slot });
    }
    if count == 0 && mask == 0 {
        return Ok(None);
    }
    let mut entries = Vec::with_capacity(count);
    let mut entry_vgprs = 0;
    for (entry, bytes) in slots[..count].iter().enumerate() {
        let input = input_entry(entry, bytes, vgprs)?;
        if entries
            .iter()
            .any(|seen: &InputEntry| seen.register == input.register)
        {
            return Err(InputRefusal::Register {
                entry,
                register: input.register,
            });
        }
        entry_vgprs |= u32::from(input.used) << input.first_vgpr;
        entries.push(input);
    }
    if count == 0 || mask & !SYSTEM_VALUE_VGPRS != entry_vgprs {
        return Err(InputRefusal::VgprMask {
            found: mask,
            entries: entry_vgprs,
        });
    }
    Ok(Some(InputRecord {
        entries,
        vertex_id: mask & 1 << VERTEX_ID_VGPR != 0,
        instance_id: mask & 1 << INSTANCE_ID_VGPR != 0,
    }))
}

/// Entry `entry` of an input record, its own rules checked.
fn input_entry(entry: usize, bytes: &[u8], vgprs: u16) -> Result<InputEntry, InputRefusal> {
    let tag = bytes[ENTRY_TAG];
    if tag != INPUT_TAG {
        return Err(InputRefusal::Tag { entry, tag });
    }
    let used = bytes[ENTRY_USED];
    if !(1..=ALL_COMPONENTS).contains(&used) {
        return Err(InputRefusal::Used { entry, used });
    }
    let first = bytes[ENTRY_FIRST_VGPR];
    // `used` is 1 to 0xf, so its highest bit is 0 to 3.
    let highest = (u8::BITS - 1 - used.leading_zeros()) as u8;
    // `entry` is below MAX_INPUTS, so the place fits in a byte.
    let place = FIRST_INPUT_VGPR + INPUT_VGPR_STEP * entry as u8;
    if first != place || u16::from(first + highest) >= vgprs {
        return Err(InputRefusal::Vgpr {
            entry,
            first,
            vgprs,
        });
    }
    let last = bytes[ENTRY_LAST];
    if last != highest {
        return Err(InputRefusal::Last { entry, last });
    }
    Ok(InputEntry {
        register: bytes[ENTRY_REGISTER],
        used,
        first_vgpr: first,
    })
}

/// The elements of the input signature part `isg1` (its data, after the
/// part header).
pub fn signature(isg1: &[u8]) -> Result<Vec<SignatureElement>, InputRefusal> {
    let short = InputRefusal::Signature { len: isg1.len() };
    let dword = |at: usize| u32_at(isg1, at as u64, "signature").map_err(|_| short.clone());
    let count = dword(SIGNATURE_COUNT_AT)?;
    let first = dword(SIGNATURE_ELEMENTS_AT)? as usize;
    let count = usize::try_from(count)
        .ok()
        .filter(|&count| count <= INPUT_SLOTS)
        .ok_or(InputRefusal::SignatureCount(count))?;
    // Checked: a 32-bit offset can overflow a 32-bit usize. Every element
    // offset below is under this end, so none of those can.
    first
        .checked_add(count * SIGNATURE_ELEMENT_BYTES)
        .filter(|&end| end <= isg1.len())
        .ok_or_else(|| short.clone())?;
    (0..count)
        .map(|element| {
            let at = first + element * SIGNATURE_ELEMENT_BYTES;
            let field = |offset: usize| dword(at + offset);
            let name_at = field(ELEMENT_NAME_AT)? as usize;
            let [mask, used, ..] = field(ELEMENT_MASKS_AT)?.to_le_bytes();
            let name = isg1
                .get(name_at..)
                .and_then(|rest| Some(&rest[..rest.iter().position(|&b| b == 0)?]))
                .map(|name| String::from_utf8_lossy(name).into_owned())
                .ok_or(InputRefusal::SignatureName { element })?;
            Ok(SignatureElement {
                name,
                index: field(ELEMENT_INDEX_AT)?,
                system_value: field(ELEMENT_SYSTEM_VALUE_AT)?,
                register: field(ELEMENT_REGISTER_AT)?,
                mask,
                used,
            })
        })
        .collect()
}

/// Whether the input record `record` (none for a shader with no fetch)
/// disagrees with the signature `elements`: its entries must be exactly
/// the elements that are no system value and are used, in order, with the
/// same register and used mask, and a record's system-value VGPRs must be
/// the signature's `SV_VertexID` and `SV_InstanceID`. A shader with no
/// fetch is checked on its fed elements only: with no record there is no
/// mask to match, and its system values do not come from a fetch (design
/// vertex-fetch.md leaves `SV_InstanceID` with no fetch open). Counted by the game
/// census only (`SignatureDiffers`); nothing refuses on it.
pub fn signature_differs(record: Option<&InputRecord>, elements: &[SignatureElement]) -> bool {
    let fed = elements
        .iter()
        .filter(|e| e.system_value == NOT_A_SYSTEM_VALUE && e.used != 0)
        .map(|e| (e.register, e.used));
    let Some(record) = record else {
        return fed.count() != 0;
    };
    let entries = record
        .entries
        .iter()
        .map(|e| (u32::from(e.register), e.used));
    let has = |value| elements.iter().any(|e| e.system_value == value);
    !fed.eq(entries) || record.vertex_id != has(VERTEX_ID) || record.instance_id != has(INSTANCE_ID)
}

#[cfg(test)]
mod tests;
