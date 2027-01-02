//! A vertex shader's inputs as its container gives them (design
//! vertex-fetch.md F1, F2): the stage record's input record and the input
//! signature (`ISG1`). Headless; outside tests only the draw-entries line
//! reads them, through [`plan`].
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
//!
//! [`plan`] joins a record to the pipeline's input layout (F4, vertex fetch
//! 2b): each entry's signature element names a semantic, and the layout
//! element with that name (without case, as D3D12 compares) and index says
//! where its bytes are. The plan is refused by name where the fetch could
//! not read it: a format outside F5's (run 116 added `R8G8B8A8_UINT`, run
//! 334 the three of step 96), or an offset that is not a multiple of
//! [`OFFSET_ALIGNMENT`] (F5: the fetch reads aligned dwords only). The
//! elements may lie on any slots (docs/shader-draw-form.md §12.4 step 141).
//! [`Fetch::executable`] is the plan as the interpreter and the lowering run
//! it; the draw entries lower a plan when given a layout (vertex fetch 6b),
//! and nothing is keyed on it.
//!
//! `behind_call` is the static scan behind the call (F5, vertex fetch
//! 3): over what lowering reaches from the call's return point, it refuses
//! a read of the link pair before some path writes it, a register jump or a way back to the call
//! (`LinkRead`), a move through
//! an index in M0 (`LinkUnchecked`), and a read before a write of what a
//! real fetch may change (`FetchReads`). The survey line reads it, and the
//! draw entries run it over what the lowering with the fetch reaches
//! before they take that lowering; a record whose dword 0 is not the call
//! is `NoCall`.

use crate::container::{u32_at, ContainerError};
use crate::emit::Reached;
use crate::provenance::{self, CONDITIONAL_COPIES, SELECTS};
use anaconda_pipeline::{InputElement, APPEND_ALIGNED};
use anaconda_rdna::table::Field;
use anaconda_rdna::{Encoding, Instruction, Modifiers, Special, Value};
use anaconda_wave::base_name;
use anaconda_wave::fetch::Format;
use anaconda_wave::float::Third;
use anaconda_wave::input::interpolates;
use anaconda_wave::jump::{CALL_REGISTER, JUMP_REGISTER};
use anaconda_wave::lanes::{PERMLANE_BOUND_CTRL, PERMLANE_FI};
use anaconda_wave::scalar::{Condition, Control, EXEC_OPS};
use anaconda_wave::store::LaneWrite;
use anaconda_wave::vector::lanewise;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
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

/// The DXGI formats the fetch reads (design vertex-fetch.md F5, as
/// revised), and no other: four 32-bit floats,
pub const R32G32B32A32_FLOAT: u32 = 2;
/// three 32-bit floats,
pub const R32G32B32_FLOAT: u32 = 6;
/// four half floats,
pub const R16G16B16A16_FLOAT: u32 = 10;
/// two 32-bit floats,
pub const R32G32_FLOAT: u32 = 16;
/// four normalised bytes,
pub const R8G8B8A8_UNORM: u32 = 28;
/// four unsigned bytes,
pub const R8G8B8A8_UINT: u32 = 30;
/// and one 32-bit float.
pub const R32_FLOAT: u32 = 41;
/// The class of an element read once a vertex
/// (`D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA`).
pub const PER_VERTEX: u32 = 0;
/// What an offset must be a multiple of: the fetch reads aligned dwords
/// only (F5, `mem_dword`).
pub const OFFSET_ALIGNMENT: u32 = DWORD as u32;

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

impl InputRecord {
    /// The VGPRs the entries' used components fill.
    pub fn entry_vgprs(&self) -> u32 {
        let entries = self.entries.iter();
        entries.fold(0, |mask, e| mask | u32::from(e.used) << e.first_vgpr)
    }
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
    /// The signature part was not read: the container error says why.
    SignatureUnread(ContainerError),
    /// The pipeline's input layout was not read (F3); its line says why.
    Layout,
    /// No layout element feeds an entry, or no signature element names
    /// its register.
    Unfed {
        /// The entry's input register.
        register: u8,
        /// The semantic the signature gives it, name and index, if any.
        semantic: Option<String>,
    },
    /// Two layout elements have an entry's semantic.
    Twice {
        /// The semantic, name and index.
        semantic: String,
    },
    /// An element's format is not one the fetch reads.
    Format(u32),
    /// An entry uses a component its element's format does not have.
    Component {
        /// The semantic, name and index.
        semantic: String,
        /// The entry's used mask.
        used: u8,
        /// The element's format.
        format: u32,
    },
    /// An element is not read once a vertex: per instance, or a step rate.
    Class {
        /// The semantic, name and index.
        semantic: String,
        /// The element's class.
        class: u32,
        /// Its step rate.
        step: u32,
    },
    /// An element's offset is `D3D12_APPEND_ALIGNED_ELEMENT`: not an
    /// offset, and not worked out (F3).
    AppendAligned {
        /// The semantic, name and index.
        semantic: String,
    },
    /// An element's offset is not a multiple of [`OFFSET_ALIGNMENT`], or
    /// its bytes end past the largest 32-bit offset.
    Unaligned {
        /// The semantic, name and index.
        semantic: String,
        /// The offset.
        offset: u32,
    },
    /// An instruction behind the call reads the link pair (s4 or s5), is
    /// an `s_setpc_b64`, or is the call at dword 0 reached again
    /// ([`behind_call`]): the first, by dword.
    LinkRead {
        /// Its dword.
        at: usize,
        /// Its mnemonic.
        mnemonic: &'static str,
    },
    /// An instruction behind the call names registers through an index
    /// in M0, so the scan cannot list what it reads: the first, by dword.
    LinkUnchecked {
        /// Its dword.
        at: usize,
        /// Its mnemonic.
        mnemonic: &'static str,
    },
    /// Registers behind the call may be read while they still hold what
    /// they held before the fetch, which a real fetch may have changed.
    FetchReads {
        /// The registers, by name.
        registers: Vec<String>,
    },
    /// The shader has an input record but its dword 0 is not an
    /// `s_swappc_b64` the fetch can stand in for: another instruction, or
    /// a call whose link the lowering refuses (`jump::link_destination`).
    NoCall,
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
            InputRefusal::SignatureUnread(_) => "SignatureUnread",
            InputRefusal::Layout => "Layout",
            InputRefusal::Unfed { .. } => "Unfed",
            InputRefusal::Twice { .. } => "Twice",
            InputRefusal::Format(_) => "Format",
            InputRefusal::Component { .. } => "Component",
            InputRefusal::Class { .. } => "Class",
            InputRefusal::AppendAligned { .. } => "AppendAligned",
            InputRefusal::Unaligned { .. } => "Unaligned",
            InputRefusal::LinkRead { .. } => "LinkRead",
            InputRefusal::LinkUnchecked { .. } => "LinkUnchecked",
            InputRefusal::FetchReads { .. } => "FetchReads",
            InputRefusal::NoCall => "NoCall",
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
            InputRefusal::SignatureUnread(why) => {
                write!(f, "{name}: the ISG1 part was not read: {why}")
            }
            InputRefusal::Layout => write!(f, "{name}: the input layout was not read"),
            InputRefusal::Unfed {
                register,
                semantic: Some(semantic),
            } => write!(
                f,
                "{name}: {semantic} (input register {register}) has no layout element"
            ),
            InputRefusal::Unfed {
                register,
                semantic: None,
            } => write!(
                f,
                "{name}: input register {register} has no signature element"
            ),
            InputRefusal::Twice { semantic } => {
                write!(f, "{name}: {semantic} has two layout elements")
            }
            InputRefusal::Format(format) => write!(f, "{name} {format}"),
            InputRefusal::Component {
                semantic,
                used,
                format,
            } => write!(
                f,
                "{name}: {semantic} uses components {used:#x}, beyond format {format}"
            ),
            InputRefusal::Class {
                semantic,
                class,
                step,
            } => write!(f, "{name}: {semantic} has class {class} step {step}"),
            InputRefusal::AppendAligned { semantic } => {
                write!(f, "{name}: {semantic} has an append-aligned offset")
            }
            InputRefusal::Unaligned { semantic, offset } => {
                write!(f, "{name}: {semantic} is at offset {offset}")
            }
            InputRefusal::LinkRead { at, mnemonic } => write!(
                f,
                "{name}: dword {at} ({mnemonic}) reads the link pair or jumps to a register"
            ),
            InputRefusal::LinkUnchecked { at, mnemonic } => write!(
                f,
                "{name}: dword {at} ({mnemonic}) names registers through M0"
            ),
            InputRefusal::FetchReads { registers } => write!(
                f,
                "{name}: {} may be read before written behind the call",
                registers.join(" ")
            ),
            InputRefusal::NoCall => {
                write!(f, "{name}: dword 0 is not a call the fetch stands in for")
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
        entries.push(input);
    }
    let record = InputRecord {
        entries,
        vertex_id: mask & 1 << VERTEX_ID_VGPR != 0,
        instance_id: mask & 1 << INSTANCE_ID_VGPR != 0,
    };
    let entry_vgprs = record.entry_vgprs();
    if count == 0 || mask & !SYSTEM_VALUE_VGPRS != entry_vgprs {
        return Err(InputRefusal::VgprMask {
            found: mask,
            entries: entry_vgprs,
        });
    }
    Ok(Some(record))
}

/// The highest component of the used mask `used`, which is 1 to 0xf: 0
/// to 3.
pub fn highest_component(used: u8) -> u8 {
    debug_assert!((1..=ALL_COMPONENTS).contains(&used), "used {used:#x}");
    (u8::BITS - 1 - used.leading_zeros()) as u8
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
    let highest = highest_component(used);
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

/// One input as the fetch reads it: the components `used` of the element
/// at `offset` in slot `slot`'s vertex, of DXGI format `format`, land in
/// VGPR `first_vgpr` on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input {
    /// The semantic its signature element names, name and index.
    pub semantic: String,
    /// The VGPR of component x.
    pub first_vgpr: u8,
    /// The components the shader uses, x in bit 0.
    pub used: u8,
    /// A DXGI format [`fetch_format`] reads.
    pub format: u32,
    /// The vertex buffer slot.
    pub slot: u32,
    /// The byte offset in a vertex.
    pub offset: u32,
}

/// A vertex buffer slot a fetch reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FetchedSlot {
    /// The slot.
    pub slot: u32,
    /// The bytes of a vertex there the inputs read: the largest offset plus
    /// its format's bytes, which the bound stride must hold (F7).
    pub reads: u32,
}

/// The plan of a vertex shader's fetch (F4): its inputs in record order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetch {
    /// The inputs, one for each record entry, in its order.
    pub inputs: Vec<Input>,
    /// The slots they are on, each once, in the order they first name them.
    pub slots: Vec<FetchedSlot>,
}

/// How the fetch reads DXGI `format`, if it reads it.
pub fn fetch_format(format: u32) -> Option<Format> {
    match format {
        R32G32B32A32_FLOAT => Some(Format::Float32 { components: 4 }),
        R32G32B32_FLOAT => Some(Format::Float32 { components: 3 }),
        R32G32_FLOAT => Some(Format::Float32 { components: 2 }),
        R32_FLOAT => Some(Format::Float32 { components: 1 }),
        R16G16B16A16_FLOAT => Some(Format::Float16x4),
        R8G8B8A8_UNORM => Some(Format::Unorm8x4),
        R8G8B8A8_UINT => Some(Format::Uint8x4),
        _ => None,
    }
}

/// The components and bytes of `format`, if the fetch reads it.
pub fn format_shape(format: u32) -> Option<(u32, u32)> {
    fetch_format(format).map(|format| (u32::from(format.components()), format.bytes()))
}

impl Fetch {
    /// The plan as the interpreter and the lowering run it (F5): each
    /// input's VGPRs, used components, format, offset and buffer, the place
    /// of its slot in [`Fetch::slots`], and the system values of `record`, the
    /// record it was planned from.
    pub fn executable(&self, record: &InputRecord) -> anaconda_wave::fetch::Fetch {
        let buffer = |slot| self.slots.iter().position(|fetched| fetched.slot == slot);
        let inputs = self.inputs.iter().map(|input| anaconda_wave::fetch::Input {
            first_vgpr: input.first_vgpr,
            used: input.used,
            format: fetch_format(input.format).expect("a planned format is read"),
            offset: input.offset,
            // No more than the inputs, which are [`MAX_INPUTS`] at most.
            buffer: buffer(input.slot).expect("a planned slot is listed") as u8,
        });
        anaconda_wave::fetch::Fetch {
            inputs: inputs.collect(),
            vertex_id: record.vertex_id,
            instance_id: record.instance_id,
        }
    }
}

/// The fetch plan of `record`, whose signature is `signature`, from the
/// pipeline's input layout `elements` (none when the layout was not read,
/// F3): each entry joined by its signature element's semantic name,
/// compared without case, and index (F4). Elements no entry names are not
/// looked at. Checked in this order for each entry: `Unfed`, `Twice`,
/// `Class` (so an entry fed only by a per-instance desc is `Class`, not
/// `Unfed` or `Format`), `Format`, `Component`, `AppendAligned`, then
/// `Unaligned`.
pub fn plan(
    record: &InputRecord,
    signature: &[SignatureElement],
    elements: Option<&[InputElement]>,
) -> Result<Fetch, InputRefusal> {
    let elements = elements.ok_or(InputRefusal::Layout)?;
    let mut inputs: Vec<Input> = Vec::with_capacity(record.entries.len());
    let mut slots: Vec<FetchedSlot> = Vec::new();
    for entry in &record.entries {
        let signed = signature
            .iter()
            .find(|e| e.register == u32::from(entry.register));
        let unfed = |semantic| InputRefusal::Unfed {
            register: entry.register,
            semantic,
        };
        let signed = signed.ok_or_else(|| unfed(None))?;
        let semantic = format!("{}{}", signed.name, signed.index);
        let mut named = elements
            .iter()
            .filter(|e| e.index == signed.index && e.semantic.eq_ignore_ascii_case(&signed.name));
        let element = named.next().ok_or_else(|| unfed(Some(semantic.clone())))?;
        if named.next().is_some() {
            return Err(InputRefusal::Twice { semantic });
        }
        if element.class != PER_VERTEX || element.step != 0 {
            return Err(InputRefusal::Class {
                semantic,
                class: element.class,
                step: element.step,
            });
        }
        let (components, bytes) =
            format_shape(element.format).ok_or(InputRefusal::Format(element.format))?;
        if u32::from(entry.used) >> components != 0 {
            return Err(InputRefusal::Component {
                semantic,
                used: entry.used,
                format: element.format,
            });
        }
        // An aligned offset just below APPEND_ALIGNED would overflow.
        let end = match element.offset {
            APPEND_ALIGNED => return Err(InputRefusal::AppendAligned { semantic }),
            offset => match offset.checked_add(bytes) {
                Some(end) if offset % OFFSET_ALIGNMENT == 0 => end,
                _ => return Err(InputRefusal::Unaligned { semantic, offset }),
            },
        };
        match slots.iter_mut().find(|slot| slot.slot == element.slot) {
            Some(slot) => slot.reads = slot.reads.max(end),
            None => slots.push(FetchedSlot {
                slot: element.slot,
                reads: end,
            }),
        }
        inputs.push(Input {
            semantic,
            first_vgpr: entry.first_vgpr,
            used: entry.used,
            format: element.format,
            slot: element.slot,
            offset: element.offset,
        });
    }
    Ok(Fetch { inputs, slots })
}

/// The link pair: the call at dword 0 writes its return address there,
/// and the fetch leaves it so (F5).
const LINK_SGPRS: [u8; 2] = [4, 5];
/// The SGPRs below this the fetch may change, the link pair aside: what it
/// does to s0-s3, s6 and s7 is not known, so a read of one before a write
/// is `FetchReads`. It keeps s8 and up (assumed, F5).
const FETCH_SGPRS: u8 = 8;
/// How the names of the moves through an index in M0 start: what they
/// read or write is not an operand the scan can list.
const INDEXED_MOVES: [&str; 2] = ["s_movrel", "v_movrel"];
/// The one-lane write: it leaves every other lane of its VGPR as it was.
const WRITE_LANE: &str = "v_writelane_b32";
/// The row permutes, which leave a lane whose source is inactive as it
/// was unless op_sel sets `fi` or `bound_ctrl`.
const ROW_PERMUTES: [&str; 2] = ["v_permlane16_b32", "v_permlanex16_b32"];
/// A DPP16 row or bank mask that writes every row or bank.
const FULL_MASK: u8 = 0xf;

/// One register dword the scan follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Reg {
    Scc,
    M0,
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    Sgpr(u8),
    Vgpr(u8),
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Reg::Scc => f.write_str("scc"),
            Reg::M0 => f.write_str("m0"),
            Reg::VccLo => f.write_str("vcc_lo"),
            Reg::VccHi => f.write_str("vcc_hi"),
            Reg::ExecLo => f.write_str("exec_lo"),
            Reg::ExecHi => f.write_str("exec_hi"),
            Reg::Sgpr(n) => write!(f, "s{n}"),
            Reg::Vgpr(n) => write!(f, "v{n}"),
        }
    }
}

/// The register dwords operand value `value` names. Constants, TTMPs and
/// the read-only sources but `src_scc`, `src_vccz`, `src_execz` and
/// `src_lds_direct` (which reads M0) name none.
fn regs(value: &Value) -> Vec<Reg> {
    match *value {
        Value::Sgpr { first, count, .. } => (0..count).map(|n| Reg::Sgpr(first + n)).collect(),
        Value::Vgpr { first, count } => (0..count).map(|n| Reg::Vgpr(first + n)).collect(),
        Value::VgprList(ref list) => list.iter().map(|&n| Reg::Vgpr(n)).collect(),
        Value::Special { reg, count } => match reg {
            Special::VccLo if count > 1 => vec![Reg::VccLo, Reg::VccHi],
            Special::VccLo => vec![Reg::VccLo],
            Special::VccHi => vec![Reg::VccHi],
            Special::ExecLo if count > 1 => vec![Reg::ExecLo, Reg::ExecHi],
            Special::ExecLo => vec![Reg::ExecLo],
            Special::ExecHi => vec![Reg::ExecHi],
            Special::Vccz => vec![Reg::VccLo, Reg::VccHi],
            Special::Execz => vec![Reg::ExecLo, Reg::ExecHi],
            Special::M0 | Special::LdsDirect => vec![Reg::M0],
            Special::Scc => vec![Reg::Scc],
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

/// Whether `inst` is a MUBUF, MTBUF or MIMG instruction but a buffer write
/// [`LaneWrite`] names: one that writes its data VGPRs and reads none of
/// them, as a load does. An image write, and an atomic that returns, are
/// told wrong: a vertex's wave always stops at them, and the scan there.
fn loads_lanes(inst: &Instruction) -> bool {
    let buffer = matches!(inst.encoding, Encoding::Mubuf | Encoding::Mtbuf);
    let writes = buffer && LaneWrite::of(inst, base_name(inst.info.name)).is_ok();
    (buffer || inst.encoding == Encoding::Mimg) && !writes
}

/// What `inst`, named `name`, reads: its source operands, as the survey's
/// provenance pass takes them, and what it reads that no operand names
/// (SCC for a branch on it and the scalar operations that add or select
/// by it, VCC for a branch on it, M0 for interpolation and an allocation
/// request, the destination
/// of an opcode that adds it, `v_fmac_f32` and `v_interp_p2_f32`). EXEC read that
/// way is left out: every vector instruction reads it (F5). So is the word
/// a half-float, 16-bit shift, SDWA or odd `d16` load's result keeps of its
/// destination: one no path has written is as arbitrary on the console.
fn reads_of(inst: &Instruction, name: &str) -> Vec<Reg> {
    let mut read: Vec<Reg> = provenance::reads(inst, name)
        .filter(|(op, _)| !(loads_lanes(inst) && op.field == Field::Vdata))
        .flat_map(|(op, _)| regs(&op.value))
        .collect();
    let by_scc = [&provenance::READS_SCC[..], &SELECTS, &CONDITIONAL_COPIES];
    if by_scc.iter().any(|names| names.contains(&name)) {
        read.push(Reg::Scc);
    }
    match Control::of(inst, name) {
        Ok(Control::Branch {
            when: Condition::Scc(_),
            ..
        }) if inst.encoding == Encoding::Sopp => read.push(Reg::Scc),
        Ok(Control::Branch {
            when: Condition::VccZero(_),
            ..
        }) if inst.encoding == Encoding::Sopp => read.extend([Reg::VccLo, Reg::VccHi]),
        _ => {}
    }
    let third = lanewise(name).and_then(|(op, _)| op.third());
    if third == Some(Third::Destination) {
        read.extend(
            inst.operand(Field::Vdst)
                .into_iter()
                .flat_map(|op| regs(&op.value)),
        );
    }
    // An allocation request sends M0 (`Control::Alloc`).
    if matches!(Control::of(inst, name), Ok(Control::Alloc)) && inst.encoding == Encoding::Sopp {
        read.push(Reg::M0);
    }
    if interpolates(inst, name) {
        read.push(Reg::M0);
        // `v_interp_p2_f32` adds to its destination's value.
        if name == "v_interp_p2_f32" {
            read.extend(
                inst.operand(Field::Vdst)
                    .into_iter()
                    .flat_map(|op| regs(&op.value)),
            );
        }
    }
    read
}

/// What a path behind the call has written for certain on entry to a
/// case.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Written {
    /// The register dwords every path has written.
    regs: BTreeSet<Reg>,
    /// Whether some path has changed EXEC: a VGPR write then leaves the
    /// lanes it masks off holding what they held.
    exec_changed: bool,
}

impl Written {
    /// Joins `other` into this; whether anything changed.
    fn join(&mut self, other: &Written) -> bool {
        let before = self.clone();
        self.regs.retain(|reg| other.regs.contains(reg));
        self.exec_changed |= other.exec_changed;
        *self != before
    }

    /// After `inst`, named `name`, which runs. Only whole writes count: a
    /// conditional copy, a misaligned tuple and a VGPR write of some lanes
    /// write nothing for certain.
    fn after(&self, inst: &Instruction, name: &str) -> Written {
        let mut next = self.clone();
        let lanes_some = self.exec_changed || name == WRITE_LANE || moved_some(inst, name);
        let mut written = provenance::destinations(inst);
        if loads_lanes(inst) {
            written.extend(inst.operand(Field::Vdata));
        }
        if CONDITIONAL_COPIES.contains(&name) {
            written.clear();
        }
        let misaligned = |value: &Value| {
            matches!(
                value,
                Value::Sgpr {
                    misaligned: true,
                    ..
                }
            )
        };
        for op in written.into_iter().filter(|op| !misaligned(&op.value)) {
            for reg in regs(&op.value) {
                match reg {
                    Reg::ExecLo | Reg::ExecHi => next.exec_changed = true,
                    Reg::Vgpr(_) if lanes_some => continue,
                    _ => {}
                }
                next.regs.insert(reg);
            }
        }
        let exec_op = EXEC_OPS.iter().any(|(n, _, _)| *n == name);
        if exec_op || lanewise(name).is_some_and(|(_, writes_exec)| writes_exec) {
            next.exec_changed = true;
        }
        if exec_op || provenance::writes_scc(name) {
            next.regs.insert(Reg::Scc);
        }
        next
    }
}

/// Whether `inst`, named `name`, moves data across lanes in a way that can
/// leave some lanes of its VGPR destination as they were: DPP16 unless
/// every row and bank is written and an invalid source reads 0
/// (`bound_ctrl`), and the row permutes unless op_sel sets `fi` or
/// `bound_ctrl` (the lowering's `source0` and `permute_rows`).
fn moved_some(inst: &Instruction, name: &str) -> bool {
    match inst.modifiers {
        Modifiers::Dpp16(dpp) => {
            dpp.row_mask != FULL_MASK || dpp.bank_mask != FULL_MASK || !dpp.bound_ctrl
        }
        Modifiers::Vop3 { op_sel, .. } if ROW_PERMUTES.contains(&name) => {
            op_sel & (PERMLANE_FI | PERMLANE_BOUND_CTRL) == 0
        }
        _ => false,
    }
}

/// What the scan behind a vertex shader's call found (F5): each part is
/// one of its refusals, and EXEC is counted only.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BehindCall {
    /// Each instruction that reads s4 or s5 before some path writes it, or
    /// is `s_setpc_b64`, by dword, with its mnemonic.
    pub link_reads: BTreeMap<usize, &'static str>,
    /// Each instruction that names registers through M0, by dword, with
    /// its mnemonic.
    pub unchecked: BTreeMap<usize, &'static str>,
    /// The registers some path may read before it writes them: VCC, SCC,
    /// M0, s0-s3, s6, s7, and the VGPRs the fetch does not hand back but
    /// v0 (the vertex index, written for every vertex wave).
    pub fetch_reads: Vec<String>,
    /// The instructions that name EXEC as an operand they read before a
    /// write of it.
    pub exec_reads: usize,
}

impl BehindCall {
    /// The scan's refusal, the first of `LinkRead`, `LinkUnchecked` and
    /// `FetchReads` that it found, or none.
    pub fn result(&self) -> Result<(), InputRefusal> {
        if let Some((&at, &mnemonic)) = self.link_reads.iter().next() {
            return Err(InputRefusal::LinkRead { at, mnemonic });
        }
        if let Some((&at, &mnemonic)) = self.unchecked.iter().next() {
            return Err(InputRefusal::LinkUnchecked { at, mnemonic });
        }
        if !self.fetch_reads.is_empty() {
            return Err(InputRefusal::FetchReads {
                registers: self.fetch_reads.clone(),
            });
        }
        Ok(())
    }
}

/// The scan as a survey part: each refusal's count, the registers read
/// before written, or `passes`; then the EXEC reads.
impl fmt::Display for BehindCall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts = Vec::new();
        for (name, count) in [
            ("LinkRead", self.link_reads.len()),
            ("LinkUnchecked", self.unchecked.len()),
        ] {
            if count != 0 {
                parts.push(format!("{name} x{count}"));
            }
        }
        if !self.fetch_reads.is_empty() {
            parts.push(format!("FetchReads {}", self.fetch_reads.join(" ")));
        }
        if parts.is_empty() {
            parts.push("passes".to_string());
        }
        if self.exec_reads != 0 {
            parts.push(format!("exec read x{}", self.exec_reads));
        }
        f.write_str(&parts.join("; "))
    }
}

/// The VGPRs that hold something known after the fetch: the record's
/// entries, v0 (the vertex index) and, with `SV_InstanceID`, v3.
fn kept_vgprs(record: &InputRecord) -> u32 {
    let instance = if record.instance_id {
        1 << INSTANCE_ID_VGPR
    } else {
        0
    };
    record.entry_vgprs() | 1 << VERTEX_ID_VGPR | instance
}

/// Whether a read of `reg` before a write is `FetchReads`, given the VGPRs
/// `kept`.
fn fetch_may_change(reg: Reg, kept: u32) -> bool {
    match reg {
        Reg::Scc | Reg::M0 | Reg::VccLo | Reg::VccHi => true,
        Reg::ExecLo | Reg::ExecHi => false,
        Reg::Sgpr(n) => n < FETCH_SGPRS && !LINK_SGPRS.contains(&n),
        Reg::Vgpr(n) => kept.checked_shr(u32::from(n)).unwrap_or(0) & 1 == 0,
    }
}

/// The scan behind the call (F5) of a vertex shader whose fetch hands back
/// `record`, over `cases` (the worklist's, `emit::reach`): none
/// when dword 0 is not `s_swappc_b64`. It walks what lowering reaches from
/// the call's return point: from each case that does not stop every wave
/// to its successors. `LinkRead` and `LinkUnchecked` look at every case it
/// reaches; `FetchReads` and the EXEC count only at those that run, in one
/// forward pass that carries what every path has written.
pub(crate) fn behind_call(
    cases: &BTreeMap<usize, Reached>,
    record: &InputRecord,
) -> Option<BehindCall> {
    let call = cases.get(&0)?;
    let named = call
        .case
        .inst
        .as_ref()
        .map(|inst| base_name(inst.info.name));
    if named != Some(CALL_REGISTER) {
        return None;
    }
    let kept = kept_vgprs(record);
    let mut found = BehindCall::default();
    let mut fetch_reads = BTreeSet::new();
    let mut exec_reads = BTreeSet::new();
    let mut entry: BTreeMap<usize, Written> = call
        .successors
        .iter()
        .map(|&to| (to, Written::default()))
        .collect();
    let mut work: Vec<usize> = entry.keys().copied().collect();
    while let Some(at) = work.pop() {
        let (Some(reached), Some(written)) = (cases.get(&at), entry.get(&at)) else {
            continue;
        };
        // A word that does not decode ends the path: nothing runs there.
        let Some(inst) = &reached.case.inst else {
            continue;
        };
        let name = base_name(inst.info.name);
        let read = reads_of(inst, name);
        // A read of the pair after every path wrote it reads the shader's
        // own value, not the link (run 116: the 0x6b0 vertex shader).
        let link = read.iter().any(|reg| {
            matches!(reg, Reg::Sgpr(n) if LINK_SGPRS.contains(n)) && !written.regs.contains(reg)
        });
        // Dword 0 reached again would fetch again, and the lowering takes
        // the vertex index from v0 as it is then, not as launched.
        if link || name == JUMP_REGISTER || at == 0 {
            found.link_reads.insert(at, inst.info.name);
        }
        if INDEXED_MOVES.iter().any(|start| name.starts_with(start)) {
            found.unchecked.insert(at, inst.info.name);
        }
        // It stops every wave: it reads nothing, and lowering goes no
        // further.
        if reached.case.always {
            continue;
        }
        for &reg in read.iter().filter(|reg| !written.regs.contains(reg)) {
            match reg {
                Reg::ExecLo | Reg::ExecHi => {
                    exec_reads.insert(at);
                }
                _ if fetch_may_change(reg, kept) => {
                    fetch_reads.insert(reg);
                }
                _ => {}
            }
        }
        let after = written.after(inst, name);
        for &to in &reached.successors {
            let changed = match entry.entry(to) {
                Entry::Vacant(new) => {
                    new.insert(after.clone());
                    true
                }
                Entry::Occupied(mut old) => old.get_mut().join(&after),
            };
            if changed {
                work.push(to);
            }
        }
    }
    found.fetch_reads = fetch_reads.iter().map(Reg::to_string).collect();
    found.exec_reads = exec_reads.len();
    Some(found)
}

#[cfg(test)]
mod tests;
