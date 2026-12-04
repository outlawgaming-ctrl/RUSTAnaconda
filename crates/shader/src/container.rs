//! The console's shader container (design.md §3 shaders, §5 step 5): from
//! the bytes the title hands pipeline creation to the program's dwords.
//!
//! The title's shaders are DXBC containers, the PC's format, whose `DXIL`
//! part holds no bitcode. After that part's program header comes a table of
//! the console compiler's own blocks (`XDAT`): each row is a type, an offset
//! from the part's first byte and a size. One block (`XBCH`) is the console
//! shader, zlib-packed. Unpacked it is an `FSSM` record: a header, then a
//! payload whose offsets count from the payload's first byte. The payload
//! has a slot per hardware stage, unset but for the stage the shader runs
//! as, and that slot names a record that starts with where the code is and
//! how long.
//!
//! The code opens with six dwords that are not the program: two VOP3
//! `v_nop`s whose third source names a literal, so each is three dwords
//! long and carries 64 bits the compiler chose (the program's identity).
//! The program starts after them, which is where [`read`] starts it:
//! branches are relative, so nothing in it counts from the code's start.
//!
//! Every layout here was read off the shaders one real title embeds (a
//! vertex and nine pixel shaders), on the player's machine; none comes from
//! another project. Each layer's tag, the two console versions and the
//! shapes [`read`] relies on are checked, and one those shaders did not show
//! is an error that names it ([`ContainerError`]), never a guess. Fields
//! [`read`] has no use for are not read, and blocks and parts it does not
//! need are stepped over by the sizes their tables give.

use crate::{ColourTarget, DrawError, Launch, Linkage, Lowered, Stop, PARAMETERS_OUT};
use anaconda_rdna::layout::{vop3, vop3_sources, LITERAL};
use anaconda_wave::export::ColourFormat;
use std::fmt::{self, Write};

/// A DXBC container's tag.
const DXBC_TAG: u32 = u32::from_le_bytes(*b"DXBC");
/// Where a DXBC container keeps its size in bytes; the tag, a 16-byte
/// digest and the version come before it.
const DXBC_SIZE_AT: u64 = 24;
/// Where it keeps the number of its parts; their offsets follow.
const DXBC_PARTS_AT: u64 = 28;
/// The bytes of a part's tag and size, before its data.
const PART_HEADER: u64 = 8;
/// Where a part, a block table row and both console headers keep their
/// second dword: a part's size, a row's offset, the header's version.
const SECOND_DWORD: u64 = 4;
/// The tag of the part that holds the program, and of the program header
/// inside it.
const DXIL_TAG: u32 = u32::from_le_bytes(*b"DXIL");
/// Where the `DXIL` part's program header keeps its tag.
const PROGRAM_TAG_AT: u64 = 8;
/// The bytes of the program header; the console's block table follows.
const PROGRAM_HEADER: u64 = 24;

/// The block table's tag.
const XDAT_TAG: u32 = u32::from_le_bytes(*b"XDAT");
/// The bytes of the table's tag, row count and row bytes, before its rows.
const XDAT_HEADER: u64 = 12;
/// The bytes of a row: type, offset and size.
const XDAT_ROW: u64 = 12;
/// Where the table keeps the bytes of its rows, and a row its block's size.
const THIRD_DWORD: u64 = 8;
/// The row type of the packed console shader.
const XDAT_PACKED_SHADER: u32 = 0x0d;

/// The packed shader block's tag.
const XBCH_TAG: u32 = u32::from_le_bytes(*b"XBCH");
/// The one block version seen.
const XBCH_VERSION: u32 = 3;
/// The bytes of the block's tag, version, packed size and unpacked size,
/// before the zlib stream.
const XBCH_HEADER: u64 = 24;
/// Where the block keeps its packed size.
const XBCH_PACKED_AT: u64 = 8;
/// Where it keeps its unpacked size.
const XBCH_UNPACKED_AT: u64 = 16;
/// The most bytes a deflate stream gives for each of its own, rounded up.
const MAX_INFLATE_RATIO: u64 = 1032;

/// The unpacked shader's tag.
const FSSM_TAG: u32 = u32::from_le_bytes(*b"FSSM");
/// The one record version seen.
const FSSM_VERSION: u32 = 0x101;
/// The bytes of the record's tag, version and payload size, before the
/// payload.
const FSSM_HEADER: u64 = 16;
/// Where the record keeps its payload size.
const FSSM_SIZE_AT: u64 = 8;
/// Where the payload keeps its first hardware stage slot.
const STAGE_SLOTS_AT: u64 = 8;
/// The slots.
pub const STAGE_SLOTS: usize = 12;
/// The bytes of a slot, and of each field of the record it names: the
/// code's offset, then its size.
const QWORD: u64 = 8;
/// What a slot with no stage holds.
const NO_STAGE: u64 = 0xdead_beef_dead_beef;

/// Bytes in a dword.
const DWORD: usize = 4;
/// Dwords of one identity instruction: a VOP3 instruction and its literal.
const IDENTITY_GROUP: usize = 3;
/// The dwords ahead of the program: two identity instructions.
pub const IDENTITY_DWORDS: usize = 2 * IDENTITY_GROUP;
/// `v_nop`'s opcode in VOP3.
const VOP3_NOP: u32 = 0x180;

/// The step limit [`report`] lowers with: it reads only what stops a
/// wave, so no wave runs to it.
const REPORT_STEP_LIMIT: u32 = u32::MAX;

/// A console shader out of its container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsoleShader {
    /// The hardware stage slot that holds the shader. Slot 4 held every
    /// vertex shader seen and slot 5 every pixel shader.
    pub hardware_stage: usize,
    /// The dwords ahead of the program, which tell one program from
    /// another.
    pub identity: [u32; IDENTITY_DWORDS],
    /// The program from its first instruction, with whatever padding the
    /// compiler put after its end.
    pub program: Vec<u32>,
}

/// Why a container gives no shader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContainerError {
    /// `what` needs `len` bytes at `offset` of the layer it is in, which
    /// ends before that.
    Truncated {
        /// What was being read.
        what: &'static str,
        /// Its offset in its layer.
        offset: u64,
        /// Its length in bytes.
        len: u64,
    },
    /// `what` holds `found`, which no shader seen had there.
    Unexpected {
        /// What was read.
        what: &'static str,
        /// What it held.
        found: u64,
    },
    /// The container has no `what`.
    Missing(&'static str),
    /// The packed shader is no zlib stream of the size it declares.
    Inflate {
        /// The unpacked size it declares.
        declared: u64,
    },
    /// The hardware stage slots in use, when that is not exactly one.
    Stages(Vec<usize>),
}

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContainerError::Truncated { what, offset, len } => write!(
                f,
                "{what}: needs {len:#x} bytes at offset {offset:#x}, past the end"
            ),
            ContainerError::Unexpected { what, found } => {
                write!(f, "{what} is {found:#x}, which no shader seen had")
            }
            ContainerError::Missing(what) => write!(f, "the container has no {what}"),
            ContainerError::Inflate { declared } => write!(
                f,
                "the packed shader is no zlib stream of the {declared:#x} bytes it declares"
            ),
            ContainerError::Stages(slots) => write!(
                f,
                "hardware stage slots {slots:?} are in use; exactly one is expected"
            ),
        }
    }
}

impl std::error::Error for ContainerError {}

/// Reads the console shader out of `container`, the bytes a pipeline's
/// stage names.
pub fn read(container: &[u8]) -> Result<ConsoleShader, ContainerError> {
    let shader = unpack(packed_shader(dxil_part(container)?)?)?;
    let (hardware_stage, code) = stage_code(&shader)?;
    let (identity, program) = program(code)?;
    Ok(ConsoleShader {
        hardware_stage,
        identity,
        program,
    })
}

/// One line on how the translator takes `container`: where its program
/// is and what in it stops a wave, by mnemonic and count, or why it gives
/// no program. For the run log, as each pipeline is made. With it, when
/// `surveyed` and the program is read, a second line for the log's one
/// mention of each distinct shader: what the program holds behind those
/// stops ([`crate::survey`]), in counts. That is a second pass over the
/// program, so it is made only when asked for.
pub fn report(container: &[u8], surveyed: bool) -> (String, Option<String>) {
    let shader = match read(container) {
        Ok(shader) => shader,
        Err(error) => return (format!("not read: {error}"), None),
    };
    let lowered = crate::lower(&shader.program, REPORT_STEP_LIMIT);
    let place = format!(
        "hardware stage {}, {} dwords, ",
        shader.hardware_stage,
        shader.program.len(),
    );
    let mut line = format!(
        "{place}{} instructions lowered, ",
        lowered.cost.instructions
    );
    let stops = lowered.stops_by_name();
    if stops.is_empty() {
        line += "runs whole";
    } else {
        line += "stops at:";
        for (name, count) in stops {
            let _ = write!(line, " {name} x{count}");
        }
    }
    let survey = surveyed.then(|| format!("survey: {place}{}", crate::survey(&shader.program)));
    (line, survey)
}

/// The launch map the title's first shaders show (docs/shader-draw-form.md
/// §4): the vertex index in v0.
const VERTEX_INDEX: u8 = 0;

/// A draw entry (docs/shader-draw-form.md §8 step 6) as [`draw_entries`]
/// makes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrawEntry {
    /// The entry's HLSL ([`Lowered::vertex`] or [`Lowered::pixel`]).
    pub hlsl: String,
    /// The program's stop table ([`Lowered::stops`]): what each of the
    /// entry's `stops` buffer slots after the first two counts, in order.
    pub stops: Vec<Stop>,
}

/// The draw entries (docs/shader-draw-form.md §8 step 6) of a graphics
/// pipeline's vertex and pixel `containers`, whose colour slot `n` draws to
/// render target `n` of export format `targets[n]`: each entry, or why it
/// is not made.
// shortcut: the launch map, a one-to-one attribute linkage and slot `n` to
// target `n` are assumed, not read from the console's pipeline state; read
// them when a real shader needs them (§8 step 7).
pub fn draw_entries(
    vertex: &[u8],
    pixel: &[u8],
    targets: &[ColourFormat],
) -> (Result<DrawEntry, String>, Result<DrawEntry, String>) {
    let lane = |container: &[u8]| {
        read(container)
            .map(|shader| crate::lower_lane(&shader.program, REPORT_STEP_LIMIT))
            .map_err(|error| format!("not read: {error}"))
    };
    let vertex = lane(vertex);
    // The pixel takes in what the vertex hands on (`Linkage::handed_on`).
    let handed_on = vertex.as_ref().ok().map(Lowered::handed_on);
    let vertex = vertex.and_then(|lowered| {
        let launch = Launch {
            vertex_index: Some(VERTEX_INDEX),
        };
        entry(lowered.vertex(&launch), &lowered)
    });
    let pixel = lane(pixel).and_then(|lowered| {
        let linkage = Linkage {
            parameters: (0..PARAMETERS_OUT as u8).collect(),
            handed_on,
        };
        let targets: Vec<_> = (0u8..)
            .zip(targets)
            .map(|(n, &format)| ColourTarget {
                slot: n,
                target: n,
                format,
            })
            .collect();
        entry(lowered.pixel(&linkage, &targets), &lowered)
    });
    (vertex, pixel)
}

/// The entry of `lowered` whose HLSL is `hlsl`, or why it is not made.
fn entry(hlsl: Result<String, DrawError>, lowered: &Lowered) -> Result<DrawEntry, String> {
    let hlsl = hlsl.map_err(|e| format!("not made: {e}"))?;
    Ok(DrawEntry {
        hlsl,
        stops: lowered.stops().to_vec(),
    })
}

/// One line on [`draw_entries`]' `vertex` and `pixel`: whether each entry
/// is made, or why not.
pub fn draw_line<T>(vertex: &Result<T, String>, pixel: &Result<T, String>) -> String {
    let said = |entry: &Result<T, String>| match entry {
        Ok(_) => "made".to_string(),
        Err(why) => why.clone(),
    };
    format!(
        "draw entries: vertex {}, pixel {}",
        said(vertex),
        said(pixel)
    )
}

/// `len` bytes at `offset` of `bytes`. Every read goes through here, so a
/// short or hostile container is an error, never a panic.
fn slice<'a>(
    bytes: &'a [u8],
    offset: u64,
    len: u64,
    what: &'static str,
) -> Result<&'a [u8], ContainerError> {
    let range = usize::try_from(offset)
        .ok()
        .zip(usize::try_from(len).ok())
        .and_then(|(start, len)| Some(start..start.checked_add(len)?));
    range
        .and_then(|range| bytes.get(range))
        .ok_or(ContainerError::Truncated { what, offset, len })
}

fn u32_at(bytes: &[u8], offset: u64, what: &'static str) -> Result<u32, ContainerError> {
    let field = slice(bytes, offset, 4, what)?;
    Ok(u32::from_le_bytes(field.try_into().expect("four bytes")))
}

fn u64_at(bytes: &[u8], offset: u64, what: &'static str) -> Result<u64, ContainerError> {
    let field = slice(bytes, offset, 8, what)?;
    Ok(u64::from_le_bytes(field.try_into().expect("eight bytes")))
}

/// An error unless `found` is `expected`.
fn expect(what: &'static str, found: u64, expected: u64) -> Result<(), ContainerError> {
    if found == expected {
        Ok(())
    } else {
        Err(ContainerError::Unexpected { what, found })
    }
}

/// The data of the DXBC container's `DXIL` part.
fn dxil_part(container: &[u8]) -> Result<&[u8], ContainerError> {
    let tag = u32_at(container, 0, "container tag")?;
    expect("container tag", tag.into(), DXBC_TAG.into())?;
    let size = u32_at(container, DXBC_SIZE_AT, "container size")?;
    let container = slice(container, 0, size.into(), "container")?;
    let parts = u32_at(container, DXBC_PARTS_AT, "part count")?;
    for part in 0..u64::from(parts) {
        let at = DXBC_PARTS_AT + (1 + part) * DWORD as u64;
        let offset = u64::from(u32_at(container, at, "part offset")?);
        let tag = u32_at(container, offset, "part tag")?;
        let size = u32_at(container, offset + SECOND_DWORD, "part size")?;
        if tag == DXIL_TAG {
            return slice(container, offset + PART_HEADER, size.into(), "DXIL part");
        }
    }
    Err(ContainerError::Missing("DXIL part"))
}

/// The packed shader block of a `DXIL` part's block table.
fn packed_shader(dxil: &[u8]) -> Result<&[u8], ContainerError> {
    let tag = u32_at(dxil, PROGRAM_TAG_AT, "program tag")?;
    expect("program tag", tag.into(), DXIL_TAG.into())?;
    // A PC shader has its bitcode here and is refused by this tag.
    let table = slice(dxil, PROGRAM_HEADER, XDAT_HEADER, "block table")?;
    expect(
        "block table tag",
        u32_at(table, 0, "block table tag")?.into(),
        XDAT_TAG.into(),
    )?;
    let rows = u64::from(u32_at(table, SECOND_DWORD, "block count")?);
    let row_bytes = u32_at(table, THIRD_DWORD, "block table size")?;
    expect("block table size", row_bytes.into(), rows * XDAT_ROW)?;

    let mut packed = None;
    for row in 0..rows {
        let at = PROGRAM_HEADER + XDAT_HEADER + row * XDAT_ROW;
        if u32_at(dxil, at, "block type")? != XDAT_PACKED_SHADER {
            continue;
        }
        let offset = u32_at(dxil, at + SECOND_DWORD, "block offset")?;
        let size = u32_at(dxil, at + THIRD_DWORD, "block size")?;
        let block = slice(dxil, offset.into(), size.into(), "packed shader block")?;
        if packed.replace(block).is_some() {
            return Err(ContainerError::Unexpected {
                what: "a second packed shader block's row",
                found: row,
            });
        }
    }
    packed.ok_or(ContainerError::Missing("packed shader block"))
}

/// The shader a packed shader block inflates to.
fn unpack(block: &[u8]) -> Result<Vec<u8>, ContainerError> {
    let tag = u32_at(block, 0, "packed shader tag")?;
    expect("packed shader tag", tag.into(), XBCH_TAG.into())?;
    let version = u32_at(block, SECOND_DWORD, "packed shader version")?;
    expect("packed shader version", version.into(), XBCH_VERSION.into())?;
    let packed = u64_at(block, XBCH_PACKED_AT, "packed size")?;
    let unpacked = u64_at(block, XBCH_UNPACKED_AT, "unpacked size")?;
    let stream = slice(block, XBCH_HEADER, packed, "packed shader")?;
    // No stream inflates to more than this, so a declared size past it is
    // wrong, and as the limit it would let a hostile stream fill memory.
    let limit = usize::try_from(unpacked)
        .ok()
        .filter(|_| unpacked <= packed.saturating_mul(MAX_INFLATE_RATIO))
        .ok_or(ContainerError::Unexpected {
            what: "unpacked size",
            found: unpacked,
        })?;
    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(stream, limit)
        .ok()
        .filter(|shader| shader.len() == limit)
        .ok_or(ContainerError::Inflate { declared: unpacked })
}

/// The hardware stage slot an unpacked shader uses, and that stage's code.
fn stage_code(shader: &[u8]) -> Result<(usize, &[u8]), ContainerError> {
    let tag = u32_at(shader, 0, "shader tag")?;
    expect("shader tag", tag.into(), FSSM_TAG.into())?;
    let version = u32_at(shader, SECOND_DWORD, "shader version")?;
    expect("shader version", version.into(), FSSM_VERSION.into())?;
    let size = u64_at(shader, FSSM_SIZE_AT, "payload size")?;
    let payload = slice(shader, FSSM_HEADER, size, "payload")?;
    expect(
        "payload size",
        size,
        shader.len() as u64 - FSSM_HEADER, // the slice above fits
    )?;

    let mut used = Vec::new();
    for slot in 0..STAGE_SLOTS {
        let at = STAGE_SLOTS_AT + slot as u64 * QWORD;
        let record = u64_at(payload, at, "hardware stage slot")?;
        if record != NO_STAGE {
            used.push((slot, record));
        }
    }
    let &[(slot, record)] = used.as_slice() else {
        return Err(ContainerError::Stages(
            used.into_iter().map(|(slot, _)| slot).collect(),
        ));
    };
    let offset = u64_at(payload, record, "code offset")?;
    let len = u64_at(
        payload,
        record.saturating_add(QWORD), // saturated, it is past any payload
        "code size",
    )?;
    Ok((slot, slice(payload, offset, len, "code")?))
}

/// A stage's code as its identity and its program.
fn program(code: &[u8]) -> Result<([u32; IDENTITY_DWORDS], Vec<u32>), ContainerError> {
    expect(
        "code size (in whole dwords, the rest)",
        (code.len() % DWORD) as u64,
        0,
    )?;
    let mut dwords = code
        .chunks_exact(DWORD)
        .map(|dword| u32::from_le_bytes(dword.try_into().expect("four bytes")));
    let mut identity = [0; IDENTITY_DWORDS];
    for dword in &mut identity {
        *dword = dwords.next().ok_or(ContainerError::Truncated {
            what: "identity",
            offset: 0,
            len: (IDENTITY_DWORDS * DWORD) as u64,
        })?;
    }
    for group in identity.chunks_exact(IDENTITY_GROUP) {
        let nop = vop3::PREFIX.matches(group[0]) && vop3::OPCODE.get(group[0]) == VOP3_NOP;
        if !nop {
            return Err(ContainerError::Unexpected {
                what: "an identity instruction",
                found: group[0].into(),
            });
        }
        // Only the third source names a literal: one in the first two
        // would make the instruction longer than its three dwords.
        let sources = vop3_sources::SRC.map(|source| source.get(group[1]) == u32::from(LITERAL));
        if sources != [false, false, true] {
            return Err(ContainerError::Unexpected {
                what: "an identity instruction's sources",
                found: group[1].into(),
            });
        }
    }
    Ok((identity, dwords.collect()))
}

#[cfg(test)]
mod tests;
