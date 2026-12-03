//! `anaconda-pm4`: the console GPU's command packets, headless (§3, §5
//! step 3).
//!
//! The console's GPU is RDNA2-class, and its command processor reads PM4
//! packets from command buffers the title fills. [`Packets`] walks a buffer
//! one packet at a time. Every packet's length comes from its header, so the
//! walk never loses its place; [`Packet::Other`] is a packet this reader does
//! not decode yet, which the translator must refuse rather than skip.
//!
//! Synchronisation is exact: a [`WaitRegMem`] is met only by its own
//! comparison, and the reserved comparison is a decode error, never "met".

use std::fmt;

pub mod fences;
pub mod run;

/// `NOP`: filler, or data the driver embeds in the stream.
const OP_NOP: u8 = 0x10;
/// `WAIT_REG_MEM`: block until a register or memory value compares true.
const OP_WAIT_REG_MEM: u8 = 0x3c;
/// `INDIRECT_BUFFER`: run another command buffer, then come back.
const OP_INDIRECT_BUFFER: u8 = 0x3f;
/// `RELEASE_MEM`: at the end of the work before it, write a fence value.
const OP_RELEASE_MEM: u8 = 0x49;
/// `INDEX_BUFFER_SIZE`: how many indices the buffer of an offset draw holds.
const OP_INDEX_BUFFER_SIZE: u8 = 0x13;
/// `INDEX_BASE`: the address of the index buffer of an offset draw.
const OP_INDEX_BASE: u8 = 0x26;
/// `DRAW_INDEX_2`: a draw from the index buffer the packet names.
const OP_DRAW_INDEX_2: u8 = 0x27;
/// `INDEX_TYPE`: the size of the indices of later draws.
const OP_INDEX_TYPE: u8 = 0x2a;
/// `DRAW_INDEX_AUTO`: a draw of vertices 0, 1, 2 and on, with no index
/// buffer.
const OP_DRAW_INDEX_AUTO: u8 = 0x2d;
/// `NUM_INSTANCES`: the instances of later draws.
const OP_NUM_INSTANCES: u8 = 0x2f;
/// `DRAW_INDEX_OFFSET_2`: a draw from the `INDEX_BASE` buffer, from an
/// offset into it.
const OP_DRAW_INDEX_OFFSET_2: u8 = 0x35;
/// `SET_CONFIG_REG`.
const OP_SET_CONFIG_REG: u8 = 0x68;
/// `SET_CONTEXT_REG`.
const OP_SET_CONTEXT_REG: u8 = 0x69;
/// `SET_SH_REG`.
const OP_SET_SH_REG: u8 = 0x76;
/// `SET_UCONFIG_REG`.
const OP_SET_UCONFIG_REG: u8 = 0x79;

/// The register spaces the `SET_*_REG` packets write, by byte address of
/// their first register.
const CONFIG_REG_BASE: u32 = 0x8000;
const SH_REG_BASE: u32 = 0xb000;
const CONTEXT_REG_BASE: u32 = 0x2_8000;
const UCONFIG_REG_BASE: u32 = 0x3_0000;

/// The draw initiator's source select: indices read from memory, or made
/// from 0 on.
const SOURCE_DMA: u32 = 0;
const SOURCE_AUTO_INDEX: u32 = 2;
/// The draw initiator's `USE_OPAQUE`: the count comes from stream output.
const USE_OPAQUE: u32 = 1 << 6;

/// `VGT_PRIMITIVE_TYPE`, by byte address: what later draws draw, as a
/// `DI_PT_*` value (1 points, 2 lines, 4 triangles, 6 a triangle strip,
/// 0x11 rectangles, and others).
pub const PRIMITIVE_TYPE: u32 = 0x3_0908;

/// Bytes in a dword: register offsets in packets count dwords.
const DWORD: u32 = 4;

/// One decoded packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Packet<'a> {
    /// A type-2 filler dword or a `NOP` and its body.
    Nop,
    /// Consecutive registers written from `first` (a byte address).
    SetRegisters { first: u32, values: &'a [u32] },
    /// Block until a value compares true.
    Wait(WaitRegMem),
    /// Write a fence value once the work before it is done.
    Release(ReleaseMem),
    /// Run `dwords` dwords of commands at `address`, then come back.
    IndirectBuffer { address: u64, dwords: u32 },
    /// The address of the index buffer of later offset draws.
    IndexBase(u64),
    /// How many indices that buffer holds.
    IndexBufferSize(u32),
    /// The size of the indices of later draws.
    IndexType(IndexType),
    /// The instances of later draws.
    Instances(u32),
    /// A draw.
    Draw(Draw),
    /// A type-3 packet not decoded yet: the translator refuses it.
    Other { opcode: u8, body: &'a [u32] },
}

/// The size of an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexType {
    U16,
    U32,
    U8,
}

impl IndexType {
    /// Bytes in an index.
    pub fn bytes(self) -> u64 {
        match self {
            IndexType::U8 => 1,
            IndexType::U16 => 2,
            IndexType::U32 => 4,
        }
    }
}

/// A draw of `count` vertices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Draw {
    pub count: u32,
    pub indices: Indices,
}

/// Where a draw's vertex indices come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Indices {
    /// 0, 1, 2 and on.
    Auto,
    /// The buffer at `address`, which holds `max` indices.
    Buffer { address: u64, max: u32 },
    /// The `INDEX_BASE` buffer from index `offset` on, of which `max`
    /// may be read.
    Offset { offset: u32, max: u32 },
}

/// What a wait polls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Poll {
    /// A register, by byte address.
    Register(u32),
    /// A dword in memory, by GPU address.
    Memory(u64),
}

/// How a polled value is compared with the reference, after masking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compare {
    Always,
    Less,
    LessEqual,
    Equal,
    NotEqual,
    GreaterEqual,
    Greater,
}

/// A `WAIT_REG_MEM`: blocks until `(value & mask) compare reference`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitRegMem {
    pub poll: Poll,
    pub compare: Compare,
    pub reference: u32,
    pub mask: u32,
}

impl WaitRegMem {
    /// Whether `value`, as polled, ends the wait.
    pub fn met(&self, value: u32) -> bool {
        let (v, r) = (value & self.mask, self.reference);
        match self.compare {
            Compare::Always => true,
            Compare::Less => v < r,
            Compare::LessEqual => v <= r,
            Compare::Equal => v == r,
            Compare::NotEqual => v != r,
            Compare::GreaterEqual => v >= r,
            Compare::Greater => v > r,
        }
    }
}

/// The value a `RELEASE_MEM` writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseData {
    /// Nothing is written: the release only orders work.
    None,
    /// The low dword of the data.
    Value32(u32),
    /// Both dwords of the data.
    Value64(u64),
}

/// A `RELEASE_MEM`: once the work before it is done, write `data` at
/// `address`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseMem {
    /// The event that ends the work it waits for.
    pub event: u8,
    pub address: u64,
    pub data: ReleaseData,
}

/// Why a buffer could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pm4Error {
    /// A packet's body runs past the end of the buffer.
    Truncated { at: usize, needs: usize },
    /// A type-1 header, which no RDNA2 command processor takes.
    Type1 { at: usize, header: u32 },
    /// A field holds a value the packet reserves.
    Reserved {
        at: usize,
        opcode: u8,
        field: &'static str,
        value: u32,
    },
    /// A packet's body is shorter than its opcode needs.
    Short {
        at: usize,
        opcode: u8,
        dwords: usize,
    },
}

impl fmt::Display for Pm4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Pm4Error::Truncated { at, needs } => {
                write!(
                    f,
                    "the packet at dword {at} needs {needs} dwords past the end"
                )
            }
            Pm4Error::Type1 { at, header } => {
                write!(f, "a type-1 header {header:#010x} at dword {at}")
            }
            Pm4Error::Reserved {
                at,
                opcode,
                field,
                value,
            } => write!(
                f,
                "packet {opcode:#04x} at dword {at}: {field} {value} is reserved"
            ),
            Pm4Error::Short { at, opcode, dwords } => write!(
                f,
                "packet {opcode:#04x} at dword {at} has a {dwords}-dword body, too short"
            ),
        }
    }
}

impl std::error::Error for Pm4Error {}

/// Walks a command buffer packet by packet; each item is the packet's dword
/// offset and the packet. It stops after the first error.
pub struct Packets<'a> {
    words: &'a [u32],
    at: usize,
    failed: bool,
}

impl<'a> Packets<'a> {
    /// The packets of `words`, from the first.
    pub fn new(words: &'a [u32]) -> Packets<'a> {
        Packets {
            words,
            at: 0,
            failed: false,
        }
    }
}

impl<'a> Iterator for Packets<'a> {
    type Item = Result<(usize, Packet<'a>), Pm4Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed || self.at >= self.words.len() {
            return None;
        }
        let at = self.at;
        let read = read(self.words, at);
        match &read {
            Ok((len, _)) => self.at += len,
            Err(_) => self.failed = true,
        }
        Some(read.map(|(_, p)| (at, p)))
    }
}

/// The packet at dword `at` and its length in dwords, header included.
fn read(words: &[u32], at: usize) -> Result<(usize, Packet<'_>), Pm4Error> {
    let header = words[at];
    match header >> 30 {
        0 => {
            // Type 0: `count + 1` registers from a dword register offset.
            let body = body(words, at, header)?;
            let first = (header & 0xffff) * DWORD;
            Ok((
                body.len() + 1,
                Packet::SetRegisters {
                    first,
                    values: body,
                },
            ))
        }
        1 => Err(Pm4Error::Type1 { at, header }),
        2 => Ok((1, Packet::Nop)),
        _ => {
            let body = body(words, at, header)?;
            let opcode = (header >> 8) as u8;
            Ok((body.len() + 1, type3(at, opcode, body)?))
        }
    }
}

/// A type-0 or type-3 packet's body: `count + 1` dwords after the header.
fn body(words: &[u32], at: usize, header: u32) -> Result<&[u32], Pm4Error> {
    let len = ((header >> 16) & 0x3fff) as usize + 1;
    words
        .get(at + 1..at + 1 + len)
        .ok_or(Pm4Error::Truncated { at, needs: len + 1 })
}

fn type3(at: usize, opcode: u8, body: &[u32]) -> Result<Packet<'_>, Pm4Error> {
    let need = |dwords: usize| {
        (body.len() >= dwords).then_some(()).ok_or(Pm4Error::Short {
            at,
            opcode,
            dwords: body.len(),
        })
    };
    let reserved = |field, value| Pm4Error::Reserved {
        at,
        opcode,
        field,
        value,
    };
    Ok(match opcode {
        OP_NOP => Packet::Nop,
        OP_SET_CONFIG_REG | OP_SET_CONTEXT_REG | OP_SET_SH_REG | OP_SET_UCONFIG_REG => {
            need(2)?;
            let base = match opcode {
                OP_SET_CONFIG_REG => CONFIG_REG_BASE,
                OP_SET_CONTEXT_REG => CONTEXT_REG_BASE,
                OP_SET_SH_REG => SH_REG_BASE,
                _ => UCONFIG_REG_BASE,
            };
            Packet::SetRegisters {
                first: base + (body[0] & 0xffff) * DWORD,
                values: &body[1..],
            }
        }
        OP_WAIT_REG_MEM => {
            need(6)?;
            let compare = match body[0] & 0x7 {
                0 => Compare::Always,
                1 => Compare::Less,
                2 => Compare::LessEqual,
                3 => Compare::Equal,
                4 => Compare::NotEqual,
                5 => Compare::GreaterEqual,
                6 => Compare::Greater,
                f => return Err(reserved("compare function", f)),
            };
            let poll = if body[0] & 0x10 != 0 {
                Poll::Memory(address(body[1], body[2]))
            } else {
                Poll::Register((body[1] & 0xffff) * DWORD)
            };
            Packet::Wait(WaitRegMem {
                poll,
                compare,
                reference: body[3],
                mask: body[4],
            })
        }
        OP_RELEASE_MEM => {
            need(6)?;
            let data = match body[1] >> 29 {
                0 => ReleaseData::None,
                1 => ReleaseData::Value32(body[4]),
                2 => ReleaseData::Value64(u64::from(body[4]) | u64::from(body[5]) << 32),
                // shortcut: timestamps and GDS data are refused; decode
                // them when a title is seen to release them.
                d => return Err(reserved("data select", d)),
            };
            Packet::Release(ReleaseMem {
                event: (body[0] & 0x3f) as u8,
                address: address(body[2], body[3]),
                data,
            })
        }
        OP_INDIRECT_BUFFER => {
            need(3)?;
            Packet::IndirectBuffer {
                address: address(body[0], body[1]),
                dwords: body[2] & 0xf_ffff,
            }
        }
        OP_INDEX_BASE => {
            need(2)?;
            Packet::IndexBase(address(body[0], body[1]))
        }
        OP_INDEX_BUFFER_SIZE => {
            need(1)?;
            Packet::IndexBufferSize(body[0])
        }
        OP_INDEX_TYPE => {
            need(1)?;
            Packet::IndexType(match body[0] & 0x3 {
                0 => IndexType::U16,
                1 => IndexType::U32,
                2 => IndexType::U8,
                t => return Err(reserved("index type", t)),
            })
        }
        OP_NUM_INSTANCES => {
            need(1)?;
            Packet::Instances(body[0])
        }
        OP_DRAW_INDEX_2 | OP_DRAW_INDEX_AUTO | OP_DRAW_INDEX_OFFSET_2 => {
            let (count, initiator, source, indices) = match opcode {
                OP_DRAW_INDEX_2 => {
                    need(5)?;
                    let indices = Indices::Buffer {
                        address: address(body[1], body[2]),
                        max: body[0],
                    };
                    (body[3], body[4], SOURCE_DMA, indices)
                }
                OP_DRAW_INDEX_OFFSET_2 => {
                    need(4)?;
                    let indices = Indices::Offset {
                        offset: body[1],
                        max: body[0],
                    };
                    (body[2], body[3], SOURCE_DMA, indices)
                }
                _ => {
                    need(2)?;
                    (body[0], body[1], SOURCE_AUTO_INDEX, Indices::Auto)
                }
            };
            // shortcut: immediate indices and stream-output counts are
            // refused; decode them when a title is seen to draw so.
            if initiator & 0x3 != source {
                return Err(reserved("source select", initiator & 0x3));
            }
            if initiator & USE_OPAQUE != 0 {
                return Err(reserved("use opaque", 1));
            }
            Packet::Draw(Draw { count, indices })
        }
        _ => Packet::Other { opcode, body },
    })
}

/// A dword-aligned GPU address from its low and high dwords (48 bits; the
/// low two bits of the low dword are not address bits).
fn address(low: u32, high: u32) -> u64 {
    u64::from(low & !0x3) | u64::from(high & 0xffff) << 32
}

#[cfg(test)]
mod tests;
