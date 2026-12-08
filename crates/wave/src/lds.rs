//! The local data share (LDS) of a compute group, and the seven LDS
//! instructions a group-shared program was seen to use
//! (docs/shader-draw-form.md §12.4 step 35): `ds_write_b32`,
//! `ds_write2_b32`, `ds_write2st64_b32`, `ds_read_b32`, `ds_read2_b32`,
//! `ds_read2st64_b32` and `ds_or_b32` without a return.
//!
//! Only a wave of a group ([`crate::group`]) holds an LDS
//! (`Wave64::lds`); every other wave refuses these as it refuses any
//! other `ds_*` opcode ([`Refusal::Opcode`]).
//!
//! Every access is one dword at byte `address VGPR + offset`, each lane
//! in ascending order. A single-address form takes its 16-bit offset; a
//! two-address form takes `offset0` and `offset1` in dwords, or in 64
//! dwords for `st64`. Where the console's result is not established, the
//! wave stops by name: an address that is not a multiple of 4
//! ([`UNALIGNED`]), one at or past the LDS size ([`PAST_SIZE`]), a read
//! of a dword no wave of the group wrote ([`UNWRITTEN`]), and a
//! `ds_write2*` whose two offsets are equal ([`SAME_OFFSETS`]), refused
//! whatever the wave holds. Every lane's places are checked, lowest lane
//! first, before anything is read or written, so a refused access
//! changes nothing; a read reads every lane before it writes any
//! destination, which may be the address register.
//!
//! Two lanes writing one dword in one instruction write it in ascending
//! lane order, the interpreter's choice, counted in
//! [`Wave64::lane_order_chosen`] as a store's is ([`crate::store`]).
//! `ds_or_b32`'s lanes commute, so its order decides nothing.

use crate::access::vgpr;
use crate::memory::DWORD_BYTES;
use crate::vector::split;
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{Instruction, Modifiers, Value};
use std::collections::BTreeSet;

/// What the interpreter gives an LDS address that is not a multiple of 4.
pub const UNALIGNED: Refusal = Refusal::Unestablished("an LDS address not a multiple of 4");

/// What it gives an LDS address at or past the group's LDS size: the
/// guide's "reads 0, write dropped" is not established for the console.
pub const PAST_SIZE: Refusal = Refusal::Unestablished("an LDS address at or past the LDS size");

/// What it gives a read of an LDS dword no wave of the group wrote: the
/// LDS holds what an earlier group left.
pub const UNWRITTEN: Refusal = Refusal::Unestablished("a read of an LDS dword no wave wrote");

/// What it gives a `ds_write2*` whose two offsets are equal: which data
/// the dword keeps is not established.
pub const SAME_OFFSETS: Refusal = Refusal::Unestablished("a ds_write2 whose two offsets are equal");

/// The refusals an access gives by its lanes' places, in the order they
/// are tested for a lane and numbered by the lowered form (from 1).
pub const PLACE_REFUSALS: [Refusal; 3] = [UNALIGNED, PAST_SIZE, UNWRITTEN];

/// Bytes a two-address form's offset counts in, and in its `st64` form.
const TWO_OFFSET_BYTES: u32 = DWORD_BYTES as u32;
const ST64_OFFSET_BYTES: u32 = 64 * TWO_OFFSET_BYTES;

/// A group's LDS: its dwords, and which of them a wave of the group
/// wrote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lds {
    /// The dwords.
    pub dwords: Vec<u32>,
    /// Whether each dword was written.
    pub written: Vec<bool>,
}

impl Lds {
    /// An LDS of `dwords` dwords, none written. Its contents are those an
    /// earlier group left, which no read may see: each reads 0 here.
    pub fn new(dwords: usize) -> Lds {
        Lds {
            dwords: vec![0; dwords],
            written: vec![false; dwords],
        }
    }
}

/// What an LDS instruction does with the dwords it addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Reads them into consecutive VGPRs from `registers[0]`.
    Read,
    /// Writes `registers[i]` to dword `i`.
    Write,
    /// Ors `registers[0]` into the dword, returning nothing.
    Or,
}

/// One of the seven LDS instructions, decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    /// What it does.
    pub op: Op,
    /// The VGPR that holds each lane's byte address.
    pub address: u8,
    /// The byte offset added to the address for each dword it accesses.
    pub offsets: [u32; 2],
    /// The dwords it accesses a lane: 1 or 2.
    pub dwords: usize,
    /// For each dword, the VGPR it reads into (a read) or writes from.
    pub registers: [u8; 2],
}

impl Access {
    /// The access `inst`, named `name` (see [`base_name`](crate::base_name)),
    /// makes; [`Refusal::Opcode`] for any other instruction, and
    /// [`SAME_OFFSETS`] for a two-address write whose offsets are equal.
    pub fn of(inst: &Instruction, name: &str) -> Result<Access, Refusal> {
        let Modifiers::Ds {
            offset0,
            offset1,
            gds,
        } = inst.modifiers
        else {
            return Err(Refusal::Opcode);
        };
        let (op, two_bytes) = match name {
            "ds_read_b32" => (Op::Read, None),
            "ds_read2_b32" => (Op::Read, Some(TWO_OFFSET_BYTES)),
            "ds_read2st64_b32" => (Op::Read, Some(ST64_OFFSET_BYTES)),
            "ds_write_b32" => (Op::Write, None),
            "ds_write2_b32" => (Op::Write, Some(TWO_OFFSET_BYTES)),
            "ds_write2st64_b32" => (Op::Write, Some(ST64_OFFSET_BYTES)),
            "ds_or_b32" => (Op::Or, None),
            _ => return Err(Refusal::Opcode),
        };
        if gds {
            return Err(Refusal::Modifier("gds"));
        }
        let (offsets, dwords) = match two_bytes {
            None => ([u32::from(u16::from_le_bytes([offset0, offset1])), 0], 1),
            Some(bytes) => ([u32::from(offset0) * bytes, u32::from(offset1) * bytes], 2),
        };
        if op == Op::Write && dwords == 2 && offset0 == offset1 {
            return Err(SAME_OFFSETS);
        }
        let (destinations, sources) = split(inst);
        let registers = match (op, destinations, sources) {
            (Op::Read, [dst], [address]) => {
                let first = match dst.value {
                    Value::Vgpr { first, count } if usize::from(count) == dwords => first,
                    _ => return Err(Refusal::Operand),
                };
                let last = first
                    .checked_add(dwords as u8 - 1)
                    .ok_or(Refusal::Operand)?;
                return Ok(Access {
                    op,
                    address: vgpr(address)?,
                    offsets,
                    dwords,
                    registers: [first, last],
                });
            }
            (Op::Write | Op::Or, [], [address, data @ ..]) if data.len() == dwords => {
                let first = vgpr(&data[0])?;
                let second = data.get(1).map_or(Ok(first), vgpr)?;
                (vgpr(address)?, [first, second])
            }
            _ => return Err(Refusal::Operand),
        };
        Ok(Access {
            op,
            address: registers.0,
            offsets,
            dwords,
            registers: registers.1,
        })
    }

    /// The dword of `lds` lane address `address` gives for the access's
    /// dword `i`, or the first of [`PLACE_REFUSALS`] it meets. The sum is
    /// taken wide, so an address near 2^32 is past the size, not wrapped.
    pub fn place(&self, lds: &Lds, address: u32, i: usize) -> Result<usize, Refusal> {
        let byte = u64::from(address) + u64::from(self.offsets[i]);
        if byte % DWORD_BYTES != 0 {
            return Err(UNALIGNED);
        }
        let index = usize::try_from(byte / DWORD_BYTES).map_err(|_| PAST_SIZE)?;
        if index >= lds.dwords.len() {
            return Err(PAST_SIZE);
        }
        if self.op != Op::Write && !lds.written[index] {
            return Err(UNWRITTEN);
        }
        Ok(index)
    }
}

impl Wave64 {
    /// Runs one of the seven LDS instructions on the wave's LDS; any
    /// other `ds_*` opcode, or any of them in a wave with no LDS, is
    /// [`Refusal::Opcode`].
    pub(crate) fn lds_access(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        let Some(mut lds) = self.lds.take() else {
            return Err(Refusal::Opcode);
        };
        let ran = Access::of(inst, name).and_then(|access| self.access(&access, &mut lds));
        self.lds = Some(lds);
        ran
    }

    /// Runs `access` on `lds`: every active lane's places checked first,
    /// lowest lane first, then the reads or writes in lane order.
    fn access(&mut self, access: &Access, lds: &mut Lds) -> Result<(), Refusal> {
        let lanes: Vec<usize> = (0..LANES).filter(|l| self.exec >> l & 1 == 1).collect();
        let mut places = Vec::with_capacity(lanes.len());
        for &lane in &lanes {
            let address = self.vgpr(access.address, lane);
            let mut place = [0; 2];
            for (i, at) in place.iter_mut().enumerate().take(access.dwords) {
                *at = access.place(lds, address, i)?;
            }
            places.push((lane, place));
        }
        let dwords = access.dwords;
        match access.op {
            Op::Read => {
                let read: Vec<(usize, [u32; 2])> = places
                    .iter()
                    .map(|&(lane, place)| (lane, place.map(|at| lds.dwords[at])))
                    .collect();
                for (lane, values) in read {
                    for (i, value) in values.iter().enumerate().take(dwords) {
                        self.set_vgpr(access.registers[0] + i as u8, lane, *value);
                    }
                }
            }
            Op::Write => {
                let mut seen = BTreeSet::new();
                let mut met = false;
                for (lane, place) in places {
                    for (i, &at) in place.iter().enumerate().take(dwords) {
                        met |= !seen.insert(at);
                        lds.dwords[at] = self.vgpr(access.registers[i], lane);
                        lds.written[at] = true;
                    }
                }
                self.lane_order_chosen += u64::from(met);
            }
            Op::Or => {
                for (lane, [at, _]) in places {
                    lds.dwords[at] |= self.vgpr(access.registers[0], lane);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
