//! The local data share (LDS) of a compute group, and the LDS
//! instructions run on it: the 32-bit reads and writes
//! (docs/shader-draw-form.md §12.4 step 35) `ds_write_b32`,
//! `ds_write2_b32`, `ds_write2st64_b32`, `ds_read_b32`, `ds_read2_b32` and
//! `ds_read2st64_b32`, the 32-bit integer atomics, with a return and
//! without one (step 103): the buffer atomics' operations
//! ([`Atomic`]) on one dword; and the 16-bit `ds_read_u16`,
//! `ds_read_u16_d16_hi`, `ds_write_b16` and `ds_write_b16_d16_hi` (step
//! 117), each of one word of a dword.
//!
//! Only a wave of a group ([`crate::group`]) holds an LDS
//! (`Wave64::lds`); every other wave refuses these as it refuses any
//! other `ds_*` opcode ([`Refusal::Opcode`]).
//!
//! Every access is at byte `address VGPR + offset`, each lane
//! in ascending order. A single-address form takes its 16-bit offset; a
//! two-address form takes `offset0` and `offset1` in dwords, or in 64
//! dwords for `st64`. Where the console's result is not established, the
//! wave stops by name: an address that is not a multiple of 4
//! ([`UNALIGNED`]), or for 16 bits of 2 ([`UNALIGNED_WORD`]), one at or
//! past the LDS size ([`PAST_SIZE`]), a read of a dword of which no wave
//! of the group wrote all that is read ([`UNWRITTEN`]), and a
//! `ds_write2*` whose two offsets are equal ([`SAME_OFFSETS`]), refused
//! whatever the wave holds. Every lane's places are checked, lowest lane
//! first, before anything is read or written, so a refused access
//! changes nothing; a read reads every lane before it writes any
//! destination, which may be the address register.
//!
//! Two lanes writing one dword in one instruction write it in ascending
//! lane order, the interpreter's choice, counted in
//! [`Wave64::lane_order_chosen`] as a store's is ([`crate::store`]). An
//! atomic's lanes run in that order too, each on the dword the lanes before
//! it left, which it returns. The lanes of one without a return commute,
//! but for `ds_cmpst_b32`'s, so their order decides nothing and is not
//! counted. `ds_cmpst*` takes its compare value from its first data VGPR
//! and the new value from its second, the reverse of
//! `buffer_atomic_cmpswap`.

use crate::access::vgpr;
use crate::memory::DWORD_BYTES;
use crate::store::Atomic;
use crate::vector::split;
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{Instruction, Modifiers, Value};
use std::collections::BTreeSet;

/// What the interpreter gives an LDS address that is not a multiple of 4.
pub const UNALIGNED: Refusal = Refusal::Unestablished("an LDS address not a multiple of 4");

/// What it gives the address of a 16-bit access that is not a multiple of 2.
pub const UNALIGNED_WORD: Refusal =
    Refusal::Unestablished("a 16-bit LDS address not a multiple of 2");

/// What it gives an LDS address at or past the group's LDS size: the
/// guide's "reads 0, write dropped" is not established for the console.
pub const PAST_SIZE: Refusal = Refusal::Unestablished("an LDS address at or past the LDS size");

/// What it gives a read of an LDS dword no wave of the group wrote: the
/// LDS holds what an earlier group left.
pub const UNWRITTEN: Refusal = Refusal::Unestablished("a read of an LDS dword no wave wrote");

/// What it gives a `ds_write2*` whose two offsets are equal: which data
/// the dword keeps is not established.
pub const SAME_OFFSETS: Refusal = Refusal::Unestablished("a ds_write2 whose two offsets are equal");

/// The refusals an access of whole dwords gives by its lanes' places, in
/// the order they are tested for a lane and numbered by the lowered form
/// (from 1). One of 16 bits has [`UNALIGNED_WORD`] for the first.
pub const PLACE_REFUSALS: [Refusal; 3] = [UNALIGNED, PAST_SIZE, UNWRITTEN];

/// The bytes of a 16-bit access.
pub const WORD_BYTES: u64 = 2;
/// The mask of both words of a dword ([`Lds::written`]).
pub const BOTH_WORDS: u8 = 0b11;

/// The low word of a dword.
const WORD: u32 = 0xffff;

/// Bytes a two-address form's offset counts in, and in its `st64` form.
const TWO_OFFSET_BYTES: u32 = DWORD_BYTES as u32;
const ST64_OFFSET_BYTES: u32 = 64 * TWO_OFFSET_BYTES;

/// A group's LDS: its dwords, and which of their words a wave of the group
/// wrote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lds {
    /// The dwords.
    pub dwords: Vec<u32>,
    /// The words of each dword that were written: bit 0 for its low one,
    /// bit 1 for its high one.
    pub written: Vec<u8>,
}

impl Lds {
    /// An LDS of `dwords` dwords, none written. Its contents are those an
    /// earlier group left, which no read may see: each reads 0 here.
    pub fn new(dwords: usize) -> Lds {
        Lds {
            dwords: vec![0; dwords],
            written: vec![0; dwords],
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
    /// Runs the atomic on the dword, with `registers[0]` as its value and
    /// `registers[1]` as its compare value.
    Atomic(Atomic),
}

/// The atomics run, by the mnemonic of the form without a return; the
/// returning form has [`RETURNS`] before the type.
/// (`ds_wrxchg_b32` has the returning form alone.)
const ATOMICS: [(&str, Atomic); 11] = [
    ("ds_wrxchg_b32", Atomic::Swap),
    ("ds_cmpst_b32", Atomic::CmpSwap),
    ("ds_add_u32", Atomic::Add),
    ("ds_sub_u32", Atomic::Sub),
    ("ds_min_i32", Atomic::Smin),
    ("ds_min_u32", Atomic::Umin),
    ("ds_max_i32", Atomic::Smax),
    ("ds_max_u32", Atomic::Umax),
    ("ds_and_b32", Atomic::And),
    ("ds_or_b32", Atomic::Or),
    ("ds_xor_b32", Atomic::Xor),
];
/// What a mnemonic holds when its atomic returns the dword as it was.
const RETURNS: &str = "_rtn";

/// The word of a VGPR a 16-bit access moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// The low one; a read makes the high one 0.
    Low,
    /// The high one; a read keeps the low one.
    High,
}

/// What a lane accesses: a dword, and which of its words
/// ([`Lds::written`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Place {
    /// The dword.
    pub dword: usize,
    /// Its words.
    pub words: u8,
}

/// An LDS instruction, decoded.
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
    /// The word of its VGPR a 16-bit access reads into or writes from;
    /// `None` for whole dwords.
    pub word: Option<Word>,
    /// For each dword, the VGPR it reads into (a read) or writes from; for
    /// an atomic, those of its value and its compare value, the same one
    /// for an atomic that compares nothing.
    pub registers: [u8; 2],
    /// The VGPR an atomic returns the dword to, as it was before it.
    pub returned: Option<u8>,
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
        let word = match name {
            "ds_read_u16" | "ds_write_b16" => Some(Word::Low),
            "ds_read_u16_d16_hi" | "ds_write_b16_d16_hi" => Some(Word::High),
            _ => None,
        };
        let (op, two_bytes) = match name {
            "ds_read_u16" | "ds_read_u16_d16_hi" => (Op::Read, None),
            "ds_write_b16" | "ds_write_b16_d16_hi" => (Op::Write, None),
            "ds_read_b32" => (Op::Read, None),
            "ds_read2_b32" => (Op::Read, Some(TWO_OFFSET_BYTES)),
            "ds_read2st64_b32" => (Op::Read, Some(ST64_OFFSET_BYTES)),
            "ds_write_b32" => (Op::Write, None),
            "ds_write2_b32" => (Op::Write, Some(TWO_OFFSET_BYTES)),
            "ds_write2st64_b32" => (Op::Write, Some(ST64_OFFSET_BYTES)),
            _ => {
                let plain = name.replacen(RETURNS, "", 1);
                let atomic = ATOMICS.iter().find(|(n, _)| *n == plain);
                (Op::Atomic(atomic.ok_or(Refusal::Opcode)?.1), None)
            }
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
        let (address, registers, returned) = match (op, destinations, sources) {
            (Op::Read, [dst], [address]) => {
                let first = match dst.value {
                    Value::Vgpr { first, count } if usize::from(count) == dwords => first,
                    _ => return Err(Refusal::Operand),
                };
                let last = first
                    .checked_add(dwords as u8 - 1)
                    .ok_or(Refusal::Operand)?;
                (address, [first, last], None)
            }
            (Op::Write, [], [address, data @ ..]) if data.len() == dwords => {
                let first = vgpr(&data[0])?;
                let second = data.get(1).map_or(Ok(first), vgpr)?;
                (address, [first, second], None)
            }
            (Op::Atomic(_), returned @ ([] | [_]), [address, data @ ..]) => {
                let registers = match data {
                    [value] => [vgpr(value)?; 2],
                    // ds_cmpst*: the compare value comes first.
                    [compare, value] => [vgpr(value)?, vgpr(compare)?],
                    _ => return Err(Refusal::Operand),
                };
                (address, registers, returned.first().map(vgpr).transpose()?)
            }
            _ => return Err(Refusal::Operand),
        };
        Ok(Access {
            op,
            address: vgpr(address)?,
            offsets,
            dwords,
            word,
            registers,
            returned,
        })
    }

    /// Whether the order its lanes run in decides a result where two meet
    /// at a dword: a write's, and an atomic's that returns or does not
    /// commute.
    pub fn ordered(&self) -> bool {
        match self.op {
            Op::Read => false,
            Op::Write => true,
            Op::Atomic(atomic) => {
                self.returned.is_some() || matches!(atomic, Atomic::Swap | Atomic::CmpSwap)
            }
        }
    }

    /// The refusals the access gives by its lanes' places, as
    /// [`PLACE_REFUSALS`]: a write reads nothing, so it never meets
    /// [`UNWRITTEN`], the last.
    pub fn place_refusals(&self) -> Vec<Refusal> {
        let [aligned, past, unwritten] = PLACE_REFUSALS;
        let aligned = self.word.map_or(aligned, |_| UNALIGNED_WORD);
        match self.op {
            Op::Write => vec![aligned, past],
            _ => vec![aligned, past, unwritten],
        }
    }

    /// The place in `lds` lane address `address` gives for the access's
    /// dword `i`, or the first of [`Access::place_refusals`] it meets. The
    /// sum is taken wide, so an address near 2^32 is past the size, not
    /// wrapped.
    pub fn place(&self, lds: &Lds, address: u32, i: usize) -> Result<Place, Refusal> {
        let byte = u64::from(address) + u64::from(self.offsets[i]);
        let words = match self.word {
            Some(_) if byte % WORD_BYTES != 0 => return Err(UNALIGNED_WORD),
            Some(_) => 1 << (byte % DWORD_BYTES / WORD_BYTES),
            None if byte % DWORD_BYTES != 0 => return Err(UNALIGNED),
            None => BOTH_WORDS,
        };
        let dword = usize::try_from(byte / DWORD_BYTES).map_err(|_| PAST_SIZE)?;
        if dword >= lds.dwords.len() {
            return Err(PAST_SIZE);
        }
        if self.op != Op::Write && lds.written[dword] & words != words {
            return Err(UNWRITTEN);
        }
        Ok(Place { dword, words })
    }

    /// What a lane reads at `place` of `lds` into a VGPR that holds `old`.
    fn read(&self, lds: &Lds, place: Place, old: u32) -> u32 {
        let dword = lds.dwords[place.dword];
        let word = dword >> place.shift() & WORD;
        match self.word {
            None => dword,
            Some(Word::Low) => word,
            Some(Word::High) => word << u16::BITS | old & WORD,
        }
    }

    /// Writes `data`, a lane's VGPR, or the word of it the access names, at
    /// `place` of `lds`.
    fn write(&self, lds: &mut Lds, place: Place, data: u32) {
        let (kept, data) = match self.word {
            None => (0, data),
            Some(Word::Low) => (!(WORD << place.shift()), data & WORD),
            Some(Word::High) => (!(WORD << place.shift()), data >> u16::BITS),
        };
        let dword = &mut lds.dwords[place.dword];
        *dword = *dword & kept | data << place.shift();
        lds.written[place.dword] |= place.words;
    }
}

impl Place {
    /// Where the place begins in its dword, in bits.
    fn shift(self) -> u32 {
        self.words.trailing_zeros() * u16::BITS
    }
}

impl Wave64 {
    /// Runs an LDS instruction on the wave's LDS; an opcode that is not run
    /// ([`Access::of`]), or any in a wave with no LDS, is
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
            let mut place = [Place::default(); 2];
            for (i, at) in place.iter_mut().enumerate().take(access.dwords) {
                *at = access.place(lds, address, i)?;
            }
            places.push((lane, place));
        }
        let dwords = access.dwords;
        match access.op {
            Op::Read => {
                let mut read = Vec::with_capacity(places.len() * dwords);
                for &(lane, place) in &places {
                    for (i, &at) in place.iter().enumerate().take(dwords) {
                        let register = access.registers[0] + i as u8;
                        let old = self.vgpr(register, lane);
                        read.push((register, lane, access.read(lds, at, old)));
                    }
                }
                for (register, lane, value) in read {
                    self.set_vgpr(register, lane, value);
                }
            }
            Op::Write => {
                for &(lane, place) in &places {
                    for (i, &at) in place.iter().enumerate().take(dwords) {
                        access.write(lds, at, self.vgpr(access.registers[i], lane));
                    }
                }
            }
            Op::Atomic(atomic) => {
                for &(lane, [at, _]) in &places {
                    let data = access.registers.map(|register| self.vgpr(register, lane));
                    let dword = &mut lds.dwords[at.dword];
                    let old = *dword;
                    *dword = atomic.apply(old, data);
                    if let Some(returned) = access.returned {
                        self.set_vgpr(returned, lane, old);
                    }
                }
            }
        }
        if access.ordered() {
            let mut seen = BTreeSet::new();
            let mut all = places.iter().flat_map(|(_, place)| &place[..dwords]);
            self.lane_order_chosen += u64::from(!all.all(|at| seen.insert(at)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
