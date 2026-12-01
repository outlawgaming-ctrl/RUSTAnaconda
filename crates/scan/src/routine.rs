//! Exact replacements for instructions the host CPU lacks, built as machine
//! code by [`crate::encode`]. Each is either a same-length sequence written
//! in place, or a routine the patch island runs in place of the
//! instruction ([`crate::plan`] puts a `jmp rel32` at the site and a jump
//! back after the routine).
//!
//! What each instruction does, from AMD's public *AMD64 Architecture
//! Programmer's Manual* (volumes 3 and 4), and what the replacement does:
//!
//! - **`insertq`** puts the low `len` bits of the source's low quadword
//!   into the destination's low quadword at bit `index`; no other bit of
//!   that quadword changes. `len` is 6 bits, 0 meaning 64. With
//!   immediates, the first is the length and the second the index; in the
//!   register form they are bits 69:64 and 77:72 of the source. The APM
//!   leaves the result undefined when `len + index > 64`; such
//!   immediates are refused at planning ([`Refuse::UndefinedFields`]),
//!   and for the register form, whose fields are known only at run time,
//!   the routine keeps the bits that land inside the quadword (the field
//!   shifted left, the overflow dropped). The APM also leaves the
//!   destination's upper quadword undefined; the routine leaves it
//!   unchanged, as hardware does, and leaves every bit above bit 127
//!   unchanged as any legacy SSE instruction does.
//! - **`extrq`** sets the destination's low quadword to its own bits
//!   `index .. index + len`, zero-extended. Fields as for `insertq` (the
//!   register form's are bits 5:0 and 13:8 of the source's low quadword);
//!   the same undefined cases, the same choice for the upper quadword.
//! - **`clzero`** zeroes the naturally aligned 64-byte line holding the
//!   address in rAX (eAX with an address-size prefix), through DS: an
//!   `fs` or `gs` override names another base, and such a `clzero` is
//!   refused ([`Refuse::Unsupported`]); the other segments have base 0.
//!   The routine stores eight zero quadwords there. The line may hold the
//!   routine's own saved rcx and flags, which sit below the title's rsp,
//!   so it keeps each of them twice, [`CLZERO_LINE`] bytes apart: no line
//!   holds both copies of a byte, and after the stores each value is the
//!   two copies or-ed (a zeroed copy adds nothing). Every byte at or
//!   above the title's rsp ends as `clzero` leaves it; bytes below it are
//!   dead (Windows x64 has no red zone), and the routine's frame there
//!   may differ. Like the original it faults on an address it may not
//!   write.
//! - **`monitorx`** arms address monitoring for a later `mwaitx` and
//!   changes no register, flag or memory: it becomes NOPs of the same
//!   length. Its fault on an unusable address is not kept.
//! - **`mwaitx`** waits for a store to the monitored line, a timer or an
//!   interrupt, and the APM lets it return early at any time for any
//!   reason, so returning at once is an exact architectural equivalent. It
//!   becomes `pause` (a hint, also returning at once) and NOPs of the same
//!   length. Nothing here waits: the title's own loop around it decides
//!   what to do next, as it must on hardware.
//!
//! Routines save every register and flag they use (`pushfq`, `push`) and
//! restore them, so the instruction's effect is the only change. They use
//! SSE4.1 (`pinsrq`, `pextrq`), which every supported host has.
//!
//! **Faults in the island.** The island has no unwind data, so a fault
//! there cannot reach the title's own `__try` or `catch` the way a fault
//! at the site would, and the unwinder, finding no entry for it, would
//! read a saved register as the return address. The `insertq` and
//! `extrq` routines touch only registers and their own stack slots, and
//! the planner moves only instructions that cannot fault
//! ([`crate::plan`]), so the one routine that can fault is `clzero`'s, on
//! an address it may not write. That fault is not exact, so the patch-site
//! handler (`anaconda-native`'s `fault` module), which sees it first,
//! ends the run naming the site rather than let dispatch walk on.

use crate::encode::{nops, Emitter, Gpr, Xmm, PAUSE};
use crate::walk::{BITNESS, DECODER_OPTIONS};
use iced_x86::{Code, Decoder, Instruction, OpKind, Register};

/// Bits in a quadword: the most a field can span.
const QWORD_BITS: u32 = 64;
/// The field length and index are 6-bit numbers.
const FIELD_MASK: u8 = 0x3f;
/// Bits the register forms keep the index above the length.
const INDEX_SHIFT: u8 = 8;
/// Bytes of a cache line `clzero` zeroes.
pub const CLZERO_LINE: u64 = 64;
/// Bytes of one zero store `clzero`'s routine makes, and of a stack slot.
const QWORD_BYTES: i8 = 8;
/// `clzero`'s routine frame, from its rsp: the saved flags and rcx, then
/// their copies [`CLZERO_LINE`] bytes higher, just below the title's rsp.
const SAVED_FLAGS: i8 = 0;
const SAVED_RCX: i8 = QWORD_BYTES;
const COPY_DISTANCE: i8 = CLZERO_LINE as i8;
/// Bytes the routine moves rsp down before its two pushes: the copies
/// take the frame's top 16 bytes, up to the title's rsp.
const CLZERO_GAP: i8 = COPY_DISTANCE;
/// The 64-bit lanes of an xmm register.
const LOW_LANE: u8 = 0;
const HIGH_LANE: u8 = 1;

/// The registers a routine uses, saved on entry and restored on exit.
const SAVED: [Gpr; 5] = [Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9];

/// What replaces an instruction the host lacks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Replacement {
    /// Bytes of the same length, written over it.
    InPlace(Vec<u8>),
    /// A routine run in its place: position-independent code that falls
    /// off its end, where the island puts the jump back.
    Routine(Vec<u8>),
}

/// Why an instruction has no exact replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// `insertq`/`extrq` immediates whose field runs past bit 63: the APM
    /// leaves the result undefined, so nothing can match it exactly.
    UndefinedFields {
        /// The field length (1 to 64).
        len: u32,
        /// The bit index.
        index: u32,
    },
    /// No replacement is written for this instruction.
    Unsupported,
}

/// A bit field's length and index, from immediates or a register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fields {
    /// Both known at planning.
    Constant { len: u32, index: u32 },
    /// Length in bits 5:0 and index in bits 13:8 of lane `lane` of `xmm`.
    Register { xmm: Xmm, lane: u8 },
}

/// The field length a 6-bit length field means: 0 is 64.
pub fn field_len(raw: u8) -> u32 {
    match u32::from(raw & FIELD_MASK) {
        0 => QWORD_BITS,
        n => n,
    }
}

/// The bit index a 6-bit index field means.
pub fn field_index(raw: u8) -> u32 {
    u32::from(raw & FIELD_MASK)
}

/// The low `len` bits set (1 to 64).
fn low_mask(len: u32) -> u64 {
    u64::MAX >> (QWORD_BITS - len)
}

/// The exact replacement for `instr`, or why there is none.
pub fn replacement(instr: &Instruction) -> Result<Replacement, Refuse> {
    let len = instr.len();
    match instr.code() {
        Code::Insertq_xmm_xmm_imm8_imm8 => {
            let fields = constant(instr.immediate8(), instr.immediate8_2nd())?;
            Ok(Replacement::Routine(insert(
                xmm(instr, 0)?,
                xmm(instr, 1)?,
                fields,
            )))
        }
        Code::Insertq_xmm_xmm => {
            let src = xmm(instr, 1)?;
            let fields = Fields::Register {
                xmm: src,
                lane: HIGH_LANE,
            };
            Ok(Replacement::Routine(insert(xmm(instr, 0)?, src, fields)))
        }
        Code::Extrq_xmm_imm8_imm8 => {
            let fields = constant(instr.immediate8(), instr.immediate8_2nd())?;
            Ok(Replacement::Routine(extract(xmm(instr, 0)?, fields)))
        }
        Code::Extrq_xmm_xmm => {
            let fields = Fields::Register {
                xmm: xmm(instr, 1)?,
                lane: LOW_LANE,
            };
            Ok(Replacement::Routine(extract(xmm(instr, 0)?, fields)))
        }
        Code::Clzeroq | Code::Clzerod
            if matches!(instr.segment_prefix(), Register::FS | Register::GS) =>
        {
            Err(Refuse::Unsupported)
        }
        Code::Clzeroq => Ok(Replacement::Routine(clzero(true))),
        Code::Clzerod => Ok(Replacement::Routine(clzero(false))),
        Code::Monitorxq | Code::Monitorxd => Ok(Replacement::InPlace(nops(len))),
        Code::Mwaitx => {
            let mut bytes = PAUSE.to_vec();
            bytes.extend(nops(
                len.checked_sub(PAUSE.len()).ok_or(Refuse::Unsupported)?,
            ));
            Ok(Replacement::InPlace(bytes))
        }
        _ => Err(Refuse::Unsupported),
    }
}

/// The routine for the one instruction `bytes` hold, decoded as the walk
/// decodes: what a trap site's handler runs in the island. Refused unless
/// `bytes` are exactly one instruction whose replacement is a routine.
pub fn routine_for(bytes: &[u8]) -> Result<Vec<u8>, Refuse> {
    let instr = Decoder::new(BITNESS, bytes, DECODER_OPTIONS).decode();
    if instr.is_invalid() || instr.len() != bytes.len() {
        return Err(Refuse::Unsupported);
    }
    match replacement(&instr)? {
        Replacement::Routine(routine) => Ok(routine),
        Replacement::InPlace(_) => Err(Refuse::Unsupported),
    }
}

/// The fields two immediates name, refused when undefined.
fn constant(len: u8, index: u8) -> Result<Fields, Refuse> {
    let (len, index) = (field_len(len), field_index(index));
    if len + index > QWORD_BITS {
        return Err(Refuse::UndefinedFields { len, index });
    }
    Ok(Fields::Constant { len, index })
}

/// Operand `n` of `instr` as an xmm register below xmm16.
fn xmm(instr: &Instruction, n: u32) -> Result<Xmm, Refuse> {
    if instr.op_kind(n) != OpKind::Register {
        return Err(Refuse::Unsupported);
    }
    let r = instr.op_register(n);
    if !r.is_xmm() {
        return Err(Refuse::Unsupported);
    }
    let number = r as u32 - Register::XMM0 as u32;
    u8::try_from(number)
        .ok()
        .and_then(Xmm::new)
        .ok_or(Refuse::Unsupported)
}

fn save(e: &mut Emitter) {
    e.pushfq();
    for r in SAVED {
        e.push(r);
    }
}

fn restore(e: &mut Emitter) {
    for r in SAVED.iter().rev() {
        e.pop(*r);
    }
    e.popfq();
}

/// Leaves the field mask (low `len` bits) in r9 and the index in rcx.
fn load_fields(e: &mut Emitter, fields: Fields) {
    match fields {
        Fields::Constant { len, index } => {
            e.mov_imm64(Gpr::R9, low_mask(len));
            e.mov_imm64(Gpr::Rcx, u64::from(index));
        }
        Fields::Register { xmm, lane } => {
            if lane == LOW_LANE {
                e.movq_from_xmm(Gpr::R8, xmm);
            } else {
                e.pextrq(Gpr::R8, xmm, lane);
            }
            // A shift by cl uses its low 6 bits, and (64 - len) mod 64 is
            // -raw mod 64 for the 6-bit raw length: 0 (meaning 64) shifts
            // nothing off the all-ones mask.
            e.mov(Gpr::Rcx, Gpr::R8)
                .neg(Gpr::Rcx)
                .mov_imm64(Gpr::R9, u64::MAX)
                .shr_cl(Gpr::R9)
                .mov(Gpr::Rcx, Gpr::R8)
                .shr_imm(Gpr::Rcx, INDEX_SHIFT);
        }
    }
}

/// `insertq dst, src, fields`.
fn insert(dst: Xmm, src: Xmm, fields: Fields) -> Vec<u8> {
    let mut e = Emitter::new();
    save(&mut e);
    // Both are read before dst is written, so dst may be src.
    e.movq_from_xmm(Gpr::Rax, dst).movq_from_xmm(Gpr::Rdx, src);
    load_fields(&mut e, fields);
    e.shl_cl(Gpr::R9) // the mask at the index
        .shl_cl(Gpr::Rdx) // the field at the index
        .and(Gpr::Rdx, Gpr::R9)
        .not(Gpr::R9)
        .and(Gpr::Rax, Gpr::R9)
        .or(Gpr::Rax, Gpr::Rdx)
        .pinsrq(dst, Gpr::Rax, LOW_LANE);
    restore(&mut e);
    e.into_bytes()
}

/// `extrq dst, fields`.
fn extract(dst: Xmm, fields: Fields) -> Vec<u8> {
    let mut e = Emitter::new();
    save(&mut e);
    e.movq_from_xmm(Gpr::Rax, dst);
    load_fields(&mut e, fields);
    e.shr_cl(Gpr::Rax)
        .and(Gpr::Rax, Gpr::R9)
        .pinsrq(dst, Gpr::Rax, LOW_LANE);
    restore(&mut e);
    e.into_bytes()
}

/// `clzero`, with a 64-bit (`wide`) or 32-bit address in rAX. The line
/// may hold the saved rcx and flags (see the module doc), so each is kept
/// twice, [`COPY_DISTANCE`] bytes apart, and restored as the two copies
/// or-ed. Every save stays at or above rsp while it is live.
fn clzero(wide: bool) -> Vec<u8> {
    let mut e = Emitter::new();
    e.lea_rsp(-CLZERO_GAP)
        .push(Gpr::Rcx)
        .pushfq()
        .store_rsp(SAVED_RCX + COPY_DISTANCE, Gpr::Rcx)
        .load_rsp(Gpr::Rcx, SAVED_FLAGS)
        .store_rsp(SAVED_FLAGS + COPY_DISTANCE, Gpr::Rcx);
    if wide {
        e.mov(Gpr::Rcx, Gpr::Rax);
    } else {
        e.mov32(Gpr::Rcx, Gpr::Rax);
    }
    e.and_imm8(Gpr::Rcx, -(CLZERO_LINE as i8));
    for disp in (0..CLZERO_LINE as i8).step_by(QWORD_BYTES as usize) {
        e.store_zero_qword(Gpr::Rcx, disp);
    }
    e.load_rsp(Gpr::Rcx, SAVED_FLAGS)
        .or_rsp(Gpr::Rcx, SAVED_FLAGS + COPY_DISTANCE)
        .store_rsp(SAVED_FLAGS, Gpr::Rcx)
        .load_rsp(Gpr::Rcx, SAVED_RCX)
        .or_rsp(Gpr::Rcx, SAVED_RCX + COPY_DISTANCE)
        .popfq()
        // popfq took the flags slot; lea drops the rcx slot and the gap
        // and changes no flag.
        .lea_rsp(QWORD_BYTES + CLZERO_GAP);
    e.into_bytes()
}

/// The instructions as the APM defines them, bit by bit: what the
/// routines are tested against, written independently of them.
pub mod model {
    use super::{field_index, field_len, QWORD_BITS};

    /// An xmm register's low 128 bits: `[low quadword, high quadword]`.
    pub type Xmm128 = [u64; 2];

    fn bit(v: u64, i: u32) -> u64 {
        (v >> i) & 1
    }

    /// The register-form fields: length in bits 5:0, index in 13:8.
    fn register_fields(v: u64) -> (u8, u8) {
        (v as u8, (v >> 8) as u8)
    }

    /// `insertq dst, src, len, index` with raw 6-bit fields; `None` when
    /// the APM leaves the result undefined. The upper quadword is kept.
    pub fn insertq(dst: Xmm128, src: Xmm128, len: u8, index: u8) -> Option<Xmm128> {
        let (len, index) = (field_len(len), field_index(index));
        if len + index > QWORD_BITS {
            return None;
        }
        let mut low = 0u64;
        for i in 0..QWORD_BITS {
            let b = if (index..index + len).contains(&i) {
                bit(src[0], i - index)
            } else {
                bit(dst[0], i)
            };
            low |= b << i;
        }
        Some([low, dst[1]])
    }

    /// `insertq dst, src` (fields in the source's high quadword).
    pub fn insertq_register(dst: Xmm128, src: Xmm128) -> Option<Xmm128> {
        let (len, index) = register_fields(src[1]);
        insertq(dst, src, len, index)
    }

    /// `extrq dst, len, index` with raw 6-bit fields; `None` when
    /// undefined. The upper quadword is kept.
    pub fn extrq(dst: Xmm128, len: u8, index: u8) -> Option<Xmm128> {
        let (len, index) = (field_len(len), field_index(index));
        if len + index > QWORD_BITS {
            return None;
        }
        let mut low = 0u64;
        for j in 0..len {
            low |= bit(dst[0], index + j) << j;
        }
        Some([low, dst[1]])
    }

    /// `extrq dst, src` (fields in the source's low quadword).
    pub fn extrq_register(dst: Xmm128, src: Xmm128) -> Option<Xmm128> {
        let (len, index) = register_fields(src[0]);
        extrq(dst, len, index)
    }

    /// The bytes `clzero` with `rax` zeroes: the aligned line holding it.
    pub fn clzero_line(rax: u64) -> std::ops::Range<u64> {
        let start = rax & !(super::CLZERO_LINE - 1);
        start..start + super::CLZERO_LINE
    }
}

#[cfg(test)]
mod tests {
    use super::model::*;
    use super::*;
    use iced_x86::{Decoder, DecoderOptions};

    fn decode(bytes: &[u8]) -> Instruction {
        Decoder::new(64, bytes, DecoderOptions::AMD).decode()
    }

    /// `insertq xmm0, xmm1, 0x10, 0x20`
    const INSERTQ: [u8; 6] = [0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x20];
    /// `extrq xmm2, 0x08, 0x38`
    const EXTRQ: [u8; 6] = [0x66, 0x0f, 0x78, 0xc2, 0x08, 0x38];
    /// `mwaitx`
    const MWAITX: [u8; 3] = [0x0f, 0x01, 0xfb];
    /// `monitorx` with an address-size prefix (eax).
    const MONITORX_32: [u8; 4] = [0x67, 0x0f, 0x01, 0xfa];
    /// `rdpid rax`: no replacement is written for it.
    const RDPID: [u8; 4] = [0xf3, 0x0f, 0xc7, 0xf8];
    /// `clzero` with a `gs` override: the line is at gs base + rax.
    const GS_CLZERO: [u8; 4] = [0x65, 0x0f, 0x01, 0xfc];
    /// `clzero` with `fs` and an address-size prefix (eax).
    const FS_CLZERO_32: [u8; 5] = [0x64, 0x67, 0x0f, 0x01, 0xfc];
    /// `clzero` with `ds` and `ss` overrides: base 0, as without one.
    const DS_CLZERO: [u8; 4] = [0x3e, 0x0f, 0x01, 0xfc];
    const SS_CLZERO: [u8; 4] = [0x36, 0x0f, 0x01, 0xfc];

    #[test]
    fn fields_follow_the_apm() {
        assert_eq!((field_len(0), field_len(1), field_len(63)), (64, 1, 63));
        // Only the low 6 bits count.
        assert_eq!((field_len(0x40), field_index(0x41)), (64, 1));
        assert_eq!(low_mask(64), u64::MAX);
        assert_eq!(low_mask(1), 1);
    }

    #[test]
    fn undefined_immediates_are_refused() {
        // len 0x10 at index 0x38: 16 + 56 > 64.
        let i = decode(&[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x38]);
        assert_eq!(
            replacement(&i),
            Err(Refuse::UndefinedFields { len: 16, index: 56 })
        );
        // len 0 (64) at index 1.
        let i = decode(&[0x66, 0x0f, 0x78, 0xc0, 0x00, 0x01]);
        assert_eq!(
            replacement(&i),
            Err(Refuse::UndefinedFields { len: 64, index: 1 })
        );
        // The edge that is defined: 8 at 56, and 64 at 0.
        assert!(replacement(&decode(&EXTRQ)).is_ok());
        assert!(replacement(&decode(&[0x66, 0x0f, 0x78, 0xc0, 0x00, 0x00])).is_ok());
    }

    #[test]
    fn monitorx_and_mwaitx_become_nops_and_pause_of_the_same_length() {
        assert_eq!(
            replacement(&decode(&MWAITX)),
            Ok(Replacement::InPlace(vec![0xf3, 0x90, 0x90]))
        );
        assert_eq!(
            replacement(&decode(&MONITORX_32)),
            Ok(Replacement::InPlace(nops(MONITORX_32.len())))
        );
    }

    #[test]
    fn routines_and_refusals_by_instruction() {
        assert!(matches!(
            replacement(&decode(&INSERTQ)),
            Ok(Replacement::Routine(_))
        ));
        assert_eq!(replacement(&decode(&RDPID)), Err(Refuse::Unsupported));
    }

    #[test]
    fn clzero_through_fs_or_gs_is_refused() {
        for (bytes, code) in [
            (&GS_CLZERO[..], Code::Clzeroq),
            (&FS_CLZERO_32[..], Code::Clzerod),
        ] {
            let i = decode(bytes);
            assert_eq!((i.code(), i.len()), (code, bytes.len()));
            assert_eq!(replacement(&i), Err(Refuse::Unsupported), "{bytes:02x?}");
        }
        for bytes in [&DS_CLZERO[..], &SS_CLZERO[..]] {
            assert_eq!(
                replacement(&decode(bytes)),
                Ok(Replacement::Routine(clzero(true))),
                "{bytes:02x?}"
            );
        }
    }

    #[test]
    fn the_models_follow_the_bit_definitions() {
        let dst = [0xffff_ffff_ffff_ffff, 0x1234];
        let src = [0x0000_0000_0000_abcd, 0x5678];
        // Insert 8 bits (0xcd) at bit 4.
        assert_eq!(
            insertq(dst, src, 8, 4),
            Some([0xffff_ffff_ffff_fcdf, 0x1234])
        );
        // Length 0 means 64: the whole quadword.
        assert_eq!(insertq(dst, src, 0, 0), Some([0xabcd, 0x1234]));
        assert_eq!(insertq(dst, src, 0, 1), None);
        assert_eq!(insertq([0, 0], [1, 0], 1, 63), Some([1 << 63, 0]));
        // Extract 8 bits at bit 4 of 0xabcd: 0xbc.
        assert_eq!(extrq(src, 8, 4), Some([0xbc, 0x5678]));
        assert_eq!(extrq(src, 0, 0), Some(src));
        assert_eq!(extrq(src, 2, 63), None);
        // Register forms read their fields from the source.
        let fields = [0x0408u64, 0];
        assert_eq!(extrq_register(src, fields), extrq(src, 8, 4));
        assert_eq!(
            insertq_register(dst, [0xabcd, 0x0408]),
            insertq(dst, [0xabcd, 0], 8, 4)
        );
        assert_eq!(clzero_line(0x1234_5678), 0x1234_5640..0x1234_5680);
    }

    #[test]
    fn routine_for_is_the_replacement_routine_of_exactly_one_instruction() {
        for bytes in [&INSERTQ[..], &EXTRQ, &DS_CLZERO] {
            let Ok(Replacement::Routine(want)) = replacement(&decode(bytes)) else {
                panic!("{bytes:02x?} has a routine");
            };
            assert_eq!(routine_for(bytes), Ok(want));
        }
        // In place, none written, a refused prefix, and trailing bytes.
        assert_eq!(routine_for(&MWAITX), Err(Refuse::Unsupported));
        assert_eq!(routine_for(&RDPID), Err(Refuse::Unsupported));
        assert_eq!(routine_for(&GS_CLZERO), Err(Refuse::Unsupported));
        assert_eq!(
            routine_for(&[&DS_CLZERO[..], &[0x90]].concat()),
            Err(Refuse::Unsupported)
        );
    }
}
