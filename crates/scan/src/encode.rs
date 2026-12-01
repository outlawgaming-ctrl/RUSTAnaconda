//! A small x86-64 encoder: the few instructions the patch routines
//! ([`crate::routine`]) are built from, as machine code bytes. Nothing is
//! assembled at run time; the tests decode every form back with iced.
//!
//! Register operands, plus two memory forms: `[base + disp8]` for the
//! zero stores and `[rsp + disp8]` (with its SIB byte) for the stack
//! slots a routine keeps, so each encoding is a REX prefix, an opcode, a
//! ModRM and at most a SIB byte and a displacement.

/// A 64-bit general register, by its x86-64 number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Gpr {
    /// rax
    Rax = 0,
    /// rcx
    Rcx = 1,
    /// rdx
    Rdx = 2,
    /// rbx
    Rbx = 3,
    /// rsp
    Rsp = 4,
    /// rbp
    Rbp = 5,
    /// rsi
    Rsi = 6,
    /// rdi
    Rdi = 7,
    /// r8
    R8 = 8,
    /// r9
    R9 = 9,
    /// r10
    R10 = 10,
    /// r11
    R11 = 11,
    /// r12
    R12 = 12,
    /// r13
    R13 = 13,
    /// r14
    R14 = 14,
    /// r15
    R15 = 15,
}

/// An SSE register, `xmm0` to `xmm15`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xmm(u8);

/// Registers an encoding can name without EVEX.
const REGISTERS: u8 = 16;

impl Xmm {
    /// `xmm<n>`, if `n` is below 16.
    pub fn new(n: u8) -> Option<Xmm> {
        (n < REGISTERS).then_some(Xmm(n))
    }

    /// Its number.
    pub fn number(self) -> u8 {
        self.0
    }
}

/// Bytes of `jmp rel32`.
pub const JMP_REL32_SIZE: usize = 5;

const REX: u8 = 0x40;
const REX_W: u8 = 0x08;
const REX_R: u8 = 0x04;
const REX_B: u8 = 0x01;
/// The low three bits of a register number go in ModRM; the fourth in REX.
const LOW_BITS: u8 = 0x07;
const HIGH_BIT: u8 = 0x08;
const MOD_REGISTER: u8 = 0b11;
const MOD_DISP8: u8 = 0b01;
/// ModRM.rm value that means a SIB byte follows.
const RM_SIB: u8 = 0b100;
/// SIB byte for `[rsp]`: no index, rsp as the base.
const SIB_RSP: u8 = 0x24;
const OPERAND_SIZE: u8 = 0x66;
const TWO_BYTE: u8 = 0x0f;

const PUSHFQ: u8 = 0x9c;
const POPFQ: u8 = 0x9d;
const PUSH_R64: u8 = 0x50;
const POP_R64: u8 = 0x58;
const MOV_R64_IMM64: u8 = 0xb8;
const MOV_RM_R: u8 = 0x89;
const MOV_R_RM: u8 = 0x8b;
const OR_R_RM: u8 = 0x0b;
const LEA: u8 = 0x8d;
const AND_RM_R: u8 = 0x21;
const OR_RM_R: u8 = 0x09;
/// Group 1 with an 8-bit immediate; /4 is `and`.
const GROUP1_IMM8: u8 = 0x83;
const GROUP1_AND: u8 = 4;
/// Group 2 by `cl`, and by an 8-bit immediate; /4 is `shl`, /5 `shr`.
const GROUP2_CL: u8 = 0xd3;
const GROUP2_IMM8: u8 = 0xc1;
const GROUP2_SHL: u8 = 4;
const GROUP2_SHR: u8 = 5;
/// Group 3; /2 is `not`, /3 `neg`.
const GROUP3: u8 = 0xf7;
const GROUP3_NOT: u8 = 2;
const GROUP3_NEG: u8 = 3;
/// `mov r/m64, imm32` (sign-extended); /0.
const MOV_RM_IMM32: u8 = 0xc7;
/// `movq r/m64, xmm` (with 66 and REX.W).
const MOVQ_RM_XMM: u8 = 0x7e;
/// Three-byte map 0F 3A: `pextrq` and `pinsrq` (with 66 and REX.W).
const MAP_3A: u8 = 0x3a;
const PEXTRQ: u8 = 0x16;
const PINSRQ: u8 = 0x22;
const JMP_REL32: u8 = 0xe9;
/// `pause`: `rep nop`.
pub const PAUSE: [u8; 2] = [0xf3, 0x90];

/// The vendors' recommended multi-byte NOPs, by length (index 0 is one
/// byte). None of them reads memory.
const NOPS: [&[u8]; 9] = [
    &[0x90],
    &[0x66, 0x90],
    &[0x0f, 0x1f, 0x00],
    &[0x0f, 0x1f, 0x40, 0x00],
    &[0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00],
    &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
];

/// `len` bytes of NOP instructions, the longest first.
pub fn nops(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut left = len;
    while left > 0 {
        let n = left.min(NOPS.len());
        out.extend_from_slice(NOPS[n - 1]);
        left -= n;
    }
    out
}

/// `jmp rel32` at address `at` to `target`, or `None` when the distance
/// does not fit in 32 bits.
pub fn jmp_rel32(at: u64, target: u64) -> Option<[u8; JMP_REL32_SIZE]> {
    let next = at.checked_add(JMP_REL32_SIZE as u64)?;
    let rel = i32::try_from(target.wrapping_sub(next) as i64).ok()?;
    let mut out = [0; JMP_REL32_SIZE];
    out[0] = JMP_REL32;
    out[1..].copy_from_slice(&rel.to_le_bytes());
    Some(out)
}

fn modrm(mode: u8, reg: u8, rm: u8) -> u8 {
    mode << 6 | (reg & LOW_BITS) << 3 | (rm & LOW_BITS)
}

/// REX with W when `wide`, and R and B from the registers' fourth bits.
fn rex(wide: bool, reg: u8, rm: u8) -> u8 {
    let mut r = REX;
    if wide {
        r |= REX_W;
    }
    if reg & HIGH_BIT != 0 {
        r |= REX_R;
    }
    if rm & HIGH_BIT != 0 {
        r |= REX_B;
    }
    r
}

/// Machine code under construction.
#[derive(Clone, Debug, Default)]
pub struct Emitter {
    bytes: Vec<u8>,
}

impl Emitter {
    /// Empty code.
    pub fn new() -> Emitter {
        Emitter::default()
    }

    /// The code.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Appends raw bytes.
    pub fn raw(&mut self, bytes: &[u8]) -> &mut Self {
        self.bytes.extend_from_slice(bytes);
        self
    }

    /// A 64-bit register-direct operation: REX.W, `opcode`, ModRM.
    fn op64(&mut self, opcode: &[u8], reg: u8, rm: u8) -> &mut Self {
        self.bytes.push(rex(true, reg, rm));
        self.bytes.extend_from_slice(opcode);
        self.bytes.push(modrm(MOD_REGISTER, reg, rm));
        self
    }

    /// An SSE operation with 66, REX.W and the 0F map: `movq`, `pextrq`
    /// and `pinsrq` all put the xmm register in ModRM.reg.
    fn sse64(&mut self, opcode: &[u8], xmm: Xmm, gpr: Gpr) -> &mut Self {
        self.bytes.push(OPERAND_SIZE);
        self.bytes.push(rex(true, xmm.0, gpr as u8));
        self.bytes.push(TWO_BYTE);
        self.bytes.extend_from_slice(opcode);
        self.bytes.push(modrm(MOD_REGISTER, xmm.0, gpr as u8));
        self
    }

    /// A one-byte opcode with the register in its low bits.
    fn short(&mut self, opcode: u8, r: Gpr) -> &mut Self {
        let n = r as u8;
        if n & HIGH_BIT != 0 {
            self.bytes.push(REX | REX_B);
        }
        self.bytes.push(opcode + (n & LOW_BITS));
        self
    }

    /// `pushfq`
    pub fn pushfq(&mut self) -> &mut Self {
        self.raw(&[PUSHFQ])
    }

    /// `popfq`
    pub fn popfq(&mut self) -> &mut Self {
        self.raw(&[POPFQ])
    }

    /// `push r`
    pub fn push(&mut self, r: Gpr) -> &mut Self {
        self.short(PUSH_R64, r)
    }

    /// `pop r`
    pub fn pop(&mut self, r: Gpr) -> &mut Self {
        self.short(POP_R64, r)
    }

    /// `mov dst, imm64`
    pub fn mov_imm64(&mut self, dst: Gpr, imm: u64) -> &mut Self {
        self.bytes.push(rex(true, 0, dst as u8));
        self.bytes.push(MOV_R64_IMM64 + (dst as u8 & LOW_BITS));
        self.raw(&imm.to_le_bytes())
    }

    /// `mov dst, src` (64-bit)
    pub fn mov(&mut self, dst: Gpr, src: Gpr) -> &mut Self {
        self.op64(&[MOV_RM_R], src as u8, dst as u8)
    }

    /// `mov dst32, src32`: the low halves, zero-extended into `dst`.
    pub fn mov32(&mut self, dst: Gpr, src: Gpr) -> &mut Self {
        let (reg, rm) = (src as u8, dst as u8);
        if (reg | rm) & HIGH_BIT != 0 {
            self.bytes.push(rex(false, reg, rm));
        }
        self.bytes.push(MOV_RM_R);
        self.bytes.push(modrm(MOD_REGISTER, reg, rm));
        self
    }

    /// `and dst, src`
    pub fn and(&mut self, dst: Gpr, src: Gpr) -> &mut Self {
        self.op64(&[AND_RM_R], src as u8, dst as u8)
    }

    /// `or dst, src`
    pub fn or(&mut self, dst: Gpr, src: Gpr) -> &mut Self {
        self.op64(&[OR_RM_R], src as u8, dst as u8)
    }

    /// `and dst, imm8` (sign-extended to 64 bits)
    pub fn and_imm8(&mut self, dst: Gpr, imm: i8) -> &mut Self {
        self.op64(&[GROUP1_IMM8], GROUP1_AND, dst as u8);
        self.raw(&imm.to_le_bytes())
    }

    /// `not r`
    pub fn not(&mut self, r: Gpr) -> &mut Self {
        self.op64(&[GROUP3], GROUP3_NOT, r as u8)
    }

    /// `neg r`
    pub fn neg(&mut self, r: Gpr) -> &mut Self {
        self.op64(&[GROUP3], GROUP3_NEG, r as u8)
    }

    /// `shl r, cl`
    pub fn shl_cl(&mut self, r: Gpr) -> &mut Self {
        self.op64(&[GROUP2_CL], GROUP2_SHL, r as u8)
    }

    /// `shr r, cl`
    pub fn shr_cl(&mut self, r: Gpr) -> &mut Self {
        self.op64(&[GROUP2_CL], GROUP2_SHR, r as u8)
    }

    /// `shr r, imm8`
    pub fn shr_imm(&mut self, r: Gpr, imm: u8) -> &mut Self {
        self.op64(&[GROUP2_IMM8], GROUP2_SHR, r as u8);
        self.raw(&[imm])
    }

    /// A 64-bit operation on `[rsp + disp]`: REX.W, `opcode`, ModRM, SIB.
    fn rsp_disp8(&mut self, opcode: u8, reg: u8, disp: i8) -> &mut Self {
        self.bytes.push(rex(true, reg, Gpr::Rsp as u8));
        self.bytes.push(opcode);
        self.bytes.push(modrm(MOD_DISP8, reg, RM_SIB));
        self.bytes.push(SIB_RSP);
        self.raw(&disp.to_le_bytes())
    }

    /// `lea rsp, [rsp + disp]`: moves the stack pointer without changing
    /// a flag.
    pub fn lea_rsp(&mut self, disp: i8) -> &mut Self {
        self.rsp_disp8(LEA, Gpr::Rsp as u8, disp)
    }

    /// `mov dst, qword ptr [rsp + disp]`
    pub fn load_rsp(&mut self, dst: Gpr, disp: i8) -> &mut Self {
        self.rsp_disp8(MOV_R_RM, dst as u8, disp)
    }

    /// `mov qword ptr [rsp + disp], src`
    pub fn store_rsp(&mut self, disp: i8, src: Gpr) -> &mut Self {
        self.rsp_disp8(MOV_RM_R, src as u8, disp)
    }

    /// `or dst, qword ptr [rsp + disp]`
    pub fn or_rsp(&mut self, dst: Gpr, disp: i8) -> &mut Self {
        self.rsp_disp8(OR_R_RM, dst as u8, disp)
    }

    /// `mov qword ptr [base + disp], 0`.
    ///
    /// # Panics
    ///
    /// When `base` is rsp or r12, which need a SIB byte this encoder does
    /// not write: a bug in the routine asking for it.
    pub fn store_zero_qword(&mut self, base: Gpr, disp: i8) -> &mut Self {
        let b = base as u8;
        assert!(
            b & LOW_BITS != RM_SIB,
            "{base:?} as a base needs a SIB byte"
        );
        self.bytes.push(rex(true, 0, b));
        self.bytes.push(MOV_RM_IMM32);
        self.bytes.push(modrm(MOD_DISP8, 0, b));
        self.raw(&disp.to_le_bytes());
        self.raw(&0u32.to_le_bytes())
    }

    /// `movq dst, src`: the low 64 bits of `src`.
    pub fn movq_from_xmm(&mut self, dst: Gpr, src: Xmm) -> &mut Self {
        self.sse64(&[MOVQ_RM_XMM], src, dst)
    }

    /// `pextrq dst, src, lane`: 64-bit lane `lane` (0 or 1) of `src`.
    pub fn pextrq(&mut self, dst: Gpr, src: Xmm, lane: u8) -> &mut Self {
        self.sse64(&[MAP_3A, PEXTRQ], src, dst);
        self.raw(&[lane])
    }

    /// `pinsrq dst, src, lane`: writes 64-bit lane `lane` of `dst` and no
    /// other bit of it (nor of the wider register it is part of).
    pub fn pinsrq(&mut self, dst: Xmm, src: Gpr, lane: u8) -> &mut Self {
        self.sse64(&[MAP_3A, PINSRQ], dst, src);
        self.raw(&[lane])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Code, Decoder, DecoderOptions, Instruction, Register};

    const ALL: [Gpr; 16] = [
        Gpr::Rax,
        Gpr::Rcx,
        Gpr::Rdx,
        Gpr::Rbx,
        Gpr::Rsp,
        Gpr::Rbp,
        Gpr::Rsi,
        Gpr::Rdi,
        Gpr::R8,
        Gpr::R9,
        Gpr::R10,
        Gpr::R11,
        Gpr::R12,
        Gpr::R13,
        Gpr::R14,
        Gpr::R15,
    ];

    /// The one instruction `bytes` holds.
    fn one(bytes: &[u8]) -> Instruction {
        let mut d = Decoder::new(64, bytes, DecoderOptions::NONE);
        let i = d.decode();
        assert!(!i.is_invalid(), "{bytes:02x?}");
        assert_eq!(i.len(), bytes.len(), "{bytes:02x?}");
        i
    }

    fn encoded(f: impl FnOnce(&mut Emitter)) -> Instruction {
        let mut e = Emitter::new();
        f(&mut e);
        one(&e.into_bytes())
    }

    fn gpr(r: Gpr) -> Register {
        Register::RAX + r as u32
    }

    fn gpr32(r: Gpr) -> Register {
        Register::EAX + r as u32
    }

    fn xmm(n: u8) -> Register {
        Register::XMM0 + u32::from(n)
    }

    #[test]
    fn register_forms_decode_back_for_every_register() {
        for r in ALL {
            let i = encoded(|e| {
                e.push(r);
            });
            assert_eq!((i.code(), i.op0_register()), (Code::Push_r64, gpr(r)));
            let i = encoded(|e| {
                e.pop(r);
            });
            assert_eq!((i.code(), i.op0_register()), (Code::Pop_r64, gpr(r)));
            let i = encoded(|e| {
                e.mov_imm64(r, 0x1122_3344_5566_7788);
            });
            assert_eq!(i.code(), Code::Mov_r64_imm64);
            assert_eq!(
                (i.op0_register(), i.immediate64()),
                (gpr(r), 0x1122_3344_5566_7788)
            );
            for (op, code) in [
                (
                    Emitter::not as fn(&mut Emitter, Gpr) -> &mut Emitter,
                    Code::Not_rm64,
                ),
                (Emitter::neg, Code::Neg_rm64),
                (Emitter::shl_cl, Code::Shl_rm64_CL),
                (Emitter::shr_cl, Code::Shr_rm64_CL),
            ] {
                let i = encoded(|e| {
                    op(e, r);
                });
                assert_eq!((i.code(), i.op0_register()), (code, gpr(r)));
            }
            let i = encoded(|e| {
                e.shr_imm(r, 8);
            });
            assert_eq!(
                (i.code(), i.op0_register(), i.immediate8()),
                (Code::Shr_rm64_imm8, gpr(r), 8)
            );
            let i = encoded(|e| {
                e.and_imm8(r, -64);
            });
            assert_eq!(i.code(), Code::And_rm64_imm8);
            assert_eq!((i.op0_register(), i.immediate8to64()), (gpr(r), -64));
            for other in ALL {
                for (op, code) in [
                    (
                        Emitter::mov as fn(&mut Emitter, Gpr, Gpr) -> &mut Emitter,
                        Code::Mov_rm64_r64,
                    ),
                    (Emitter::and, Code::And_rm64_r64),
                    (Emitter::or, Code::Or_rm64_r64),
                ] {
                    let i = encoded(|e| {
                        op(e, r, other);
                    });
                    assert_eq!(
                        (i.code(), i.op0_register(), i.op1_register()),
                        (code, gpr(r), gpr(other))
                    );
                }
                let i = encoded(|e| {
                    e.mov32(r, other);
                });
                assert_eq!(
                    (i.code(), i.op0_register(), i.op1_register()),
                    (Code::Mov_rm32_r32, gpr32(r), gpr32(other))
                );
            }
        }
    }

    #[test]
    fn sse_forms_decode_back_for_every_register_pair() {
        for n in 0..REGISTERS {
            let x = Xmm::new(n).unwrap();
            for r in ALL {
                let i = encoded(|e| {
                    e.movq_from_xmm(r, x);
                });
                assert_eq!(
                    (i.code(), i.op0_register(), i.op1_register()),
                    (Code::Movq_rm64_xmm, gpr(r), xmm(n))
                );
                let i = encoded(|e| {
                    e.pextrq(r, x, 1);
                });
                assert_eq!(
                    (i.code(), i.op0_register(), i.op1_register(), i.immediate8()),
                    (Code::Pextrq_rm64_xmm_imm8, gpr(r), xmm(n), 1)
                );
                let i = encoded(|e| {
                    e.pinsrq(x, r, 0);
                });
                assert_eq!(
                    (i.code(), i.op0_register(), i.op1_register(), i.immediate8()),
                    (Code::Pinsrq_xmm_rm64_imm8, xmm(n), gpr(r), 0)
                );
            }
        }
        assert_eq!(Xmm::new(REGISTERS), None);
    }

    #[test]
    fn a_zero_store_names_its_base_and_displacement() {
        for r in ALL.into_iter().filter(|&r| r as u8 & LOW_BITS != RM_SIB) {
            for disp in [0i8, 8, 56, -8] {
                let i = encoded(|e| {
                    e.store_zero_qword(r, disp);
                });
                assert_eq!(i.code(), Code::Mov_rm64_imm32);
                assert_eq!(i.memory_base(), gpr(r));
                assert_eq!(i.memory_displacement64(), disp as i64 as u64);
                assert_eq!(i.immediate32to64(), 0);
            }
        }
    }

    #[test]
    fn stack_slot_forms_name_rsp_and_their_displacement() {
        let i = encoded(|e| {
            e.lea_rsp(-64);
        });
        assert_eq!(
            (i.code(), i.op0_register()),
            (Code::Lea_r64_m, Register::RSP)
        );
        assert_eq!(
            (i.memory_base(), i.memory_displacement64()),
            (Register::RSP, -64i64 as u64)
        );
        for r in ALL {
            for disp in [0i8, 8, 64, 72, -8] {
                for (op, code, memory_operand) in [
                    (
                        Emitter::load_rsp as fn(&mut Emitter, Gpr, i8) -> &mut Emitter,
                        Code::Mov_r64_rm64,
                        1,
                    ),
                    (Emitter::or_rsp, Code::Or_r64_rm64, 1),
                    (|e, r, d| e.store_rsp(d, r), Code::Mov_rm64_r64, 0),
                ] {
                    let i = encoded(|e| {
                        op(e, r, disp);
                    });
                    let register = i.op_register(1 - memory_operand);
                    assert_eq!((i.code(), register), (code, gpr(r)));
                    assert_eq!(i.memory_base(), Register::RSP);
                    assert_eq!(i.memory_index(), Register::None);
                    assert_eq!(i.memory_displacement64(), disp as i64 as u64);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "needs a SIB byte")]
    fn a_zero_store_based_on_rsp_is_refused() {
        Emitter::new().store_zero_qword(Gpr::Rsp, 0);
    }

    #[test]
    fn flags_and_nops_and_pause_decode_back() {
        assert_eq!(
            encoded(|e| {
                e.pushfq();
            })
            .code(),
            Code::Pushfq
        );
        assert_eq!(
            encoded(|e| {
                e.popfq();
            })
            .code(),
            Code::Popfq
        );
        assert_eq!(one(&PAUSE).code(), Code::Pause);
        for len in 1..=20 {
            let bytes = nops(len);
            assert_eq!(bytes.len(), len);
            let mut d = Decoder::new(64, &bytes, DecoderOptions::NONE);
            for i in d.iter() {
                assert!(
                    matches!(
                        i.code(),
                        Code::Nopd | Code::Nopw | Code::Nop_rm32 | Code::Nop_rm16
                    ),
                    "{i:?}"
                );
            }
        }
    }

    #[test]
    fn jmp_rel32_reaches_both_ways_within_2_gib_only() {
        const AT: u64 = 0x1_4000_1000;
        let j = jmp_rel32(AT, AT + 0x100).unwrap();
        let mut d = Decoder::with_ip(64, &j, AT, DecoderOptions::NONE);
        let i = d.decode();
        assert_eq!(
            (i.code(), i.near_branch64()),
            (Code::Jmp_rel32_64, AT + 0x100)
        );
        let back = jmp_rel32(AT, AT - 0x1000).unwrap();
        let mut d = Decoder::with_ip(64, &back, AT, DecoderOptions::NONE);
        assert_eq!(d.decode().near_branch64(), AT - 0x1000);
        let farthest = AT + JMP_REL32_SIZE as u64 + i32::MAX as u64;
        assert!(jmp_rel32(AT, farthest).is_some());
        assert!(jmp_rel32(AT, farthest + 1).is_none());
        assert!(jmp_rel32(u64::MAX - 2, 0).is_none());
    }
}
