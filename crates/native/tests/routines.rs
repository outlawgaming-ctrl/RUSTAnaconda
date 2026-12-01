//! The patch island's routines run natively (Linux and Windows x86-64) on
//! test inputs, against the bit-by-bit models of the instructions they
//! replace (`anaconda_scan::routine::model`). Each routine is mapped
//! read-execute through the native space backend with its jump back aimed
//! at a `ret`, and called with every xmm register, the general registers
//! it uses and the flags set to known values: only the instruction's own
//! effect may change.
//!
//! No test here needs the replaced instruction: the host may lack it.

use anaconda_loader::Protection;
use anaconda_native::space::Space;
use anaconda_native::{Placement, PAGE_SIZE};
use anaconda_scan::encode::{jmp_rel32, JMP_REL32_SIZE};
use anaconda_scan::routine::{model, replacement, Replacement};
use iced_x86::{Code, Decoder, DecoderOptions};
use std::arch::asm;
use std::arch::x86_64::__m128i;

/// `ret`, where the routine's jump back lands.
const RET: u8 = 0xc3;
/// `jmp r11`: the way out for a routine run on a stack of the test's own.
const JMP_R11: [u8; 3] = [0x41, 0xff, 0xe3];
/// Registers an SSE encoding without EVEX names.
const XMM_COUNT: usize = 16;
/// Values per field combination.
const SAMPLES: usize = 8;
/// rax, rcx, rdx, r8 and r9: the general registers the routines save.
const GPR_COUNT: usize = 5;
/// Arithmetic flags all set (CF PF AF ZF SF OF), plus the reserved bit 1.
const FLAGS_SET: u64 = 0x8d7;
/// Arithmetic flags all clear.
const FLAGS_CLEAR: u64 = 0x002;
/// The flags the routines must keep: CF PF AF ZF SF OF and DF.
const ARITHMETIC_FLAGS: u64 = 0xcd5;
/// Opcode prefixes and bytes of the SSE4a instructions.
const PREFIX_INSERTQ: u8 = 0xf2;
const PREFIX_EXTRQ: u8 = 0x66;
const OP_IMMEDIATE: u8 = 0x78;
const OP_REGISTER: u8 = 0x79;
/// A field length of 0 means 64.
const LEN_64: u8 = 0;
/// Register pairs (destination, source): low and high registers, both
/// orders, and one register as both.
const PAIRS: [(u8, u8); 6] = [(0, 1), (1, 0), (8, 9), (15, 3), (2, 14), (5, 5)];
/// Field lengths and indices to try (6-bit raw fields).
const LENS: [u8; 7] = [LEN_64, 1, 7, 16, 32, 33, 63];
const INDICES: [u8; 6] = [0, 1, 13, 31, 32, 63];

/// Registers and flags around one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct State {
    xmm: [[u64; 2]; XMM_COUNT],
    gpr: [u64; GPR_COUNT],
    flags: u64,
}

/// A deterministic xorshift generator: the same inputs every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn state(&mut self, flags: u64) -> State {
        let mut s = State {
            xmm: [[0; 2]; XMM_COUNT],
            gpr: [0; GPR_COUNT],
            flags,
        };
        for x in &mut s.xmm {
            *x = [self.next(), self.next()];
        }
        for g in &mut s.gpr {
            *g = self.next();
        }
        s
    }
}

/// A routine mapped read-execute, ending in its jump back to a `ret`.
struct Mapped {
    space: Space,
}

impl Mapped {
    fn new(routine: &[u8]) -> Mapped {
        Mapped::with_exit(routine, &[RET])
    }

    /// The routine with its jump back aimed at `exit`, at the page's end.
    fn with_exit(routine: &[u8], exit: &[u8]) -> Mapped {
        let mut space = Space::reserve(0, PAGE_SIZE, Placement::Moved).unwrap();
        let base = space.base();
        let exit_at = PAGE_SIZE - exit.len();
        let bytes = space.bytes_mut();
        bytes[..routine.len()].copy_from_slice(routine);
        let back = jmp_rel32(base + routine.len() as u64, base + exit_at as u64).unwrap();
        bytes[routine.len()..routine.len() + JMP_REL32_SIZE].copy_from_slice(&back);
        bytes[exit_at..].copy_from_slice(exit);
        space
            .protect(0..PAGE_SIZE, Protection::ReadExecute)
            .unwrap();
        Mapped { space }
    }

    /// Calls the routine with `before`'s registers and flags; returns them
    /// after, and the flags read just before the call.
    fn call(&self, before: &State) -> (State, u64) {
        let to = |v: [u64; 2]| -> __m128i {
            // SAFETY: both are 16 plain bytes.
            unsafe { std::mem::transmute(v) }
        };
        let from = |v: __m128i| -> [u64; 2] {
            // SAFETY: as above.
            unsafe { std::mem::transmute(v) }
        };
        let mut x: [__m128i; XMM_COUNT] = before.xmm.map(to);
        let mut g = before.gpr;
        let (flags_in, flags_out): (u64, u64);
        // SAFETY: the routine is position-independent code that keeps the
        // stack balanced and returns through the `ret` its jump reaches;
        // every register it may change is an operand here. The flags set
        // before the call keep DF clear.
        unsafe {
            asm!(
                "push {set}",
                "popfq",
                "pushfq",
                "pop {before}",
                "call {f}",
                "pushfq",
                "pop {after}",
                f = in(reg) self.space.base(),
                set = in(reg) before.flags,
                before = out(reg) flags_in,
                after = out(reg) flags_out,
                inout("rax") g[0],
                inout("rcx") g[1],
                inout("rdx") g[2],
                inout("r8") g[3],
                inout("r9") g[4],
                inout("xmm0") x[0],
                inout("xmm1") x[1],
                inout("xmm2") x[2],
                inout("xmm3") x[3],
                inout("xmm4") x[4],
                inout("xmm5") x[5],
                inout("xmm6") x[6],
                inout("xmm7") x[7],
                inout("xmm8") x[8],
                inout("xmm9") x[9],
                inout("xmm10") x[10],
                inout("xmm11") x[11],
                inout("xmm12") x[12],
                inout("xmm13") x[13],
                inout("xmm14") x[14],
                inout("xmm15") x[15],
            );
        }
        let after = State {
            xmm: x.map(from),
            gpr: g,
            flags: flags_out,
        };
        (after, flags_in)
    }
}

/// An SSE4a instruction: `prefix`, a REX if a register is above xmm7,
/// `0F op`, a register-direct ModRM, then `immediates`.
fn sse4a(prefix: u8, op: u8, reg: u8, rm: u8, immediates: &[u8]) -> Vec<u8> {
    const REX: u8 = 0x40;
    const REX_R: u8 = 0x04;
    const REX_B: u8 = 0x01;
    const HIGH: u8 = 0x08;
    const LOW: u8 = 0x07;
    const MOD_REGISTER: u8 = 0xc0;
    let mut v = vec![prefix];
    if (reg | rm) & HIGH != 0 {
        let r = if reg & HIGH != 0 { REX_R } else { 0 };
        let b = if rm & HIGH != 0 { REX_B } else { 0 };
        v.push(REX | r | b);
    }
    v.extend_from_slice(&[0x0f, op, MOD_REGISTER | (reg & LOW) << 3 | (rm & LOW)]);
    v.extend_from_slice(immediates);
    v
}

/// The routine replacing `instruction`, which must decode as `code`.
fn routine_for(instruction: &[u8], code: Code) -> Mapped {
    let i = Decoder::new(64, instruction, DecoderOptions::AMD).decode();
    assert_eq!(
        (i.code(), i.len()),
        (code, instruction.len()),
        "{instruction:02x?}"
    );
    match replacement(&i) {
        Ok(Replacement::Routine(r)) => Mapped::new(&r),
        other => panic!("{instruction:02x?}: {other:?}"),
    }
}

/// Runs `mapped` on samples from `rng` (each prepared by `prepare`) and
/// checks that only `dst` changed, to what `want` says, with the flags and
/// general registers kept.
fn check(
    mapped: &Mapped,
    rng: &mut Rng,
    dst: u8,
    prepare: impl Fn(&mut State),
    want: impl Fn(&State) -> Option<[u64; 2]>,
    what: &str,
) {
    for flags in [FLAGS_SET, FLAGS_CLEAR] {
        for _ in 0..SAMPLES {
            let mut before = rng.state(flags);
            prepare(&mut before);
            let Some(result) = want(&before) else {
                continue;
            };
            let (after, flags_in) = mapped.call(&before);
            let mut expected = before;
            expected.xmm[usize::from(dst)] = result;
            expected.flags = after.flags;
            assert_eq!(after, expected, "{what}: {before:x?}");
            assert_eq!(
                after.flags & ARITHMETIC_FLAGS,
                flags_in & ARITHMETIC_FLAGS,
                "{what}: flags"
            );
        }
    }
}

#[test]
fn insertq_with_immediates_matches_the_model() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for (dst, src) in PAIRS {
        for len in LENS {
            for index in INDICES {
                let instr = sse4a(PREFIX_INSERTQ, OP_IMMEDIATE, dst, src, &[len, index]);
                let probe = model::insertq([0; 2], [0; 2], len, index);
                if probe.is_none() {
                    // Undefined: refused at planning (routine.rs tests).
                    continue;
                }
                let mapped = routine_for(&instr, Code::Insertq_xmm_xmm_imm8_imm8);
                let what = format!("insertq xmm{dst}, xmm{src}, {len}, {index}");
                check(
                    &mapped,
                    &mut rng,
                    dst,
                    |_| {},
                    |s| {
                        model::insertq(s.xmm[usize::from(dst)], s.xmm[usize::from(src)], len, index)
                    },
                    &what,
                );
            }
        }
    }
}

#[test]
fn extrq_with_immediates_matches_the_model() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for (dst, _) in PAIRS {
        for len in LENS {
            for index in INDICES {
                if model::extrq([0; 2], len, index).is_none() {
                    continue;
                }
                let instr = sse4a(PREFIX_EXTRQ, OP_IMMEDIATE, 0, dst, &[len, index]);
                let mapped = routine_for(&instr, Code::Extrq_xmm_imm8_imm8);
                let what = format!("extrq xmm{dst}, {len}, {index}");
                check(
                    &mapped,
                    &mut rng,
                    dst,
                    |_| {},
                    |s| model::extrq(s.xmm[usize::from(dst)], len, index),
                    &what,
                );
            }
        }
    }
}

/// Puts `len` and `index` where the register forms read them: bits 5:0
/// and 13:8 of `lane`, with the other bits of those bytes set, which the
/// instructions ignore.
fn put_fields(v: &mut u64, len: u8, index: u8) {
    const IGNORED_BITS: u8 = 0xc0;
    *v = (*v & !0xffff) | u64::from(len | IGNORED_BITS) | u64::from(index | IGNORED_BITS) << 8;
}

#[test]
fn insertq_with_register_fields_matches_the_model() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    for (dst, src) in PAIRS {
        let instr = sse4a(PREFIX_INSERTQ, OP_REGISTER, dst, src, &[]);
        let mapped = routine_for(&instr, Code::Insertq_xmm_xmm);
        for len in LENS {
            for index in INDICES {
                let what = format!("insertq xmm{dst}, xmm{src} ({len}, {index})");
                check(
                    &mapped,
                    &mut rng,
                    dst,
                    |s| put_fields(&mut s.xmm[usize::from(src)][1], len, index),
                    |s| model::insertq_register(s.xmm[usize::from(dst)], s.xmm[usize::from(src)]),
                    &what,
                );
            }
        }
    }
}

#[test]
fn extrq_with_register_fields_matches_the_model() {
    let mut rng = Rng(0xfedc_ba98_7654_3210);
    for (dst, src) in PAIRS {
        let instr = sse4a(PREFIX_EXTRQ, OP_REGISTER, dst, src, &[]);
        let mapped = routine_for(&instr, Code::Extrq_xmm_xmm);
        for len in LENS {
            for index in INDICES {
                let what = format!("extrq xmm{dst}, xmm{src} ({len}, {index})");
                check(
                    &mapped,
                    &mut rng,
                    dst,
                    |s| put_fields(&mut s.xmm[usize::from(src)][0], len, index),
                    |s| model::extrq_register(s.xmm[usize::from(dst)], s.xmm[usize::from(src)]),
                    &what,
                );
            }
        }
    }
}

#[test]
fn register_fields_past_bit_63_keep_the_bits_inside_the_quadword() {
    // Undefined in the APM; the routine's documented choice: the field
    // shifted to its index, the bits past 63 dropped.
    const LEN: u8 = 16;
    const INDEX: u8 = 56;
    let instr = sse4a(PREFIX_INSERTQ, OP_REGISTER, 0, 1, &[]);
    let mapped = routine_for(&instr, Code::Insertq_xmm_xmm);
    let mut before = Rng(7).state(FLAGS_CLEAR);
    before.xmm[0] = [0x0123_4567_89ab_cdef, 0x1111];
    before.xmm[1] = [0xffff_ffff_ffff_ff5a, 0];
    put_fields(&mut before.xmm[1][1], LEN, INDEX);
    let (after, _) = mapped.call(&before);
    assert_eq!(after.xmm[0], [0x5a23_4567_89ab_cdef, 0x1111]);
}

/// Bytes of the test buffer: three cache lines.
const LINES: usize = 3;
const LINE: usize = anaconda_scan::routine::CLZERO_LINE as usize;
/// What the buffer holds before `clzero`.
const FILL: u8 = 0xa5;

/// Runs `mapped` (a `clzero` routine) with rax = `rax`, which names
/// `address` in `buffer` (at `buffer_va`), and checks that only the line
/// holding it became zero and no register changed.
fn check_clzero(mapped: &Mapped, buffer: &mut [u8], buffer_va: u64, rax: u64, address: u64) {
    buffer.fill(FILL);
    let mut before = Rng(rax | 1).state(FLAGS_SET);
    before.gpr[0] = rax;
    let (after, flags_in) = mapped.call(&before);
    let mut expected = before;
    expected.flags = after.flags;
    assert_eq!(after, expected, "registers, rax {rax:#x}");
    assert_eq!(after.flags & ARITHMETIC_FLAGS, flags_in & ARITHMETIC_FLAGS);
    let line = model::clzero_line(address);
    for (i, &b) in buffer.iter().enumerate() {
        let va = buffer_va + i as u64;
        let want = if line.contains(&va) { 0 } else { FILL };
        assert_eq!(b, want, "byte {i} after clzero with rax {rax:#x}");
    }
}

#[test]
fn clzero_zeroes_exactly_the_line_holding_rax() {
    /// `clzero`
    const CLZERO: [u8; 3] = [0x0f, 0x01, 0xfc];
    let mapped = routine_for(&CLZERO, Code::Clzeroq);
    let mut space = Space::reserve(0, PAGE_SIZE, Placement::Moved).unwrap();
    let va = space.base();
    let buffer = &mut space.bytes_mut()[..LINES * LINE];
    for into in [0, 1, LINE / 2, LINE - 1] {
        let address = va + (LINE + into) as u64;
        check_clzero(&mapped, buffer, va, address, address);
    }
}

#[test]
fn clzero_with_a_32_bit_address_uses_eax() {
    /// `clzero` with an address-size prefix: the address is eax.
    const CLZERO_32: [u8; 4] = [0x67, 0x0f, 0x01, 0xfc];
    /// A free address below 4 GiB for the buffer.
    const LOW: u64 = 0x6a00_0000;
    /// Bits above eax that the routine must ignore.
    const HIGH_GARBAGE: u64 = 0xdead_beef_0000_0000;
    let mapped = routine_for(&CLZERO_32, Code::Clzerod);
    let mut space = Space::reserve(LOW, PAGE_SIZE, Placement::Preferred).unwrap();
    let va = space.base();
    assert!(va < 1 << 32, "the buffer must be below 4 GiB, got {va:#x}");
    let buffer = &mut space.bytes_mut()[..LINES * LINE];
    let address = va + LINE as u64 + 5;
    check_clzero(&mapped, buffer, va, HIGH_GARBAGE | address, address);
}

/// Runs `mapped` (a `clzero` routine ending in `jmp r11`) with rsp at
/// `rsp`, on a stack of the test's own, and `gpr` and `flags` set; returns
/// the registers and flags after it.
fn run_on_stack(
    mapped: &Mapped,
    rsp: u64,
    gpr: [u64; GPR_COUNT],
    flags: u64,
) -> ([u64; GPR_COUNT], u64) {
    let mut g = gpr;
    let flags_out: u64;
    // SAFETY: rsp moves to a writable page the test owns and back; the
    // routine keeps it balanced and leaves through `jmp r11` to the label,
    // and every register it may change is an operand here. r12 holds the
    // host rsp meanwhile. The flags set keep DF clear.
    unsafe {
        asm!(
            "mov r12, rsp",
            "mov rsp, {stack}",
            "push {set}",
            "popfq",
            "lea r11, [rip + 2f]",
            "jmp {f}",
            "2:",
            "pushfq",
            "pop {after}",
            "mov rsp, r12",
            f = in(reg) mapped.space.base(),
            stack = in(reg) rsp,
            set = in(reg) flags,
            after = out(reg) flags_out,
            out("r11") _,
            out("r12") _,
            inout("rax") g[0],
            inout("rcx") g[1],
            inout("rdx") g[2],
            inout("r8") g[3],
            inout("r9") g[4],
        );
    }
    (g, flags_out)
}

#[test]
fn clzero_keeps_its_saves_when_the_line_holds_the_stack() {
    /// `clzero`
    const CLZERO: [u8; 3] = [0x0f, 0x01, 0xfc];
    /// rsp, as an offset in the stack page: 16 mod 64, so the line
    /// holding it also holds bytes below it.
    const RSP_AT: usize = PAGE_SIZE / 2 + 16;
    /// Addresses from this far below rsp, past the routine's frame, up to
    /// a line above it.
    const BELOW: usize = 3 * LINE;
    let i = Decoder::new(64, &CLZERO, DecoderOptions::AMD).decode();
    let Ok(Replacement::Routine(routine)) = replacement(&i) else {
        panic!("clzero has a routine");
    };
    let mapped = Mapped::with_exit(&routine, &JMP_R11);
    let mut stack = Space::reserve(0, PAGE_SIZE, Placement::Moved).unwrap();
    let base = stack.base();
    let rsp = base + RSP_AT as u64;
    let mut rng = Rng(0x5851_f42d_4c95_7f2d);
    for flags in [FLAGS_SET, FLAGS_CLEAR] {
        for k in 0..BELOW + LINE {
            let rax = rsp - BELOW as u64 + k as u64;
            stack.bytes_mut().fill(FILL);
            let mut gpr = rng.state(flags).gpr;
            gpr[0] = rax;
            let (after, flags_out) = run_on_stack(&mapped, rsp, gpr, flags);
            assert_eq!(
                after,
                gpr,
                "registers, rax at rsp{:+}",
                k as i64 - BELOW as i64
            );
            assert_eq!(
                flags_out & ARITHMETIC_FLAGS,
                flags & ARITHMETIC_FLAGS,
                "flags, rax at rsp{:+}",
                k as i64 - BELOW as i64
            );
            // At and above rsp, exactly the line is zero; below it is dead.
            let line = model::clzero_line(rax);
            for (at, &b) in stack.bytes_mut().iter().enumerate().skip(RSP_AT) {
                let va = base + at as u64;
                let want = if line.contains(&va) { 0 } else { FILL };
                assert_eq!(b, want, "byte at rsp+{} with rax {rax:#x}", at - RSP_AT);
            }
        }
    }
}
