//! Hand assembly for the scan's tests. Every byte sequence is a named
//! const with its assembly; `Asm` places them at known RVAs of .text and
//! fills in rip-relative and rel32 operands.

#![allow(dead_code)]

use anaconda_loader::testpe::{self, put32, TestPe};
use anaconda_loader::Executable;
use anaconda_scan::{scan, Caps, Scan};

/// `ret`
pub const RET: &[u8] = &[0xc3];
/// `nop`
pub const NOP: &[u8] = &[0x90];
/// `int3`
pub const INT3: &[u8] = &[0xcc];
/// `push es`: invalid in 64-bit mode, so it never decodes.
pub const INVALID: &[u8] = &[0x06];
/// `test eax, eax`
pub const TEST_EAX: &[u8] = &[0x85, 0xc0];

/// `mov rax, gs:[0x58]`
pub const MOV_RAX_GS_58: &[u8] = &[0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
/// `mov rcx, gs:[rax+0x10]`
pub const MOV_RCX_GS_RAX_10: &[u8] = &[0x65, 0x48, 0x8b, 0x48, 0x10];
/// `mov rax, gs:[0x30]`
pub const MOV_RAX_GS_30: &[u8] = &[0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00];
/// `mov rcx, [rax+0x58]`
pub const MOV_RCX_RAX_58: &[u8] = &[0x48, 0x8b, 0x48, 0x58];
/// `mov eax, gs:[0x1234]`
pub const MOV_EAX_GS_1234: &[u8] = &[0x65, 0x8b, 0x04, 0x25, 0x34, 0x12, 0x00, 0x00];
/// `mov rax, fs:[0]`
pub const MOV_RAX_FS_0: &[u8] = &[0x64, 0x48, 0x8b, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00];
/// `mov gs:[0x68], eax`
pub const MOV_GS_68_EAX: &[u8] = &[0x65, 0x89, 0x04, 0x25, 0x68, 0x00, 0x00, 0x00];
/// `mov rcx, gs:[rax+rdx*8+0x1480]`
pub const MOV_RCX_GS_INDEXED: &[u8] = &[0x65, 0x48, 0x8b, 0x8c, 0xd0, 0x80, 0x14, 0x00, 0x00];
/// `mov rax, gs:[0x1_0000_0058]` (moffs64): above 4 GiB, not field 0x58.
pub const MOV_RAX_GS_FAR_58: &[u8] = &[
    0x65, 0x48, 0xa1, 0x58, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
];
/// `mov rax, gs:[0x58]` (moffs64 below 4 GiB): field 0x58.
pub const MOV_RAX_GS_MOFFS_58: &[u8] = &[
    0x65, 0x48, 0xa1, 0x58, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];
/// `mov rcx, [rax+rdx*8+0x1480]`
pub const MOV_RCX_RAX_INDEXED: &[u8] = &[0x48, 0x8b, 0x8c, 0xd0, 0x80, 0x14, 0x00, 0x00];
/// `mov rcx, [rdx+rax*8+0x1480]`: the self pointer as the index.
pub const MOV_RCX_RDX_RAX_INDEXED: &[u8] = &[0x48, 0x8b, 0x8c, 0xc2, 0x80, 0x14, 0x00, 0x00];
/// `cmp rax, gs:[0x30]`: reads the self pointer but loads no register.
pub const CMP_RAX_GS_30: &[u8] = &[0x65, 0x48, 0x3b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00];
/// `mov rcx, [rax+8]`
pub const MOV_RCX_RAX_8: &[u8] = &[0x48, 0x8b, 0x48, 0x08];
/// `mov rax, fs:[rcx+8]`
pub const MOV_RAX_FS_RCX_8: &[u8] = &[0x64, 0x48, 0x8b, 0x41, 0x08];
/// `mov rax, gs:[rip+rel32]`
pub const MOV_RAX_GS_RIP: &[u8] = &[0x65, 0x48, 0x8b, 0x05];
/// `lods al, gs:[rsi]`
pub const LODS_GS: &[u8] = &[0x65, 0xac];
/// `mov rax, rbx`
pub const MOV_RAX_RBX: &[u8] = &[0x48, 0x89, 0xd8];
/// `gs nop`: a segment prefix with no memory operand.
pub const GS_NOP: &[u8] = &[0x65, 0x90];

/// `insertq xmm0, xmm1, 0x10, 0x20` (SSE4a)
pub const INSERTQ: &[u8] = &[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x20];
/// `extrq xmm0, 0x10, 0x20` (SSE4a)
pub const EXTRQ: &[u8] = &[0x66, 0x0f, 0x78, 0xc0, 0x10, 0x20];
/// `clzero`
pub const CLZERO: &[u8] = &[0x0f, 0x01, 0xfc];
/// `monitorx`
pub const MONITORX: &[u8] = &[0x0f, 0x01, 0xfa];
/// `mwaitx`
pub const MWAITX: &[u8] = &[0x0f, 0x01, 0xfb];
/// `rdpid rax`
pub const RDPID: &[u8] = &[0xf3, 0x0f, 0xc7, 0xf8];
/// `clwb [rax]`
pub const CLWB: &[u8] = &[0x66, 0x0f, 0xae, 0x30];
/// `sha1msg1 xmm0, xmm1`
pub const SHA1MSG1: &[u8] = &[0x0f, 0x38, 0xc9, 0xc1];
/// `vaddps zmm0, zmm1, zmm2` (AVX-512)
pub const VADDPS_ZMM: &[u8] = &[0x62, 0xf1, 0x74, 0x48, 0x58, 0xc2];
/// `blcfill eax, ecx` (TBM)
pub const BLCFILL: &[u8] = &[0x8f, 0xe9, 0x78, 0x01, 0xc9];
/// `vpcmov xmm0, xmm1, xmm2, xmm3` (XOP)
pub const VPCMOV: &[u8] = &[0x8f, 0xe8, 0x70, 0xa2, 0xc2, 0x30];
/// `vfmaddps xmm0, xmm1, xmm2, xmm3` (FMA4)
pub const VFMADDPS: &[u8] = &[0xc4, 0xe3, 0xf1, 0x68, 0xc3, 0x20];
/// `bextr eax, ecx, edx` (BMI1: baseline)
pub const BEXTR: &[u8] = &[0xc4, 0xe2, 0x68, 0xf7, 0xc1];

/// `adcx rax, rcx` (ADX)
pub const ADCX: &[u8] = &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc1];
/// `aesenc xmm0, xmm1` (AES)
pub const AESENC: &[u8] = &[0x66, 0x0f, 0x38, 0xdc, 0xc1];
/// `pclmulqdq xmm0, xmm1, 0` (PCLMULQDQ)
pub const PCLMULQDQ: &[u8] = &[0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x00];
/// `hlt`: privileged, one byte.
pub const HLT: &[u8] = &[0xf4];

/// `syscall`
pub const SYSCALL: &[u8] = &[0x0f, 0x05];
/// `sysenter`
pub const SYSENTER: &[u8] = &[0x0f, 0x34];
/// `int 0x29` (`__fastfail`)
pub const INT_29: &[u8] = &[0xcd, 0x29];
/// `int 0x2c`
pub const INT_2C: &[u8] = &[0xcd, 0x2c];
/// `cli`
pub const CLI: &[u8] = &[0xfa];
/// `in al, dx`
pub const IN_AL_DX: &[u8] = &[0xec];
/// `cpuid`
pub const CPUID: &[u8] = &[0x0f, 0xa2];
/// `rdtsc`
pub const RDTSC: &[u8] = &[0x0f, 0x31];
/// `rdtscp`
pub const RDTSCP: &[u8] = &[0x0f, 0x01, 0xf9];
/// `xgetbv`
pub const XGETBV: &[u8] = &[0x0f, 0x01, 0xd0];

/// `call qword ptr [rip+rel32]`
pub const CALL_RIP: &[u8] = &[0xff, 0x15];
/// `jmp qword ptr [rip+rel32]`
pub const JMP_RIP: &[u8] = &[0xff, 0x25];
/// `rex.w jmp qword ptr [rip+rel32]`, the form a retpoline-ready linker
/// emits for an import tail call.
pub const REX_JMP_RIP: &[u8] = &[0x48, 0xff, 0x25];
/// `mov rax, qword ptr [rip+rel32]`
pub const MOV_RAX_RIP: &[u8] = &[0x48, 0x8b, 0x05];
/// `lea rcx, [rip+rel32]`
pub const LEA_RCX_RIP: &[u8] = &[0x48, 0x8d, 0x0d];
/// `lea rdx, [rip+rel32]`
pub const LEA_RDX_RIP: &[u8] = &[0x48, 0x8d, 0x15];
/// `cmp ecx, imm8`, before its immediate.
pub const CMP_ECX_IMM8: &[u8] = &[0x83, 0xf9];
/// `ja rel8`
pub const JA_REL8: u8 = 0x77;
/// `jae rel8`
pub const JAE_REL8: u8 = 0x73;
/// `jbe rel8`
pub const JBE_REL8: u8 = 0x76;
/// `movsxd rax, ecx`
pub const MOVSXD_RAX_ECX: &[u8] = &[0x48, 0x63, 0xc1];
/// `mov ecx, dword [rdx+rax*4+disp32]`
pub const MOV_ECX_TABLE: &[u8] = &[0x8b, 0x8c, 0x82];
/// `movzx eax, byte [rdx+rax+disp32]`
pub const MOVZX_EAX_BYTE_TABLE: &[u8] = &[0x0f, 0xb6, 0x84, 0x02];
/// `add rcx, rdx`
pub const ADD_RCX_RDX: &[u8] = &[0x48, 0x01, 0xd1];
/// `jmp rcx`
pub const JMP_RCX: &[u8] = &[0xff, 0xe1];
/// `call rax`
pub const CALL_RAX: &[u8] = &[0xff, 0xd0];
/// `xbegin rel32`
pub const XBEGIN: &[u8] = &[0xc7, 0xf8];
/// `call rel32`
pub const CALL_REL: &[u8] = &[0xe8];
/// `jmp rel32`
pub const JMP_REL: &[u8] = &[0xe9];
/// `je rel8`
pub const JE_REL8: u8 = 0x74;
/// `jmp rel8`
pub const JMP_REL8: u8 = 0xeb;

/// `lea r12, [rip+rel32]`
pub const LEA_R12_RIP: &[u8] = &[0x4c, 0x8d, 0x25];
/// `movsxd rax, dword [r12+rax*4]`
pub const MOVSXD_RAX_R12_TABLE: &[u8] = &[0x49, 0x63, 0x04, 0x84];
/// `add rax, r12`
pub const ADD_RAX_R12: &[u8] = &[0x4c, 0x01, 0xe0];
/// `movsxd rax, dword [rcx+rax*4]`
pub const MOVSXD_RAX_RCX_TABLE: &[u8] = &[0x48, 0x63, 0x04, 0x81];
/// `add rax, rcx`
pub const ADD_RAX_RCX: &[u8] = &[0x48, 0x01, 0xc8];
/// `jmp rax`
pub const JMP_RAX: &[u8] = &[0xff, 0xe0];
/// `rex.w jmp rax`: the tail call that ends an epilogue.
pub const REX_W_JMP_RAX: &[u8] = &[0x48, 0xff, 0xe0];
/// `rex.w jmp far [rax]`
pub const REX_W_JMP_FAR_RAX: &[u8] = &[0x48, 0xff, 0x28];
/// `mov eax, ecx`
pub const MOV_EAX_ECX: &[u8] = &[0x89, 0xc8];
/// `cmp eax, imm8`, before its immediate.
pub const CMP_EAX_IMM8: &[u8] = &[0x83, 0xf8];
/// `and eax, imm8`, before its immediate.
pub const AND_EAX_IMM8: &[u8] = &[0x83, 0xe0];
/// `movzx ebp, byte [rcx]`
pub const MOVZX_EBP_BYTE_RCX: &[u8] = &[0x0f, 0xb6, 0x29];
/// `mov eax, ebp`
pub const MOV_EAX_EBP: &[u8] = &[0x89, 0xe8];
/// `cmp ebp, imm8`, before its immediate.
pub const CMP_EBP_IMM8: &[u8] = &[0x83, 0xfd];
/// `test edi, edi`
pub const TEST_EDI: &[u8] = &[0x85, 0xff];
/// `test esi, esi`
pub const TEST_ESI: &[u8] = &[0x85, 0xf6];
/// `mov eax, edx`
pub const MOV_EAX_EDX: &[u8] = &[0x89, 0xd0];
/// `mov rax, rcx`
pub const MOV_RAX_RCX: &[u8] = &[0x48, 0x89, 0xc8];
/// `mov ecx, dword [r12+rax*4]`: an entry zero extended.
pub const MOV_ECX_R12_TABLE: &[u8] = &[0x41, 0x8b, 0x0c, 0x84];
/// `add rcx, r12`
pub const ADD_RCX_R12: &[u8] = &[0x4c, 0x01, 0xe1];
/// `movzx eax, byte [rcx]`
pub const MOVZX_EAX_BYTE_RCX: &[u8] = &[0x0f, 0xb6, 0x01];
/// `movzx ax, byte [rcx]`: keeps rax's upper bits.
pub const MOVZX_AX_BYTE_RCX: &[u8] = &[0x66, 0x0f, 0xb6, 0x01];
/// `cmp ah, imm8`, before its immediate.
pub const CMP_AH_IMM8: &[u8] = &[0x80, 0xfc];
/// `jne rel8`
pub const JNE_REL8: u8 = 0x75;

/// Offset in .text of the first case block of the function-wide jump
/// table tests, the space between case blocks, and the function's end.
pub const FLOW_CASES: u32 = 0x100;
pub const FLOW_CASE_SPACING: u32 = 0x10;
pub const FLOW_END: u32 = 0x180;

/// RVA of the function-wide tests' jump table, in .rdata's scratch room:
/// tables in .rdata are not code a `lea` of them could start.
pub fn flow_table() -> u32 {
    testpe::rdata_rva(testpe::UNWIND_SCRATCH)
}

/// `n` case blocks at .text + [`FLOW_CASES`] on, each a `ret` but the
/// last, which reads gs:[0x58] first; and their RVAs.
pub fn flow_cases(code: Asm, n: u32) -> (Asm, Vec<u32>) {
    let rvas: Vec<u32> = (0..n)
        .map(|i| text(FLOW_CASES + i * FLOW_CASE_SPACING))
        .collect();
    let mut code = code;
    for (i, &rva) in rvas.iter().enumerate() {
        code = code.pad_to(rva);
        if i + 1 == rvas.len() {
            code = code.raw(MOV_RAX_GS_58);
        }
        code = code.raw(RET);
    }
    (code, rvas)
}

/// `mov eax, ecx; and eax, 3; lea rcx, [rip+table];
/// movsxd rax, [rcx+rax*4]; add rax, rcx; jmp rax`: a switch of four
/// entries bounded by a mask, with its table at [`flow_table`].
pub fn masked_switch() -> Asm {
    Asm::new()
        .raw(MOV_EAX_ECX)
        .raw(AND_EAX_IMM8)
        .raw(&[3])
        .rel32(LEA_RCX_RIP, flow_table())
        .raw(MOVSXD_RAX_RCX_TABLE)
        .raw(ADD_RAX_RCX)
        .raw(JMP_RAX)
}

/// A file whose exception table holds one function, .text + 0 to
/// [`FLOW_END`], and whose table at [`flow_table`] has `targets` as
/// offsets from the table (clang's form).
pub fn flow_file(code: &Asm, targets: &[u32]) -> Vec<u8> {
    flow_file_of(&[text(FLOW_END)], code, targets)
}

/// [`flow_file`] with functions one after another from .text + 0, each
/// ending at the next of `ends`.
pub fn flow_file_of(ends: &[u32], code: &Asm, targets: &[u32]) -> Vec<u8> {
    let mut f = TestPe::new()
        .with_functions(ends)
        .with_code(code.bytes())
        .build();
    let table = flow_table();
    for (i, &target) in targets.iter().enumerate() {
        put32(
            &mut f,
            testpe::rdata_file(testpe::UNWIND_SCRATCH) + 4 * i,
            target.wrapping_sub(table),
        );
    }
    f
}

/// Code for .text, built from its start.
pub struct Asm {
    bytes: Vec<u8>,
}

impl Asm {
    pub fn new() -> Asm {
        Asm { bytes: Vec::new() }
    }

    /// RVA of the next byte.
    pub fn here(&self) -> u32 {
        TestPe::TEXT_RVA + self.bytes.len() as u32
    }

    /// Appends `bytes`.
    pub fn raw(mut self, bytes: &[u8]) -> Asm {
        self.bytes.extend_from_slice(bytes);
        self
    }

    /// Appends `bytes` `n` times.
    pub fn repeat(mut self, bytes: &[u8], n: usize) -> Asm {
        for _ in 0..n {
            self.bytes.extend_from_slice(bytes);
        }
        self
    }

    /// Appends `op` and a rel32 to `target` from the end of the
    /// instruction: rip-relative memory operands and rel32 branches.
    pub fn rel32(mut self, op: &[u8], target: u32) -> Asm {
        let end = self.here() + op.len() as u32 + 4;
        self.bytes.extend_from_slice(op);
        self.bytes
            .extend_from_slice(&(target.wrapping_sub(end) as i32).to_le_bytes());
        self
    }

    /// Appends a two-byte branch `op` with a rel8 to `target`.
    pub fn rel8(mut self, op: u8, target: u32) -> Asm {
        let end = self.here() + 2;
        let rel = i8::try_from(target as i64 - end as i64).expect("rel8 in range");
        self.bytes.extend_from_slice(&[op, rel as u8]);
        self
    }

    /// Appends `op` and a 32-bit displacement: an RVA from the image base.
    pub fn disp32(mut self, op: &[u8], rva: u32) -> Asm {
        self.bytes.extend_from_slice(op);
        self.bytes.extend_from_slice(&rva.to_le_bytes());
        self
    }

    /// Appends 32-bit little-endian words: a table of RVAs.
    pub fn dwords(mut self, words: &[u32]) -> Asm {
        for w in words {
            self.bytes.extend_from_slice(&w.to_le_bytes());
        }
        self
    }

    /// Appends `cmp ecx, imm` and `ja` to `target`: the bound of a switch
    /// of `imm + 1` cases.
    pub fn bound(mut self, imm: u8, target: u32) -> Asm {
        self.bytes.extend_from_slice(CMP_ECX_IMM8);
        self.bytes.push(imm);
        self.rel8(JA_REL8, target)
    }

    /// Fills with `int3` up to `rva`.
    pub fn pad_to(mut self, rva: u32) -> Asm {
        assert!(rva >= self.here(), "code already past {rva:#x}");
        self.bytes
            .resize((rva - TestPe::TEXT_RVA) as usize, INT3[0]);
        self
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// RVA of `.text + off`.
pub fn text(off: u32) -> u32 {
    TestPe::TEXT_RVA + off
}

/// Scans `file` with the default caps.
pub fn scan_file(file: &[u8]) -> Scan {
    let exe = Executable::parse(file).unwrap();
    scan(&exe, &Caps::default()).unwrap()
}

/// Scans a plain test file whose .text holds `code`.
pub fn scan_code(code: &Asm) -> Scan {
    scan_file(&TestPe::new().with_code(code.bytes()).build())
}
