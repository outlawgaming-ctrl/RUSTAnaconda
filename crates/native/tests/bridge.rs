//! Bridge execution tests (a) to (g) of the step 1 design: hand-assembled
//! title code calls through its import slots into host functions and loud
//! stubs, natively, on Linux and Windows x86-64.

mod common;

use anaconda_loader::testpe::TestPe;
use anaconda_measure::Hatch;
use anaconda_native::entry::enter;
use anaconda_native::entry::HOST_STACK_ARGS;
use anaconda_native::table::E_NOTIMPL;
use anaconda_native::thunk;
use anaconda_native::{Failure, HostTable, Outcome, Placement, Stop, StopReason};
use anaconda_stub::{Policy, StubLog, Unimplemented};
use common::{
    image, load_file, load_with_log, Asm, Run, ADD_EAX_1, ADD_RSP_28, FLAG_SET, RET, SUB_RSP_28,
};
use std::arch::global_asm;
use std::ffi::c_void;
use std::sync::Arc;

/// The stubbed or host-bound import every program calls.
const XMEM_ALLOC: &str = "xmem.dll!XMemAlloc";
/// The five arguments the programs pass, and what a correct host gets.
const ARGS: [u64; 5] = [0x1111, 0x2222, 0x3333, 0x4444, 0x5555];
/// What the test host function returns when its arguments are right.
const HOST_RETURNS: u64 = 41;
/// What it returns when they are not.
const WRONG_ARGS: u64 = 0xbad;

/// `mov ecx, 0x1111`
const MOV_ECX_ARG0: [u8; 5] = [0xb9, 0x11, 0x11, 0x00, 0x00];
/// `mov edx, 0x2222`
const MOV_EDX_ARG1: [u8; 5] = [0xba, 0x22, 0x22, 0x00, 0x00];
/// `mov r8d, 0x3333`
const MOV_R8D_ARG2: [u8; 6] = [0x41, 0xb8, 0x33, 0x33, 0x00, 0x00];
/// `mov r9d, 0x4444`
const MOV_R9D_ARG3: [u8; 6] = [0x41, 0xb9, 0x44, 0x44, 0x00, 0x00];
/// `mov qword ptr [rsp + 0x20], 0x5555`: the fifth argument, on the stack.
const MOV_STACK_ARG4: [u8; 9] = [0x48, 0xc7, 0x44, 0x24, 0x20, 0x55, 0x55, 0x00, 0x00];

extern "win64" fn host_five(a: u64, b: u64, c: u64, d: u64, e: u64) -> u64 {
    if [a, b, c, d, e] == ARGS {
        HOST_RETURNS
    } else {
        WRONG_ARGS
    }
}

fn host_table() -> HostTable {
    let mut t = HostTable::new();
    // SAFETY: host_five has the win64 signature the programs call.
    unsafe { t.insert(XMEM_ALLOC, host_five as *const ()) };
    t
}

/// The entry point: passes the five arguments to XMemAlloc, sets the flag
/// to show it ran on, then (`add_one`) adds 1 to the result and returns it.
///
/// ```text
/// sub rsp, 0x28
/// mov ecx, 0x1111 / mov edx, 0x2222 / mov r8d, 0x3333 / mov r9d, 0x4444
/// mov qword ptr [rsp + 0x20], 0x5555
/// call qword ptr [rip + XMemAlloc slot]
/// mov byte ptr [rip + flag], 1
/// add eax, 1            ; when add_one
/// add rsp, 0x28
/// ret
/// ```
///
/// Returns the code and the RVA just after the call.
fn call_five(add_one: bool) -> (Asm, u32) {
    let asm = Asm::new()
        .put(&SUB_RSP_28)
        .put(&MOV_ECX_ARG0)
        .put(&MOV_EDX_ARG1)
        .put(&MOV_R8D_ARG2)
        .put(&MOV_R9D_ARG3)
        .put(&MOV_STACK_ARG4)
        .call_slot(TestPe::SLOTS_RVA);
    let after_call = asm.here();
    let asm = asm.set_flag();
    let asm = if add_one { asm.put(&ADD_EAX_1) } else { asm };
    (asm.put(&ADD_RSP_28).put(&RET), after_call)
}

fn run(r: &common::Run) -> Outcome {
    // SAFETY: the image is hand-written Win64 code.
    unsafe { r.loaded.run() }.unwrap()
}

#[test]
fn a_trap_with_an_empty_table_names_the_import_and_caller() {
    let (code, after_call) = call_five(false);
    let r = load_file(
        &image(&code, TestPe::TEXT_RVA),
        &HostTable::new(),
        Placement::Preferred,
        Policy::Trap,
    );
    assert_eq!(
        run(&r),
        Outcome::Trapped(Unimplemented {
            name: XMEM_ALLOC.into(),
            caller: r.loaded.base() + u64::from(after_call),
        })
    );
    assert_eq!(r.flag(), 0, "title code ran on past a trapped stub");
    assert_eq!(
        r.hatches.get(Hatch::StubReturned),
        0,
        "a trap is a stop, not a hatch"
    );
}

#[test]
fn b_log_returns_zero_once_logged_and_counted() {
    let (code, _) = call_five(false);
    let r = load_file(
        &image(&code, TestPe::TEXT_RVA),
        &HostTable::new(),
        Placement::Preferred,
        Policy::Log,
    );
    assert_eq!(run(&r), Outcome::Exited(0));
    assert_eq!(r.flag(), FLAG_SET, "Log runs on past the stub");
    let lines = r.lines.lock().unwrap();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].contains(XMEM_ALLOC) && lines[0].contains("xmm0"),
        "{}",
        lines[0]
    );
    assert_eq!(r.hatches.get(Hatch::StubReturned), 1);
    assert_eq!(r.stubs.report()[0].calls, 1);
}

#[test]
fn b_log_returns_a_declared_failure() {
    let (code, _) = call_five(false);
    let mut table = HostTable::new();
    table.declare_failure(XMEM_ALLOC, Failure::Hresult(E_NOTIMPL));
    let r = load_file(
        &image(&code, TestPe::TEXT_RVA),
        &table,
        Placement::Preferred,
        Policy::Log,
    );
    assert_eq!(run(&r), Outcome::Exited(0x8000_4001));
    assert_eq!(r.hatches.get(Hatch::StubReturned), 1);
}

#[test]
fn b_a_panic_in_a_stub_stops_the_run_as_a_host_panic() {
    const BOOM: &str = "sink boom";
    let (code, _) = call_five(false);
    // The stub log calls its sink on the stub's first call, inside stub_hit.
    let stubs = Arc::new(StubLog::with_sink(
        Policy::Log,
        Box::new(|_: &str| panic!("{BOOM}")),
    ));
    let r = load_with_log(
        &image(&code, TestPe::TEXT_RVA),
        &HostTable::new(),
        Placement::Preferred,
        stubs,
        Arc::default(),
    );
    match run(&r) {
        Outcome::Stopped(StopReason::HostPanic(message)) => {
            assert!(message.contains(BOOM), "{message}");
        }
        other => panic!("expected a host panic, got {other:?}"),
    }
    assert_eq!(r.flag(), 0, "title code ran on past a panicking stub");
    assert_eq!(r.hatches.get(Hatch::StubReturned), 0);
}

#[test]
fn c_a_host_function_gets_all_five_arguments() {
    let (code, _) = call_five(true);
    let r = load_file(
        &image(&code, TestPe::TEXT_RVA),
        &host_table(),
        Placement::Preferred,
        Policy::Trap,
    );
    assert_eq!(run(&r), Outcome::Exited(HOST_RETURNS as u32 + 1));
    assert_eq!(r.flag(), FLAG_SET);
    assert!(r.stubs.report().is_empty());
}

#[test]
fn d_a_host_function_gets_all_five_arguments_at_a_moved_base() {
    let (code, _) = call_five(true);
    let r = load_file(
        &image(&code, TestPe::TEXT_RVA),
        &host_table(),
        Placement::Moved,
        Policy::Trap,
    );
    assert_ne!(r.loaded.base(), TestPe::IMAGE_BASE);
    // The relocated pointer at the start of .data points into the moved image.
    // SAFETY: .data is mapped read-write at base + DATA_RVA.
    let relocated = unsafe { *((r.loaded.base() + u64::from(TestPe::DATA_RVA)) as *const u64) };
    assert_eq!(relocated, r.loaded.base() + u64::from(TestPe::TEXT_RVA));
    assert_eq!(run(&r), Outcome::Exited(HOST_RETURNS as u32 + 1));
}

/// Values the title puts in its nonvolatile registers.
const TITLE_RBX: u64 = 0x0123_4567_89ab_cdef;
const TITLE_R12: u64 = 0xfedc_ba98_7654_3210;
const TITLE_XMM6: u64 = 0x5a5a_a5a5_0f0f_f0f0;

/// Sets rbx, r12 and xmm6, calls the (logging) stub, and returns 0 when all
/// three still hold their values, else 1.
///
/// ```text
/// mov rbx, TITLE_RBX / mov r12, TITLE_R12
/// mov rax, TITLE_XMM6 / movq xmm6, rax
/// sub rsp, 0x28 / call qword ptr [rip + XMemAlloc slot] / add rsp, 0x28
/// mov rax, TITLE_RBX / xor rbx, rax
/// mov rax, TITLE_R12 / xor r12, rax
/// movq rax, xmm6 / mov rcx, TITLE_XMM6 / xor rax, rcx
/// or rax, rbx / or rax, r12
/// setnz al / movzx eax, al
/// ret
/// ```
fn keeps_title_nonvolatiles() -> Asm {
    /// `mov rbx, imm64`
    const MOV_RBX: [u8; 2] = [0x48, 0xbb];
    /// `mov r12, imm64`
    const MOV_R12: [u8; 2] = [0x49, 0xbc];
    /// `mov rax, imm64`
    const MOV_RAX: [u8; 2] = [0x48, 0xb8];
    /// `mov rcx, imm64`
    const MOV_RCX: [u8; 2] = [0x48, 0xb9];
    /// `movq xmm6, rax`
    const MOVQ_XMM6_RAX: [u8; 5] = [0x66, 0x48, 0x0f, 0x6e, 0xf0];
    /// `movq rax, xmm6`
    const MOVQ_RAX_XMM6: [u8; 5] = [0x66, 0x48, 0x0f, 0x7e, 0xf0];
    /// `xor rbx, rax`
    const XOR_RBX_RAX: [u8; 3] = [0x48, 0x31, 0xc3];
    /// `xor r12, rax`
    const XOR_R12_RAX: [u8; 3] = [0x49, 0x31, 0xc4];
    /// `xor rax, rcx`
    const XOR_RAX_RCX: [u8; 3] = [0x48, 0x31, 0xc8];
    /// `or rax, rbx`
    const OR_RAX_RBX: [u8; 3] = [0x48, 0x09, 0xd8];
    /// `or rax, r12`
    const OR_RAX_R12: [u8; 3] = [0x4c, 0x09, 0xe0];
    /// `setnz al`
    const SETNZ_AL: [u8; 3] = [0x0f, 0x95, 0xc0];
    /// `movzx eax, al`
    const MOVZX_EAX_AL: [u8; 3] = [0x0f, 0xb6, 0xc0];
    Asm::new()
        .put(&MOV_RBX)
        .put(&TITLE_RBX.to_le_bytes())
        .put(&MOV_R12)
        .put(&TITLE_R12.to_le_bytes())
        .put(&MOV_RAX)
        .put(&TITLE_XMM6.to_le_bytes())
        .put(&MOVQ_XMM6_RAX)
        .put(&SUB_RSP_28)
        .call_slot(TestPe::SLOTS_RVA)
        .put(&ADD_RSP_28)
        .put(&MOV_RAX)
        .put(&TITLE_RBX.to_le_bytes())
        .put(&XOR_RBX_RAX)
        .put(&MOV_RAX)
        .put(&TITLE_R12.to_le_bytes())
        .put(&XOR_R12_RAX)
        .put(&MOVQ_RAX_XMM6)
        .put(&MOV_RCX)
        .put(&TITLE_XMM6.to_le_bytes())
        .put(&XOR_RAX_RCX)
        .put(&OR_RAX_RBX)
        .put(&OR_RAX_R12)
        .put(&SETNZ_AL)
        .put(&MOVZX_EAX_AL)
        .put(&RET)
}

#[test]
fn e_title_nonvolatiles_survive_a_stub_call() {
    let r = load_file(
        &image(&keeps_title_nonvolatiles(), TestPe::TEXT_RVA),
        &HostTable::new(),
        Placement::Preferred,
        Policy::Log,
    );
    assert_eq!(
        run(&r),
        Outcome::Exited(0),
        "rbx, r12 or xmm6 was clobbered"
    );
}

/// Zeroes every Win64 nonvolatile register, then calls the stub.
///
/// ```text
/// xor ebx, ebx / xor ebp, ebp / xor edi, edi / xor esi, esi
/// xor r12d, r12d / xor r13d, r13d / xor r14d, r14d / xor r15d, r15d
/// pxor xmm6, xmm6 ... pxor xmm15, xmm15
/// sub rsp, 0x28 / call qword ptr [rip + XMemAlloc slot] / add rsp, 0x28
/// ret
/// ```
fn clobbers_every_nonvolatile() -> Asm {
    #[rustfmt::skip]
    const CLOBBER: [u8; 68] = [
        0x31, 0xdb,                   // xor ebx, ebx
        0x31, 0xed,                   // xor ebp, ebp
        0x31, 0xff,                   // xor edi, edi
        0x31, 0xf6,                   // xor esi, esi
        0x45, 0x31, 0xe4,             // xor r12d, r12d
        0x45, 0x31, 0xed,             // xor r13d, r13d
        0x45, 0x31, 0xf6,             // xor r14d, r14d
        0x45, 0x31, 0xff,             // xor r15d, r15d
        0x66, 0x0f, 0xef, 0xf6,       // pxor xmm6, xmm6
        0x66, 0x0f, 0xef, 0xff,       // pxor xmm7, xmm7
        0x66, 0x45, 0x0f, 0xef, 0xc0, // pxor xmm8, xmm8
        0x66, 0x45, 0x0f, 0xef, 0xc9, // pxor xmm9, xmm9
        0x66, 0x45, 0x0f, 0xef, 0xd2, // pxor xmm10, xmm10
        0x66, 0x45, 0x0f, 0xef, 0xdb, // pxor xmm11, xmm11
        0x66, 0x45, 0x0f, 0xef, 0xe4, // pxor xmm12, xmm12
        0x66, 0x45, 0x0f, 0xef, 0xed, // pxor xmm13, xmm13
        0x66, 0x45, 0x0f, 0xef, 0xf6, // pxor xmm14, xmm14
        0x66, 0x45, 0x0f, 0xef, 0xff, // pxor xmm15, xmm15
    ];
    Asm::new()
        .put(&CLOBBER)
        .put(&SUB_RSP_28)
        .call_slot(TestPe::SLOTS_RVA)
        .put(&ADD_RSP_28)
        .put(&RET)
}

/// rbx, rbp, rdi, rsi, r12-r15, then the low halves of xmm6-xmm15.
const NONVOLATILES: usize = 18;

// probe(function, args, patterns, out) -> rax: loads `patterns` into every
// Win64 nonvolatile register, calls `function(args[0..5])` (the fifth on the
// stack), stores the registers to `out`, restores its caller's and returns
// what `function` returned. Test-only and never unwound through, so it
// carries no unwind info.
//
// Frame: 0x20 shadow, the fifth argument at 0x20, xmm saves at 0x30..0xd0,
// `out` at 0xd0; 0xe8 keeps rsp 16-aligned after the eight pushes.
global_asm!(
    ".text",
    ".globl anaconda_test_probe_nonvolatiles",
    ".p2align 4",
    "anaconda_test_probe_nonvolatiles:",
    "push rbx",
    "push rbp",
    "push rdi",
    "push rsi",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 0xe8",
    "movdqa xmmword ptr [rsp + 0x30], xmm6",
    "movdqa xmmword ptr [rsp + 0x40], xmm7",
    "movdqa xmmword ptr [rsp + 0x50], xmm8",
    "movdqa xmmword ptr [rsp + 0x60], xmm9",
    "movdqa xmmword ptr [rsp + 0x70], xmm10",
    "movdqa xmmword ptr [rsp + 0x80], xmm11",
    "movdqa xmmword ptr [rsp + 0x90], xmm12",
    "movdqa xmmword ptr [rsp + 0xa0], xmm13",
    "movdqa xmmword ptr [rsp + 0xb0], xmm14",
    "movdqa xmmword ptr [rsp + 0xc0], xmm15",
    "mov qword ptr [rsp + 0xd0], r9",
    "mov r11, rcx",
    "mov r10, rdx",
    "mov rbx, qword ptr [r8]",
    "mov rbp, qword ptr [r8 + 0x08]",
    "mov rdi, qword ptr [r8 + 0x10]",
    "mov rsi, qword ptr [r8 + 0x18]",
    "mov r12, qword ptr [r8 + 0x20]",
    "mov r13, qword ptr [r8 + 0x28]",
    "mov r14, qword ptr [r8 + 0x30]",
    "mov r15, qword ptr [r8 + 0x38]",
    "movq xmm6, qword ptr [r8 + 0x40]",
    "movq xmm7, qword ptr [r8 + 0x48]",
    "movq xmm8, qword ptr [r8 + 0x50]",
    "movq xmm9, qword ptr [r8 + 0x58]",
    "movq xmm10, qword ptr [r8 + 0x60]",
    "movq xmm11, qword ptr [r8 + 0x68]",
    "movq xmm12, qword ptr [r8 + 0x70]",
    "movq xmm13, qword ptr [r8 + 0x78]",
    "movq xmm14, qword ptr [r8 + 0x80]",
    "movq xmm15, qword ptr [r8 + 0x88]",
    "mov rax, qword ptr [r10 + 0x20]",
    "mov qword ptr [rsp + 0x20], rax",
    "mov rcx, qword ptr [r10]",
    "mov rdx, qword ptr [r10 + 0x08]",
    "mov r8, qword ptr [r10 + 0x10]",
    "mov r9, qword ptr [r10 + 0x18]",
    "call r11",
    "mov r11, qword ptr [rsp + 0xd0]",
    "mov qword ptr [r11], rbx",
    "mov qword ptr [r11 + 0x08], rbp",
    "mov qword ptr [r11 + 0x10], rdi",
    "mov qword ptr [r11 + 0x18], rsi",
    "mov qword ptr [r11 + 0x20], r12",
    "mov qword ptr [r11 + 0x28], r13",
    "mov qword ptr [r11 + 0x30], r14",
    "mov qword ptr [r11 + 0x38], r15",
    "movq qword ptr [r11 + 0x40], xmm6",
    "movq qword ptr [r11 + 0x48], xmm7",
    "movq qword ptr [r11 + 0x50], xmm8",
    "movq qword ptr [r11 + 0x58], xmm9",
    "movq qword ptr [r11 + 0x60], xmm10",
    "movq qword ptr [r11 + 0x68], xmm11",
    "movq qword ptr [r11 + 0x70], xmm12",
    "movq qword ptr [r11 + 0x78], xmm13",
    "movq qword ptr [r11 + 0x80], xmm14",
    "movq qword ptr [r11 + 0x88], xmm15",
    "movdqa xmm6, xmmword ptr [rsp + 0x30]",
    "movdqa xmm7, xmmword ptr [rsp + 0x40]",
    "movdqa xmm8, xmmword ptr [rsp + 0x50]",
    "movdqa xmm9, xmmword ptr [rsp + 0x60]",
    "movdqa xmm10, xmmword ptr [rsp + 0x70]",
    "movdqa xmm11, xmmword ptr [rsp + 0x80]",
    "movdqa xmm12, xmmword ptr [rsp + 0x90]",
    "movdqa xmm13, xmmword ptr [rsp + 0xa0]",
    "movdqa xmm14, xmmword ptr [rsp + 0xb0]",
    "movdqa xmm15, xmmword ptr [rsp + 0xc0]",
    "add rsp, 0xe8",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rsi",
    "pop rdi",
    "pop rbp",
    "pop rbx",
    "ret",
    // A stand-in title routine: clobbers every nonvolatile register, then
    // abandons to the frame in rcx with ABANDON_CODE.
    ".globl anaconda_test_clobber_and_abandon",
    ".p2align 4",
    "anaconda_test_clobber_and_abandon:",
    "xor ebx, ebx",
    "xor ebp, ebp",
    "xor edi, edi",
    "xor esi, esi",
    "xor r12d, r12d",
    "xor r13d, r13d",
    "xor r14d, r14d",
    "xor r15d, r15d",
    "pxor xmm6, xmm6",
    "pxor xmm7, xmm7",
    "pxor xmm8, xmm8",
    "pxor xmm9, xmm9",
    "pxor xmm10, xmm10",
    "pxor xmm11, xmm11",
    "pxor xmm12, xmm12",
    "pxor xmm13, xmm13",
    "pxor xmm14, xmm14",
    "pxor xmm15, xmm15",
    "mov edx, 0x7",
    "jmp anaconda_title_abandon",
);

/// What `anaconda_test_clobber_and_abandon` returns through the abandon.
const ABANDON_CODE: u64 = 7;

extern "win64" {
    fn anaconda_test_probe_nonvolatiles(
        function: *const (),
        args: *const [u64; 5],
        patterns: *const [u64; NONVOLATILES],
        out: *mut [u64; NONVOLATILES],
    ) -> u64;
    fn anaconda_test_clobber_and_abandon();
    /// anaconda-native's own crossing, called here with no Rust frame
    /// between it and the probe.
    fn anaconda_title_enter();
}

/// Distinct values for every nonvolatile register.
fn patterns() -> [u64; NONVOLATILES] {
    const PATTERN_BASE: u64 = 0xa5a5_0000_0000_0000;
    std::array::from_fn(|i| PATTERN_BASE | (i as u64 + 1))
}

/// Runs the probe around `function(args)`: its result and the registers
/// after it.
fn probe(function: *const (), args: [u64; 5]) -> (u64, [u64; NONVOLATILES]) {
    let mut out = [0u64; NONVOLATILES];
    // SAFETY: the probe keeps the ABI for its own caller, and every test
    // function it is given is Win64 code taking these arguments.
    let rax = unsafe { anaconda_test_probe_nonvolatiles(function, &args, &patterns(), &mut out) };
    (rax, out)
}

#[test]
fn e_enter_and_abandon_restore_every_host_nonvolatile() {
    // No Rust frame between probe, enter and abandon: on Linux a Rust
    // callback would save xmm6-xmm15, rdi and rsi itself (they are volatile
    // in System V) and hide a missing save in enter.
    let mut frame_rsp = 0u64;
    let frame = &mut frame_rsp as *mut u64 as u64;
    let target = anaconda_test_clobber_and_abandon as *const () as u64;
    let (rax, out) = probe(
        anaconda_title_enter as *const (),
        [target, frame, 0, 0, frame],
    );
    assert_eq!(rax, ABANDON_CODE);
    assert_eq!(
        out,
        patterns(),
        "a host nonvolatile register changed across the abandon"
    );
}

/// What the probe's callback enters, and what came back.
struct EnterCall {
    entry: u64,
    result: Option<Result<u64, Stop>>,
}

extern "win64" fn enter_from_probe(ctx: *mut c_void) {
    // SAFETY: the test passes a live EnterCall.
    let call = unsafe { &mut *ctx.cast::<EnterCall>() };
    // SAFETY: the entry is hand-written Win64 code in a live image.
    call.result = Some(unsafe { enter(call.entry, [0; 3]) });
}

#[test]
fn e_host_nonvolatiles_survive_a_trap_abandon() {
    // The whole path: title code clobbers every nonvolatile, calls a stub
    // under Trap, and the stub entry abandons. On Linux this callback's own
    // saves cover xmm6-xmm15, rdi and rsi (see the test above).
    let r = load_file(
        &image(&clobbers_every_nonvolatile(), TestPe::TEXT_RVA),
        &HostTable::new(),
        Placement::Preferred,
        Policy::Trap,
    );
    let mut call = EnterCall {
        entry: r.loaded.entry(),
        result: None,
    };
    let ctx = &mut call as *mut EnterCall as u64;
    let (_, out) = probe(enter_from_probe as *const (), [ctx, 0, 0, 0, 0]);
    assert!(
        matches!(call.result, Some(Err(Stop::Trapped(_)))),
        "{:?}",
        call.result
    );
    assert_eq!(
        out,
        patterns(),
        "a host nonvolatile register changed across the abandon"
    );
}

/// Three title functions deep, the innermost calls the stub:
///
/// ```text
/// f2:    sub rsp, 0x28 / call qword ptr [rip + XMemAlloc slot]
///        mov byte ptr [rip + flag], 1 / add rsp, 0x28 / ret
/// f1:    sub rsp, 0x28 / call f2 / add rsp, 0x28 / ret
/// entry: sub rsp, 0x28 / call f1 / add rsp, 0x28 / ret
/// ```
///
/// Returns the code, the entry RVA and the RVA after the stub call.
fn three_deep() -> (Asm, u32, u32) {
    let f2 = TestPe::TEXT_RVA;
    let asm = Asm::new().put(&SUB_RSP_28).call_slot(TestPe::SLOTS_RVA);
    let after_stub_call = asm.here();
    let asm = asm.set_flag().put(&ADD_RSP_28).put(&RET);
    let f1 = asm.here();
    let asm = asm.put(&SUB_RSP_28).call(f2).put(&ADD_RSP_28).put(&RET);
    let entry = asm.here();
    let asm = asm.put(&SUB_RSP_28).call(f1).put(&ADD_RSP_28).put(&RET);
    (asm, entry, after_stub_call)
}

#[test]
fn f_a_trap_three_calls_deep_then_a_second_load_runs() {
    let (code, entry, after_stub_call) = three_deep();
    let trapped = load_file(
        &image(&code, entry),
        &HostTable::new(),
        Placement::Preferred,
        Policy::Trap,
    );
    assert_eq!(
        run(&trapped),
        Outcome::Trapped(Unimplemented {
            name: XMEM_ALLOC.into(),
            caller: trapped.loaded.base() + u64::from(after_stub_call),
        })
    );
    assert_eq!(trapped.flag(), 0, "title code ran on past a trapped stub");
    drop(trapped);

    let (code, _) = call_five(true);
    let second = load_file(
        &image(&code, TestPe::TEXT_RVA),
        &host_table(),
        Placement::Preferred,
        Policy::Trap,
    );
    assert_eq!(run(&second), Outcome::Exited(HOST_RETURNS as u32 + 1));
}

#[test]
fn g_the_same_image_run_twice_gives_identical_stub_reports() {
    let (code, _) = call_five(false);
    let file = image(&code, TestPe::TEXT_RVA);
    let report = || {
        let r = load_file(&file, &HostTable::new(), Placement::Preferred, Policy::Log);
        assert_eq!(run(&r), Outcome::Exited(0));
        // Callers as RVAs: tests running in parallel may move the base.
        let base = r.loaded.base();
        r.stubs
            .report()
            .into_iter()
            .map(|c| (c.name, c.calls, c.first_caller - base))
            .collect::<Vec<_>>()
    };
    let first = report();
    assert_eq!(first.len(), 1);
    assert_eq!(first, report());
}

/// Arguments 1 to 16: four in registers and every stack slot the host
/// call copies.
const ALL_ARGS: usize = 4 + HOST_STACK_ARGS;

#[allow(clippy::too_many_arguments)]
extern "win64" fn host_sixteen(
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
    a10: u64,
    a11: u64,
    a12: u64,
    a13: u64,
    a14: u64,
    a15: u64,
    a16: u64,
) -> u64 {
    let got = [
        a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16,
    ];
    let want: Vec<u64> = (1..=ALL_ARGS as u64).collect();
    if got[..] == want[..] {
        HOST_RETURNS
    } else {
        WRONG_ARGS
    }
}

#[test]
fn a_host_function_gets_every_stack_argument_the_host_call_copies() {
    // sub rsp, 0x88; ecx, edx, r8d, r9d = 1..4;
    // mov qword ptr [rsp + 0x20 + 8 * i], 5 + i for each stack argument;
    // call qword ptr [rip + XMemAlloc slot]; add rsp, 0x88; ret
    let mut asm = Asm::new()
        .put(&[0x48, 0x81, 0xec, 0x88, 0, 0, 0])
        .put(&[0xb9, 1, 0, 0, 0])
        .put(&[0xba, 2, 0, 0, 0])
        .put(&[0x41, 0xb8, 3, 0, 0, 0])
        .put(&[0x41, 0xb9, 4, 0, 0, 0]);
    for i in 0..HOST_STACK_ARGS as u8 {
        asm = asm.put(&[0x48, 0xc7, 0x44, 0x24, 0x20 + 8 * i, 5 + i, 0, 0, 0]);
    }
    let code = asm
        .call_slot(TestPe::SLOTS_RVA)
        .put(&[0x48, 0x81, 0xc4, 0x88, 0, 0, 0])
        .put(&RET);
    let mut table = HostTable::new();
    // SAFETY: host_sixteen has the win64 signature the program calls.
    unsafe { table.insert(XMEM_ALLOC, host_sixteen as *const ()) };
    let r = load_file(
        &image(&code, TestPe::TEXT_RVA),
        &table,
        Placement::Moved,
        Policy::Trap,
    );
    assert_eq!(run(&r), Outcome::Exited(HOST_RETURNS as u32));
}

#[test]
fn delay_slots_are_bound_at_load_like_the_others() {
    let mut table = host_table();
    // SAFETY: host_five has the win64 signature; nothing calls LateCall.
    unsafe { table.insert("late.dll!LateCall", host_five as *const ()) };
    let r = load_file(
        &image(&Asm::new().put(&RET), TestPe::TEXT_RVA),
        &table,
        Placement::Preferred,
        Policy::Log,
    );
    let base = r.loaded.base();
    // SAFETY: .data, which holds every slot, is mapped read-write.
    let slot = |rva: u32| unsafe { *((base + u64::from(rva)) as *const u64) };
    // Host slots hold a trampoline into the host call, naming the function.
    let host = host_five as *const () as u64;
    let names = |rva: u32| {
        let t = slot(rva) as *const u8;
        // SAFETY: the arena is mapped readable; the trampoline is 32 bytes.
        let read = |at: usize| unsafe { (t.add(at) as *const u64).read_unaligned() };
        read(thunk::SITE_OFFSET)
    };
    assert_eq!(
        names(TestPe::DELAY_SLOT_RVA),
        host,
        "the delay helper never runs"
    );
    assert_eq!(names(TestPe::SLOTS_RVA), host);
    let image_end = base + u64::from(TestPe::SIZE_OF_IMAGE);
    // XMemFree (the slot after XMemAlloc) and the ordinal import are stubs.
    const XMEM_FREE_SLOT_RVA: u32 = TestPe::SLOTS_RVA + 8;
    for stub_slot in [XMEM_FREE_SLOT_RVA, TestPe::ORDINAL_SLOT_RVA] {
        assert!(
            slot(stub_slot) >= image_end,
            "{stub_slot:#x} holds a trampoline"
        );
    }
}

#[test]
fn title_code_reads_a_data_import_through_its_slot() {
    static OBJECT: u32 = 0x5eed;
    let mut table = HostTable::new();
    // SAFETY: OBJECT is a static u32, which is all the title reads.
    unsafe { table.insert_data("xmem.dll!XMemFree", &OBJECT as *const u32 as *const ()) };
    // mov rax, qword ptr [rip + XMemFree's slot]; mov eax, dword ptr [rax]; ret
    let slot = TestPe::SLOTS_RVA + 8;
    let mut code = vec![0x48, 0x8b, 0x05];
    let next = TestPe::TEXT_RVA + 7;
    code.extend_from_slice(&slot.wrapping_sub(next).to_le_bytes());
    code.extend_from_slice(&[0x8b, 0x00, 0xc3]);
    let r = load_file(
        &image(&Asm::new().put(&code), TestPe::TEXT_RVA),
        &table,
        Placement::Moved,
        Policy::Trap,
    );
    assert_eq!(run(&r), Outcome::Exited(0x5eed));
}

extern "win64" fn host_base() -> u64 {
    anaconda_native::with_run(|r| r.base).unwrap_or(0)
}

#[test]
fn a_host_function_knows_the_run_calling_it() {
    let mut table = HostTable::new();
    // SAFETY: host_base has the win64 signature the program calls.
    unsafe { table.insert(XMEM_ALLOC, host_base as *const ()) };
    let code = Asm::new()
        .put(&SUB_RSP_28)
        .call_slot(TestPe::SLOTS_RVA)
        .put(&ADD_RSP_28)
        .put(&RET);
    let r = load_file(
        &image(&code, TestPe::TEXT_RVA),
        &table,
        Placement::Moved,
        Policy::Trap,
    );
    // The entry point's exit code is eax: the base's low half.
    assert_eq!(run(&r), Outcome::Exited(r.loaded.base() as u32));
    assert_eq!(host_base(), 0, "no run outside one");
}

/// Where the thread function sits in the image of the test below.
static THREAD_START_RVA: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Starts a title thread at the program's thread function with `param`,
/// waits for it, and returns its exit code.
extern "win64" fn host_start_thread(param: u64) -> u64 {
    anaconda_native::with_run(|r| {
        let start = r.base + u64::from(THREAD_START_RVA.load(std::sync::atomic::Ordering::Relaxed));
        // SAFETY: the start is the program's own thread function.
        let body = unsafe { r.title_thread(start, param) }.expect("the run starts threads");
        u64::from(std::thread::spawn(body).join().unwrap())
    })
    .unwrap_or(WRONG_ARGS)
}

/// A program whose main starts a title thread with 41 and returns its exit
/// code, and whose thread function is `thread`.
fn thread_program(thread: impl FnOnce(Asm) -> Asm) -> Run {
    let mut table = HostTable::new();
    // SAFETY: host_start_thread has the win64 signature the program calls.
    unsafe { table.insert(XMEM_ALLOC, host_start_thread as *const ()) };
    let code = Asm::new()
        .put(&SUB_RSP_28)
        .put(&[0xb9, 41, 0, 0, 0]) // mov ecx, 41
        .call_slot(TestPe::SLOTS_RVA)
        .put(&ADD_RSP_28)
        .put(&RET);
    // Every program here has the same main, so the same thread RVA.
    THREAD_START_RVA.store(code.here(), std::sync::atomic::Ordering::Relaxed);
    let code = thread(code);
    load_file(
        &image(&code, TestPe::TEXT_RVA),
        &table,
        Placement::Moved,
        Policy::Trap,
    )
}

#[test]
fn a_title_thread_runs_title_code_in_the_run() {
    // lea eax, [rcx + 1]; ret
    let r = thread_program(|a| a.put(&[0x8d, 0x41, 0x01]).put(&RET));
    assert_eq!(run(&r), Outcome::Exited(42));
}

#[test]
fn a_stop_on_a_title_thread_ends_the_run() {
    // Calls XMemFree, a stub, which stops the run under trap.
    let r = thread_program(|a| {
        a.put(&SUB_RSP_28)
            .call_slot(TestPe::SLOTS_RVA + 8)
            .put(&ADD_RSP_28)
            .put(&RET)
    });
    assert!(
        matches!(run(&r), Outcome::Trapped(_)),
        "the thread's stop wins over main's exit"
    );
}
