//! Title exceptions on Windows (§5 step 1, exceptions), with hand-assembled
//! TestPe images: the title's exception table is registered while it is
//! loaded; its own handler on the faulting function resumes the fault; an
//! exception no title handler takes stops the run at the enter, naming its
//! code and address, also when the handler is a stubbed import; and an
//! exception in a host function ends the process before any title handler
//! sees it. Linux has no SEH dispatcher, so these run on the Windows CI job
//! only; the pure parts are unit tested in `seh.rs` and `plan.rs` on every
//! platform.

#![cfg(windows)]

mod common;

use anaconda_loader::testpe::TestPe;
use anaconda_measure::Hatch;
use anaconda_native::{HostTable, Outcome, Placement, StopReason};
use anaconda_stub::Policy;
use common::{load_file, Run};
use std::process::Command;
use windows_sys::Win32::System::Diagnostics::Debug::{RaiseException, RtlLookupFunctionEntry};

/// `EXCEPTION_ACCESS_VIOLATION` and `EXCEPTION_ILLEGAL_INSTRUCTION`.
const ACCESS_VIOLATION: u32 = 0xc000_0005;
const ILLEGAL_INSTRUCTION: u32 = 0xc000_001d;
/// What the title's handler puts in rax before resuming.
const HANDLED: u32 = 0x77;
/// Where the title's own language handler starts in .text.
const HANDLER_IN_TEXT: u32 = 0x100;

/// Function 0 (`TestPe::functions`, plain unwind info) calls function 1
/// (unwind info naming a handler), which faults at .text + 0x16 reading
/// address 0, then returns its eax.
#[rustfmt::skip]
const TWO_FRAMES: [u8; 0x1d] = [
    // fn0: push rbx; sub rsp, 0x28; call fn1; add rsp, 0x28; pop rbx; ret
    0x53, 0x48, 0x83, 0xec, 0x28, 0xe8, 0x06, 0x00, 0x00, 0x00,
    0x48, 0x83, 0xc4, 0x28, 0x5b, 0xc3,
    // fn1: sub rsp, 0x28; xor eax, eax; mov eax, [rax]; add rsp, 0x28; ret
    0x48, 0x83, 0xec, 0x28, 0x31, 0xc0, 0x8b, 0x00,
    0x48, 0x83, 0xc4, 0x28, 0xc3,
];
/// Offset in .text of the fault in [`TWO_FRAMES`].
const TWO_FRAMES_FAULT: u32 = 0x16;

/// A language handler: skips the 2-byte faulting load, sets rax and
/// resumes (`ExceptionContinueExecution`).
#[rustfmt::skip]
const RESUMING_HANDLER: [u8; 19] = [
    0x49, 0x83, 0x80, 0xf8, 0x00, 0x00, 0x00, 0x02, // add qword ptr [r8 + 0xf8], 2 (Rip)
    0x49, 0xc7, 0x40, 0x78, HANDLED as u8, 0, 0, 0,  // mov qword ptr [r8 + 0x78], HANDLED (Rax)
    0x31, 0xc0,                                      // xor eax, eax
    0xc3,                                            // ret
];

/// One framed function ending at .text + 0x17 whose 2-byte instruction at
/// .text + 0xf is `fault`, then `ret` with nothing to take the exception.
fn framed(fault: [u8; 2]) -> Vec<u8> {
    #[rustfmt::skip]
    let mut code = vec![
        0x53, 0x48, 0x83, 0xec, 0x28,                   // push rbx; sub rsp, 0x28
        0x48, 0xc7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x00, // mov qword ptr [rsp], 0
        0x31, 0xc0,                                     // xor eax, eax
    ];
    code.extend_from_slice(&fault);
    code.extend_from_slice(&[0x48, 0x83, 0xc4, 0x28, 0x5b, 0xc3]);
    code
}
const FRAMED_FAULT: u32 = 0xf;

fn text(offset: u32) -> u32 {
    TestPe::TEXT_RVA + offset
}

fn run(run: &Run) -> Outcome {
    // SAFETY: the test images follow the Win64 ABI.
    unsafe { run.loaded.run() }.unwrap()
}

fn stopped(run: &Run, code: u32, offset: u32) -> Outcome {
    Outcome::Stopped(StopReason::TitleException {
        code,
        at: run.loaded.base() + u64::from(text(offset)),
    })
}

#[test]
fn a_title_handler_on_the_faulting_function_resumes_the_fault() {
    let mut code = vec![0xcc; (HANDLER_IN_TEXT as usize) + RESUMING_HANDLER.len()];
    code[..TWO_FRAMES.len()].copy_from_slice(&TWO_FRAMES);
    code[HANDLER_IN_TEXT as usize..].copy_from_slice(&RESUMING_HANDLER);
    let file = TestPe::new()
        .with_code(&code)
        .with_pdata()
        .with_handler(text(HANDLER_IN_TEXT))
        .build();
    let r = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
    assert_eq!(run(&r), Outcome::Exited(HANDLED));
    assert_eq!(r.hatches.get(Hatch::StubReturned), 0);
}

#[test]
fn an_exception_no_title_handler_takes_stops_the_run() {
    for (fault, code) in [
        ([0x8b, 0x00], ACCESS_VIOLATION),    // mov eax, [rax]
        ([0x0f, 0x0b], ILLEGAL_INSTRUCTION), // ud2
    ] {
        let file = TestPe::new()
            .with_code(&framed(fault))
            .with_one_function(text(0x17))
            .build();
        let r = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
        assert_eq!(run(&r), stopped(&r, code, FRAMED_FAULT));
        // The enter was left as it was found: the same image runs again.
        assert_eq!(run(&r), stopped(&r, code, FRAMED_FAULT));
    }
}

/// [`TWO_FRAMES`] whose function 1 names the TestPe handler thunk, which
/// jumps through `xmem.dll!XMemAlloc`'s slot: a stub.
fn stubbed_handler(policy: Policy) -> Run {
    let file = TestPe::new()
        .with_imports()
        .with_code(&TWO_FRAMES)
        .with_pdata()
        .build();
    load_file(&file, &HostTable::new(), Placement::Moved, policy)
}

#[test]
fn a_stubbed_language_handler_passes_the_exception_on() {
    let r = stubbed_handler(Policy::Log);
    assert_eq!(run(&r), stopped(&r, ACCESS_VIOLATION, TWO_FRAMES_FAULT));
    assert_eq!(r.hatches.get(Hatch::StubReturned), 1);
    assert_eq!(run(&r), stopped(&r, ACCESS_VIOLATION, TWO_FRAMES_FAULT));
}

#[test]
fn a_stubbed_language_handler_under_trap_stops_and_the_image_still_runs() {
    let r = stubbed_handler(Policy::Trap);
    for _ in 0..2 {
        match run(&r) {
            Outcome::Trapped(u) => assert_eq!(u.name, "xmem.dll!XMemAlloc"),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn the_table_is_registered_while_the_image_is_loaded() {
    let file = TestPe::new().with_code(&TWO_FRAMES).with_pdata().build();
    let r = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
    let base = r.loaded.base();
    let pc = base + u64::from(text(1));
    let lookup = || {
        let mut found = 0u64;
        // SAFETY: a lookup only.
        let entry = unsafe { RtlLookupFunctionEntry(pc, &mut found, std::ptr::null_mut()) };
        (!entry.is_null()).then_some(found)
    };
    assert_eq!(lookup(), Some(base));
    drop(r);
    assert_eq!(lookup(), None);
}

/// What the host function raises in [`host_exception_child`].
const HOST_RAISES: u32 = 0xe000_0001;
/// The child test, and the variable that makes it run.
const CHILD: &str = "host_exception_child";
const CHILD_MARK: &str = "NATIVE_SEH_TEST_CHILD";

extern "win64" fn host_raise() -> u64 {
    // SAFETY: a plain raise; the host call's handler ends the process.
    unsafe { RaiseException(HOST_RAISES, 0, 0, std::ptr::null()) };
    unreachable!("the raise ends the process");
}

/// Run only by [`an_exception_in_a_host_function_ends_the_process`], in a
/// child process: function 1 (whose handler passes everything on) calls a
/// host function that raises. Without the host call's frame the exception
/// would reach the title's handler, then the enter's, and the run would
/// stop normally.
#[test]
#[ignore = "run as a child process by an_exception_in_a_host_function_ends_the_process"]
fn host_exception_child() {
    if std::env::var_os(CHILD_MARK).is_none() {
        return;
    }
    // Function 1 is the entry point: an entry from enter is 16-byte
    // aligned after its `sub rsp, 0x28`, as the system's raise needs.
    // Function 0's room is padding.
    let mut code = vec![0xcc; 0x10];
    // fn1: sub rsp, 0x28; call qword ptr [rip + XMemAlloc slot]
    code.extend_from_slice(&[0x48, 0x83, 0xec, 0x28, 0xff, 0x15]);
    let next = text(code.len() as u32 + 4);
    code.extend_from_slice(&TestPe::SLOTS_RVA.wrapping_sub(next).to_le_bytes());
    // add rsp, 0x28; ret
    code.extend_from_slice(&[0x48, 0x83, 0xc4, 0x28, 0xc3]);
    code.resize(HANDLER_IN_TEXT as usize, 0xcc);
    // The title's handler: mov eax, 1 (ExceptionContinueSearch); ret
    code.extend_from_slice(&[0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3]);
    let file = TestPe::new()
        .with_imports()
        .with_code(&code)
        .with_pdata()
        .with_handler(text(HANDLER_IN_TEXT))
        .entry(text(0x10))
        .build();
    let mut table = HostTable::new();
    // SAFETY: host_raise has the win64 signature the program calls.
    unsafe { table.insert("xmem.dll!XMemAlloc", host_raise as *const ()) };
    let r = load_file(&file, &table, Placement::Moved, Policy::Trap);
    let outcome = run(&r);
    panic!("the raise did not end the process: {outcome:?}");
}

#[test]
fn an_exception_in_a_host_function_ends_the_process() {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", CHILD, "--nocapture"])
        .env(CHILD_MARK, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(
        stderr.contains(&format!("title exception {HOST_RAISES:#x}"))
            && stderr.contains("raised under a host function the title called"),
        "{stderr}"
    );
}

/// `int3`, then `mov eax, 5; ret`: an assert that carries on.
const ASSERT_THEN_FIVE: [u8; 7] = [0xcc, 0xb8, 0x05, 0x00, 0x00, 0x00, 0xc3];
const BREAKPOINT: u32 = 0x8000_0003;

#[test]
fn a_title_int3_is_stepped_over_and_counted_under_log_only() {
    let file = TestPe::new().with_code(&ASSERT_THEN_FIVE).build();
    let r = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Log);
    assert_eq!(run(&r), Outcome::Exited(5));
    assert_eq!(r.hatches.get(Hatch::TitleBreakpointSkipped), 1);
    let r = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
    assert_eq!(run(&r), stopped(&r, BREAKPOINT, 0));
    assert_eq!(r.hatches.get(Hatch::TitleBreakpointSkipped), 0);
}
