//! A stack walk from every instruction of a stub's stop path finds the
//! right caller: title code calls a stub under Trap, the stub entry frees its
//! frame and jumps to abandon, and abandon switches back to enter's frame.
//! A debugger, a profiler sample or a fault can stop the thread at any of
//! those instructions, so each one's unwind info must say where its return
//! address is.
//!
//! The test single-steps the thread (the x86 trap flag) and, at each step
//! inside `anaconda_stub_entry` or `anaconda_title_abandon`, walks the stack
//! with `_Unwind_Backtrace` from the signal handler. The first caller must
//! be the title's return address or enter's resume point. Title code has no
//! unwind info, so the walk is not followed further.
//!
//! Linux only: the walk is libgcc's, over the `.cfi_*` description. The
//! Windows `.seh_*` description of the same code says the same things.

#![cfg(target_os = "linux")]

mod common;

use anaconda_loader::testpe::TestPe;
use anaconda_native::entry::enter;
use anaconda_native::{HostTable, Placement, Stop};
use anaconda_stub::Policy;
use common::{image, load_file, Asm, ADD_RSP_28, RET, SUB_RSP_28};
use std::arch::asm;
use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::ptr;

/// The x86 trap flag in rflags: a debug trap after every instruction.
const TRAP_FLAG: u64 = 0x100;
/// Steps after which stepping stops whatever happened, so a broken abandon
/// fails the test instead of stepping the harness forever.
const STEP_BUDGET: u64 = 10_000_000;
/// Frames a walk records: the handler's own, the signal trampoline, the
/// stepped instruction and its caller fit with room to spare.
const WALK_FRAMES: usize = 32;
/// `_URC_NO_REASON`: keep walking.
const URC_NO_REASON: c_int = 0;
/// `_URC_NORMAL_STOP`: the walk has what it needs.
const URC_NORMAL_STOP: c_int = 4;

extern "C" {
    fn _Unwind_Backtrace(
        trace: extern "C" fn(*mut c_void, *mut c_void) -> c_int,
        arg: *mut c_void,
    ) -> c_int;
    fn _Unwind_GetIP(context: *mut c_void) -> usize;
    fn _Unwind_FindEnclosingFunction(pc: *mut c_void) -> *mut c_void;
}

extern "win64" {
    fn anaconda_title_enter();
    fn anaconda_title_abandon();
    fn anaconda_stub_entry();
}

/// What the step handler saw.
#[derive(Clone, Copy, Debug, Default)]
struct Steps {
    /// The title's return address from its stub call.
    title_return: u64,
    /// Steps taken.
    taken: u64,
    /// Steps inside the stub entry.
    in_stub_entry: u64,
    /// Steps inside abandon.
    in_abandon: u64,
    /// The first step whose walk found the wrong caller: (rip, caller).
    wrong: Option<(u64, u64)>,
    /// Back in enter after abandon: stepping has stopped.
    done: bool,
}

thread_local! {
    // A signal handler takes no argument, so the handler and the test share
    // this thread's record. Test-only; const-initialised and Copy, so the
    // handler touches no lazy or destructor state.
    static STEPS: Cell<Steps> = const {
        Cell::new(Steps {
            title_return: 0,
            taken: 0,
            in_stub_entry: 0,
            in_abandon: 0,
            wrong: None,
            done: false,
        })
    };
}

/// The instruction pointers of one walk.
struct Walk {
    ips: [u64; WALK_FRAMES],
    len: usize,
}

extern "C" fn record_frame(context: *mut c_void, walk: *mut c_void) -> c_int {
    // SAFETY: `walk` is the Walk caller_of passed; `context` is libgcc's.
    let walk = unsafe { &mut *walk.cast::<Walk>() };
    walk.ips[walk.len] = unsafe { _Unwind_GetIP(context) } as u64;
    walk.len += 1;
    if walk.len == WALK_FRAMES {
        URC_NORMAL_STOP
    } else {
        URC_NO_REASON
    }
}

/// The caller the unwind info gives for the interrupted instruction at
/// `rip`, or None when the walk never reached it.
fn caller_of(rip: u64) -> Option<u64> {
    let mut walk = Walk {
        ips: [0; WALK_FRAMES],
        len: 0,
    };
    // SAFETY: record_frame writes only into `walk`, within its bounds.
    unsafe { _Unwind_Backtrace(record_frame, ptr::addr_of_mut!(walk).cast()) };
    let ips = &walk.ips[..walk.len];
    let at = ips.iter().position(|&ip| ip == rip)?;
    ips.get(at + 1).copied()
}

/// The start of the function holding `pc`, from the unwind tables. The
/// lookup is for `pc - 1`, as `pc` is taken to be a return address: a
/// return address can sit just past its function's last instruction.
fn function_of(pc: u64) -> u64 {
    // SAFETY: a lookup in the unwind tables; it reads no memory at `pc`.
    unsafe { _Unwind_FindEnclosingFunction(pc as *mut c_void) as u64 }
}

extern "C" fn on_step(_signal: c_int, _info: *mut libc::siginfo_t, context: *mut c_void) {
    // SAFETY: SA_SIGINFO handlers get the interrupted thread's ucontext.
    let context = unsafe { &mut *context.cast::<libc::ucontext_t>() };
    let gregs = &mut context.uc_mcontext.gregs;
    let rip = gregs[libc::REG_RIP as usize] as u64;
    let mut steps = STEPS.with(Cell::get);
    steps.taken += 1;
    // The interrupted instruction is at `rip` itself, not before it: at a
    // function's first byte, `function_of(rip)` would name the function
    // laid out just before it.
    let function = function_of(rip + 1);
    let enter = anaconda_title_enter as *const () as u64;
    if function == anaconda_stub_entry as *const () as u64
        || function == anaconda_title_abandon as *const () as u64
    {
        if function == anaconda_stub_entry as *const () as u64 {
            steps.in_stub_entry += 1;
        } else {
            steps.in_abandon += 1;
        }
        let caller = caller_of(rip);
        let right = caller.is_some_and(|c| c == steps.title_return || function_of(c) == enter);
        if !right && steps.wrong.is_none() {
            steps.wrong = Some((rip, caller.unwrap_or(0)));
        }
    } else if function == enter && steps.in_abandon > 0 {
        steps.done = true;
    }
    if steps.done || steps.taken >= STEP_BUDGET {
        gregs[libc::REG_EFL as usize] &= !(TRAP_FLAG as i64);
    }
    STEPS.with(|s| s.set(steps));
}

/// Calls the stub through its slot, as the bridge tests do:
/// `sub rsp, 0x28 / call qword ptr [rip + XMemAlloc slot] / add rsp, 0x28 / ret`.
/// Returns the code and the RVA after the call.
fn call_stub() -> (Asm, u32) {
    let asm = Asm::new().put(&SUB_RSP_28).call_slot(TestPe::SLOTS_RVA);
    let after_call = asm.here();
    (asm.put(&ADD_RSP_28).put(&RET), after_call)
}

#[test]
fn every_instruction_of_the_stop_path_unwinds_to_the_right_caller() {
    let (code, after_call) = call_stub();
    let r = load_file(
        &image(&code, TestPe::TEXT_RVA),
        &HostTable::new(),
        Placement::Preferred,
        Policy::Trap,
    );
    STEPS.with(|s| {
        s.set(Steps {
            title_return: r.loaded.base() + u64::from(after_call),
            ..Steps::default()
        })
    });
    // SAFETY: an all-zero sigaction with a valid SA_SIGINFO handler.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_step as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO;
        assert_eq!(libc::sigaction(libc::SIGTRAP, &action, ptr::null_mut()), 0);
    }
    // Enter on this thread (Loaded::run starts another), stepping from here
    // until the handler sees enter again after abandon.
    // SAFETY: setting the trap flag only adds a SIGTRAP after each
    // instruction, which on_step handles; the image is hand-written Win64.
    let result = unsafe {
        asm!("pushfq", "or qword ptr [rsp], {tf}", "popfq", tf = in(reg) TRAP_FLAG);
        let result = enter(r.loaded.entry(), [0; 3]);
        asm!("pushfq", "and qword ptr [rsp], {keep}", "popfq", keep = in(reg) !TRAP_FLAG);
        result
    };
    let steps = STEPS.with(Cell::get);
    assert!(matches!(result, Err(Stop::Trapped(_))), "{result:?}");
    assert!(steps.done, "stepping never came back to enter: {steps:?}");
    assert!(
        steps.in_stub_entry > 0 && steps.in_abandon > 0,
        "the stop path was not stepped: {steps:?}"
    );
    if let Some((rip, caller)) = steps.wrong {
        panic!(
            "a walk at {rip:#x} ({:#x} into its function) found the caller {caller:#x}: {steps:?}",
            rip - function_of(rip + 1)
        );
    }
}
