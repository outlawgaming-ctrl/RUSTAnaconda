//! Crossing between host and title code, in `global_asm!` with unwind info
//! (`.seh_*` on Windows, `.cfi_*` on ELF). Naked functions would need Rust
//! 1.88; `global_asm!` fits the workspace's 1.80.
//!
//! - `anaconda_title_enter(target, rcx, rdx, r8, frame)` saves every Win64
//!   nonvolatile register (rbx, rbp, rdi, rsi, r12-r15, xmm6-xmm15), records
//!   rsp in `frame`, and calls `target` with three arguments.
//! - `anaconda_title_abandon(frame, code)` puts rsp back to what `frame`
//!   recorded and returns `code` from that enter through its epilog, which
//!   restores the registers. It skips only title and stub-entry frames,
//!   never a Rust frame: it runs only after the Rust code that asked for it
//!   has returned. It skips title destructors and does not release title
//!   locks, which is acceptable only because every abandon ends the run.
//!   It is a leaf at every instruction, so a stack walk anywhere in it (a
//!   debugger, a profiler sample, a fault) finds the right caller: `[rsp]`
//!   is its caller's return address until it moves rsp, and then enter's
//!   resume point, which its last instruction, a `ret`, takes. Callers must
//!   free their own frames before jumping to it.
//! - `anaconda_host_call`, reached from a trampoline with a host function
//!   in r10, calls it with the title's arguments: the four in registers
//!   and the first [`HOST_STACK_ARGS`] on the stack, copied into its own
//!   frame. That frame is the boundary [`crate::seh`] needs: its language
//!   handler ends the process on any exception in the host function, so
//!   none reaches a title handler that would unwind through Rust frames.
//! - `anaconda_stub_entry`, reached from a trampoline with the `Site` in
//!   r10, calls `stub_hit` with the site, the title's return address and
//!   an action slot. A null action returns rax to the title; otherwise the
//!   action is the frame to abandon to.
//!
//! **The one documented exception to rule 16 (no globals):** title code
//! calls stubs with no spare argument for host state, so a stub finds the
//! innermost enter of its thread through the thread-local `INNERMOST`. The
//! Site itself carries the run's shared state (stub log and hatch tally), so
//! nothing else is reached that way. The patch-site handler
//! ([`crate::fault`]) reads `INNERMOST` too, only to find the enter to
//! abandon to; its own state comes through its trampoline, as a Site's does.
//! Enter's language handler ([`crate::seh`]) reads it for the same reason,
//! and to check the exception reached this thread's innermost enter.

use crate::run_end::{Stop, StopReason};
use crate::table::Failure;
use anaconda_measure::{Hatch, HatchTally};
use anaconda_stub::StubLog;
use std::any::Any;
use std::arch::global_asm;
use std::cell::Cell;
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::sync::Arc;

/// What the stubs of one load share: the run's stub log and hatch tally.
pub(crate) struct Bridge {
    pub stubs: Arc<StubLog>,
    pub hatches: Arc<HatchTally>,
}

/// One stubbed import. Its trampoline holds its address, so it must not
/// move while the image can run: the loaded image keeps all of them in one
/// boxed slice.
pub(crate) struct Site {
    name: String,
    failure: Option<Failure>,
    bridge: Arc<Bridge>,
}

/// What a stub does about one call.
enum Answer {
    /// Return this value in rax.
    Return(u64),
    /// End the run.
    Stop(Stop),
}

impl Site {
    pub fn new(name: String, failure: Option<Failure>, bridge: Arc<Bridge>) -> Site {
        Site {
            name,
            failure,
            bridge,
        }
    }

    /// Logs and counts one call from `caller`; under Log it returns the
    /// declared failure (else 0) and counts `Hatch::StubReturned`.
    fn answer(&self, caller: u64) -> Answer {
        let returned = self.failure.map_or(0, Failure::value);
        let note = || {
            let why = match self.failure {
                Some(f) => format!("its declared {f:?}"),
                None => "no declared failure".to_string(),
            };
            format!(
                "under ANACONDA_STUBS=log it returns {returned:#x} ({why}) and leaves xmm0 unwritten"
            )
        };
        match self.bridge.stubs.hit_noting(&self.name, caller, note) {
            Ok(_) => {
                self.bridge.hatches.add(Hatch::StubReturned);
                Answer::Return(returned)
            }
            Err(unimplemented) => Answer::Stop(Stop::Trapped(unimplemented)),
        }
    }
}

/// One active `enter` on this thread. `rsp` is written by the assembly and
/// must stay the first field.
#[repr(C)]
struct EnterFrame {
    /// rsp after enter's prolog, for abandon.
    rsp: u64,
    /// Why title code was abandoned, set before abandoning.
    stop: Option<Stop>,
}

thread_local! {
    /// The innermost active enter of this thread, or null: see the module
    /// documentation for why this one thread-local exists.
    static INNERMOST: Cell<*mut EnterFrame> = const { Cell::new(ptr::null_mut()) };
}

/// Calls title code at `target` with `args` in rcx, rdx and r8 (r9 is 0),
/// and returns its rax, or the [`Stop`] that abandoned it.
///
/// # Safety
///
/// `target` must be title code mapped by a [`crate::Loaded`] that outlives
/// the call, following the Win64 ABI. Title code runs with full access to
/// this process.
pub unsafe fn enter(target: u64, args: [u64; 3]) -> Result<u64, Stop> {
    let mut frame = EnterFrame { rsp: 0, stop: None };
    // Only this raw pointer touches the frame from here on: the assembly and
    // stub_hit write through it while the call is active.
    let frame = ptr::addr_of_mut!(frame);
    let outer = INNERMOST.with(|innermost| innermost.replace(frame));
    let rax = anaconda_title_enter(target, args[0], args[1], args[2], frame.cast());
    INNERMOST.with(|innermost| innermost.set(outer));
    match (*frame).stop.take() {
        Some(stop) => Err(stop),
        None => Ok(rax),
    }
}

/// The address stub trampolines jump to.
pub(crate) fn stub_entry_address() -> u64 {
    anaconda_stub_entry as *const () as u64
}

/// How many stack arguments (after the four in registers) a host function
/// gets: `anaconda_host_call` copies this many into its own frame.
pub const HOST_STACK_ARGS: usize = 12;

/// The address host-function trampolines jump to.
pub(crate) fn host_call_address() -> u64 {
    anaconda_host_call as *const () as u64
}

/// The address of `anaconda_title_enter`, for the unwind info tests.
#[cfg(all(windows, test))]
pub(crate) fn enter_address() -> u64 {
    anaconda_title_enter as *const () as u64
}

/// Called by `anaconda_stub_entry` for every call of a stubbed import.
/// Returns the stub's rax; writes to `action` null to return to the title,
/// or the frame to abandon to.
extern "win64" fn stub_hit(site: *const Site, caller: u64, action: *mut u64) -> u64 {
    // SAFETY: r10 held the address this site's trampoline was built with,
    // and the loaded image keeps its sites alive while its code runs.
    let site = unsafe { &*site };
    // A panic must never unwind into the assembly or title frames.
    let answer =
        panic::catch_unwind(AssertUnwindSafe(|| site.answer(caller))).unwrap_or_else(|payload| {
            Answer::Stop(Stop::Stopped(StopReason::HostPanic(panic_text(&*payload))))
        });
    let (rax, abandon_to) = match answer {
        Answer::Return(rax) => (rax, ptr::null_mut()),
        Answer::Stop(stop) => (0, innermost_with(stop)),
    };
    // SAFETY: `action` points at the slot in anaconda_stub_entry's frame.
    unsafe { *action = abandon_to as u64 };
    rax
}

/// The innermost enter frame of this thread, with `stop` recorded in it.
fn innermost_with(stop: Stop) -> *mut EnterFrame {
    let frame = INNERMOST.with(Cell::get);
    if frame.is_null() {
        // Only title code calls stubs, and it runs only inside enter; a stub
        // reached any other way has no host frame to return to.
        eprintln!("[native] {stop} with no title enter on this thread; aborting");
        std::process::abort();
    }
    // SAFETY: INNERMOST holds a live frame: enter clears it before returning.
    unsafe { (*frame).stop = Some(stop) };
    frame
}

/// Whether this thread is inside an [`enter`]. Title code running on a
/// thread that is not was started by a thread the host did not create.
#[cfg_attr(not(windows), allow(dead_code))] // used by the Windows fault handler
pub(crate) fn in_enter() -> bool {
    !INNERMOST.with(Cell::get).is_null()
}

/// rsp after the prolog of this thread's innermost enter: its establisher
/// frame, as the system's dispatcher names it.
#[cfg(windows)]
pub(crate) fn innermost_rsp() -> Option<u64> {
    let frame = INNERMOST.with(Cell::get);
    // SAFETY: INNERMOST holds a live frame or null.
    (!frame.is_null()).then(|| unsafe { (*frame).rsp })
}

/// The registers a fault handler sets so the faulting thread resumes in
/// `anaconda_title_abandon`, which returns from its innermost enter.
#[cfg_attr(not(windows), allow(dead_code))] // used by the Windows fault handler
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Redirect {
    pub rip: u64,
    pub rsp: u64,
    /// The enter frame abandon reads.
    pub rcx: u64,
    /// What that enter returns in rax.
    pub rdx: u64,
}

/// Records `stop` in this thread's innermost enter and returns where a
/// fault handler resumes the thread to abandon to it: rsp at the slot
/// enter's `call` pushed, which abandon rewrites, so it stays a leaf. With
/// no enter, aborts naming `stop` ([`innermost_with`]). `None`, recording
/// nothing, when that enter is already being abandoned (a fault on the
/// way out): the caller passes the fault on.
#[cfg_attr(not(windows), allow(dead_code))] // used by the Windows fault handler
pub(crate) fn abandon_from_fault(stop: Stop) -> Option<Redirect> {
    let frame = INNERMOST.with(Cell::get);
    // SAFETY: INNERMOST holds a live frame or null.
    if !frame.is_null() && unsafe { (*frame).stop.is_some() } {
        return None;
    }
    let frame = innermost_with(stop);
    Some(Redirect {
        rip: anaconda_title_abandon as *const () as u64,
        // SAFETY: as above; enter's assembly wrote rsp before title code ran.
        rsp: unsafe { (*frame).rsp } - RETURN_ADDRESS,
        rcx: frame as u64,
        rdx: 0,
    })
}

/// The message of a panic payload.
fn panic_text(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "a panic with no message".to_string()
    }
}

// No exception dispatch and no unwind ever crosses enter or the stub entry:
// their language handlers ([`crate::seh`]) stop the run or end the process
// first. That is what keeps these declarations, which cannot unwind, true.
extern "win64" {
    fn anaconda_title_enter(
        target: u64,
        rcx: u64,
        rdx: u64,
        r8: u64,
        // The frame's first field, `rsp`: all the assembly writes.
        frame_rsp: *mut u64,
    ) -> u64;
    fn anaconda_stub_entry();
    fn anaconda_host_call();
    // Reached only by jumps and redirected faults, never called from Rust.
    #[cfg_attr(not(windows), allow(dead_code))]
    fn anaconda_title_abandon();
}

/// Bytes of a return address ([`return_address!`] in the assembly).
#[cfg_attr(not(windows), allow(dead_code))] // used by the Windows fault handler
const RETURN_ADDRESS: u64 = 8;

// Unwind directives, written once for both object formats.
#[cfg(windows)]
macro_rules! unwind {
    (proc $name:literal) => {
        concat!(".seh_proc ", $name)
    };
    // A language handler ([`crate::seh`]), by its unmangled name.
    (handler $sym:literal, $flags:literal) => {
        concat!(".seh_handler ", $sym, ", ", $flags)
    };
    (push $reg:literal) => {
        concat!(".seh_pushreg ", $reg)
    };
    (alloc $size:expr) => {
        concat!(".seh_stackalloc ", $size)
    };
    (save_xmm $reg:literal, $at:literal) => {
        concat!(".seh_savexmm ", $reg, ", ", $at)
    };
    (end_prologue) => {
        ".seh_endprologue"
    };
    // The Windows unwinder recognises epilogs from the code itself.
    (pop $reg:literal) => {
        ""
    };
    (free $size:expr) => {
        ""
    };
    (remember) => {
        ""
    };
    (restore) => {
        ""
    };
    (frame_freed) => {
        ""
    };
    (end_proc) => {
        ".seh_endproc"
    };
}

#[cfg(not(windows))]
macro_rules! unwind {
    (proc $name:literal) => {
        ".cfi_startproc"
    };
    // No SEH dispatcher, so no language handlers.
    (handler $sym:literal, $flags:literal) => {
        ""
    };
    (push $reg:literal) => {
        concat!(".cfi_adjust_cfa_offset 8\n.cfi_rel_offset ", $reg, ", 0")
    };
    (alloc $size:expr) => {
        concat!(".cfi_adjust_cfa_offset ", $size)
    };
    // System V has no callee-saved xmm registers, so DWARF unwinders never
    // restore them; the Win64 saves need no description here.
    (save_xmm $reg:literal, $at:literal) => {
        ""
    };
    (end_prologue) => {
        ""
    };
    (pop $reg:literal) => {
        concat!(".cfi_adjust_cfa_offset -8\n.cfi_restore ", $reg)
    };
    (free $size:expr) => {
        concat!(".cfi_adjust_cfa_offset -", $size)
    };
    (remember) => {
        ".cfi_remember_state"
    };
    (restore) => {
        ".cfi_restore_state"
    };
    // Every frame freed: only the return address is left, as at entry.
    // Stated outright, not as an adjustment: LLVM's assembler does not take
    // `.cfi_restore_state` back into the offset it adjusts from, so an
    // adjustment after a restore lands on the wrong CFA.
    (frame_freed) => {
        ".cfi_def_cfa_offset 8"
    };
    (end_proc) => {
        ".cfi_endproc"
    };
}

/// A global function symbol, 16-byte aligned.
#[cfg(windows)]
macro_rules! function {
    ($name:literal) => {
        concat!(
            ".globl ",
            $name,
            "\n.def ",
            $name,
            "\n.scl 2\n.type 32\n.endef\n.p2align 4\n",
            $name,
            ":"
        )
    };
}

#[cfg(not(windows))]
macro_rules! function {
    ($name:literal) => {
        concat!(
            ".globl ",
            $name,
            "\n.type ",
            $name,
            ",@function\n.p2align 4\n",
            $name,
            ":"
        )
    };
}

/// Bytes enter allocates below its eight pushes: a 0x20 shadow area for
/// the call, ten 16-byte xmm saves (0xa0), and 8 so rsp is 16-aligned
/// (rsp is 8 mod 16 on entry and the pushes keep it so).
macro_rules! enter_alloc {
    () => {
        "0xc8"
    };
}

/// Offset from enter's rsp after its prolog to its fifth argument (the
/// frame): the allocation (0xc8), eight pushes (0x40), the return address
/// (8) and the four-slot shadow area of the caller (0x20).
macro_rules! enter_frame_arg {
    () => {
        "0x130"
    };
}

/// Hands the xmm6-xmm15 save slots of enter (16 bytes each, above the 0x20
/// shadow area) to `$apply`.
macro_rules! enter_xmm_slots {
    ($apply:ident) => {
        $apply!(
            "xmm6" "0x20", "xmm7" "0x30", "xmm8" "0x40", "xmm9" "0x50", "xmm10" "0x60",
            "xmm11" "0x70", "xmm12" "0x80", "xmm13" "0x90", "xmm14" "0xa0", "xmm15" "0xb0"
        )
    };
}

macro_rules! save_xmms {
    ($($reg:literal $at:literal),*) => {
        concat!($(
            "movdqa xmmword ptr [rsp + ", $at, "], ", $reg, "\n",
            unwind!(save_xmm $reg, $at), "\n",
        )*)
    };
}

macro_rules! restore_xmms {
    ($($reg:literal $at:literal),*) => {
        concat!($("movdqa ", $reg, ", xmmword ptr [rsp + ", $at, "]\n",)*)
    };
}

/// Bytes of a return address: where enter's `call` pushed its resume point,
/// below the rsp it recorded.
macro_rules! return_address {
    () => {
        "8"
    };
}

/// Bytes the stub entry allocates: a 0x20 shadow area, the 8-byte action
/// slot and 0x10 more, so rsp (8 mod 16 on entry) is 16-aligned.
macro_rules! stub_alloc {
    () => {
        "0x38"
    };
}

/// Offset of the action slot above the stub entry's shadow area.
macro_rules! stub_action {
    () => {
        "0x20"
    };
}

/// Bytes the host call allocates: a 0x20 shadow area and
/// [`HOST_STACK_ARGS`] copied arguments (0x60), and 8 so rsp (8 mod 16 on
/// entry) is 16-aligned.
macro_rules! host_alloc {
    () => {
        "0x88"
    };
}

/// Copies the title's stack arguments 5 to 16 into the host call's frame:
/// from above the title's return address and shadow area (0x88 + 8 + 0x20
/// = 0xb0) to above its own shadow area (0x20). rax is free: it carries no
/// argument.
macro_rules! copy_host_args {
    ($($from:literal $to:literal),*) => {
        concat!($(
            "mov rax, qword ptr [rsp + ", $from, "]\n",
            "mov qword ptr [rsp + ", $to, "], rax\n",
        )*)
    };
}

const _: () = assert!(HOST_STACK_ARGS == 12, "copy_host_args lists 12 slots");

global_asm!(
    ".text",
    // ---- anaconda_title_enter(target, rcx, rdx, r8, frame) -> rax ----
    function!("anaconda_title_enter"),
    unwind!(proc "anaconda_title_enter"),
    unwind!(handler "anaconda_enter_exception", "@except, @unwind"),
    "push rbp",
    unwind!(push "rbp"),
    "push rbx",
    unwind!(push "rbx"),
    "push rdi",
    unwind!(push "rdi"),
    "push rsi",
    unwind!(push "rsi"),
    "push r12",
    unwind!(push "r12"),
    "push r13",
    unwind!(push "r13"),
    "push r14",
    unwind!(push "r14"),
    "push r15",
    unwind!(push "r15"),
    concat!("sub rsp, ", enter_alloc!()),
    unwind!(alloc enter_alloc!()),
    enter_xmm_slots!(save_xmms),
    unwind!(end_prologue),
    concat!("mov rax, qword ptr [rsp + ", enter_frame_arg!(), "]"),
    "mov qword ptr [rax], rsp",
    "mov rax, rcx",
    "mov rcx, rdx",
    "mov rdx, r8",
    "mov r8, r9",
    "xor r9d, r9d",
    "call rax",
    // Abandon lands here too, with rsp back at the recorded value.
    ".Lanaconda_enter_resume:",
    enter_xmm_slots!(restore_xmms),
    concat!("add rsp, ", enter_alloc!()),
    unwind!(free enter_alloc!()),
    "pop r15",
    unwind!(pop "r15"),
    "pop r14",
    unwind!(pop "r14"),
    "pop r13",
    unwind!(pop "r13"),
    "pop r12",
    unwind!(pop "r12"),
    "pop rsi",
    unwind!(pop "rsi"),
    "pop rdi",
    unwind!(pop "rdi"),
    "pop rbx",
    unwind!(pop "rbx"),
    "pop rbp",
    unwind!(pop "rbp"),
    "ret",
    unwind!(end_proc),
    // ---- anaconda_title_abandon(frame, code) -> returns from frame's enter ----
    // A leaf throughout: until the `lea`, [rsp] is the caller's return
    // address; after it, [rsp] is enter's resume point, which the `ret`
    // takes. Enter's `call` pushed that address to the same slot; writing it
    // again covers title code that reused the slot.
    function!("anaconda_title_abandon"),
    unwind!(proc "anaconda_title_abandon"),
    unwind!(end_prologue),
    "mov rax, rdx",
    "mov rcx, qword ptr [rcx]",
    "lea rdx, [rip + .Lanaconda_enter_resume]",
    concat!("mov qword ptr [rcx - ", return_address!(), "], rdx"),
    concat!("lea rsp, [rcx - ", return_address!(), "]"),
    "ret",
    unwind!(end_proc),
    // ---- anaconda_host_call: r10 = the host function, [rsp] = the title's return address ----
    function!("anaconda_host_call"),
    unwind!(proc "anaconda_host_call"),
    unwind!(handler "anaconda_host_exception", "@except"),
    concat!("sub rsp, ", host_alloc!()),
    unwind!(alloc host_alloc!()),
    unwind!(end_prologue),
    copy_host_args!(
        "0xb0" "0x20", "0xb8" "0x28", "0xc0" "0x30", "0xc8" "0x38",
        "0xd0" "0x40", "0xd8" "0x48", "0xe0" "0x50", "0xe8" "0x58",
        "0xf0" "0x60", "0xf8" "0x68", "0x100" "0x70", "0x108" "0x78"
    ),
    "call r10",
    // The return address must not start the epilog: the Windows unwinder
    // treats a pc on `add rsp; ret` as already leaving and calls no
    // handler for this frame (the reason MSVC puts a nop after such calls).
    "nop",
    concat!("add rsp, ", host_alloc!()),
    unwind!(free host_alloc!()),
    "ret",
    unwind!(end_proc),
    // ---- anaconda_stub_entry: r10 = &Site, [rsp] = the title's return address ----
    function!("anaconda_stub_entry"),
    unwind!(proc "anaconda_stub_entry"),
    unwind!(handler "anaconda_host_exception", "@except"),
    concat!("sub rsp, ", stub_alloc!()),
    unwind!(alloc stub_alloc!()),
    unwind!(end_prologue),
    "mov rcx, r10",
    concat!("mov rdx, qword ptr [rsp + ", stub_alloc!(), "]"),
    concat!("lea r8, [rsp + ", stub_action!(), "]"),
    "call {stub_hit}",
    concat!("mov rcx, qword ptr [rsp + ", stub_action!(), "]"),
    "test rcx, rcx",
    "jnz .Lanaconda_stub_stop",
    unwind!(remember),
    concat!("add rsp, ", stub_alloc!()),
    unwind!(free stub_alloc!()),
    "ret",
    unwind!(restore),
    // Free the frame before leaving for abandon, so [rsp] is the title's
    // return address there; `add rsp` then a `jmp` out of the function is
    // an epilog to the Windows unwinder, and the CFI says the same.
    ".Lanaconda_stub_stop:",
    "xor edx, edx",
    concat!("add rsp, ", stub_alloc!()),
    unwind!(frame_freed),
    "jmp anaconda_title_abandon",
    unwind!(end_proc),
    stub_hit = sym stub_hit,
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fault_abandons_to_the_innermost_enter_once() {
        let mut frame = EnterFrame {
            rsp: 0x1000,
            stop: None,
        };
        let at = ptr::addr_of_mut!(frame);
        let outer = INNERMOST.with(|i| i.replace(at));
        let first = Stop::Stopped(StopReason::IslandFault { rva: 1 });
        let to = abandon_from_fault(first.clone());
        // On the way out a second fault is passed on, keeping the first.
        let again = abandon_from_fault(Stop::Stopped(StopReason::IslandFault { rva: 2 }));
        let inside = in_enter();
        INNERMOST.with(|i| i.set(outer));
        let want = Redirect {
            rip: anaconda_title_abandon as *const () as u64,
            rsp: 0x1000 - RETURN_ADDRESS,
            rcx: at as u64,
            rdx: 0,
        };
        assert_eq!(to, Some(want));
        assert_eq!(again, None);
        assert!(inside && !in_enter());
        assert_eq!(frame.stop, Some(first));
    }

    #[test]
    fn panic_text_reads_str_and_string_payloads() {
        assert_eq!(panic_text(&"a"), "a");
        assert_eq!(panic_text(&String::from("b")), "b");
        assert_eq!(panic_text(&1u8), "a panic with no message");
    }
}
