//! The patch-site handler (§5 step 1, PR 5 of the step 1 design): what a
//! fault in title code means for the patch plan.
//!
//! On Windows one vectored handler per [`crate::Loaded`] runs before
//! frame-based dispatch. [`Faults::classify`] decides, in order:
//!
//! 1. **A fault in the patch island** stops the run naming the patch
//!    whose routine faulted. Only `clzero`'s routine can fault there, on a
//!    line it may not write; the island has no unwind data, so the title's
//!    own handlers could not see the fault as the original's.
//! 2. **A trap's `int3`** sends rip to the trap's routine in the island,
//!    which runs the instruction exactly and jumps back past the site: the
//!    same routine an island patch runs, so there is one implementation.
//! 3. **An access violation in the image on a thread outside any
//!    [`crate::entry::enter`]** stops the run: that thread was not created
//!    by the host, so it never got the run's TLS slot, and its rewritten
//!    TLS reads gave it no TLS block. The read itself does not fault, so
//!    the nearest rewritten TLS site before the fault is named as a hint.
//!    With no enter to return to, the stop is printed and the process
//!    aborts ([`crate::entry::abandon_from_fault`]).
//!
//! Everything else is passed on unchanged: host faults, the title's own
//! `int3`s and faults inside an enter. Those go to the title's own
//! handlers, through its registered exception table, and to the enter's
//! handler if none takes them ([`crate::seh`]).
//!
//! [`Faults`] is pure and tested on every platform; the handler itself
//! (`veh`) is Windows only. On Linux nothing is registered, and a trap
//! still ends the test process with `SIGTRAP`.

use crate::run_end::StopReason;
use anaconda_measure::HatchTally;
use anaconda_scan::plan::{PatchKind, PatchPlan};
use std::ops::Range;
use std::sync::Arc;

/// `EXCEPTION_BREAKPOINT`: an `int3`.
pub const BREAKPOINT: i32 = 0x8000_0003_u32 as i32;
/// `EXCEPTION_ACCESS_VIOLATION`.
pub const ACCESS_VIOLATION: i32 = 0xC000_0005_u32 as i32;

/// One routine in the island.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Routine {
    /// RVA of its patch site.
    rva: u32,
    /// Its offset in the island.
    offset: u64,
    /// Whether its site is a trap's `int3`.
    trap: bool,
}

/// What the handler needs of one loaded image, kept for as long as its
/// code can run.
#[derive(Debug)]
pub struct Faults {
    image: Range<u64>,
    /// The island's routines, without the padding after them.
    island: Range<u64>,
    /// In plan order: both rva and offset ascend.
    routines: Box<[Routine]>,
    /// Sorted.
    tls_sites: Box<[u32]>,
    /// Where a title `int3` stepped over is counted, when they are
    /// (`ANACONDA_STUBS=log`).
    step_over: Option<Arc<HatchTally>>,
}

/// What to do about one exception.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    /// Not ours: let dispatch go on.
    Pass,
    /// Continue at this address.
    Resume(u64),
    /// A title `int3` at this address: continue after it, if it is one.
    StepOver(u64),
    /// End the run.
    Stop(StopReason),
}

impl Faults {
    /// The handler's view of `plan` applied to the image at `image` with
    /// its island at `island_base`. With `step_over`, a title `int3` inside
    /// an enter is stepped over and counted there.
    pub fn new(
        plan: &PatchPlan,
        image: Range<u64>,
        island_base: u64,
        step_over: Option<Arc<HatchTally>>,
    ) -> Faults {
        let (offsets, used) = plan.island_layout();
        let routines = plan
            .patches
            .iter()
            .zip(offsets)
            .filter_map(|(p, offset)| {
                Some(Routine {
                    rva: p.rva,
                    offset: offset? as u64,
                    trap: p.kind == PatchKind::Trap,
                })
            })
            .collect();
        Faults {
            image,
            island: island_base..island_base + used as u64,
            routines,
            tls_sites: plan.tls_sites().into(),
            step_over,
        }
    }

    /// What exception `code` at address `at` means, on a thread inside an
    /// enter or not. Never panics: it runs inside exception dispatch.
    pub fn classify(&self, code: i32, at: u64, in_enter: bool) -> Action {
        if self.island.contains(&at) {
            let offset = at - self.island.start;
            let k = self.routines.partition_point(|r| r.offset <= offset);
            return match k.checked_sub(1).and_then(|k| self.routines.get(k)) {
                Some(r) => Action::Stop(StopReason::IslandFault { rva: r.rva }),
                None => Action::Pass,
            };
        }
        if !self.image.contains(&at) {
            return Action::Pass;
        }
        let Ok(rva) = u32::try_from(at - self.image.start) else {
            return Action::Pass;
        };
        if code == BREAKPOINT {
            let title_own = || match &self.step_over {
                Some(_) if in_enter => Action::StepOver(at),
                _ => Action::Pass,
            };
            return match self.routines.binary_search_by_key(&rva, |r| r.rva) {
                Ok(k) => match self.routines.get(k) {
                    Some(r) if r.trap => Action::Resume(self.island.start + r.offset),
                    // A patch site that is no trap holds no int3 of its own.
                    _ => Action::Pass,
                },
                Err(_) => title_own(),
            };
        }
        if code == ACCESS_VIOLATION && !in_enter {
            let before = self.tls_sites.partition_point(|&s| s <= rva);
            let tls_site = before
                .checked_sub(1)
                .and_then(|k| self.tls_sites.get(k))
                .copied();
            return Action::Stop(StopReason::ForeignThread { rva, tls_site });
        }
        Action::Pass
    }
}

#[cfg(windows)]
pub(crate) mod veh {
    //! The vectored handler, reached through its trampoline in the arena
    //! ([`crate::thunk::encode_handler_trampoline`]) with its [`Faults`].
    //! Under a debugger, a trap's `int3` arrives first as a breakpoint the
    //! debugger must pass on.

    use super::{Action, Faults, ACCESS_VIOLATION, BREAKPOINT};
    use anaconda_measure::Hatch;
    /// The one-byte `int3`.
    const INT3_BYTE: u8 = 0xcc;
    use crate::entry::{abandon_from_fault, in_enter, Redirect};
    use crate::run_end::Stop;
    use std::ffi::c_void;
    use std::io;
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, CONTEXT,
        EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
        PVECTORED_EXCEPTION_HANDLER,
    };

    const _: () = assert!(BREAKPOINT == EXCEPTION_BREAKPOINT);
    const _: () = assert!(ACCESS_VIOLATION == EXCEPTION_ACCESS_VIOLATION);
    /// The direction flag, which the Win64 ABI wants clear at a call.
    const DIRECTION_FLAG: u32 = 0x400;
    /// Ask to be called before handlers already registered.
    const FIRST: u32 = 1;

    /// Ends the process if a panic tries to unwind out of a handler.
    pub(crate) struct AbortOnUnwind;

    impl Drop for AbortOnUnwind {
        fn drop(&mut self) {
            std::process::abort();
        }
    }

    /// The handler, with the exception in rcx and its trampoline's
    /// [`Faults`] in rdx. No allocation and no lock, except the abort path
    /// a stop with no enter takes.
    pub(crate) extern "win64" fn fault_hit(
        pointers: *mut EXCEPTION_POINTERS,
        faults: *const Faults,
    ) -> i32 {
        let guard = AbortOnUnwind;
        // SAFETY: the system passes valid pointers, and the Loaded that
        // owns `faults` keeps them while the handler is registered (see the
        // shortcut on `Loaded` for calls still running at its removal).
        let answer = unsafe { handle(&mut *pointers, &*faults) };
        std::mem::forget(guard);
        answer
    }

    unsafe fn handle(pointers: &mut EXCEPTION_POINTERS, faults: &Faults) -> i32 {
        let (record, context) = (&*pointers.ExceptionRecord, &mut *pointers.ContextRecord);
        let at = record.ExceptionAddress as u64;
        match faults.classify(record.ExceptionCode, at, in_enter()) {
            Action::Pass => EXCEPTION_CONTINUE_SEARCH,
            Action::Resume(rip) => {
                context.Rip = rip;
                EXCEPTION_CONTINUE_EXECUTION
            }
            // Only a one-byte `int3` is stepped over: `int 3` and `int 0x29`
            // (a fast fail) go on to dispatch.
            Action::StepOver(at) if *(at as *const u8) == INT3_BYTE => {
                if let Some(hatches) = &faults.step_over {
                    hatches.add(Hatch::TitleBreakpointSkipped);
                }
                context.Rip = at + 1;
                EXCEPTION_CONTINUE_EXECUTION
            }
            Action::StepOver(_) => EXCEPTION_CONTINUE_SEARCH,
            Action::Stop(reason) => match abandon_from_fault(Stop::Stopped(reason)) {
                None => EXCEPTION_CONTINUE_SEARCH,
                Some(to) => {
                    apply(context, to);
                    EXCEPTION_CONTINUE_EXECUTION
                }
            },
        }
    }

    /// Sets `context` so the thread resumes in abandon, as `to` says.
    pub(crate) fn apply(context: &mut CONTEXT, to: Redirect) {
        context.Rip = to.rip;
        context.Rsp = to.rsp;
        context.Rcx = to.rcx;
        context.Rdx = to.rdx;
        context.EFlags &= !DIRECTION_FLAG;
    }

    /// The handler registered at a trampoline; removed on drop.
    pub(crate) struct Registration(*mut c_void);

    // SAFETY: the handle is only passed back to the system on drop.
    unsafe impl Send for Registration {}
    unsafe impl Sync for Registration {}

    impl Registration {
        /// Registers the handler trampoline at `trampoline`.
        ///
        /// # Safety
        ///
        /// `trampoline` must hold [`fault_hit`]'s trampoline, executable,
        /// with [`Faults`] that outlive the registration.
        pub(crate) unsafe fn register(trampoline: u64) -> io::Result<Registration> {
            let handler: PVECTORED_EXCEPTION_HANDLER = std::mem::transmute(trampoline);
            let handle = AddVectoredExceptionHandler(FIRST, handler);
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Registration(handle))
        }
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            // SAFETY: the handle came from AddVectoredExceptionHandler.
            unsafe { RemoveVectoredExceptionHandler(self.0) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_scan::plan::{Patch, TlsSlotRule, FORMAT, INT3};

    const IMAGE: u64 = 0x1_4000_0000;
    const ISLAND: u64 = 0x1_4001_0000;
    /// `clzero`, as a trap at 0x100 and an island patch at 0x200 (with a
    /// moved `nop`x2), and a TLS read at 0x80.
    const CLZERO: [u8; 3] = [0x0f, 0x01, 0xfc];
    const TRAP_RVA: u32 = 0x100;
    const ISLAND_RVA: u32 = 0x200;
    const TLS_RVA: u32 = 0x80;

    fn faults() -> Faults {
        faults_stepping(None)
    }

    fn faults_stepping(step_over: Option<Arc<HatchTally>>) -> Faults {
        let tls = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
        let routine = anaconda_scan::routine::routine_for(&CLZERO).unwrap();
        let plan = PatchPlan {
            format: FORMAT,
            exe_sha256: String::new(),
            tls_slot_rule: TlsSlotRule::TEB_INLINE,
            native_features: Vec::new(),
            patches: vec![
                Patch {
                    rva: TLS_RVA,
                    expect: tls.to_vec(),
                    replace: tls.to_vec(),
                    kind: PatchKind::TlsSlot {
                        disp_offset: 5,
                        disp_size: 4,
                    },
                    sweep_only: false,
                },
                Patch {
                    rva: TRAP_RVA,
                    expect: CLZERO.to_vec(),
                    replace: vec![INT3, 0x01, 0xfc],
                    kind: PatchKind::Trap,
                    sweep_only: false,
                },
                Patch {
                    rva: ISLAND_RVA,
                    expect: [&CLZERO[..], &[0x90, 0x90]].concat(),
                    replace: [&routine[..], &[0x90, 0x90]].concat(),
                    kind: PatchKind::Island { site_len: 3 },
                    sweep_only: false,
                },
            ],
            refusals: Vec::new(),
        };
        plan.validate().unwrap();
        Faults::new(&plan, IMAGE..IMAGE + 0x1000, ISLAND, step_over)
    }

    #[test]
    fn title_int3s_are_stepped_over_only_when_asked_and_inside_an_enter() {
        let f = faults_stepping(Some(Arc::new(HatchTally::new())));
        let own = IMAGE + 0x300;
        assert_eq!(f.classify(BREAKPOINT, own, true), Action::StepOver(own));
        assert_eq!(f.classify(BREAKPOINT, own, false), Action::Pass);
        // A trap still goes to its routine; an island site is not ours.
        let trap = IMAGE + u64::from(TRAP_RVA);
        assert_eq!(f.classify(BREAKPOINT, trap, true), Action::Resume(ISLAND));
        let island_site = IMAGE + u64::from(ISLAND_RVA);
        assert_eq!(f.classify(BREAKPOINT, island_site, true), Action::Pass);
        // Outside the image, or without the step-over: dispatch goes on.
        assert_eq!(f.classify(BREAKPOINT, IMAGE + 0x2000, true), Action::Pass);
        assert_eq!(faults().classify(BREAKPOINT, own, true), Action::Pass);
    }

    #[test]
    fn a_trap_int3_resumes_at_its_routine_and_nothing_else_does() {
        let f = faults();
        let at = IMAGE + u64::from(TRAP_RVA);
        assert_eq!(f.classify(BREAKPOINT, at, true), Action::Resume(ISLAND));
        assert_eq!(f.classify(BREAKPOINT, at, false), Action::Resume(ISLAND));
        // One byte on, an island site's own jump, or another code: not ours.
        assert_eq!(f.classify(BREAKPOINT, at + 1, true), Action::Pass);
        let island_site = IMAGE + u64::from(ISLAND_RVA);
        assert_eq!(f.classify(BREAKPOINT, island_site, true), Action::Pass);
        assert_eq!(f.classify(ACCESS_VIOLATION, at, true), Action::Pass);
    }

    #[test]
    fn a_fault_in_the_island_names_the_routine_it_is_in() {
        let f = faults();
        let second = f.routines[1].offset;
        let stop = |rva| Action::Stop(StopReason::IslandFault { rva });
        assert_eq!(f.classify(ACCESS_VIOLATION, ISLAND, true), stop(TRAP_RVA));
        let last_of_first = ISLAND + second - 1;
        assert_eq!(
            f.classify(ACCESS_VIOLATION, last_of_first, true),
            stop(TRAP_RVA)
        );
        let first_of_second = ISLAND + second;
        assert_eq!(
            f.classify(BREAKPOINT, first_of_second, false),
            stop(ISLAND_RVA)
        );
        // The padding after the last routine is not the island's code.
        assert_eq!(
            f.classify(ACCESS_VIOLATION, f.island.end, true),
            Action::Pass
        );
    }

    #[test]
    fn an_access_violation_off_any_enter_is_a_foreign_thread() {
        let f = faults();
        let stop = |rva, tls_site| Action::Stop(StopReason::ForeignThread { rva, tls_site });
        let at = |rva: u32| IMAGE + u64::from(rva);
        assert_eq!(
            f.classify(ACCESS_VIOLATION, at(0x90), false),
            stop(0x90, Some(TLS_RVA))
        );
        assert_eq!(
            f.classify(ACCESS_VIOLATION, at(TLS_RVA), false),
            stop(TLS_RVA, Some(TLS_RVA))
        );
        assert_eq!(
            f.classify(ACCESS_VIOLATION, at(0x10), false),
            stop(0x10, None)
        );
        // Inside an enter the title's handlers may expect it.
        assert_eq!(f.classify(ACCESS_VIOLATION, at(0x90), true), Action::Pass);
        assert_eq!(f.classify(BREAKPOINT, at(0x90), false), Action::Pass);
    }

    #[test]
    fn faults_outside_the_image_and_island_are_not_ours() {
        let f = faults();
        for at in [0, IMAGE - 1, IMAGE + 0x1000, ISLAND - 1, u64::MAX] {
            assert_eq!(f.classify(ACCESS_VIOLATION, at, false), Action::Pass);
            assert_eq!(f.classify(BREAKPOINT, at, false), Action::Pass);
        }
    }
}
