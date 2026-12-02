//! Title exceptions (§5 step 1, exceptions): the title's own handlers run,
//! and an exception none of them takes stops the run at the enter it would
//! have crossed.
//!
//! The host maps the image itself, so on Windows the system does not know
//! its exception table. `os::Registration` hands the mapped `.pdata` to
//! `RtlAddFunctionTable`, so the dispatcher and unwinder walk title frames
//! and call the title's language handlers, as they would for an image the
//! system loaded.
//!
//! **No dispatch and no unwind crosses into host frames.** Language
//! handlers named by the unwind info of the assembly in [`crate::entry`]
//! keep that true:
//! - `anaconda_title_enter`'s handler takes a continuable exception that
//!   reached it (`escape` decides) and redirects the thread to abandon,
//!   so the run stops with
//!   [`crate::run_end::StopReason::TitleException`]. An unwind about
//!   to cross it, or a non-continuable exception, ends the process.
//! - `anaconda_stub_entry`'s and `anaconda_host_call`'s handler ends the
//!   process: an exception in host code the title called (a stub, or a
//!   host function from [`crate::HostTable::insert`]) must not reach a
//!   title `__except`, which would skip Rust frames.
//!
//! Linux has no SEH dispatcher: nothing is registered there, and only the
//! pure parts below are tested on it.

use crate::load::Error;
use anaconda_loader::pe::dir;
use anaconda_loader::{Executable, LoadError};

/// `EXCEPTION_NONCONTINUABLE` (winnt.h).
#[cfg_attr(not(windows), allow(dead_code))] // used by the Windows handler
pub(crate) const NONCONTINUABLE: u32 = 0x1;
/// The unwind flags of winnt.h: `EXCEPTION_UNWINDING` (2),
/// `EXCEPTION_EXIT_UNWIND` (4), `EXCEPTION_TARGET_UNWIND` (0x20) and
/// `EXCEPTION_COLLIDED_UNWIND` (0x40).
#[cfg_attr(not(windows), allow(dead_code))] // used by the Windows handler
pub(crate) const UNWIND_FLAGS: u32 = 0x66;
/// What `RtlAddFunctionTable` takes: DWORD-aligned entries.
const TABLE_ALIGN: u32 = 4;

/// Where the image's exception table is, and how many functions it lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FunctionTable {
    /// RVA of the first entry.
    pub rva: u32,
    /// Entries.
    pub count: u32,
}

/// The table to register, or `None` when the image lists no functions.
/// The loader has checked the entries; the system also wants them aligned.
pub(crate) fn function_table(exe: &Executable) -> Result<Option<FunctionTable>, Error> {
    let Some(d) = exe
        .directory(dir::EXCEPTION)
        .filter(|_| !exe.functions.is_empty())
    else {
        return Ok(None);
    };
    if d.rva % TABLE_ALIGN != 0 {
        return Err(Error::Image(LoadError::Malformed {
            what: "exception table",
            detail: format!("at {:#x}, not {TABLE_ALIGN}-byte aligned", d.rva),
        }));
    }
    Ok(Some(FunctionTable {
        rva: d.rva,
        // pdata caps the count at MAX_FUNCTIONS, far under u32::MAX.
        count: exe.functions.len() as u32,
    }))
}

/// Whether an exception with `flags` that reached the enter whose frame is
/// at `establisher` may stop the run there. `innermost` is this thread's
/// innermost enter frame, if any. An `Err` names why the process must end.
#[cfg_attr(not(windows), allow(dead_code))] // used by the Windows handler
pub(crate) fn escape(
    flags: u32,
    establisher: u64,
    innermost: Option<u64>,
) -> Result<(), &'static str> {
    if flags & UNWIND_FLAGS != 0 {
        return Err("an unwind would cross the title enter into host frames");
    }
    if innermost != Some(establisher) {
        return Err("it reached an enter that is not this thread's innermost");
    }
    if flags & NONCONTINUABLE != 0 {
        // shortcut: a non-continuable exception cannot be redirected, so it
        // ends the process; nothing raises one while RaiseException and
        // _CxxThrowException are stubs. When a host raise lands, unwind to
        // enter's resume point with RtlUnwindEx instead, which also runs
        // the title's __finally blocks.
        return Err("a non-continuable exception reached the title enter");
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) mod os {
    //! The registration and the two boundary handlers.

    use super::{escape, FunctionTable};
    use crate::entry::{abandon_from_fault, innermost_rsp};
    use crate::fault::veh::{apply, AbortOnUnwind};
    use crate::run_end::{Stop, StopReason};
    use std::ffi::c_void;
    use std::io;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        RtlAddFunctionTable, RtlDeleteFunctionTable, CONTEXT, EXCEPTION_RECORD,
        IMAGE_RUNTIME_FUNCTION_ENTRY,
    };
    use windows_sys::Win32::System::Kernel::{ExceptionContinueExecution, EXCEPTION_DISPOSITION};

    /// The image's exception table, known to the system until dropped.
    pub(crate) struct Registration(*const IMAGE_RUNTIME_FUNCTION_ENTRY);

    // SAFETY: the pointer is only passed back to the system on drop.
    unsafe impl Send for Registration {}
    unsafe impl Sync for Registration {}

    impl Registration {
        /// Registers the table at `base + t.rva`.
        ///
        /// # Safety
        ///
        /// The image at `base` must hold the table, mapped and readable,
        /// for as long as the registration lives.
        pub(crate) unsafe fn register(base: u64, t: FunctionTable) -> io::Result<Registration> {
            let table = (base + u64::from(t.rva)) as *const IMAGE_RUNTIME_FUNCTION_ENTRY;
            if RtlAddFunctionTable(table, t.count, base) == 0 {
                return Err(io::Error::other("RtlAddFunctionTable refused the table"));
            }
            Ok(Registration(table))
        }
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            // SAFETY: the table was registered by `register`.
            unsafe { RtlDeleteFunctionTable(self.0) };
        }
    }

    /// Prints why and ends the process.
    fn end(record: &EXCEPTION_RECORD, why: &str) -> ! {
        eprintln!(
            "[native] title exception {:#x} at {:#x}: {why}; aborting",
            record.ExceptionCode as u32, record.ExceptionAddress as u64
        );
        std::process::abort();
    }

    /// `anaconda_title_enter`'s language handler: an exception no title
    /// handler took stops the run.
    ///
    /// shortcut: the redirect skips the title's `__finally` blocks and
    /// destructors between the fault and the enter, safe while a stop ends
    /// the image's use (as every abandon does). After a title stack
    /// overflow the guard page is not re-armed. Revisit when a run goes on
    /// after a stop.
    #[no_mangle]
    unsafe extern "system" fn anaconda_enter_exception(
        record: *mut EXCEPTION_RECORD,
        establisher: *mut c_void,
        context: *mut CONTEXT,
        _dispatcher: *mut c_void,
    ) -> EXCEPTION_DISPOSITION {
        let guard = AbortOnUnwind;
        let (record, context) = (&*record, &mut *context);
        if let Err(why) = escape(record.ExceptionFlags, establisher as u64, innermost_rsp()) {
            end(record, why);
        }
        let reason = StopReason::TitleException {
            code: record.ExceptionCode as u32,
            at: record.ExceptionAddress as u64,
        };
        let Some(to) = abandon_from_fault(Stop::Stopped(reason)) else {
            end(record, "it was raised while the run was already stopping");
        };
        apply(context, to);
        std::mem::forget(guard);
        ExceptionContinueExecution
    }

    /// `anaconda_stub_entry`'s and `anaconda_host_call`'s language
    /// handler: host code the title called, or title code it called back,
    /// raised, and nothing past here may take it.
    #[no_mangle]
    unsafe extern "system" fn anaconda_host_exception(
        record: *mut EXCEPTION_RECORD,
        _establisher: *mut c_void,
        _context: *mut CONTEXT,
        _dispatcher: *mut c_void,
    ) -> EXCEPTION_DISPOSITION {
        let _guard = AbortOnUnwind;
        end(&*record, "raised under a host function the title called (in it, or in title code it called back, such as an `_initterm` initialiser)");
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;

        /// The UNWIND_INFO of the host function at `f`: its flags and its
        /// language handler's address.
        fn handler_of(f: u64) -> (u8, u64) {
            let mut base = 0u64;
            // SAFETY: a lookup in this process's own tables.
            let entry = unsafe { RtlLookupFunctionEntry(f, &mut base, std::ptr::null_mut()) };
            assert!(!entry.is_null(), "{f:#x} has no unwind info");
            // SAFETY: the system returned a live entry of a loaded image.
            unsafe {
                let info = (base + u64::from((*entry).Anonymous.UnwindInfoAddress)) as *const u8;
                let codes = u64::from(*info.add(2));
                let handler = info.add(4 + ((codes + 1) & !1) as usize * 2) as *const u32;
                (*info >> 3, base + u64::from(*handler))
            }
        }

        #[test]
        fn enter_and_stub_entry_name_their_handlers() {
            /// `UNW_FLAG_EHANDLER` and `UNW_FLAG_UHANDLER`.
            const EXCEPT: u8 = 1;
            const UNWIND: u8 = 2;
            assert_eq!(
                handler_of(crate::entry::enter_address()),
                (
                    EXCEPT | UNWIND,
                    anaconda_enter_exception as *const () as u64
                )
            );
            assert_eq!(
                handler_of(crate::entry::host_call_address()),
                (EXCEPT, anaconda_host_exception as *const () as u64)
            );
            assert_eq!(
                handler_of(crate::entry::stub_entry_address()),
                (EXCEPT, anaconda_host_exception as *const () as u64)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_loader::testpe::{self, TestPe};

    #[test]
    fn the_table_is_the_exception_directory_when_it_lists_functions() {
        let table = |f: &[u8]| function_table(&Executable::parse(f).unwrap()).unwrap();
        assert_eq!(
            table(&TestPe::new().with_pdata().build()),
            Some(FunctionTable {
                rva: testpe::rdata_rva(testpe::PDATA),
                count: 3
            })
        );
        assert_eq!(table(&TestPe::new().build()), None);
    }

    #[test]
    fn an_unaligned_table_is_refused() {
        // Moved by 2 bytes into zeros it would read as no entries, so the
        // entries are moved with it.
        let mut file = TestPe::new().with_pdata().build();
        let at = testpe::rdata_file(testpe::PDATA);
        let len = 3 * anaconda_loader::pdata::ENTRY_SIZE as usize;
        file.copy_within(at..at + len, at + 2);
        testpe::set_directory(
            &mut file,
            dir::EXCEPTION,
            testpe::rdata_rva(testpe::PDATA) + 2,
            len as u32,
        );
        let e = function_table(&Executable::parse(&file).unwrap()).unwrap_err();
        assert!(e.to_string().contains("not 4-byte aligned"), "{e}");
    }

    #[test]
    fn only_a_continuable_exception_at_the_innermost_enter_stops_the_run() {
        const FRAME: u64 = 0x7000;
        assert_eq!(escape(0, FRAME, Some(FRAME)), Ok(()));
        let why = |flags, innermost| escape(flags, FRAME, innermost).unwrap_err();
        assert!(why(0, Some(FRAME + 8)).contains("not this thread's innermost"));
        assert!(why(0, None).contains("not this thread's innermost"));
        assert!(why(NONCONTINUABLE, Some(FRAME)).contains("non-continuable"));
        // An unwind is refused first, whatever else holds.
        for flag in [2, 4, 0x20, 0x40] {
            assert!(why(flag, Some(FRAME)).contains("would cross"));
            assert!(why(flag | NONCONTINUABLE, None).contains("would cross"));
        }
    }
}
