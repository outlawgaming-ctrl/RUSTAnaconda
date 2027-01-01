//! Host functions for the title's imports (§5 step 1, host functions).
//!
//! The first batch forwards console imports to the host's own DLLs where
//! the host function behaves the same as the console one: the title calls
//! the host's code directly through its import slot (and
//! `anaconda_host_call`'s frame). Every other import stays a loud stub.
//!
//! The batch was picked by static call sites per import in a title's
//! executable, leaving out every function whose console behaviour differs
//! from the host's or that needs its own step:
//! - files and paths (step 8), and `FILE` streams, which reach them;
//! - virtual memory (step 2: the console's flags and tiers);
//! - library loading and `GetProcAddress`, which must answer from this
//!   table, not the host's DLLs;
//! - threads and process control, which go through the host's own title
//!   threads;
//! - exception machinery (language handlers, throw, unhandled-exception
//!   filters, unwinding), whose boundary is [`anaconda_native::seh`];
//! - C runtime start-up and exit that reach the host process (`_crt_atexit`,
//!   `exit`, the command line), though `_initterm` and the on-exit table
//!   helpers, which only walk title data, are forwarded;
//! - code page and locale conversions, whose defaults may differ;
//! - thread priorities, whose console meaning differs.
//!
//! The title's window and message loop forward to the host's `user32.dll`
//! ([`USER`]).
//!
//! The second batch is the C++ standard library (`msvcp140.dll`), the
//! largest group left by call sites, but for the parts in [`MSVCP_NOT`].
//! Its data exports (vtables, facet ids) are served as data: their slots
//! hold the host object's address, told apart from functions by whether
//! the host address is executable.
//!
//! A forward is exact, so it counts no hatch. A function the host lacks
//! stays a stub.

use anaconda_loader::imports::ImportDll;
use anaconda_native::HostTable;

pub use device::{
    capture_frames, memory_line_every, objects_kept, resource_counts, write_target_counts,
    MemoryLineWriter, ResourceCounts,
};
pub use physical::{available_ram, page_views, pool_touch_line};
pub use shaders::{
    compute_entries_bytes, compute_entries_left, draw_text_counts, shed_compute_entries,
    ComputeEntriesLeft, Described,
};
pub use title_time::{title_times, TitleTimes};

mod audio;
mod bvh;
mod com;
mod device;
#[cfg(windows)]
mod files;
mod gameinput;
#[cfg(windows)]
mod modules;
mod network;
// Used by the Windows-only file functions; tested on every platform.
mod footprint;
#[cfg_attr(not(windows), allow(dead_code))]
mod paths;
mod physical;
mod registry;
mod root_signature;
// Used by the Windows-only module functions; tested on every platform.
#[cfg_attr(not(windows), allow(dead_code))]
mod runtime;
#[cfg_attr(not(windows), allow(dead_code))]
mod save;
mod shaders;
mod sound;
mod startup;
mod storage;
#[cfg(windows)]
mod threads;
mod title_time;
#[cfg_attr(not(windows), allow(dead_code))]
mod user;
mod video;
mod window;
#[cfg_attr(not(windows), allow(dead_code))]
mod xasync;
mod xmem;

/// The kernel functions forwarded to the host's `kernel32.dll`, from
/// `kernel32.dll`, `kernelbase.dll` or any `api-ms-win-core-*` API set.
/// The processor topology is the host's: the title's threads run on this
/// PC's processors, so its worker counts and affinity masks fit them. The
/// thread functions work on the handles the served `CreateThread` gives,
/// and the file functions, which only read, on the handles the served
/// `CreateFileW` and storage file open give (step 8). `VirtualFree` is not
/// forwarded: `xmem` serves it, telling the run's GPU memory first; nor is
/// `ReadFile`, which `files` serves for the same reason (step 67.5b).
const KERNEL: &[&str] = &[
    "AcquireSRWLockExclusive",
    "AcquireSRWLockShared",
    "CloseHandle",
    "CreateEventA",
    "CreateEventExW",
    "CreateEventW",
    "CreateMutexA",
    "CreateMutexW",
    "CreateSemaphoreExW",
    "CreateSemaphoreW",
    "DeleteCriticalSection",
    "EnterCriticalSection",
    "FileTimeToSystemTime",
    "GetCurrentProcess",
    "GetCurrentProcessId",
    "GetCurrentThread",
    "GetCurrentThreadId",
    "GetExitCodeThread",
    "GetFileInformationByHandle",
    "GetFileSizeEx",
    "GetFileTime",
    "GetFileType",
    "GetLastError",
    "GetLocalTime",
    "GetLogicalProcessorInformation",
    "GetLogicalProcessorInformationEx",
    "GetStartupInfoW",
    "GetSystemTime",
    "GetSystemTimeAsFileTime",
    "GetSystemTimePreciseAsFileTime",
    "GetThreadGroupAffinity",
    "GetThreadId",
    "GetThreadPriority",
    "GetTickCount",
    "GetTickCount64",
    "GetUserDefaultGeoName",
    "GetUserDefaultLocaleName",
    "InitializeConditionVariable",
    "InitializeCriticalSection",
    "InitializeCriticalSectionAndSpinCount",
    "InitializeCriticalSectionEx",
    "InitializeSListHead",
    "InitializeSRWLock",
    "InterlockedFlushSList",
    "InterlockedPopEntrySList",
    "InterlockedPushEntrySList",
    "IsDebuggerPresent",
    "IsProcessorFeaturePresent",
    "LeaveCriticalSection",
    "LocaleNameToLCID",
    "OpenThread",
    "OutputDebugStringA",
    "OutputDebugStringW",
    "QueryDepthSList",
    "QueryPerformanceCounter",
    "QueryPerformanceFrequency",
    "ReleaseMutex",
    "ReleaseSRWLockExclusive",
    "ReleaseSRWLockShared",
    "ReleaseSemaphore",
    "ResetEvent",
    "ResumeThread",
    "SetEvent",
    "SetFilePointerEx",
    "SetLastError",
    "SetProcessPriorityBoost",
    "SetThreadAffinityMask",
    "SetThreadGroupAffinity",
    "SetThreadPriority",
    "Sleep",
    "SleepConditionVariableCS",
    "SleepConditionVariableSRW",
    "SleepEx",
    "SuspendThread",
    "SwitchToThread",
    "SystemTimeToFileTime",
    "TryAcquireSRWLockExclusive",
    "TryAcquireSRWLockShared",
    "TryEnterCriticalSection",
    "WaitForMultipleObjects",
    "WaitForMultipleObjectsEx",
    "WaitForSingleObject",
    "WaitForSingleObjectEx",
    "WakeAllConditionVariable",
    "WakeConditionVariable",
];

/// C runtime functions forwarded from API sets whose other functions are
/// not all forwarded.
///
/// The start-up helpers here work only on what the title passes them: its
/// initialiser lists and its own on-exit table. Those that touch the host
/// process (`_crt_atexit`, `exit`, the command line) stay stubs.
const CRT_RUNTIME: &[&str] = &[
    "_errno",
    "_execute_onexit_table",
    "_get_errno",
    "_initialize_narrow_environment",
    "_initialize_onexit_table",
    "_initialize_wide_environment",
    "_initterm",
    "_initterm_e",
    "_invalid_parameter_noinfo",
    "_invalid_parameter_noinfo_noreturn",
    "_register_onexit_function",
    "_seh_filter_exe",
    "_set_app_type",
    "_set_errno",
];
/// String formatting and scanning only: no `FILE` stream.
const CRT_STDIO: &[&str] = &[
    "__p__commode",
    "__p__fmode",
    "__stdio_common_vsnprintf_s",
    "__stdio_common_vsnwprintf_s",
    "__stdio_common_vsprintf",
    "__stdio_common_vsprintf_p",
    "__stdio_common_vsprintf_s",
    "__stdio_common_vsscanf",
    "__stdio_common_vswprintf",
    "__stdio_common_vswprintf_p",
    "__stdio_common_vswprintf_s",
    "__stdio_common_vswscanf",
    "_set_fmode",
];
/// The thread's own locale switch only: the conversions stay stubs.
const CRT_LOCALE: &[&str] = &["_configthreadlocale", "localeconv"];
const CRT_TIME: &[&str] = &[
    "_difftime64",
    "_ftime64",
    "_gmtime64",
    "_gmtime64_s",
    "_localtime64",
    "_localtime64_s",
    "_mkgmtime64",
    "_mktime64",
    "_time64",
];
/// The window and message functions the title imports, forwarded to the
/// host's `user32.dll` (§5 step 11): the title's window is a host window and
/// its message loop pumps it. The window procedure is title code the host's
/// `DispatchMessageA` and `CreateWindowExA` call.
// shortcut: the window procedure runs under host frames, so an exception
// in it ends the process (as `qsort`'s comparison); revisit if a title
// throws through one, or when the host's own window (step 3) takes over.
const USER: &[&str] = &[
    "CreateWindowExA",
    "DefWindowProcA",
    "DispatchMessageA",
    "PeekMessageA",
    "RegisterClassExA",
    "ShowWindow",
    "TranslateMessage",
];
/// `vcruntime140.dll`'s memory and string functions, and the C language
/// handler that runs the title's `__try`/`__except` scopes (bound
/// directly, see [`DIRECT`]); its C++ exception machinery stays a stub.
/// The console graphics runtime's functions the PC's `d3d12.dll` serves
/// with the same signature (run 35).
// shortcut: the console's root signature description is taken as the PC's,
// but for the directly-indexed flags the host refuses, which
// `root_signature` clears over this forward (run 52c).
const D3D12: &[&str] = &["D3D12SerializeVersionedRootSignature"];
const VCRUNTIME: &[&str] = &[
    "__C_specific_handler",
    "memchr",
    "memcmp",
    "memcpy",
    "memmove",
    "memset",
    "strchr",
    "strrchr",
    "strstr",
    "wcschr",
    "wcsrchr",
    "wcsstr",
];

/// Forwards bound straight to the host export, with no host-call
/// trampoline, as the Windows loader binds them: the system calls these
/// during exception dispatch, and they run the title's filters and unwind
/// through its frames, which a trampoline frame must not sit between.
#[cfg(windows)]
const DIRECT: &[&str] = &["__C_specific_handler"];

/// The C++ standard library's exports that stay stubs, by name prefix:
/// the `_X*` and `_Throw*` helpers throw (exception machinery),
/// `uncaught_exception` reads it, `_Fiopen` opens files (step 8) and
/// `_Thrd_` starts threads the host would not know. Everything else (the
/// streams, locales, `_Lockit`, `_Mtx_*`) is the same library the console
/// links, and its classes keep one layout across runtime versions.
const MSVCP_NOT: &[&str] = &[
    "?_X",
    "?_Throw",
    "?uncaught_exception",
    "?_Fiopen",
    "_Thrd_",
];

/// Which functions of the DLLs a rule matches.
enum Functions {
    /// Every function: the whole API set behaves the same on the host.
    All,
    /// Only these.
    Only(&'static [&'static str]),
    /// Every function but those beginning with one of these.
    AllBut(&'static [&'static str]),
}

/// Imports from DLLs named `dlls` (a name ending in `-` matches every DLL
/// it begins, across API set versions) forwarded to the host's `host`.
struct Rule {
    dlls: &'static [&'static str],
    functions: Functions,
    host: &'static str,
}

const UCRT: &str = "ucrtbase.dll";

const RULES: &[Rule] = &[
    Rule {
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-"],
        functions: Functions::Only(KERNEL),
        host: "kernel32.dll",
    },
    // shortcut: `qsort` and `bsearch` call the title's comparison from
    // host code, so an exception in it ends the process (the host call's
    // frame); revisit if a title throws through one.
    Rule {
        dlls: &[
            "api-ms-win-crt-math-",
            "api-ms-win-crt-string-",
            "api-ms-win-crt-convert-",
            "api-ms-win-crt-utility-",
            "api-ms-win-crt-heap-",
        ],
        functions: Functions::All,
        host: UCRT,
    },
    Rule {
        dlls: &["api-ms-win-crt-runtime-"],
        functions: Functions::Only(CRT_RUNTIME),
        host: UCRT,
    },
    Rule {
        dlls: &["api-ms-win-crt-stdio-"],
        functions: Functions::Only(CRT_STDIO),
        host: UCRT,
    },
    Rule {
        dlls: &["api-ms-win-crt-locale-"],
        functions: Functions::Only(CRT_LOCALE),
        host: UCRT,
    },
    Rule {
        dlls: &["api-ms-win-crt-time-"],
        functions: Functions::Only(CRT_TIME),
        host: UCRT,
    },
    Rule {
        dlls: &["user32.dll", "ext-ms-win-rtcore-ntuser-"],
        functions: Functions::Only(USER),
        host: "user32.dll",
    },
    Rule {
        dlls: &["msvcp140.dll"],
        functions: Functions::AllBut(MSVCP_NOT),
        host: "msvcp140.dll",
    },
    Rule {
        dlls: &["d3d12_xs.dll", "d3d12_x.dll"],
        functions: Functions::Only(D3D12),
        host: "d3d12.dll",
    },
    Rule {
        dlls: &["vcruntime140.dll"],
        functions: Functions::Only(VCRUNTIME),
        host: "vcruntime140.dll",
    },
];

/// Where an import is forwarded: the host DLL and the function's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forward<'a> {
    pub host: &'static str,
    pub function: &'a str,
}

/// The forward of the import `name` (`dll!function`, as
/// `imports::stub_name` gives it), if it is in the batch. Imports by
/// ordinal are never forwarded.
pub fn forward(name: &str) -> Option<Forward<'_>> {
    let (dll, function) = name.split_once('!')?;
    if function.starts_with('#') {
        return None;
    }
    rule(dll)
        .filter(|r| match r.functions {
            Functions::All => true,
            Functions::Only(list) => list.binary_search(&function).is_ok(),
            Functions::AllBut(prefixes) => !prefixes.iter().any(|p| function.starts_with(p)),
        })
        .map(|r| Forward {
            host: r.host,
            function,
        })
}

/// The rule for imports from `dll` (any case), if any.
fn rule(dll: &str) -> Option<&'static Rule> {
    let dll = dll.to_ascii_lowercase();
    RULES.iter().find(|r| {
        r.dlls.iter().any(|d| {
            if d.ends_with('-') {
                dll.starts_with(d)
            } else {
                dll == *d
            }
        })
    })
}

/// The host DLL that serves imports from `dll` (any case), if any.
fn host_dll(dll: &str) -> Option<&'static str> {
    rule(dll).map(|r| r.host)
}

/// The host table for an executable with imports `dlls`: each forwarded
/// import the host's DLL exports is served by it. Off Windows the table is
/// empty: titles run only there.
pub fn table<'a>(dlls: impl IntoIterator<Item = &'a ImportDll>) -> HostTable {
    let dlls: Vec<&ImportDll> = dlls.into_iter().collect();
    #[cfg(windows)]
    let mut table = os::table(dlls.iter().copied());
    #[cfg(not(windows))]
    let mut table = HostTable::new();
    startup::serve(&mut table, dlls.iter().copied());
    gameinput::serve(&mut table, dlls.iter().copied());
    storage::serve(&mut table, dlls.iter().copied());
    device::serve(&mut table, dlls.iter().copied());
    registry::serve(&mut table, dlls.iter().copied());
    network::serve(&mut table, dlls.iter().copied());
    com::serve(&mut table, dlls.iter().copied());
    audio::serve(&mut table, dlls.iter().copied());
    video::serve(&mut table, dlls.iter().copied());
    xmem::serve(&mut table, dlls.iter().copied());
    root_signature::serve(&mut table, dlls.iter().copied());
    window::serve(&mut table, dlls.iter().copied());
    bvh::serve(&mut table, dlls.iter().copied());
    #[cfg(windows)]
    threads::serve(&mut table, dlls.iter().copied());
    #[cfg(windows)]
    files::serve(&mut table, dlls.iter().copied());
    #[cfg(windows)]
    modules::serve(&mut table, dlls);
    table
}

#[cfg(windows)]
mod os {
    use super::{forward, Forward, DIRECT};
    use anaconda_loader::imports::{slots, ImportDll};
    use anaconda_native::HostTable;
    use std::collections::HashMap;
    use std::ffi::CString;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
    };

    /// The host DLLs loaded so far, by name. They stay loaded for the life
    /// of the process.
    #[derive(Default)]
    struct Resolver {
        modules: HashMap<&'static str, HMODULE>,
    }

    pub(super) fn table<'a>(dlls: impl IntoIterator<Item = &'a ImportDll>) -> HostTable {
        let mut table = HostTable::new();
        let mut resolver = Resolver::default();
        for slot in slots(dlls) {
            let Some(f) = forward(&slot.name) else {
                continue;
            };
            let Some(address) = resolver.resolve(f) else {
                continue;
            };
            // SAFETY: the host export is the console one with the same
            // signature or layout (the batch is chosen so) and is never
            // unloaded; no function in the batch takes more than four
            // register and twelve stack arguments.
            unsafe {
                if executable(address) && !DIRECT.contains(&f.function) {
                    table.insert(&slot.name, address)
                } else {
                    table.insert_data(&slot.name, address)
                }
            }
        }
        table
    }

    /// Whether `address` is in executable memory: a function export, not
    /// data.
    pub(super) fn executable(address: *const ()) -> bool {
        // SAFETY: zeroes are a valid MEMORY_BASIC_INFORMATION.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of_val(&info);
        // SAFETY: a query only, into a buffer of `size` bytes.
        let got = unsafe { VirtualQuery(address.cast(), &mut info, size) };
        got != 0
            && info.Protect
                & (PAGE_EXECUTE
                    | PAGE_EXECUTE_READ
                    | PAGE_EXECUTE_READWRITE
                    | PAGE_EXECUTE_WRITECOPY)
                != 0
    }

    impl Resolver {
        fn resolve(&mut self, f: Forward) -> Option<*const ()> {
            let module = *self.modules.entry(f.host).or_insert_with(|| {
                let wide: Vec<u16> = f.host.encode_utf16().chain([0]).collect();
                // SAFETY: a NUL-terminated name of a system DLL.
                unsafe { LoadLibraryW(wide.as_ptr()) }
            });
            if module.is_null() {
                return None;
            }
            let name = CString::new(f.function).ok()?;
            // SAFETY: a loaded module and a NUL-terminated name.
            let address = unsafe { GetProcAddress(module, name.as_ptr().cast()) }?;
            Some(address as *const ())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_loader::imports::{Import, Symbol};

    #[test]
    fn the_lists_are_sorted_for_lookup() {
        for list in [
            KERNEL,
            CRT_RUNTIME,
            CRT_STDIO,
            CRT_LOCALE,
            CRT_TIME,
            USER,
            D3D12,
            VCRUNTIME,
        ] {
            assert!(list.windows(2).all(|w| w[0] < w[1]), "{list:?}");
        }
    }

    #[test]
    fn kernel_functions_forward_from_any_api_set_version_or_kernel_dll() {
        for dll in [
            "api-ms-win-core-profile-l1-1-0.dll",
            "API-MS-WIN-CORE-PROFILE-L1-2-9.DLL",
            "kernel32.dll",
            "KernelBase.dll",
        ] {
            assert_eq!(
                forward(&format!("{dll}!QueryPerformanceCounter")),
                Some(Forward {
                    host: "kernel32.dll",
                    function: "QueryPerformanceCounter"
                }),
                "{dll}"
            );
        }
    }

    #[test]
    fn functions_whose_console_behaviour_differs_stay_stubs() {
        for name in [
            "api-ms-win-core-file-l1-1-0.dll!CreateFileW",
            "api-ms-win-core-memory-l1-1-0.dll!VirtualAlloc",
            "api-ms-win-core-libraryloader-l1-2-0.dll!GetProcAddress",
            "api-ms-win-core-processthreads-l1-1-0.dll!CreateThread",
            "api-ms-win-core-string-l1-1-0.dll!WideCharToMultiByte",
            "api-ms-win-crt-runtime-l1-1-0.dll!exit",
            "api-ms-win-crt-runtime-l1-1-0.dll!_crt_atexit",
            "api-ms-win-crt-stdio-l1-1-0.dll!fopen",
            "api-ms-win-crt-stdio-l1-1-0.dll!__stdio_common_vfprintf",
            "vcruntime140.dll!__CxxFrameHandler3",
            "vcruntime140.dll!_CxxThrowException",
            "msvcp140.dll!?_Xlength_error@std@@YAXPEBD@Z",
            "msvcp140.dll!?_Throw_C_error@std@@YAXH@Z",
            "msvcp140.dll!?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z",
            "msvcp140.dll!?uncaught_exception@std@@YA_NXZ",
        ] {
            assert_eq!(forward(name), None, "{name}");
        }
    }

    #[test]
    fn whole_crt_api_sets_forward_to_the_universal_crt() {
        for name in [
            "api-ms-win-crt-math-l1-1-0.dll!atan2f",
            "api-ms-win-crt-string-l1-1-0.dll!_stricmp",
            "api-ms-win-crt-utility-l1-1-0.dll!qsort",
            "api-ms-win-crt-heap-l1-1-0.dll!malloc",
            "api-ms-win-crt-runtime-l1-1-0.dll!_errno",
            "api-ms-win-crt-runtime-l1-1-0.dll!_initterm",
            "api-ms-win-crt-stdio-l1-1-0.dll!__stdio_common_vsprintf",
            "api-ms-win-crt-time-l1-1-0.dll!_time64",
            "api-ms-win-crt-locale-l1-1-0.dll!localeconv",
        ] {
            assert_eq!(forward(name).map(|f| f.host), Some(UCRT), "{name}");
        }
        assert_eq!(
            forward("vcruntime140.dll!memcpy").map(|f| f.host),
            Some("vcruntime140.dll")
        );
    }

    #[test]
    fn the_cpp_library_forwards_but_for_throwing_files_and_threads() {
        for name in [
            "msvcp140.dll!??1?$basic_ios@DU?$char_traits@D@std@@@std@@UEAA@XZ",
            "msvcp140.dll!??_7ios_base@std@@6B@",
            "MSVCP140.dll!_Mtx_lock",
        ] {
            assert_eq!(
                forward(name).map(|f| f.host),
                Some("msvcp140.dll"),
                "{name}"
            );
        }
        assert_eq!(forward("msvcp140.dll!_Thrd_create"), None);
    }

    #[test]
    fn the_title_s_window_functions_forward_to_user32() {
        for name in [
            "ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll!RegisterClassExA",
            "ext-ms-win-rtcore-ntuser-message-l1-1-0.dll!TranslateMessage",
            "user32.dll!PeekMessageA",
        ] {
            assert_eq!(forward(name).map(|f| f.host), Some("user32.dll"), "{name}");
        }
        assert_eq!(forward("user32.dll!MessageBoxA"), None);
    }

    #[test]
    fn ordinals_and_case_changed_names_are_not_forwarded() {
        assert_eq!(forward("kernel32.dll!#1"), None);
        assert_eq!(forward("api-ms-win-crt-math-l1-1-0.dll!#3"), None);
        assert_eq!(forward("kernel32.dll!sleep"), None);
        assert_eq!(forward("no-dll-part"), None);
    }

    fn imports(names: &[(&str, &str)]) -> Vec<ImportDll> {
        names
            .iter()
            .enumerate()
            .map(|(i, (dll, f))| ImportDll {
                dll: dll.to_string(),
                functions: vec![Import {
                    symbol: Symbol::Name(f.to_string()),
                    slot_rva: 0x1000 + 8 * i as u32,
                }],
            })
            .collect()
    }

    #[test]
    fn the_command_line_is_served_on_every_platform() {
        let t = table(&imports(&[(
            "api-ms-win-crt-runtime-l1-1-0.dll",
            "__p___argc",
        )]));
        assert!(t
            .function("api-ms-win-crt-runtime-l1-1-0.dll!__p___argc")
            .is_some());
    }

    #[test]
    fn the_table_serves_only_forwarded_imports() {
        let t = table(&imports(&[
            ("api-ms-win-core-file-l1-1-0.dll", "WriteFile"),
            ("xmem.dll", "XMemIsToolsMemAvailable"),
        ]));
        assert_eq!(
            t.function("api-ms-win-core-file-l1-1-0.dll!WriteFile"),
            None
        );
        assert_eq!(t.function("xmem.dll!XMemIsToolsMemAvailable"), None);
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_each_forward_is_the_host_function() {
        let t = table(&imports(&[
            (
                "api-ms-win-core-profile-l1-1-0.dll",
                "QueryPerformanceFrequency",
            ),
            ("api-ms-win-crt-string-l1-1-0.dll", "strlen"),
            ("vcruntime140.dll", "memcmp"),
        ]));
        let qpf = t
            .function("api-ms-win-core-profile-l1-1-0.dll!QueryPerformanceFrequency")
            .expect("kernel32 exports QueryPerformanceFrequency");
        let mut hz = 0i64;
        // SAFETY: QueryPerformanceFrequency's Win64 signature.
        let f: extern "win64" fn(*mut i64) -> i32 =
            unsafe { std::mem::transmute(qpf.address() as *const ()) };
        assert_ne!(f(&mut hz), 0);
        assert!(hz > 0, "{hz}");
        let strlen = t
            .function("api-ms-win-crt-string-l1-1-0.dll!strlen")
            .expect("ucrtbase exports strlen");
        // SAFETY: strlen's Win64 signature.
        let f: extern "win64" fn(*const std::ffi::c_char) -> usize =
            unsafe { std::mem::transmute(strlen.address() as *const ()) };
        assert_eq!(f(c"four".as_ptr()), 4);
        assert!(t.function("vcruntime140.dll!memcmp").is_some());
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_data_exports_are_served_as_data() {
        const VTABLE: &str = "msvcp140.dll!??_7ios_base@std@@6B@";
        const DTOR: &str = "msvcp140.dll!??1ios_base@std@@UEAA@XZ";
        let t = table(&imports(&[
            ("msvcp140.dll", &VTABLE[13..]),
            ("msvcp140.dll", &DTOR[13..]),
        ]));
        let vtable = t.data(VTABLE).expect("msvcp140 exports ios_base's vtable");
        assert_eq!(t.function(VTABLE), None);
        let dtor = t
            .function(DTOR)
            .expect("msvcp140 exports ios_base's destructor");
        assert_eq!(t.data(DTOR), None);
        // SAFETY: a vtable's first entry is a code pointer (the deleting
        // destructor), readable for as long as msvcp140 is loaded.
        let first = unsafe { *(vtable as *const *const ()) };
        assert!(os::executable(first));
        assert_ne!(dtor.address(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_the_language_handler_is_bound_directly() {
        const HANDLER: &str = "vcruntime140.dll!__C_specific_handler";
        let t = table(&imports(&[("vcruntime140.dll", &HANDLER[17..])]));
        let address = t.data(HANDLER).expect("vcruntime140 exports it");
        assert_eq!(t.function(HANDLER), None, "no host-call trampoline");
        assert!(os::executable(address as *const ()));
    }
}
