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
//! - C runtime start-up and exit, which would register title callbacks in
//!   the host's runtime;
//! - code page and locale conversions, whose defaults may differ;
//! - thread priorities, whose console meaning differs;
//! - the C++ standard library (`msvcp140.dll`), whose classes tie the
//!   title to one runtime's layout.
//!
//! A forward is exact, so it counts no hatch. A function the host lacks
//! stays a stub.

use anaconda_loader::imports::ImportDll;
use anaconda_native::HostTable;

/// The kernel functions forwarded to the host's `kernel32.dll`, from
/// `kernel32.dll`, `kernelbase.dll` or any `api-ms-win-core-*` API set.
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
    "GetLastError",
    "GetLocalTime",
    "GetSystemTime",
    "GetSystemTimeAsFileTime",
    "GetSystemTimePreciseAsFileTime",
    "GetTickCount",
    "GetTickCount64",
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
    "SetEvent",
    "SetLastError",
    "Sleep",
    "SleepConditionVariableCS",
    "SleepConditionVariableSRW",
    "SleepEx",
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
const CRT_RUNTIME: &[&str] = &[
    "_errno",
    "_get_errno",
    "_invalid_parameter_noinfo",
    "_invalid_parameter_noinfo_noreturn",
    "_set_errno",
];
/// String formatting and scanning only: no `FILE` stream.
const CRT_STDIO: &[&str] = &[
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
];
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
/// `vcruntime140.dll`'s memory and string functions; its exception
/// machinery stays a stub.
const VCRUNTIME: &[&str] = &[
    "memchr", "memcmp", "memcpy", "memmove", "memset", "strchr", "strrchr", "strstr", "wcschr",
    "wcsrchr", "wcsstr",
];

/// Which functions of the DLLs a rule matches.
enum Functions {
    /// Every function: the whole API set behaves the same on the host.
    All,
    /// Only these.
    Only(&'static [&'static str]),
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
        dlls: &["api-ms-win-crt-time-"],
        functions: Functions::Only(CRT_TIME),
        host: UCRT,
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
    let dll = dll.to_ascii_lowercase();
    let matches = |d: &str| {
        if d.ends_with('-') {
            dll.starts_with(d)
        } else {
            dll == d
        }
    };
    RULES
        .iter()
        .find(|r| r.dlls.iter().any(|d| matches(d)))
        .filter(|r| match r.functions {
            Functions::All => true,
            Functions::Only(list) => list.binary_search(&function).is_ok(),
        })
        .map(|r| Forward {
            host: r.host,
            function,
        })
}

/// The host table for an executable with imports `dlls`: each forwarded
/// import the host's DLL exports is served by it. Off Windows the table is
/// empty: titles run only there.
pub fn table(dlls: &[ImportDll]) -> HostTable {
    #[cfg(windows)]
    return os::table(dlls);
    #[cfg(not(windows))]
    {
        let _ = dlls;
        HostTable::new()
    }
}

#[cfg(windows)]
mod os {
    use super::{forward, Forward};
    use anaconda_loader::imports::{slots, ImportDll};
    use anaconda_native::HostTable;
    use std::collections::HashMap;
    use std::ffi::CString;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    /// The host DLLs loaded so far, by name. They stay loaded for the life
    /// of the process.
    #[derive(Default)]
    struct Resolver {
        modules: HashMap<&'static str, HMODULE>,
    }

    pub(super) fn table(dlls: &[ImportDll]) -> HostTable {
        let mut table = HostTable::new();
        let mut resolver = Resolver::default();
        for slot in slots(dlls) {
            let Some(address) = forward(&slot.name).and_then(|f| resolver.resolve(f)) else {
                continue;
            };
            // SAFETY: the host function has the console function's Win64
            // signature (the batch is chosen so), is never unloaded, and
            // none in the batch takes more than four register and twelve
            // stack arguments.
            unsafe { table.insert(&slot.name, address) };
        }
        table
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
        for list in [KERNEL, CRT_RUNTIME, CRT_STDIO, CRT_TIME, VCRUNTIME] {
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
            "api-ms-win-core-processthreads-l1-1-0.dll!SetThreadPriority",
            "api-ms-win-core-string-l1-1-0.dll!WideCharToMultiByte",
            "api-ms-win-crt-runtime-l1-1-0.dll!exit",
            "api-ms-win-crt-runtime-l1-1-0.dll!_initterm",
            "api-ms-win-crt-stdio-l1-1-0.dll!fopen",
            "api-ms-win-crt-stdio-l1-1-0.dll!__stdio_common_vfprintf",
            "vcruntime140.dll!__CxxFrameHandler3",
            "vcruntime140.dll!_CxxThrowException",
            "msvcp140.dll!?_Xlength_error@std@@YAXPEBD@Z",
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
            "api-ms-win-crt-stdio-l1-1-0.dll!__stdio_common_vsprintf",
            "api-ms-win-crt-time-l1-1-0.dll!_time64",
        ] {
            assert_eq!(forward(name).map(|f| f.host), Some(UCRT), "{name}");
        }
        assert_eq!(
            forward("vcruntime140.dll!memcpy").map(|f| f.host),
            Some("vcruntime140.dll")
        );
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
    fn the_table_serves_only_forwarded_imports() {
        let t = table(&imports(&[
            ("api-ms-win-core-file-l1-1-0.dll", "CreateFileW"),
            ("xmem.dll", "XMemAlloc"),
        ]));
        assert_eq!(
            t.function("api-ms-win-core-file-l1-1-0.dll!CreateFileW"),
            None
        );
        assert_eq!(t.function("xmem.dll!XMemAlloc"), None);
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
}
