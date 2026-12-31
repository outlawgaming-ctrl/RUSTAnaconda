//! The vendor's driver library for CPU-visible video memory
//! (docs/shader-draw-form.md §12.4 step 67.14): where a device makes no
//! GPU upload heaps, the driver can still place an upload-type heap in
//! card memory the CPU maps, through two calls of its library, loaded at
//! run time.
//!
//! The interface ids, the heap parameters' layout and version, the heap
//! flag and the status numbers are taken from NVIDIA's MIT-licensed NVAPI
//! headers (github.com/NVIDIA/nvapi: `nvapi_interface.h`, `nvapi.h`,
//! `nvapi_lite_common.h`); no file of them is in this repository. The
//! library's file name (`nvapi64.dll`) and its one export
//! (`nvapi_QueryInterface`, which gives a function's address by id, null
//! for an id the installed driver lacks) are not in those headers.
//!
//! The ids, the layout and the status text are pure and tested on every
//! platform; loading and calling the library is Windows only.

/// `NvAPI_Initialize` (`nvapi_interface.h`).
pub const INITIALIZE: u32 = 0x0150_e828;
/// `NvAPI_D3D12_CreateHeap2` (`nvapi_interface.h`), driver release 465 on.
pub const D3D12_CREATE_HEAP2: u32 = 0x924b_e9d6;
/// `NvAPI_D3D12_QueryCpuVisibleVidmem` (`nvapi_interface.h`), driver
/// release 465 on.
pub const D3D12_QUERY_CPU_VISIBLE_VIDMEM: u32 = 0x2632_2bc3;
/// `NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM` (`nvapi.h`): a hint that an
/// upload-type heap be placed in CPU-visible video memory.
pub const HEAP_FLAG_CPU_VISIBLE_VIDMEM: u32 = 1;

/// `NV_HEAP_PARAMS_V1` (`nvapi.h`): the version, then the vendor's heap
/// flags, both 32-bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapParams {
    /// [`HEAP_PARAMS_VERSION`].
    pub version: u32,
    /// [`HEAP_FLAG_CPU_VISIBLE_VIDMEM`] or none.
    pub flags: u32,
}

/// `NV_HEAP_PARAMS_VER_1`: `MAKE_NVAPI_VERSION` is the struct's size with
/// the version number in the high half (`nvapi_lite_common.h`).
pub const HEAP_PARAMS_VERSION: u32 = std::mem::size_of::<HeapParams>() as u32 | 1 << 16;

/// The `NvAPI_Status` values this host may meet, by name
/// (`nvapi_lite_common.h`).
const STATUS_NAMES: [(i32, &str); 10] = [
    (0, "NVAPI_OK"),
    (-1, "NVAPI_ERROR"),
    (-2, "NVAPI_LIBRARY_NOT_FOUND"),
    (-3, "NVAPI_NO_IMPLEMENTATION"),
    (-4, "NVAPI_API_NOT_INITIALIZED"),
    (-5, "NVAPI_INVALID_ARGUMENT"),
    (-6, "NVAPI_NVIDIA_DEVICE_NOT_FOUND"),
    (-9, "NVAPI_INCOMPATIBLE_STRUCT_VERSION"),
    (-104, "NVAPI_NOT_SUPPORTED"),
    (-130, "NVAPI_OUT_OF_MEMORY"),
];

/// A status as text: its name where it is one of [`STATUS_NAMES`], else
/// the number.
pub fn status_text(status: i32) -> String {
    match STATUS_NAMES.iter().find(|(value, _)| *value == status) {
        Some((_, name)) => (*name).to_string(),
        None => format!("status {status}"),
    }
}

/// The driver's CPU-visible video memory, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vidmem {
    /// All of it.
    pub total: u64,
    /// What is not yet taken.
    pub free: u64,
}

#[cfg(windows)]
pub use windows_part::{loaded, Nvapi};

#[cfg(windows)]
mod windows_part {
    use super::{
        status_text, HeapParams, Vidmem, D3D12_CREATE_HEAP2, D3D12_QUERY_CPU_VISIBLE_VIDMEM,
        HEAP_FLAG_CPU_VISIBLE_VIDMEM, HEAP_PARAMS_VERSION, INITIALIZE,
    };
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows::core::{s, w, Interface, GUID};
    use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Heap, D3D12_HEAP_DESC};
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };

    // The library loaded and the conventions assumed are x86-64's only.
    const _: () = assert!(cfg!(target_pointer_width = "64"));

    /// `nvapi_QueryInterface`.
    type QueryInterface = unsafe extern "C" fn(id: u32) -> *mut c_void;
    /// `NvAPI_Initialize` (`nvapi.h`).
    type Initialize = unsafe extern "C" fn() -> i32;
    /// `NvAPI_D3D12_CreateHeap2` (`nvapi.h`).
    type CreateHeap2 = unsafe extern "C" fn(
        device: *mut c_void,
        desc: *const D3D12_HEAP_DESC,
        params: *const HeapParams,
        riid: *const GUID,
        heap: *mut *mut c_void,
    ) -> i32;
    /// `NvAPI_D3D12_QueryCpuVisibleVidmem` (`nvapi.h`).
    type QueryCpuVisibleVidmem =
        unsafe extern "C" fn(device: *mut c_void, total: *mut u64, free: *mut u64) -> i32;

    /// The library's two calls this host makes, loaded and initialized.
    pub struct Nvapi {
        create_heap2: CreateHeap2,
        query: QueryCpuVisibleVidmem,
    }

    /// The library, loaded and initialized once per process: it belongs
    /// to the process, as the driver does, not to one device. Why not,
    /// kept and given again.
    pub fn loaded() -> Result<&'static Nvapi, &'static str> {
        static LOADED: OnceLock<Result<Nvapi, String>> = OnceLock::new();
        LOADED.get_or_init(load).as_ref().map_err(String::as_str)
    }

    /// Loads the library from the system folder and asks for its calls.
    fn load() -> Result<Nvapi, String> {
        // The system folder only: a file of that name beside the
        // executable or in the working folder is never loaded.
        // shortcut: never freed (and NvAPI_Unload never called), as the
        // driver lives as long as the process; free it if the host ever
        // makes and drops devices of many adapters.
        // SAFETY: a NUL-terminated literal name.
        let module =
            unsafe { LoadLibraryExW(w!("nvapi64.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
                .map_err(|_| "nvapi64.dll is not installed (no driver of that vendor)")?;
        // SAFETY: `module` is loaded and never freed; the name is a
        // NUL-terminated literal.
        let query_interface = unsafe { GetProcAddress(module, s!("nvapi_QueryInterface")) }
            .ok_or("nvapi64.dll has no query interface")?;
        // SAFETY: the export takes an id and gives an address (see the
        // module's comment). x86-64 only (asserted at the top of this
        // module): there every `extern "C"` call has one convention; a
        // 32-bit build would need `nvapi.dll` and its conventions.
        let query_interface: QueryInterface = unsafe { std::mem::transmute(query_interface) };
        // SAFETY: the export's own signature; any id may be asked.
        let address = |id| unsafe { query_interface(id) };
        let initialize = address(INITIALIZE);
        if initialize.is_null() {
            return Err("the driver's NVAPI has no initialize".into());
        }
        let (create_heap2, query) = (
            address(D3D12_CREATE_HEAP2),
            address(D3D12_QUERY_CPU_VISIBLE_VIDMEM),
        );
        if create_heap2.is_null() || query.is_null() {
            return Err(
                "the driver is older than release 465 (no CPU-visible video memory \
                        calls)"
                    .into(),
            );
        }
        // SAFETY: each address is the driver's function of that id, whose
        // signature the headers give and the types above copy.
        let (initialize, create_heap2, query) = unsafe {
            (
                std::mem::transmute::<*mut c_void, Initialize>(initialize),
                std::mem::transmute::<*mut c_void, CreateHeap2>(create_heap2),
                std::mem::transmute::<*mut c_void, QueryCpuVisibleVidmem>(query),
            )
        };
        // SAFETY: takes nothing; may be called more than once.
        let status = unsafe { initialize() };
        if status != 0 {
            return Err(format!("NVAPI did not initialize: {}", status_text(status)));
        }
        Ok(Nvapi {
            create_heap2,
            query,
        })
    }

    impl Nvapi {
        /// The CPU-visible video memory the driver has for `device`;
        /// refused for a device of another vendor.
        pub fn vidmem(&self, device: &ID3D12Device) -> Result<Vidmem, String> {
            let (mut total, mut free) = (0u64, 0u64);
            // SAFETY: a live device, borrowed for the call; the out
            // pointers are locals.
            let status = unsafe { (self.query)(device.as_raw(), &mut total, &mut free) };
            if status != 0 {
                return Err(format!(
                    "the driver's CPU-visible video memory query: {}",
                    status_text(status)
                ));
            }
            Ok(Vidmem { total, free })
        }

        /// A heap as `desc` says, of upload type, asked to be placed in
        /// CPU-visible video memory (a hint the driver may not take).
        pub fn upload_heap(
            &self,
            device: &ID3D12Device,
            desc: &D3D12_HEAP_DESC,
        ) -> Result<ID3D12Heap, String> {
            let params = HeapParams {
                version: HEAP_PARAMS_VERSION,
                flags: HEAP_FLAG_CPU_VISIBLE_VIDMEM,
            };
            let mut heap = std::ptr::null_mut();
            // SAFETY: a live device; `desc`, `params`, the id and the out
            // pointer outlive the call.
            let status = unsafe {
                (self.create_heap2)(device.as_raw(), desc, &params, &ID3D12Heap::IID, &mut heap)
            };
            if status != 0 {
                return Err(status_text(status));
            }
            if heap.is_null() {
                return Err("NVAPI_OK with no heap".into());
            }
            // SAFETY: a heap the call made, its one reference ours.
            Ok(unsafe { ID3D12Heap::from_raw(heap) })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_heap_parameters_have_the_headers_layout_and_version() {
        assert_eq!(std::mem::size_of::<HeapParams>(), 8);
        assert_eq!(std::mem::align_of::<HeapParams>(), 4);
        assert_eq!(std::mem::offset_of!(HeapParams, flags), 4);
        assert_eq!(HEAP_PARAMS_VERSION, 0x0001_0008);
        assert_eq!(HEAP_FLAG_CPU_VISIBLE_VIDMEM, 1);
    }

    #[test]
    fn the_interface_ids_are_the_headers_and_distinct() {
        assert_eq!(INITIALIZE, 0x0150e828);
        assert_eq!(D3D12_CREATE_HEAP2, 0x924be9d6);
        assert_eq!(D3D12_QUERY_CPU_VISIBLE_VIDMEM, 0x26322bc3);
        assert_ne!(INITIALIZE, D3D12_CREATE_HEAP2);
        assert_ne!(INITIALIZE, D3D12_QUERY_CPU_VISIBLE_VIDMEM);
        assert_ne!(D3D12_CREATE_HEAP2, D3D12_QUERY_CPU_VISIBLE_VIDMEM);
    }

    #[test]
    fn a_status_is_named_or_numbered() {
        assert_eq!(status_text(0), "NVAPI_OK");
        assert_eq!(status_text(-3), "NVAPI_NO_IMPLEMENTATION");
        assert_eq!(status_text(-104), "NVAPI_NOT_SUPPORTED");
        assert_eq!(status_text(-7), "status -7");
    }
}
