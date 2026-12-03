//! The title's root signature serialisation (§5 step 4, graphics
//! objects). The host's `d3d12.dll` serialises it, but refuses the
//! description's flags `0x400` and `0x800` (CBV/SRV/UAV and sampler heaps
//! directly indexed) with `E_INVALIDARG`, and the title then fails 97% of
//! the object tables it builds (run 52c). Those two flags are cleared before
//! the host serialises, counted.

use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;
use std::sync::OnceLock;

/// `D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
/// `D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED`.
const DIRECTLY_INDEXED: u32 = 0x400 | 0x800;
/// Bytes of `D3D12_VERSIONED_ROOT_SIGNATURE_DESC` (every version).
const DESC_BYTES: usize = 0x30;
/// Where each version's description keeps its flags.
const FLAGS_AT: usize = 0x28;
/// `E_FAIL`.
const E_FAIL: i32 = 0x8000_4005_u32 as i32;

/// `D3D12SerializeVersionedRootSignature(desc, blob, error)`.
type Serialize =
    unsafe extern "system" fn(*const c_void, *mut *mut c_void, *mut *mut c_void) -> i32;

/// The host's serialiser, found once.
// shortcut: one process-wide lookup of a system export that never moves.
static HOST: OnceLock<Option<usize>> = OnceLock::new();

/// A copy of the description `desc` with the directly-indexed flags
/// cleared, and whether any were set.
fn cleared(desc: &[u8; DESC_BYTES]) -> ([u8; DESC_BYTES], bool) {
    let mut copy = *desc;
    let flags = u32::from_le_bytes(copy[FLAGS_AT..FLAGS_AT + 4].try_into().unwrap());
    copy[FLAGS_AT..FLAGS_AT + 4].copy_from_slice(&(flags & !DIRECTLY_INDEXED).to_le_bytes());
    (copy, flags & DIRECTLY_INDEXED != 0)
}

/// The title's serialise call: the host's, on a copy of `desc` without the
/// flags the host refuses.
// shortcut: the cleared flags are lost; root signatures are not translated
// yet (the host's CreateRootSignature ignores the bytes), so keep them
// alongside the blob once step 6 builds host pipelines from them.
extern "win64" fn serialize(
    desc: *const [u8; DESC_BYTES],
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> i32 {
    let Some(host) = *HOST.get_or_init(os::host) else {
        return E_FAIL;
    };
    // SAFETY: the title's description, 0x30 bytes in every version.
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return os::E_INVALIDARG;
    };
    let (copy, had) = cleared(desc);
    if had {
        with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    }
    // SAFETY: the host export's signature; the copy outlives the call, and
    // the title's out-pointers pass through.
    unsafe { std::mem::transmute::<usize, Serialize>(host)(copy.as_ptr().cast(), blob, error) }
}

/// Serves the console's serialise import, over the forward to the host's.
pub(crate) fn serve<'a>(
    table: &mut HostTable,
    dlls: impl IntoIterator<Item = &'a anaconda_loader::imports::ImportDll>,
) {
    for slot in anaconda_loader::imports::slots(dlls) {
        if slot.name.ends_with("!D3D12SerializeVersionedRootSignature") {
            // SAFETY: the export's signature, register arguments only; it
            // lives as long as the program.
            unsafe { table.insert(&slot.name, serialize as *const ()) };
        }
    }
}

#[cfg(windows)]
mod os {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    pub(super) const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;

    /// The host `d3d12.dll`'s serialiser.
    pub(super) fn host() -> Option<usize> {
        let name: Vec<u16> = "d3d12.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-ended system DLL name, kept loaded.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: a loaded module and a NUL-ended name.
        unsafe {
            GetProcAddress(
                module,
                c"D3D12SerializeVersionedRootSignature".as_ptr().cast(),
            )
        }
        .map(|f| f as usize)
    }
}

#[cfg(not(windows))]
mod os {
    pub(super) const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;

    /// Titles run only on Windows.
    pub(super) fn host() -> Option<usize> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run 52c's refused description, key 0x120c00: flags 0xc00.
    const REFUSED: &str = "02000000fa00fb0003000000fe00ff0080c5c20c000000000b0000001d00210040c3c20c00000000000c000082008700";

    fn desc(hex: &str) -> [u8; DESC_BYTES] {
        let mut out = [0; DESC_BYTES];
        for (i, b) in out.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap();
        }
        out
    }

    #[test]
    fn only_the_directly_indexed_flags_are_cleared() {
        let refused = desc(REFUSED);
        let (copy, had) = cleared(&refused);
        assert!(had);
        assert_eq!(&copy[FLAGS_AT..FLAGS_AT + 4], &[0, 0, 0, 0]);
        assert_eq!(
            &copy[..FLAGS_AT],
            &refused[..FLAGS_AT],
            "the rest unchanged"
        );
        let mut kept = refused;
        kept[FLAGS_AT] = 0x01;
        kept[FLAGS_AT + 1] = 0x04;
        let (copy, had) = cleared(&kept);
        assert!(had);
        assert_eq!(
            &copy[FLAGS_AT..FLAGS_AT + 2],
            &[0x01, 0x00],
            "other flags stay"
        );
        let (same, had) = cleared(&copy);
        assert!(!had);
        assert_eq!(same, copy);
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_a_directly_indexed_root_signature_serialises() {
        // Version 1.1, no parameters or samplers, flags 0xc01.
        let mut empty = [0u8; DESC_BYTES];
        empty[0] = 2;
        empty[FLAGS_AT..FLAGS_AT + 4].copy_from_slice(&0xc01u32.to_le_bytes());
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize(&empty, &mut blob, &mut error), 0);
        assert!(!blob.is_null());
    }
}
