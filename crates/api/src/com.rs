//! The title's COM object creation (§5 step 11, "the rest, by frequency").
//! The audio device enumerator is the PC's own (the same MMDevice API on
//! both): with none, the title's audio renderer leaves a lock held and its
//! frame loop stops (run 53e). Any other class answers that it is not
//! registered, counted, with a null object; a stub's `S_OK` with no object
//! made the title read through null (run 45).

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;

/// `REGDB_E_CLASSNOTREG`.
const CLASS_NOT_REGISTERED: u32 = 0x8004_0154;

/// `CLSID_MMDeviceEnumerator`, {BCDE0395-E52F-467C-8E3D-C4579291692E}, as
/// it lies in memory.
const MM_DEVICE_ENUMERATOR: [u8; 16] = [
    0x95, 0x03, 0xde, 0xbc, 0x2f, 0xe5, 0x7c, 0x46, 0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e,
];

/// `CoCreateInstance(class, outer, context, riid, out)`: the PC's audio
/// device enumerator; otherwise no class, a null object.
extern "win64" fn co_create_instance(
    class: *const [u8; 16],
    _outer: *const c_void,
    context: u32,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    // SAFETY: the title's class and interface ids, when not null.
    let (class_id, interface) = unsafe { (class.as_ref(), iid.as_ref()) };
    if class_id == Some(&MM_DEVICE_ENUMERATOR) {
        if let Some(created) = os::create(class, context, iid, out) {
            eprintln!("[com] audio device enumerator: the PC's, answered {created:#x}");
            // SAFETY: the title's out-pointer, just written by the PC.
            let made = unsafe { out.as_mut() }.filter(|_| created == 0);
            match made {
                // A PC with no active output gets the stand-in (run 54).
                Some(made) if active_outputs(*made) == 0 => {
                    release(*made);
                    *made = crate::sound::enumerator();
                }
                _ => return created,
            }
            return 0;
        }
    }
    // SAFETY: the title's out-pointer, when not null.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = std::ptr::null();
    }
    let (class, iid) = (class_id, interface);
    eprintln!(
        "[com] not served: CoCreateInstance of class {class:02x?}, interface {iid:02x?}, \
         context {context:#x}, answered class not registered"
    );
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    CLASS_NOT_REGISTERED
}

type Method = extern "system" fn(*const c_void, usize, usize, *mut *const c_void) -> u32;

/// Slot `slot` of COM object `object`'s method table.
fn method(object: *const c_void, slot: usize) -> Method {
    // SAFETY: a live COM object, whose table holds at least `slot` + 1
    // methods; every slot used here takes at most these arguments.
    unsafe { std::mem::transmute::<usize, Method>(*(*(object as *const *const usize)).add(slot)) }
}

/// `Release` of COM object `object`.
fn release(object: *const c_void) {
    method(object, 2)(object, 0, 0, std::ptr::null_mut());
}

/// How many active render endpoints the PC's enumerator `enumerator`
/// lists: `EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)`, then
/// `GetCount`. Any failure counts as none.
fn active_outputs(enumerator: *const c_void) -> u32 {
    let mut collection: *const c_void = std::ptr::null();
    if method(enumerator, 3)(enumerator, 0, 1, &mut collection) != 0 || collection.is_null() {
        return 0;
    }
    let mut count = 0u32;
    let got = method(collection, 3)(
        collection,
        &mut count as *mut u32 as usize,
        0,
        std::ptr::null_mut(),
    );
    release(collection);
    if got == 0 {
        count
    } else {
        0
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    type Create = unsafe extern "system" fn(
        *const [u8; 16],
        *const c_void,
        u32,
        *const [u8; 16],
        *mut *const c_void,
    ) -> u32;
    type Initialize = unsafe extern "system" fn(*const c_void, u32) -> u32;
    /// What `GetProcAddress` hands back.
    type Export = unsafe extern "system" fn() -> isize;
    /// `COINIT_MULTITHREADED`.
    const MULTITHREADED: u32 = 0;

    /// The host's `CoCreateInstance` of `class`, on a thread joined to the
    /// multithreaded apartment first (a thread already in one keeps it);
    /// `None` when the host has no COM.
    pub(super) fn create(
        class: *const [u8; 16],
        context: u32,
        iid: *const [u8; 16],
        out: *mut *const c_void,
    ) -> Option<u32> {
        let name: Vec<u16> = "combase.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-ended system DLL name, kept loaded.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: a loaded module and NUL-ended names; the exports have
        // these signatures.
        let (initialize, create) = unsafe {
            (
                std::mem::transmute::<Export, Initialize>(GetProcAddress(
                    module,
                    c"CoInitializeEx".as_ptr().cast(),
                )?),
                std::mem::transmute::<Export, Create>(GetProcAddress(
                    module,
                    c"CoCreateInstance".as_ptr().cast(),
                )?),
            )
        };
        // SAFETY: joining an apartment; S_FALSE or RPC_E_CHANGED_MODE both
        // leave the thread able to create.
        unsafe { initialize(std::ptr::null(), MULTITHREADED) };
        // SAFETY: the title's arguments, passed as the console takes them.
        Some(unsafe { create(class, std::ptr::null(), context, iid, out) })
    }
}

#[cfg(not(windows))]
mod os {
    use std::ffi::c_void;

    /// Titles run only on Windows.
    pub(super) fn create(
        _: *const [u8; 16],
        _: u32,
        _: *const [u8; 16],
        _: *mut *const c_void,
    ) -> Option<u32> {
        None
    }
}

/// Whether the import `name` (`dll!function`) is `CoCreateInstance`, from
/// whichever DLL the title names for it.
fn is_create(name: &str) -> bool {
    name.split_once('!')
        .is_some_and(|(_, function)| function == "CoCreateInstance")
}

/// `CoTaskMemFree(memory)`: the PC's, as the stand-in sound output and
/// the PC's own objects give out its task memory (run 55).
extern "win64" fn co_task_mem_free(memory: *mut c_void) {
    crate::sound::os::task_free(memory);
}

fn is_task_free(name: &str) -> bool {
    name.split_once('!')
        .is_some_and(|(_, function)| function == "CoTaskMemFree")
}

/// Serves the title's `CoCreateInstance` and `CoTaskMemFree` imports.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if is_create(&slot.name) {
            // SAFETY: the function's signature, one stack argument it reads
            // where the title puts it, and it lives as long as the program.
            unsafe { table.insert(&slot.name, co_create_instance as *const ()) };
        } else if is_task_free(&slot.name) {
            // SAFETY: the function's signature; it lives as long as the
            // program.
            unsafe { table.insert(&slot.name, co_task_mem_free as *const ()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creation_answers_class_not_registered_with_a_null_object() {
        assert!(is_create("combase.dll!CoCreateInstance"));
        assert!(is_create("api-ms-win-core-com-l1-1-0.dll!CoCreateInstance"));
        assert!(!is_create("combase.dll!CoInitializeEx"));
        assert!(is_task_free("api-ms-win-core-com-l1-1-0.dll!CoTaskMemFree"));
        assert!(!is_task_free("combase.dll!CoTaskMemAlloc"));
        let mut out: *const c_void = 8 as *const c_void;
        let null = std::ptr::null();
        assert_eq!(
            co_create_instance(&[1; 16], null, 0x17, &[2; 16], &mut out),
            CLASS_NOT_REGISTERED
        );
        assert!(out.is_null());
        assert_eq!(
            co_create_instance(
                std::ptr::null(),
                null,
                0,
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            CLASS_NOT_REGISTERED
        );
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_the_audio_device_enumerator_is_the_pc_s() {
        /// `IID_IMMDeviceEnumerator`, {A95664D2-9614-4F35-A746-DE8DB63617E6}.
        const ENUMERATOR: [u8; 16] = [
            0xd2, 0x64, 0x56, 0xa9, 0x14, 0x96, 0x35, 0x4f, 0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36,
            0x17, 0xe6,
        ];
        let mut out: *const c_void = std::ptr::null();
        let made = co_create_instance(
            &MM_DEVICE_ENUMERATOR,
            std::ptr::null(),
            0x17,
            &ENUMERATOR,
            &mut out,
        );
        assert_eq!(made, 0);
        assert!(!out.is_null());
        type Release = unsafe extern "system" fn(*const c_void) -> u32;
        // SAFETY: a COM object: slot 2 of its table is Release.
        unsafe {
            let table = *(out as *const *const Release);
            (*table.add(2))(out);
        }
    }
}
