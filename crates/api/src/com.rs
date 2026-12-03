//! The title's COM object creation (§5 step 11, "the rest, by frequency").
//! No console COM class is served, so `CoCreateInstance` answers that the
//! class is not registered, counted, and writes a null object. A stub's
//! `S_OK` with no object made the title read through null (run 45).

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;

/// `REGDB_E_CLASSNOTREG`.
const CLASS_NOT_REGISTERED: u32 = 0x8004_0154;

/// `CoCreateInstance(class, outer, context, riid, out)`: no class, a null
/// object.
extern "win64" fn co_create_instance(
    class: *const [u8; 16],
    _outer: *const c_void,
    context: u32,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    // SAFETY: the title's out-pointer, when not null.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = std::ptr::null();
    }
    // SAFETY: the title's class and interface ids, when not null.
    let (class, iid) = unsafe { (class.as_ref(), iid.as_ref()) };
    eprintln!(
        "[com] not served: CoCreateInstance of class {class:02x?}, interface {iid:02x?}, \
         context {context:#x}, answered class not registered"
    );
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    CLASS_NOT_REGISTERED
}

/// Whether the import `name` (`dll!function`) is `CoCreateInstance`, from
/// whichever DLL the title names for it.
fn is_create(name: &str) -> bool {
    name.split_once('!')
        .is_some_and(|(_, function)| function == "CoCreateInstance")
}

/// Serves the title's `CoCreateInstance` import.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if is_create(&slot.name) {
            // SAFETY: the function's signature, one stack argument it reads
            // where the title puts it, and it lives as long as the program.
            unsafe { table.insert(&slot.name, co_create_instance as *const ()) };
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
}
