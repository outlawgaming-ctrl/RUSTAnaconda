//! The title's audio hardware set-up (§5 step 11, "the rest, by
//! frequency"). The host serves no console audio processor, so its heap
//! creation and shape-context allocation answer a failure, counted, and the
//! title takes its own failure branch. A stub's success with no buffer made
//! the title write through null (run 46).

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};

/// `E_FAIL`.
const E_FAIL: u32 = 0x8000_4005;

/// The audio processor's heap creation and shape-context allocation, by
/// the names the console's audio hardware DLL exports.
const REFUSED: [&str; 2] = ["ApuCreateHeap", "AcpHalAllocateShapeContexts"];

/// Either call, whatever its arguments: a failure, and nothing written.
extern "win64" fn refused() -> u32 {
    eprintln!("[audio] not served: audio processor set-up, answered failure");
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    E_FAIL
}

/// Whether the import `name` (`dll!function`) is one of `REFUSED`.
fn is_refused(name: &str) -> bool {
    name.split_once('!')
        .is_some_and(|(_, function)| REFUSED.contains(&function))
}

/// Serves the title's audio processor set-up imports.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if is_refused(&slot.name) {
            // SAFETY: it reads no argument, and it lives as long as the
            // program.
            unsafe { table.insert(&slot.name, refused as *const ()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_processor_set_up_answers_failure() {
        assert!(is_refused("acphal.dll!ApuCreateHeap"));
        assert!(is_refused("acphal.dll!AcpHalAllocateShapeContexts"));
        assert!(!is_refused("acphal.dll!ApuFree"));
        assert_eq!(refused(), E_FAIL);
    }
}
