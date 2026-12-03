//! The title's network start-up (§5 step 11, "the rest, by frequency").
//! The design plan serves no network: the title runs offline, as a console
//! with no connection does. `WSAStartup` (`ws2_32.dll` ordinal 115, the
//! number the console's import uses) answers that the network is not
//! ready, counted, so the title takes its own offline path.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};

/// `WSASYSNOTREADY`: the network subsystem is unavailable.
const WSASYSNOTREADY: i32 = 10091;

/// `WSAStartup(version, data)`: not ready; `data` is left as it is, as the
/// failure allows.
extern "win64" fn wsa_startup(_version: u16, _data: *mut u8) -> i32 {
    eprintln!("[network] not served: WSAStartup, answered not ready");
    with_run(|r| r.hatches.add(Hatch::NetworkNotServed));
    WSASYSNOTREADY
}

/// Whether the import `name` (`dll!function`) is `WSAStartup`, by name or
/// by its ordinal.
fn is_startup(name: &str) -> bool {
    let Some((dll, function)) = name.split_once('!') else {
        return false;
    };
    dll.eq_ignore_ascii_case("ws2_32.dll") && (function == "#115" || function == "WSAStartup")
}

/// Serves the title's `WSAStartup` import.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if is_startup(&slot.name) {
            // SAFETY: the Winsock function's signature, no stack arguments,
            // and it lives as long as the program.
            unsafe { table.insert(&slot.name, wsa_startup as *const ()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_is_found_by_ordinal_or_name_and_answers_not_ready() {
        assert!(is_startup("WS2_32.dll!#115"));
        assert!(is_startup("ws2_32.dll!WSAStartup"));
        assert!(!is_startup("ws2_32.dll!#116"));
        assert!(!is_startup("other.dll!#115"));
        assert_eq!(wsa_startup(0x202, std::ptr::null_mut()), WSASYSNOTREADY);
    }
}
