//! The host table: which imports the host implements, and what a stub
//! returns under `ANACONDA_STUBS=log`.
//!
//! Keys are the loader's `dll!function` form (`imports::stub_name`), with
//! the DLL in lower case, so the stub log, the census and this table share
//! one key. Function names keep their case: exports are case-sensitive.
//!
//! Tests fill the table by hand; `anaconda-api` fills it for a title.

use std::collections::HashMap;

/// `E_NOTIMPL`: the HRESULT a COM-style call returns when it is not
/// implemented.
pub const E_NOTIMPL: u32 = 0x8000_4001;

/// What a stub returns in rax under `ANACONDA_STUBS=log`, declared for a
/// function whose callers handle failure. Without one a stub returns 0.
/// Either way the call is counted as `Hatch::StubReturned`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// An HRESULT, such as [`E_NOTIMPL`], in eax.
    Hresult(u32),
    /// A null pointer or handle.
    Null,
    /// Any other value.
    Value(u64),
}

impl Failure {
    /// The value the stub leaves in rax.
    pub fn value(self) -> u64 {
        match self {
            Failure::Hresult(hr) => u64::from(hr),
            Failure::Null => 0,
            Failure::Value(v) => v,
        }
    }
}

/// The address of a host function the title calls directly through its
/// import slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostFn(u64);

impl HostFn {
    /// The function's address.
    pub fn address(self) -> u64 {
        self.0
    }
}

/// The imports the host serves, by `dll!function` key.
#[derive(Clone, Debug, Default)]
pub struct HostTable {
    functions: HashMap<String, HostFn>,
    data: HashMap<String, u64>,
    failures: HashMap<String, Failure>,
}

impl HostTable {
    /// An empty table: every import is a loud stub.
    pub fn new() -> Self {
        Self::default()
    }

    /// Serves the import `name` (`dll!function`, DLL in any case) with the
    /// host function at `function`.
    ///
    /// # Safety
    ///
    /// `function` must be an `extern "win64"` function with the console
    /// function's exact signature, alive for as long as any image bound with
    /// this table runs, taking at most four register and
    /// [`crate::entry::HOST_STACK_ARGS`] stack arguments. Title code calls it
    /// through `anaconda_host_call`, whose frame ends the process on any
    /// exception it raises ([`crate::seh`]).
    ///
    /// # Panics
    ///
    /// When `name` has no `!`: a bug in the table.
    pub unsafe fn insert(&mut self, name: &str, function: *const ()) {
        self.functions.insert(key(name), HostFn(function as u64));
    }

    /// Serves the data import `name` (`dll!symbol`, DLL in any case), such
    /// as a C++ class's vtable, with the host's object at `address`: its
    /// slot holds `address` itself, not a trampoline.
    ///
    /// # Safety
    ///
    /// `address` must be the host's object of the console symbol's exact
    /// type and layout, alive for as long as any image bound with this
    /// table runs.
    ///
    /// # Panics
    ///
    /// When `name` has no `!`: a bug in the table.
    pub unsafe fn insert_data(&mut self, name: &str, address: *const ()) {
        self.data.insert(key(name), address as u64);
    }

    /// Declares what the stub of `name` returns under `ANACONDA_STUBS=log`.
    ///
    /// # Panics
    ///
    /// When `name` has no `!`: a bug in the table.
    pub fn declare_failure(&mut self, name: &str, failure: Failure) {
        self.failures.insert(key(name), failure);
    }

    /// The host function serving `name`, if any.
    pub fn function(&self, name: &str) -> Option<HostFn> {
        self.functions.get(&key(name)).copied()
    }

    /// The host object serving the data import `name`, if any.
    pub fn data(&self, name: &str) -> Option<u64> {
        self.data.get(&key(name)).copied()
    }

    /// The declared failure of `name`'s stub, if any.
    pub fn failure(&self, name: &str) -> Option<Failure> {
        self.failures.get(&key(name)).copied()
    }
}

/// `name` with its DLL part in lower case, as Windows compares DLL names.
fn key(name: &str) -> String {
    let (dll, function) = name
        .split_once('!')
        .unwrap_or_else(|| panic!("host table key {name:?} is not dll!function"));
    format!("{}!{function}", dll.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "win64" fn host_fn() -> u64 {
        0
    }

    #[test]
    fn dll_names_match_without_case_and_functions_with_case() {
        let mut t = HostTable::new();
        // SAFETY: the test never runs title code.
        unsafe { t.insert("XMem.DLL!XMemAlloc", host_fn as *const ()) };
        let want = Some(HostFn(host_fn as *const () as u64));
        assert_eq!(t.function("xmem.dll!XMemAlloc"), want);
        assert_eq!(t.function("XMEM.dll!XMemAlloc"), want);
        assert_eq!(t.function("xmem.dll!xmemalloc"), None);
    }

    #[test]
    fn data_imports_are_kept_apart_from_functions() {
        static OBJECT: u64 = 7;
        let mut t = HostTable::new();
        // SAFETY: the test never runs title code.
        unsafe { t.insert_data("Lib.dll!Object", &OBJECT as *const u64 as *const ()) };
        assert_eq!(t.data("lib.dll!Object"), Some(&OBJECT as *const u64 as u64));
        assert_eq!(t.function("lib.dll!Object"), None);
        assert_eq!(t.data("lib.dll!Other"), None);
    }

    #[test]
    fn declared_failures_give_their_value() {
        let mut t = HostTable::new();
        t.declare_failure("d3d.dll!Create", Failure::Hresult(E_NOTIMPL));
        assert_eq!(
            t.failure("D3D.dll!Create").map(Failure::value),
            Some(0x8000_4001)
        );
        assert_eq!(t.failure("d3d.dll!Other"), None);
        assert_eq!(Failure::Null.value(), 0);
        assert_eq!(Failure::Value(7).value(), 7);
    }

    #[test]
    #[should_panic(expected = "not dll!function")]
    fn a_key_without_a_dll_is_a_bug() {
        HostTable::new().declare_failure("NoDll", Failure::Null);
    }
}
