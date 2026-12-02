//! The slot plan (pure): what every import address slot will hold.

use crate::table::{Failure, HostFn, HostTable};
use anaconda_loader::imports::{slots, thunk_slot};
use anaconda_loader::unwind::{census, MAX_CHAIN_DEPTH};
use anaconda_loader::{Executable, LoadError};
use std::collections::{BTreeSet, HashSet};

/// `ExceptionContinueSearch`: what a stubbed language handler returns, so
/// the exception goes on to the next handler instead of resuming the fault
/// forever.
pub const EXCEPTION_CONTINUE_SEARCH: u64 = 1;

/// What an import slot points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// A host function the title calls directly.
    Host(HostFn),
    /// A host object (a data import, such as a vtable) whose address the
    /// slot holds.
    Data(u64),
    /// A loud stub trampoline, returning `failure` (else 0) under
    /// `ANACONDA_STUBS=log`.
    Stub {
        /// The declared failure, if any.
        failure: Option<Failure>,
    },
}

/// One import slot and its target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedSlot {
    /// The `dll!function` key.
    pub name: String,
    /// RVA of the 8-byte address slot.
    pub slot_rva: u32,
    /// What the slot will hold.
    pub target: Target,
}

/// Every import and delay-import slot of an executable, each exactly once,
/// with its target. Delay slots are bound eagerly like the others, so the
/// title's delay-load helper never runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotPlan {
    slots: Vec<PlannedSlot>,
}

impl SlotPlan {
    /// Plans every slot of `exe` against `table`. An ordinal import is a stub
    /// unless the table names that ordinal (`dll!#7`).
    ///
    /// Two imports sharing one slot is refused: one would silently get the
    /// other's function.
    ///
    /// A stubbed import that the exception table names as a language
    /// handler (through its import thunk) returns
    /// [`EXCEPTION_CONTINUE_SEARCH`] under `log`, whatever the table
    /// declares; under `trap` it stops the run from inside the dispatcher.
    ///
    /// shortcut: a stubbed language handler passes every exception on, so
    /// the run stops ([`crate::seh`]) where the title would have caught it.
    /// Handlers linked into the title that call stubs are not found here;
    /// `trap` shows them. Upgrade with host CRT handlers: `anaconda-api`
    /// binds `__C_specific_handler` (as data, so no trampoline sits in the
    /// dispatch); `__CxxFrameHandler3`/`4` remain.
    pub fn new(exe: &Executable, table: &HostTable) -> Result<SlotPlan, LoadError> {
        let handler_slots: BTreeSet<u32> = census(exe, &exe.functions, MAX_CHAIN_DEPTH)?
            .handlers
            .keys()
            .filter_map(|&rva| thunk_slot(exe, rva))
            .collect();
        let mut seen = HashSet::new();
        let mut planned = Vec::new();
        for slot in slots(exe.imports.iter().chain(&exe.delay_imports)) {
            if !seen.insert(slot.slot_rva) {
                return Err(LoadError::Malformed {
                    what: "import slots",
                    detail: format!(
                        "{} shares its address slot {:#x} with another import",
                        slot.name, slot.slot_rva
                    ),
                });
            }
            let target = match (table.function(&slot.name), table.data(&slot.name)) {
                (Some(f), _) => Target::Host(f),
                (None, Some(address)) => Target::Data(address),
                _ if handler_slots.contains(&slot.slot_rva) => Target::Stub {
                    failure: Some(Failure::Value(EXCEPTION_CONTINUE_SEARCH)),
                },
                _ => Target::Stub {
                    failure: table.failure(&slot.name),
                },
            };
            planned.push(PlannedSlot {
                name: slot.name,
                slot_rva: slot.slot_rva,
                target,
            });
        }
        Ok(SlotPlan { slots: planned })
    }

    /// The slots, in import table order then delay-import order.
    pub fn slots(&self) -> &[PlannedSlot] {
        &self.slots
    }

    /// How many slots get a stub trampoline.
    pub fn stub_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s.target, Target::Stub { .. }))
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::E_NOTIMPL;
    use anaconda_loader::testpe::TestPe;

    /// Bytes of one address slot: XMemFree's follows XMemAlloc's.
    const SLOT_SIZE: u32 = 8;

    extern "win64" fn host_fn() -> u64 {
        0
    }

    fn host_table(names: &[&str]) -> HostTable {
        let mut t = HostTable::new();
        for n in names {
            // SAFETY: the test never runs title code.
            unsafe { t.insert(n, host_fn as *const ()) };
        }
        t
    }

    #[test]
    fn lists_every_import_and_delay_slot_exactly_once() {
        let file = TestPe::new().with_imports().build();
        let exe = Executable::parse(&file).unwrap();
        let plan = SlotPlan::new(&exe, &HostTable::new()).unwrap();
        let got: Vec<_> = plan
            .slots()
            .iter()
            .map(|s| (s.name.as_str(), s.slot_rva))
            .collect();
        assert_eq!(
            got,
            [
                ("xmem.dll!XMemAlloc", TestPe::SLOTS_RVA),
                ("xmem.dll!XMemFree", TestPe::SLOTS_RVA + SLOT_SIZE),
                ("ordinals.dll!#7", TestPe::ORDINAL_SLOT_RVA),
                ("late.dll!LateCall", TestPe::DELAY_SLOT_RVA),
            ]
        );
        assert_eq!(plan.stub_count(), 4);
    }

    #[test]
    fn host_functions_match_dll_names_without_case() {
        let file = TestPe::new().with_imports().build();
        let exe = Executable::parse(&file).unwrap();
        let table = host_table(&["XMEM.DLL!XMemFree", "Late.dll!LateCall"]);
        let plan = SlotPlan::new(&exe, &table).unwrap();
        let host = Target::Host(table.function("xmem.dll!XMemFree").unwrap());
        let targets: Vec<_> = plan.slots().iter().map(|s| s.target).collect();
        let stub = Target::Stub { failure: None };
        assert_eq!(targets, [stub, host, stub, host]);
        assert_eq!(plan.stub_count(), 2);
    }

    #[test]
    fn data_imports_hold_the_host_address() {
        let file = TestPe::new().with_imports().build();
        let exe = Executable::parse(&file).unwrap();
        let mut table = HostTable::new();
        // SAFETY: the test never runs title code.
        unsafe { table.insert_data("xmem.dll!XMemFree", 0x1234 as *const ()) };
        let plan = SlotPlan::new(&exe, &table).unwrap();
        assert_eq!(plan.slots()[1].target, Target::Data(0x1234));
        assert_eq!(plan.stub_count(), 3);
    }

    #[test]
    fn ordinal_imports_are_stubs_unless_the_table_names_the_ordinal() {
        let file = TestPe::new().with_imports().build();
        let exe = Executable::parse(&file).unwrap();
        let ordinal = |t: &HostTable| SlotPlan::new(&exe, t).unwrap().slots()[2].target;
        assert!(matches!(ordinal(&HostTable::new()), Target::Stub { .. }));
        assert!(matches!(
            ordinal(&host_table(&["ordinals.dll!#7"])),
            Target::Host(_)
        ));
    }

    #[test]
    fn stubs_carry_their_declared_failure() {
        let file = TestPe::new().with_imports().build();
        let exe = Executable::parse(&file).unwrap();
        let mut t = HostTable::new();
        t.declare_failure("xmem.dll!XMemAlloc", Failure::Hresult(E_NOTIMPL));
        let plan = SlotPlan::new(&exe, &t).unwrap();
        assert_eq!(
            plan.slots()[0].target,
            Target::Stub {
                failure: Some(Failure::Hresult(E_NOTIMPL))
            }
        );
    }

    #[test]
    fn a_stubbed_language_handler_passes_exceptions_on() {
        // Function 1's handler is the thunk through XMemAlloc's slot.
        let mut t = HostTable::new();
        t.declare_failure("xmem.dll!XMemAlloc", Failure::Hresult(E_NOTIMPL));
        let first = |pe: TestPe, t: &HostTable| {
            let file = pe.build();
            let exe = Executable::parse(&file).unwrap();
            SlotPlan::new(&exe, t).unwrap().slots()[0].target
        };
        let search = Target::Stub {
            failure: Some(Failure::Value(EXCEPTION_CONTINUE_SEARCH)),
        };
        assert_eq!(first(TestPe::new().with_imports().with_pdata(), &t), search);
        // Not without the table, nor when the handler is not a thunk.
        let declared = Target::Stub {
            failure: Some(Failure::Hresult(E_NOTIMPL)),
        };
        assert_eq!(first(TestPe::new().with_imports(), &t), declared);
        let own = TestPe::new()
            .with_imports()
            .with_pdata()
            .with_handler(TestPe::TEXT_RVA + 0x100);
        assert_eq!(first(own, &t), declared);
        // A host function stays one.
        let host = host_table(&["xmem.dll!XMemAlloc"]);
        assert!(matches!(
            first(TestPe::new().with_imports().with_pdata(), &host),
            Target::Host(_)
        ));
    }

    #[test]
    fn two_imports_sharing_a_slot_are_refused() {
        let file = TestPe::new().with_imports().build();
        let mut exe = Executable::parse(&file).unwrap();
        exe.delay_imports[0].functions[0].slot_rva = TestPe::SLOTS_RVA;
        let e = SlotPlan::new(&exe, &HostTable::new()).unwrap_err();
        assert!(e.to_string().contains("shares its address slot"), "{e}");
    }
}
