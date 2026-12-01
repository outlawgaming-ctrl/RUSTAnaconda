//! The slot plan (pure): what every import address slot will hold.

use crate::table::{Failure, HostFn, HostTable};
use anaconda_loader::imports::slots;
use anaconda_loader::{Executable, LoadError};
use std::collections::HashSet;

/// What an import slot points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// A host function the title calls directly.
    Host(HostFn),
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
    pub fn new(exe: &Executable, table: &HostTable) -> Result<SlotPlan, LoadError> {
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
            let target = match table.function(&slot.name) {
                Some(f) => Target::Host(f),
                None => Target::Stub {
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
    fn two_imports_sharing_a_slot_are_refused() {
        let file = TestPe::new().with_imports().build();
        let mut exe = Executable::parse(&file).unwrap();
        exe.delay_imports[0].functions[0].slot_rva = TestPe::SLOTS_RVA;
        let e = SlotPlan::new(&exe, &HostTable::new()).unwrap_err();
        assert!(e.to_string().contains("shares its address slot"), "{e}");
    }
}
