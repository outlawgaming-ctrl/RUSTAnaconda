//! Code that reaches an import slot: `call/jmp [rip+slot]`, `mov reg,
//! [rip+slot]`, and direct calls and jumps to an import thunk.

use crate::site::{IatKind, IatSite, Origin};
use anaconda_loader::imports::{slots, thunk_slot, ImportSlot};
use anaconda_loader::Executable;
use iced_x86::{FlowControl, Instruction, Mnemonic, OpKind};
use std::collections::HashMap;

/// Every import and delay-import slot of an executable, found by RVA.
pub struct ImportSlots<'e> {
    slots: Vec<ImportSlot<'e>>,
    by_rva: HashMap<u32, usize>,
}

impl<'e> ImportSlots<'e> {
    /// The slots of `exe`, from the loader's one loop over the imports.
    pub fn new(exe: &'e Executable) -> ImportSlots<'e> {
        let slots: Vec<_> = slots(exe.imports.iter().chain(&exe.delay_imports)).collect();
        let by_rva = slots
            .iter()
            .enumerate()
            .map(|(i, s)| (s.slot_rva, i))
            .collect();
        ImportSlots { slots, by_rva }
    }

    /// The slot at `rva`, if it is one.
    pub fn get(&self, rva: u32) -> Option<&ImportSlot<'e>> {
        self.by_rva.get(&rva).map(|&i| &self.slots[i])
    }

    fn contains(&self, rva: u32) -> bool {
        self.by_rva.contains_key(&rva)
    }
}

/// The import site `instr` is, if any.
pub(crate) fn site(
    exe: &Executable,
    slots: &ImportSlots,
    instr: &Instruction,
    rva: u32,
    origin: Origin,
) -> Option<IatSite> {
    let image_rva = |va: u64| {
        va.checked_sub(exe.image_base)
            .filter(|&r| r < u64::from(exe.size_of_image))
            .map(|r| r as u32)
    };
    let rip_slot = || {
        instr
            .is_ip_rel_memory_operand()
            .then(|| image_rva(instr.ip_rel_memory_address()))
            .flatten()
            .filter(|&s| slots.contains(s))
    };
    let (kind, slot_rva) = if instr.is_call_near_indirect() {
        (IatKind::Call, rip_slot()?)
    } else if instr.is_jmp_near_indirect() {
        (IatKind::Jmp, rip_slot()?)
    } else if instr.mnemonic() == Mnemonic::Mov
        && instr.op0_kind() == OpKind::Register
        && instr.op1_kind() == OpKind::Memory
    {
        (IatKind::Load, rip_slot()?)
    } else if instr.op0_kind() == OpKind::NearBranch64 {
        let kind = match instr.flow_control() {
            FlowControl::Call => IatKind::CallViaThunk,
            FlowControl::UnconditionalBranch => IatKind::JmpViaThunk,
            _ => return None,
        };
        let target = image_rva(instr.near_branch_target())?;
        (
            kind,
            thunk_slot(exe, target).filter(|&s| slots.contains(s))?,
        )
    } else {
        return None;
    };
    Some(IatSite {
        rva,
        slot_rva,
        len: instr.len() as u8,
        kind,
        origin,
    })
}
