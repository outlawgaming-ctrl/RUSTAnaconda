//! TEB accesses: memory operands through `gs:` (the x64 TEB) or `fs:`, and
//! memory operands through a register just loaded with the TEB's own
//! address (`gs:[0x30]`), which the TLS rewrite (design: Threads, TLS and
//! exceptions) cannot see.

use crate::site::{Access, Origin, Segment, TebForm, TebSite};
use iced_x86::{
    FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};

/// x64 TEB offsets the design lists as known.
pub mod offset {
    /// `NtTib.StackBase`, read by `__chkstk`.
    pub const STACK_BASE: u32 = 0x08;
    /// `NtTib.StackLimit`, read by `__chkstk`.
    pub const STACK_LIMIT: u32 = 0x10;
    /// `NtTib.Self`: the TEB's own address.
    pub const SELF: u32 = 0x30;
    /// `ClientId.UniqueProcess`.
    pub const PROCESS_ID: u32 = 0x40;
    /// `ClientId.UniqueThread`.
    pub const THREAD_ID: u32 = 0x48;
    /// `ThreadLocalStoragePointer`: implicit TLS, rewritten by the plan.
    pub const TLS_POINTER: u32 = 0x58;
    /// `ProcessEnvironmentBlock`.
    pub const PEB: u32 = 0x60;
    /// `LastErrorValue`.
    pub const LAST_ERROR: u32 = 0x68;
    /// `TlsSlots[0]`; 64 eight-byte slots follow.
    pub const TLS_SLOTS: u32 = 0x1480;
    /// Bytes of `TlsSlots`.
    pub const TLS_SLOTS_SIZE: u32 = 64 * 8;
    /// `TlsExpansionSlots`.
    pub const TLS_EXPANSION_SLOTS: u32 = 0x1780;
}

/// The name of the TEB field at `offset` through `segment`, if the design
/// lists it. Every other offset, and every `fs:` access, is unknown: a
/// loud census finding, never a guess.
pub fn field_name(segment: Segment, offset: u32) -> Option<&'static str> {
    use offset::*;
    if segment != Segment::Gs {
        return None;
    }
    Some(match offset {
        STACK_BASE => "StackBase",
        STACK_LIMIT => "StackLimit",
        SELF => "Self",
        PROCESS_ID => "ProcessId",
        THREAD_ID => "ThreadId",
        TLS_POINTER => "ThreadLocalStoragePointer",
        PEB => "ProcessEnvironmentBlock",
        LAST_ERROR => "LastErrorValue",
        TLS_EXPANSION_SLOTS => "TlsExpansionSlots",
        o if (TLS_SLOTS..TLS_SLOTS + TLS_SLOTS_SIZE).contains(&o) => "TlsSlots",
        _ => return None,
    })
}

/// Instructions after a `gs:[0x30]` load in which a `[reg+disp]` use of
/// that register counts as a TEB access. Compilers use the pointer at
/// once; a longer window would mostly find unrelated reuse.
pub const SELF_WINDOW: u8 = 16;

/// Follows the register a `mov reg, gs:[0x30]` loaded, along one
/// straight-line run of the walk.
#[derive(Default)]
pub(crate) struct SelfTracker {
    reg: Option<Register>,
    left: u8,
}

/// Finds TEB sites in each instruction of a run. Holds iced's info
/// factory, which reuses its buffers across instructions.
pub(crate) struct TebFinder {
    info: InstructionInfoFactory,
}

impl TebFinder {
    pub fn new() -> TebFinder {
        TebFinder {
            info: InstructionInfoFactory::new(),
        }
    }

    /// The TEB site `instr` is, if any, and the tracker moved past it.
    pub fn inspect(
        &mut self,
        instr: &Instruction,
        rva: u32,
        origin: Origin,
        track: &mut SelfTracker,
    ) -> Option<TebSite> {
        let segment = match instr.segment_prefix() {
            Register::GS => Some(Segment::Gs),
            Register::FS => Some(Segment::Fs),
            _ => None,
        };
        let site = match segment {
            Some(segment) => self.segment_site(instr, rva, origin, segment),
            None => track
                .reg
                .and_then(|reg| self.via_self(instr, rva, origin, reg)),
        };
        self.step(instr, site.as_ref(), track);
        site
    }

    fn segment_site(
        &mut self,
        instr: &Instruction,
        rva: u32,
        origin: Origin,
        segment: Segment,
    ) -> Option<TebSite> {
        let kinds = (0..instr.op_count()).map(|i| instr.op_kind(i));
        let mut memory = false;
        let mut string = false;
        for kind in kinds {
            match kind {
                OpKind::Memory => memory = true,
                OpKind::MemorySegSI
                | OpKind::MemorySegESI
                | OpKind::MemorySegRSI
                | OpKind::MemorySegDI
                | OpKind::MemorySegEDI
                | OpKind::MemorySegRDI => string = true,
                _ => {}
            }
        }
        let (form, offset) = if memory {
            let (base, index) = (instr.memory_base(), instr.memory_index());
            let displacement = instr.memory_displacement64();
            let form = if base == Register::RIP {
                TebForm::RipRelative
            } else if index != Register::None {
                TebForm::Indexed
            } else if base != Register::None {
                TebForm::BaseDisp
            } else if u32::try_from(displacement).is_ok() {
                TebForm::Absolute
            } else {
                // A moffs64 or a sign-extended disp32 above 4 GiB: its low
                // bits would pass for a listed field.
                TebForm::FarAbsolute
            };
            // The low 32 bits: the TEB offset for Absolute, else context.
            (form, displacement as u32)
        } else if string {
            (TebForm::String, 0)
        } else {
            // A segment prefix on an instruction with no memory operand
            // changes nothing.
            return None;
        };
        let target = match segment {
            Segment::Gs => Register::GS,
            Segment::Fs => Register::FS,
        };
        let access = self.access(instr, |m| m == target);
        Some(TebSite {
            rva,
            offset,
            code: instr.code(),
            len: instr.len() as u8,
            segment,
            form,
            access,
            origin,
            // Known to the walk, which sets it (crate::walk).
            overlaps_decoded: false,
        })
    }

    fn via_self(
        &mut self,
        instr: &Instruction,
        rva: u32,
        origin: Origin,
        reg: Register,
    ) -> Option<TebSite> {
        let memory = (0..instr.op_count()).any(|i| instr.op_kind(i) == OpKind::Memory);
        let (base, index) = (instr.memory_base(), instr.memory_index());
        if !memory || (base.full_register() != reg && index.full_register() != reg) {
            return None;
        }
        // An index register makes the offset unknown statically, as for
        // an inline `TlsSlots[i]` read.
        let form = if index == Register::None {
            TebForm::ViaSelf
        } else {
            TebForm::ViaSelfIndexed
        };
        let access = self.access(instr, |_| true);
        Some(TebSite {
            rva,
            offset: instr.memory_displacement64() as u32,
            code: instr.code(),
            len: instr.len() as u8,
            segment: Segment::Gs,
            form,
            access,
            origin,
            // Known to the walk, which sets it (crate::walk).
            overlaps_decoded: false,
        })
    }

    /// What `instr` does to its memory operand whose segment `segment`
    /// accepts.
    fn access(&mut self, instr: &Instruction, segment: impl Fn(Register) -> bool) -> Access {
        let info = self.info.info(instr);
        let op = info
            .used_memory()
            .iter()
            .find(|m| segment(m.segment()))
            .map_or(OpAccess::NoMemAccess, |m| m.access());
        match op {
            OpAccess::Read | OpAccess::CondRead => Access::Read,
            OpAccess::Write | OpAccess::CondWrite => Access::Write,
            OpAccess::ReadWrite | OpAccess::ReadCondWrite => Access::ReadWrite,
            _ => Access::None,
        }
    }

    /// Moves the tracker past `instr`: starts it on `mov reg, gs:[0x30]`,
    /// stops it when the register is written, at a call (the callee may
    /// change it), or after [`SELF_WINDOW`] instructions. A conditional
    /// branch keeps it: the fall-through still holds the pointer.
    fn step(&mut self, instr: &Instruction, site: Option<&TebSite>, track: &mut SelfTracker) {
        let loads_self = site.is_some_and(|s| {
            s.segment == Segment::Gs
                && s.form == TebForm::Absolute
                && s.offset == offset::SELF
                && instr.mnemonic() == Mnemonic::Mov
                && instr.op0_kind() == OpKind::Register
        });
        if loads_self {
            track.reg = Some(instr.op0_register().full_register());
            track.left = SELF_WINDOW;
            return;
        }
        let Some(reg) = track.reg else {
            return;
        };
        let written = self.info.info(instr).used_registers().iter().any(|r| {
            r.register().full_register() == reg
                && matches!(
                    r.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                )
        });
        track.left = track.left.saturating_sub(1);
        let flows_on = matches!(
            instr.flow_control(),
            FlowControl::Next | FlowControl::ConditionalBranch
        );
        if written || track.left == 0 || !flows_on {
            track.reg = None;
        }
    }
}
