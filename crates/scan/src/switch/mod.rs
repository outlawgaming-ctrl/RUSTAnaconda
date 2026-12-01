//! Jump tables. A `switch` compiles to a bounds check, then a table of
//! 32-bit entries, each an offset from an anchor address that a `lea reg,
//! [rip+X]` loads: the image base, so entries are RVAs (MSVC), or the
//! table itself (clang):
//!
//! ```text
//! cmp    ecx, N                ; the bound: N + 1 entries
//! ja     default
//! lea    rdx, [rip+X]          ; the anchor
//! movsxd rax, ecx              ; (optional) copies of the index
//! movzx  eax, byte [rdx+rax+bytes]   ; (optional) a byte table of indices
//! mov    ecx, [rdx+rax*4+disp] ; or movsxd; disp is 0 when X is the table
//! add    rcx, rdx
//! jmp    rcx
//! ```
//!
//! The case blocks are reached only through the table, so without it they
//! would be found by the sweep alone, and the patch plan refuses sweep-only
//! sites, apart from TLS reads, which it patches as counted escape hatches.
//! [`SwitchTracker`] follows that idiom along one straight-line run
//! of the walk and hands back the table at the `jmp`. A `jmp` it leaves
//! unresolved is tried again by [`flow`], which follows the idiom across
//! the blocks of the whole function; what neither resolves stays an
//! unresolved indirect branch.

pub(crate) mod flow;

use anaconda_loader::{Executable, LoadError};
use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};

/// Instructions the tracker keeps a piece of the idiom after it last
/// changed. MSVC emits the idiom in a handful of instructions.
const WINDOW: u8 = 24;
/// Most entries a table may have. Real switches have at most a few
/// thousand cases; a larger bound is not one this module trusts.
pub(crate) const MAX_ENTRIES: u32 = 1 << 16;
/// Bytes of one table entry: an RVA.
const ENTRY_SIZE: u32 = 4;
/// The index scale of a table of RVAs.
const ENTRY_SCALE: u32 = ENTRY_SIZE;
/// Bytes of one entry of a byte table of indices, and its index scale.
const BYTE_ENTRY_SIZE: u32 = 1;
const WHAT: &str = "jump table";

/// A table the walk found a `jmp` dispatching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JumpTable {
    /// Address of the first entry.
    pub va: u64,
    /// Entries: the bound plus one.
    pub entries: u32,
    /// The address each entry is a signed offset from.
    pub anchor: u64,
}

impl JumpTable {
    /// The addresses the table's entries name, read from the file.
    pub fn targets(&self, exe: &Executable) -> Result<Vec<u64>, LoadError> {
        let rva = image_rva(exe, self.va).ok_or_else(|| LoadError::Malformed {
            what: WHAT,
            detail: format!("table at {:#x} is outside the image", self.va),
        })?;
        let bytes = exe.file_slice_at_rva(rva, (self.entries * ENTRY_SIZE) as usize, WHAT)?;
        Ok(bytes
            .chunks_exact(ENTRY_SIZE as usize)
            .map(|e| {
                let offset = i32::from_le_bytes(e.try_into().expect("4-byte entry"));
                self.anchor.wrapping_add_signed(i64::from(offset))
            })
            .collect())
    }
}

/// The RVA of `va` in `exe`, if it is inside the image.
fn image_rva(exe: &Executable, va: u64) -> Option<u32> {
    va.checked_sub(exe.image_base)
        .filter(|&rva| rva < u64::from(exe.size_of_image))
        .map(|rva| rva as u32)
}

/// A register holding a switch index, and the largest value it can hold.
pub(crate) type IndexBound = (Register, u32);

/// What the tracker knows, each piece with the register that holds it.
#[derive(Default)]
pub(crate) struct SwitchTracker {
    /// A `cmp reg, imm` whose flags the next conditional branch tests.
    compared: Option<(Register, u64)>,
    /// A register holding an anchor address, and the address.
    anchor: Option<(Register, u64)>,
    /// A register holding an index no greater than the bound.
    bounded: Option<IndexBound>,
    /// The bound the instruction just stepped past puts on its branch
    /// target (`cmp; jbe target`).
    taken: Option<IndexBound>,
    /// A register holding a table entry, and the table.
    entry: Option<(Register, JumpTable)>,
    /// A register holding the entry plus the anchor: the target.
    target: Option<(Register, JumpTable)>,
    /// Instructions left before the pieces are dropped.
    left: u8,
}

impl SwitchTracker {
    /// A tracker for a run entered by a branch that bounds an index.
    pub fn entered(bound: Option<IndexBound>) -> SwitchTracker {
        SwitchTracker {
            bounded: bound,
            left: WINDOW,
            ..SwitchTracker::default()
        }
    }

    /// The bound the instruction last stepped past puts on the index at
    /// its branch target: `jbe` and `jb` after a `cmp` branch when the
    /// index is small, often to the dispatch.
    pub fn taken(&self) -> Option<IndexBound> {
        self.taken
    }

    fn active(&self) -> bool {
        self.compared.is_some()
            || self.anchor.is_some()
            || self.bounded.is_some()
            || self.entry.is_some()
            || self.target.is_some()
    }

    /// Moves the tracker past `instr`, and hands back the table when
    /// `instr` is the `jmp` that dispatches one. `info` gives the registers
    /// `instr` writes.
    pub fn step(
        &mut self,
        exe: &Executable,
        info: &mut InstructionInfoFactory,
        instr: &Instruction,
    ) -> Option<JumpTable> {
        let compared = self.compared.take();
        self.taken = taken_bound(instr, compared);
        let flow = instr.flow_control();
        if flow == FlowControl::IndirectBranch && instr.op0_kind() == OpKind::Register {
            let reg = instr.op0_register().full_register();
            let table = self.target.filter(|&(r, _)| r == reg).map(|(_, t)| t);
            *self = SwitchTracker::default();
            return table;
        }
        if !matches!(flow, FlowControl::Next | FlowControl::ConditionalBranch) {
            *self = SwitchTracker::default();
            return None;
        }
        let effect = self.effect(exe, instr, compared);
        if flow == FlowControl::ConditionalBranch {
            // A conditional branch keeps the flags: the next one may test
            // the same `cmp` (`ja` then `jae` narrows the bound by one).
            self.compared = compared;
        }
        if effect.is_none() && !self.active() {
            return None;
        }
        // Drop each piece whose register `instr` writes, then apply what
        // `instr` itself does.
        if self.active() {
            for r in info.info(instr).used_registers() {
                if writes(r.access()) {
                    self.forget(r.register().full_register());
                }
            }
        }
        match effect {
            Some(effect) => {
                self.apply(effect);
                self.left = WINDOW;
            }
            None => {
                self.left = self.left.saturating_sub(1);
                if self.left == 0 {
                    *self = SwitchTracker::default();
                }
            }
        }
        None
    }

    /// Drops every piece held in `reg`.
    fn forget(&mut self, reg: Register) {
        if self.anchor.is_some_and(|(r, _)| r == reg) {
            self.anchor = None;
        }
        if self.bounded.is_some_and(|(r, _)| r == reg) {
            self.bounded = None;
        }
        if self.entry.is_some_and(|(r, _)| r == reg) {
            self.entry = None;
        }
        if self.target.is_some_and(|(r, _)| r == reg) {
            self.target = None;
        }
    }

    fn apply(&mut self, effect: Effect) {
        match effect {
            Effect::Compared(reg, imm) => self.compared = Some((reg, imm)),
            // Two bounds on one register both hold: keep the tighter.
            Effect::Bounded(reg, max) => {
                let max = match self.bounded {
                    Some((r, old)) if r == reg => old.min(max),
                    _ => max,
                };
                self.bounded = Some((reg, max));
            }
            Effect::Anchor(reg, va) => self.anchor = Some((reg, va)),
            Effect::Entry(reg, table) => self.entry = Some((reg, table)),
            Effect::Target(reg, table) => self.target = Some((reg, table)),
        }
    }

    /// What `instr` adds to the idiom, given the `cmp` just before it.
    fn effect(
        &self,
        exe: &Executable,
        instr: &Instruction,
        compared: Option<(Register, u64)>,
    ) -> Option<Effect> {
        let op0_reg =
            (instr.op0_kind() == OpKind::Register).then(|| instr.op0_register().full_register());
        match instr.mnemonic() {
            Mnemonic::Cmp if is_immediate(instr.op1_kind()) => {
                let imm = instr.immediate(1);
                Some(Effect::Compared(op0_reg?, imm))
            }
            // Unsigned, on the fall-through: the index is at most imm
            // (ja), below it (jae), or not imm (je: below it once a ja has
            // bounded it at imm).
            Mnemonic::Ja => {
                let (reg, imm) = compared?;
                Some(Effect::Bounded(reg, u32::try_from(imm).ok()?))
            }
            Mnemonic::Jae => {
                let (reg, imm) = compared?;
                Some(Effect::Bounded(
                    reg,
                    u32::try_from(imm.checked_sub(1)?).ok()?,
                ))
            }
            Mnemonic::Je => {
                let (reg, imm) = compared?;
                let (bounded, max) = self.bounded?;
                (bounded == reg && u64::from(max) == imm)
                    .then(|| Some(Effect::Bounded(reg, max.checked_sub(1)?)))
                    .flatten()
            }
            Mnemonic::Lea if instr.is_ip_rel_memory_operand() => {
                let va = instr.ip_rel_memory_address();
                image_rva(exe, va)?;
                Some(Effect::Anchor(op0_reg?, va))
            }
            Mnemonic::Mov | Mnemonic::Movsxd | Mnemonic::Movzx => {
                let dest = op0_reg?;
                match instr.op1_kind() {
                    // A copy of the bounded index: still bounded (an index
                    // checked unsigned to be small keeps its value when
                    // sign or zero extended).
                    OpKind::Register => {
                        let (reg, max) = self.bounded?;
                        (instr.op1_register().full_register() == reg)
                            .then_some(Effect::Bounded(dest, max))
                    }
                    OpKind::Memory => self.table_read(exe, instr, dest),
                    _ => None,
                }
            }
            // `cdqe` sign extends eax in place.
            _ if instr.code() == Code::Cdqe => {
                let (reg, max) = self.bounded?;
                (reg == Register::RAX).then_some(Effect::Bounded(reg, max))
            }
            Mnemonic::Add if instr.op1_kind() == OpKind::Register => {
                let (reg, table) = self.entry?;
                let (base, anchor) = self.anchor?;
                (op0_reg? == reg
                    && instr.op1_register().full_register() == base
                    && anchor == table.anchor)
                    .then_some(Effect::Target(reg, table))
            }
            _ => None,
        }
    }

    /// `instr` reads `[image base + bounded index * scale + disp]` into
    /// `dest`: a dword table entry, or a byte table's index into one.
    fn table_read(&self, exe: &Executable, instr: &Instruction, dest: Register) -> Option<Effect> {
        let (base, anchor) = self.anchor?;
        let (index, max) = self.bounded?;
        if instr.memory_base().full_register() != base
            || instr.memory_index().full_register() != index
        {
            return None;
        }
        let va = anchor.wrapping_add(instr.memory_displacement64());
        let entries = max.checked_add(1).filter(|&n| n <= MAX_ENTRIES)?;
        match (
            instr.memory_size().size() as u32,
            instr.memory_index_scale(),
        ) {
            (ENTRY_SIZE, ENTRY_SCALE) => Some(Effect::Entry(
                dest,
                JumpTable {
                    va,
                    entries,
                    anchor,
                },
            )),
            (BYTE_ENTRY_SIZE, BYTE_ENTRY_SIZE) if instr.mnemonic() == Mnemonic::Movzx => {
                let max = byte_table_max(exe, va, entries)?;
                Some(Effect::Bounded(dest, u32::from(max)))
            }
            _ => None,
        }
    }
}

/// One step of the idiom.
#[derive(Clone, Copy)]
enum Effect {
    Compared(Register, u64),
    Bounded(Register, u32),
    Anchor(Register, u64),
    Entry(Register, JumpTable),
    Target(Register, JumpTable),
}

/// Whether a register used with `access` is written.
fn writes(access: OpAccess) -> bool {
    matches!(
        access,
        OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

/// The largest of the `entries` bytes of a byte table of indices at `va`,
/// if they can all be read: the bound on the index they give.
fn byte_table_max(exe: &Executable, va: u64, entries: u32) -> Option<u8> {
    let bytes = exe
        .file_slice_at_rva(image_rva(exe, va)?, entries as usize, WHAT)
        .ok()?;
    bytes.iter().copied().max()
}

fn is_immediate(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}

/// The bound a `jbe`/`jb` after `cmp reg, imm` puts on its target.
fn taken_bound(instr: &Instruction, compared: Option<(Register, u64)>) -> Option<IndexBound> {
    let (reg, imm) = compared?;
    let max = match instr.mnemonic() {
        Mnemonic::Jbe => imm,
        Mnemonic::Jb => imm.checked_sub(1)?,
        _ => return None,
    };
    Some((reg, u32::try_from(max).ok()?))
}
