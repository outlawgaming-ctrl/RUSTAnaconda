//! Compact site records. The walk keeps these, never decoded instruction
//! objects: each holds the RVA, the length and iced's `Code` (two bytes,
//! from which the mnemonic, operands' shape and cpuid features follow), so
//! the patch plan (PR 4) can check the bytes at `rva..rva + len` and plan a
//! rewrite of the same length.

use iced_x86::{Code, FlowControl, Instruction};

/// How a site was reached. The patch plan trusts only sites found by
/// recursive descent from a seed (or confirmed by the DVRT): a site the
/// linear sweep found may be data decoded as code. Descent follows direct
/// branches, `lea reg, [rip+code]` (an address taken without a
/// relocation) and jump tables it resolves (`crate::switch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Origin {
    /// Reached by following control flow from a seed.
    Descent,
    /// Found only by the linear sweep of a function's range, or by
    /// following control flow from code the sweep found.
    Sweep,
}

/// A pair of values, one per [`Origin`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByOrigin<T> {
    /// The value for [`Origin::Descent`].
    pub descent: T,
    /// The value for [`Origin::Sweep`].
    pub sweep: T,
}

impl<T> ByOrigin<T> {
    /// The value for `origin`.
    pub fn get(&self, origin: Origin) -> &T {
        match origin {
            Origin::Descent => &self.descent,
            Origin::Sweep => &self.sweep,
        }
    }

    /// The value for `origin`, to change.
    pub fn get_mut(&mut self, origin: Origin) -> &mut T {
        match origin {
            Origin::Descent => &mut self.descent,
            Origin::Sweep => &mut self.sweep,
        }
    }
}

impl ByOrigin<u64> {
    /// Both values added.
    pub fn total(&self) -> u64 {
        self.descent + self.sweep
    }
}

/// The segment register of a TEB access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Segment {
    /// `fs:`, which x64 Windows code does not use.
    Fs,
    /// `gs:`, the x64 TEB.
    Gs,
}

/// How a TEB access addresses the TEB.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TebForm {
    /// `seg:[disp32]`, such as `mov rax, gs:[0x58]`: the offset is the
    /// displacement, and a rewrite of the displacement keeps the length.
    Absolute,
    /// `seg:[moffs64]` or a sign-extended `seg:[disp32]` whose address does
    /// not fit in 32 bits: no TEB field is there, whatever the low bits say.
    FarAbsolute,
    /// `seg:[reg+disp]`: the offset depends on a register.
    BaseDisp,
    /// `seg:[base+index*scale+disp]`.
    Indexed,
    /// `seg:[rip+disp]`, which names an image address, not a TEB field.
    RipRelative,
    /// A string instruction (`movs`, `lods` ...) with a segment override.
    String,
    /// `[reg+disp]` with no segment, where `reg` was loaded from the TEB's
    /// own address (`gs:[0x30]`) a few instructions before: a TEB field
    /// read the TLS rewrite cannot see.
    ViaSelf,
    /// `[base+index*scale+disp]` with no segment, where the base or index
    /// was loaded from the TEB's own address: an inline `TlsSlots[i]` read
    /// and the like, whose offset is not known statically.
    ViaSelfIndexed,
}

/// What a TEB access does to the memory it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Access {
    /// Reads it.
    Read,
    /// Writes it.
    Write,
    /// Reads and writes it.
    ReadWrite,
    /// Neither (`lea`, a prefetch hint).
    None,
}

/// A TEB access: a memory operand through `gs:` or `fs:`, or through the
/// TEB's own address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TebSite {
    /// RVA of the instruction.
    pub rva: u32,
    /// The displacement: the TEB offset for [`TebForm::Absolute`] and
    /// [`TebForm::ViaSelf`]; 0 for strings; the low 32 bits otherwise.
    pub offset: u32,
    /// The instruction.
    pub code: Code,
    /// Bytes of the instruction.
    pub len: u8,
    /// The segment, `gs` for [`TebForm::ViaSelf`] and
    /// [`TebForm::ViaSelfIndexed`].
    pub segment: Segment,
    /// How the operand addresses the TEB.
    pub form: TebForm,
    /// What the instruction does to the memory.
    pub access: Access,
    /// How the site was reached.
    pub origin: Origin,
    /// Whether a byte after the instruction's first was already inside an
    /// instruction decoded before it: the bytes decode two ways, and at
    /// most one of them is code. Descent decodes before the sweep, so a
    /// sweep site with it set runs into code descent may have proved.
    pub overlaps_decoded: bool,
}

/// An instruction that needs a cpuid feature outside the baseline
/// ([`crate::isa::is_baseline`]). `code.cpuid_features()` lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsaSite {
    /// RVA of the instruction.
    pub rva: u32,
    /// The instruction.
    pub code: Code,
    /// Bytes of the instruction.
    pub len: u8,
    /// How the site was reached.
    pub origin: Origin,
    /// Bytes from the site's start, at most [`TARGET_WINDOW`], before the
    /// next byte any branch, jump table, seed or taken address names: how
    /// far a patch at the site may reach without cutting under a jump
    /// into it. Every byte of a window with no such target counts.
    pub target_free: u8,
}

/// How far past an ISA site [`IsaSite::target_free`] looks: the most bytes
/// a patch there takes (a `jmp rel32` needs 5, and the instructions it
/// covers end within one maximal instruction of that).
pub const TARGET_WINDOW: u8 = 16;

/// What a special instruction is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpecialKind {
    /// `syscall`: a direct system call, which bypasses the import table.
    Syscall,
    /// `sysenter`.
    Sysenter,
    /// `int 29h`: `__fastfail`, which ends the process.
    FastFail,
    /// `int3` that is not padding (`__debugbreak`).
    Int3,
    /// Any other `int n`.
    Int(u8),
    /// An instruction user mode may not run (iced's privileged list:
    /// CPL 0 instructions and the IOPL ones).
    Privileged,
    /// `cpuid`: native, census only (the console's answers differ).
    Cpuid,
    /// `rdtsc`: native, census only.
    Rdtsc,
    /// `rdtscp`: native, census only.
    Rdtscp,
    /// `xgetbv`: native, census only.
    Xgetbv,
}

/// The `int` vector of `__fastfail`.
pub const FAST_FAIL_VECTOR: u8 = 0x29;

impl SpecialKind {
    /// The kind of `instr`, if it is special. `int3_padding` says whether
    /// an `int3` there is padding, which is not special.
    pub fn of(instr: &Instruction, int3_padding: bool) -> Option<SpecialKind> {
        Some(match instr.code() {
            Code::Syscall => SpecialKind::Syscall,
            Code::Sysenter => SpecialKind::Sysenter,
            Code::Int3 if int3_padding => return None,
            Code::Int3 => SpecialKind::Int3,
            Code::Int_imm8 if instr.immediate8() == FAST_FAIL_VECTOR => SpecialKind::FastFail,
            Code::Int_imm8 => SpecialKind::Int(instr.immediate8()),
            Code::Cpuid => SpecialKind::Cpuid,
            Code::Rdtsc => SpecialKind::Rdtsc,
            Code::Rdtscp => SpecialKind::Rdtscp,
            Code::Xgetbv => SpecialKind::Xgetbv,
            _ if instr.is_privileged() => SpecialKind::Privileged,
            _ => return None,
        })
    }
}

/// A special instruction: a system call, a trap, a privileged instruction
/// or one whose answer differs on the console.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialSite {
    /// RVA of the instruction.
    pub rva: u32,
    /// The instruction.
    pub code: Code,
    /// Bytes of the instruction.
    pub len: u8,
    /// What it is.
    pub kind: SpecialKind,
    /// How the site was reached.
    pub origin: Origin,
}

/// How code reaches an import slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IatKind {
    /// `call [rip+slot]`.
    Call,
    /// `jmp [rip+slot]`: a tail call, or an import thunk.
    Jmp,
    /// `mov reg, [rip+slot]`: the import's address, called later.
    Load,
    /// `call rel32` to an import thunk (`jmp [rip+slot]`).
    CallViaThunk,
    /// `jmp rel32` to an import thunk.
    JmpViaThunk,
}

impl IatKind {
    /// Whether the site names the slot itself (`[rip+slot]`), as a DVRT
    /// import fix-up does.
    pub fn is_direct(self) -> bool {
        matches!(self, IatKind::Call | IatKind::Jmp)
    }
}

/// Code that reaches an import slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IatSite {
    /// RVA of the instruction.
    pub rva: u32,
    /// RVA of the import slot.
    pub slot_rva: u32,
    /// Bytes of the instruction.
    pub len: u8,
    /// How it reaches the slot.
    pub kind: IatKind,
    /// How the site was reached.
    pub origin: Origin,
}

/// How an indirect branch that is not an import site transfers control.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BranchKind {
    /// `call reg` or `call [mem]`.
    Call,
    /// `jmp reg` or `jmp [mem]` the walk did not resolve.
    Jmp,
    /// `jmp reg` dispatching a jump table the walk resolved and walked.
    SwitchJmp,
}

/// An indirect call or jump that is not an import site: what the DVRT's
/// INDIR_CONTROL_TRANSFER and SWITCHABLE_BRANCH fix-ups are checked
/// against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BranchSite {
    /// RVA of the instruction.
    pub rva: u32,
    /// Bytes of the instruction.
    pub len: u8,
    /// How it transfers control.
    pub kind: BranchKind,
    /// How the site was reached.
    pub origin: Origin,
}

/// Bytes that did not decode as an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failure {
    /// RVA of the first byte.
    pub rva: u32,
    /// How the walk got there.
    pub origin: Origin,
    /// Whether it is inside a function's range in the exception table.
    pub in_function: bool,
}

/// Decode failures: counted, and the first few listed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Failures {
    /// Failures inside a function's range, by origin.
    pub in_functions: ByOrigin<u64>,
    /// Failures outside every function's range, by origin.
    pub outside_functions: ByOrigin<u64>,
    /// The first failures, at most [`crate::Caps::failures_listed`].
    pub listed: Vec<Failure>,
}

/// Every site the walk found, in the order it found them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sites {
    /// TEB accesses.
    pub teb: Vec<TebSite>,
    /// Instructions needing an extension outside the baseline.
    pub isa: Vec<IsaSite>,
    /// System, trap, privileged and census-only instructions.
    pub special: Vec<SpecialSite>,
    /// Code reaching an import slot.
    pub iat: Vec<IatSite>,
    /// Indirect calls and jumps that are not import sites.
    pub branches: Vec<BranchSite>,
    /// Bytes that did not decode.
    pub failures: Failures,
}

/// Whether the instruction before an `int3` makes it padding: nothing
/// falls through into it, or it follows a call (compilers pad after a call
/// that does not return).
pub(crate) fn ends_fallthrough(flow: FlowControl) -> bool {
    matches!(
        flow,
        FlowControl::Call
            | FlowControl::IndirectCall
            | FlowControl::UnconditionalBranch
            | FlowControl::IndirectBranch
            | FlowControl::Return
            | FlowControl::Interrupt
            | FlowControl::Exception
    )
}
