//! Jump tables whose pieces the straight-line [`super::SwitchTracker`]
//! cannot see together: the anchor loaded in the function's prologue and
//! kept in a callee-saved register across loops and calls, an index copied
//! before the `cmp` that bounds it, an index bounded by an `and` mask
//! instead of a `cmp`:
//!
//! ```text
//! lea    r12, [rip+table]      ; in the prologue
//! ...                          ; loops, calls, other blocks
//! mov    eax, ebp              ; a copy, made before the bound
//! cmp    ebp, 0x28             ; or: and r12d, 0xf
//! ja     default
//! movsxd rax, dword [r12+rax*4]
//! add    rax, r12
//! jmp    rax
//! ```
//!
//! [`analyse`] runs a forward data flow over one function of the exception
//! table, from its start, through its own branches and the tables it
//! resolves, to a fixed point: at a join, a fact holds only if it holds on
//! every way in. It knows, per general register, an exact address a `lea
//! reg, [rip+X]` loaded, an upper bound on an unsigned value, or a table
//! entry and its sum with the anchor; and which registers hold the same
//! value. A bound comes only from a branch on a `cmp` with an immediate or
//! from an `and` mask, never from a guess. A call keeps the registers the
//! Windows x64 ABI makes the callee preserve and forgets the rest.
//!
//! A table is resolved only when every entry can be read and lands inside
//! the same function; otherwise none of it is used. The analysis follows
//! the tables the walk resolved too. Nothing is known where control enters
//! the function: at its start, and at a byte the walk saw a seed, call,
//! `lea` or another function's branch reach. Ways in the walk never saw
//! (an unresolved indirect branch elsewhere) are assumed not to land inside
//! a function other than at its start. That does not hold for an indirect
//! jump of the function's own that neither the walk nor the analysis
//! resolved, such as a table it refused: unless it is marked as a tail
//! call, it may land anywhere in the function, so nothing is resolved in
//! a function that holds one.

use super::{
    byte_table_max, image_rva, is_immediate, writes, JumpTable, BYTE_ENTRY_SIZE, ENTRY_SCALE,
    MAX_ENTRIES,
};
use crate::code::CodeMap;
use crate::walk::{BITNESS, DECODER_OPTIONS};
use anaconda_loader::pdata::RuntimeFunction;
use anaconda_loader::Executable;
use iced_x86::{
    Code, Decoder, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpKind, Register,
};
use std::collections::hash_map::Entry as Slot;
use std::collections::{HashMap, HashSet};

/// General registers, by x64 register number.
const GPRS: usize = 16;
/// The largest value a 32-bit register write leaves in its 64-bit register.
const U32_MAX: u64 = u32::MAX as u64;
/// The largest non-negative 32-bit signed value: sign extension keeps it.
const I32_MAX: u64 = i32::MAX as u64;
/// The largest value of an 8-bit and a 16-bit zero extension.
const U8_MAX: u64 = u8::MAX as u64;
const U16_MAX: u64 = u16::MAX as u64;
/// Registers a call may change, by the Windows x64 ABI.
const VOLATILE: [Register; 7] = [
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::R8,
    Register::R9,
    Register::R10,
    Register::R11,
];
/// Registers that name bits 8 to 15 of another.
const HIGH_BYTES: [Register; 4] = [Register::AH, Register::BH, Register::CH, Register::DH];
/// The opcode of an indirect `jmp` (`FF /4`), and its ModRM reg field.
const INDIRECT_JMP: u8 = 0xff;
const MODRM_REG: u8 = 0x38;
const JMP_REG_FIELD: u8 = 4 << 3;
/// A REX prefix with W set, under the mask that ignores R, X and B.
const REX_W_MASK: u8 = 0xf8;
const REX_W: u8 = 0x48;

/// What the analysis made of one `jmp reg` it found dispatching a table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Resolution {
    /// Every entry checked out: the table and the addresses it names.
    Table(JumpTable, Vec<u64>),
    /// The idiom named a table, but an entry could not be read, was out of
    /// range for its load, or left the function.
    Refused,
}

/// What [`analyse`] found in one function.
pub(crate) enum Analysis {
    /// The fixed point, with each `jmp` that dispatches a table, by RVA.
    Done(HashMap<u32, Resolution>),
    /// A `jmp` goes where neither the walk nor the analysis can tell,
    /// inside the function as far as anyone knows: no bound found in the
    /// function holds, so only the tables refused, by RVA, are kept.
    UnknownJump(HashMap<u32, Resolution>),
    /// More instruction visits than the cap allowed: nothing resolved.
    OverCap,
}

/// What the walk knows of the ways into code, besides falling through.
pub(crate) struct Arrivals<'k> {
    /// Bytes control may reach from outside their function's own jumps.
    pub outside: &'k HashSet<u32>,
    /// The RVAs each resolved jump table's `jmp` (by RVA) goes to.
    pub tables: &'k HashMap<u32, Vec<u32>>,
}

/// Resolves the jump tables of function `f` of `exe`, decoding from
/// `code`, in at most `max_visits` instruction visits.
pub(crate) fn analyse(
    exe: &Executable,
    code: &CodeMap,
    f: &RuntimeFunction,
    known: &Arrivals,
    max_visits: usize,
) -> Analysis {
    let mut flow = Flow {
        exe,
        code,
        tables: known.tables,
        begin: f.begin,
        end: f.end,
        info: InstructionInfoFactory::new(),
        decoded: HashMap::new(),
        visits_left: max_visits,
    };
    // Every other way in the walk knows is a jump or table of the
    // function's own, which the analysis follows as well, since it decodes
    // at least what the walk decoded from each place it starts.
    let roots: Vec<u32> = code
        .targets_in(f.begin, f.end)
        .into_iter()
        .filter(|rva| known.outside.contains(rva))
        .chain([f.begin])
        .collect();
    let Some(states) = flow.fixed_point(&roots) else {
        return Analysis::OverCap;
    };
    let mut resolutions = flow.resolutions(&states);
    if flow.reaches_unknown_jump(&states, &resolutions) {
        resolutions.retain(|_, r| *r == Resolution::Refused);
        Analysis::UnknownJump(resolutions)
    } else {
        Analysis::Done(resolutions)
    }
}

/// A table entry a register holds, and how it was loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Load {
    table: JumpTable,
    /// `mov r32, [..]`: the entry is zero extended, so only entries the
    /// sign extension [`JumpTable::targets`] reads the same way are valid.
    zero_extended: bool,
}

/// What is known of one register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Unknown,
    /// Exactly this address, from `lea reg, [rip+X]`.
    Addr(u64),
    /// An unsigned value no greater than this.
    Max(u64),
    /// An entry of this table.
    Entry(Load),
    /// The entry plus the table's anchor: where the switch goes.
    Target(Load),
}

impl Value {
    /// What holds on both ways into a join.
    fn meet(self, other: Value) -> Value {
        match (self, other) {
            (a, b) if a == b => a,
            (Value::Max(a), Value::Max(b)) => Value::Max(a.max(b)),
            _ => Value::Unknown,
        }
    }

    /// The bound, if the value is known to be at most `limit`.
    fn max_within(self, limit: u64) -> Option<u64> {
        match self {
            Value::Max(m) if m <= limit => Some(m),
            _ => None,
        }
    }
}

/// A `cmp reg, imm` whose flags are still live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Compare {
    reg: usize,
    imm: u64,
    /// Width of the compare: the bound holds for the whole register only
    /// when its bits above this width are known to be zero.
    bits: u32,
}

/// What is known before one instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    values: [Value; GPRS],
    /// Registers holding the same 64-bit value share a class, named by its
    /// lowest register number.
    class: [u8; GPRS],
    flags: Option<Compare>,
}

impl State {
    fn unknown() -> State {
        State {
            values: [Value::Unknown; GPRS],
            class: std::array::from_fn(|i| i as u8),
            flags: None,
        }
    }

    /// Keeps only what also holds in `other`; whether anything changed.
    fn meet(&mut self, other: &State) -> bool {
        let before = self.clone();
        for (v, &o) in self.values.iter_mut().zip(&other.values) {
            *v = v.meet(o);
        }
        // Two registers stay together only if they are together on both
        // ways in.
        let mine = before.class;
        for i in 0..GPRS {
            let first = (0..GPRS)
                .find(|&j| mine[j] == mine[i] && other.class[j] == other.class[i])
                .expect("i itself matches");
            self.class[i] = first as u8;
        }
        if self.flags != other.flags {
            self.flags = None;
        }
        *self != before
    }

    /// Takes `reg` out of its class, keeping the class's name its lowest
    /// remaining member.
    fn detach(&mut self, reg: usize) {
        let old = self.class[reg];
        self.class[reg] = reg as u8;
        if let Some(first) = (0..GPRS).find(|&i| i != reg && self.class[i] == old) {
            for (i, class) in self.class.iter_mut().enumerate() {
                if i != reg && *class == old {
                    *class = first as u8;
                }
            }
        }
    }

    /// `reg` now holds `value`, unrelated to any other register.
    fn set(&mut self, reg: usize, value: Value) {
        self.detach(reg);
        self.values[reg] = value;
        if self.flags.is_some_and(|c| c.reg == reg) {
            self.flags = None;
        }
    }

    /// `dst` now holds what `src` holds.
    fn copy(&mut self, dst: usize, src: usize) {
        self.set(dst, self.values[src]);
        let old = self.class[src];
        let name = old.min(dst as u8);
        for (i, class) in self.class.iter_mut().enumerate() {
            if i == dst || *class == old {
                *class = name;
            }
        }
    }

    /// Every register of `reg`'s class is at most `max`, given a compare
    /// of `bits` bits: kept only where the bits above are known zero.
    fn bound(&mut self, reg: usize, max: u64, bits: u32) {
        let limit = width_max(bits);
        let value = self.values[reg];
        let narrowed = match value {
            Value::Max(m) if m <= limit => Value::Max(m.min(max)),
            Value::Unknown if bits == u64::BITS => Value::Max(max),
            _ => return,
        };
        let class = self.class[reg];
        for (value, &c) in self.values.iter_mut().zip(&self.class) {
            if c == class {
                *value = narrowed;
            }
        }
    }

    /// A call: the volatile registers and the flags are gone.
    fn call(&mut self) {
        for reg in VOLATILE {
            if let Some(r) = gpr(reg) {
                self.set(r, Value::Unknown);
            }
        }
        self.flags = None;
    }
}

/// The largest value `bits` bits hold.
fn width_max(bits: u32) -> u64 {
    if bits >= u64::BITS {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// The x64 number of the 64-bit register `reg` is part of, if it is a
/// general register.
fn gpr(reg: Register) -> Option<usize> {
    let full = reg.full_register();
    full.is_gpr64().then(|| full.number())
}

/// What one instruction does to the state, beyond forgetting what it
/// writes.
enum Effect {
    Set(usize, Value),
    /// `dst` gets `src`'s value; `dst == src` keeps it as it is.
    Copy {
        dst: usize,
        src: usize,
    },
    Flags(Compare),
}

struct Flow<'e, 'a, 'c> {
    exe: &'e Executable<'a>,
    code: &'c CodeMap<'a>,
    /// Tables the walk resolved, followed where the analysis cannot
    /// resolve them itself.
    tables: &'c HashMap<u32, Vec<u32>>,
    begin: u32,
    end: u32,
    info: InstructionInfoFactory,
    decoded: HashMap<u32, Option<Instruction>>,
    visits_left: usize,
}

impl Flow<'_, '_, '_> {
    /// The state before every instruction reached from `roots`, with
    /// nothing known at each root. `None` past the visit cap.
    fn fixed_point(&mut self, roots: &[u32]) -> Option<HashMap<u32, State>> {
        let mut states: HashMap<u32, State> = HashMap::new();
        let mut work = Vec::new();
        for &rva in roots {
            states.insert(rva, State::unknown());
            work.push(rva);
        }
        while let Some(rva) = work.pop() {
            self.visits_left = self.visits_left.checked_sub(1)?;
            let state = states[&rva].clone();
            let (next, _) = self.successors(rva, &state);
            for (to, s) in next {
                match states.entry(to) {
                    Slot::Vacant(v) => {
                        v.insert(s);
                        work.push(to);
                    }
                    Slot::Occupied(mut o) => {
                        if o.get_mut().meet(&s) {
                            work.push(to);
                        }
                    }
                }
            }
        }
        Some(states)
    }

    /// The tables the `jmp`s dispatch at the fixed point.
    fn resolutions(&mut self, states: &HashMap<u32, State>) -> HashMap<u32, Resolution> {
        states
            .iter()
            .filter_map(|(&rva, state)| Some((rva, self.successors(rva, state).1?)))
            .collect()
    }

    /// Whether an indirect `jmp` is reached whose targets are not known
    /// and which is not a tail call.
    fn reaches_unknown_jump(
        &mut self,
        states: &HashMap<u32, State>,
        resolutions: &HashMap<u32, Resolution>,
    ) -> bool {
        states.keys().any(|&rva| {
            let resolved = matches!(resolutions.get(&rva), Some(Resolution::Table(..)))
                || self.tables.contains_key(&rva);
            !resolved
                && self.decode(rva).is_some_and(|instr| {
                    instr.flow_control() == FlowControl::IndirectBranch
                        && !self.tail_call(rva, &instr)
                })
        })
    }

    /// Whether the indirect `jmp` `instr` at `rva` has a REX.W prefix:
    /// the Windows x64 unwinder reads `rex.w jmp` as the end of an
    /// epilogue, a tail call out of the function, and compilers emit it
    /// for nothing else (a switch's `jmp` has none).
    fn tail_call(&self, rva: u32, instr: &Instruction) -> bool {
        let Some((section, off)) = self.code.locate(rva) else {
            return false;
        };
        let Some(bytes) = self.code.sections[section].data.get(off..off + instr.len()) else {
            return false;
        };
        // Prefixes and REX are never 0xff, so the first is the opcode.
        let Some(op) = bytes.iter().position(|&b| b == INDIRECT_JMP) else {
            return false;
        };
        let rex_w = op
            .checked_sub(1)
            .is_some_and(|i| bytes[i] & REX_W_MASK == REX_W);
        let jmp = bytes
            .get(op + 1)
            .is_some_and(|&modrm| modrm & MODRM_REG == JMP_REG_FIELD);
        rex_w && jmp
    }

    /// The instruction at `rva`, or `None` where it does not decode or is
    /// outside the code's file data.
    fn decode(&mut self, rva: u32) -> Option<Instruction> {
        let code = self.code;
        let base = self.exe.image_base;
        *self.decoded.entry(rva).or_insert_with(|| {
            let (section, off) = code.locate(rva)?;
            let data = code.sections[section].data.get(off..)?;
            let mut decoder =
                Decoder::with_ip(BITNESS, data, base + u64::from(rva), DECODER_OPTIONS);
            let instr = decoder.decode();
            (!instr.is_invalid()).then_some(instr)
        })
    }

    /// Where control goes from `rva` entered with `state`, each with the
    /// state it arrives with, and the table a `jmp` there dispatches.
    fn successors(&mut self, rva: u32, state: &State) -> (Vec<(u32, State)>, Option<Resolution>) {
        let Some(instr) = self.decode(rva) else {
            return (Vec::new(), None);
        };
        let next = rva + instr.len() as u32;
        let mut out = state.clone();
        let mut to = Vec::new();
        let mut resolution = None;
        match instr.flow_control() {
            FlowControl::Next => {
                self.transfer(&mut out, &instr);
                to.push((next, out));
            }
            FlowControl::Call | FlowControl::IndirectCall => {
                self.transfer(&mut out, &instr);
                out.call();
                to.push((next, out));
            }
            // Whether an interrupt returns is not always known (an `int3`
            // may be padding or a breakpoint): assume it does, so no way
            // into the code after it is missed.
            FlowControl::Interrupt => {
                self.transfer(&mut out, &instr);
                to.push((next, out));
            }
            FlowControl::ConditionalBranch | FlowControl::XbeginXabortXend => {
                let compared = out.flags;
                self.transfer(&mut out, &instr);
                let mut taken = out.clone();
                if let Some(c) = compared {
                    branch_bounds(&instr, c, &mut taken, &mut out);
                }
                if let Some(target) = self.near_target(&instr) {
                    to.push((target, taken));
                }
                to.push((next, out));
            }
            FlowControl::UnconditionalBranch => {
                if let Some(target) = self.near_target(&instr) {
                    to.push((target, out));
                }
            }
            FlowControl::IndirectBranch => {
                let held = (instr.op0_kind() == OpKind::Register)
                    .then(|| gpr(instr.op0_register()))
                    .flatten()
                    .map(|r| state.values[r]);
                if let Some(Value::Target(load)) = held {
                    resolution = Some(self.check(load));
                }
                match &resolution {
                    Some(Resolution::Table(_, targets)) => {
                        for &va in targets {
                            // Checked to be inside the function.
                            to.push(((va - self.exe.image_base) as u32, out.clone()));
                        }
                    }
                    _ => {
                        let walked = self.tables.get(&rva).into_iter().flatten();
                        to.extend(walked.map(|&t| (t, out.clone())));
                    }
                }
            }
            FlowControl::Return | FlowControl::Exception => {}
        }
        to.retain(|&(t, _)| (self.begin..self.end).contains(&t));
        (to, resolution)
    }

    /// The RVA of `instr`'s direct branch target, if it has one.
    fn near_target(&self, instr: &Instruction) -> Option<u32> {
        (instr.op0_kind() == OpKind::NearBranch64)
            .then(|| image_rva(self.exe, instr.near_branch_target()))
            .flatten()
    }

    /// The table `load` names, if every entry is readable, valid for its
    /// load and inside the function.
    fn check(&self, load: Load) -> Resolution {
        let table = load.table;
        let Ok(targets) = table.targets(self.exe) else {
            return Resolution::Refused;
        };
        let valid = targets.iter().all(|&va| {
            let offset = va.wrapping_sub(table.anchor);
            let fits_load = !load.zero_extended || offset <= I32_MAX;
            fits_load
                && image_rva(self.exe, va).is_some_and(|rva| (self.begin..self.end).contains(&rva))
        });
        if valid {
            Resolution::Table(table, targets)
        } else {
            Resolution::Refused
        }
    }

    /// Moves `state` past `instr` (not its branch).
    fn transfer(&mut self, state: &mut State, instr: &Instruction) {
        let effect = self.effect(state, instr);
        let kept = match effect {
            Some(Effect::Copy { dst, src }) if dst == src => Some(dst),
            _ => None,
        };
        // iced names a 32-bit destination by its 64-bit register, as the
        // write zero extends it.
        let dst32 = (instr.op0_kind() == OpKind::Register && instr.op0_register().is_gpr32())
            .then(|| gpr(instr.op0_register()))
            .flatten();
        for used in self.info.info(instr).used_registers() {
            let written = writes(used.access());
            let Some(r) = gpr(used.register()).filter(|&r| written && Some(r) != kept) else {
                continue;
            };
            let value = if Some(r) == dst32 {
                Value::Max(U32_MAX)
            } else {
                Value::Unknown
            };
            state.set(r, value);
        }
        if instr.rflags_modified() != 0 {
            state.flags = None;
        }
        match effect {
            Some(Effect::Set(r, v)) => state.set(r, v),
            Some(Effect::Copy { dst, src }) if dst != src => state.copy(dst, src),
            Some(Effect::Flags(c)) => state.flags = Some(c),
            _ => {}
        }
    }

    /// What `instr` adds to `state`, read before its writes.
    fn effect(&self, state: &State, instr: &Instruction) -> Option<Effect> {
        if instr.code() == Code::Cdqe {
            // Sign extends eax in place: a small value stays as it is.
            let rax = gpr(Register::RAX)?;
            state.values[rax].max_within(I32_MAX)?;
            return Some(Effect::Copy { dst: rax, src: rax });
        }
        // A high byte register is not the low bits of its register.
        let op_reg = |i: u32| {
            (instr.op_kind(i) == OpKind::Register)
                .then(|| instr.op_register(i))
                .filter(|r| !HIGH_BYTES.contains(r))
        };
        let dst_reg = op_reg(0)?;
        let dst = gpr(dst_reg)?;
        let dst_bits = dst_reg.size() as u32 * 8;
        let src_reg = op_reg(1);
        let src = src_reg.and_then(gpr);
        let src_value = src.map(|s| state.values[s]);
        match instr.mnemonic() {
            Mnemonic::Lea if instr.is_ip_rel_memory_operand() && dst_reg.is_gpr64() => {
                let va = instr.ip_rel_memory_address();
                image_rva(self.exe, va)?;
                Some(Effect::Set(dst, Value::Addr(va)))
            }
            Mnemonic::Mov => match (src_reg, instr.op1_kind()) {
                (Some(s), _) if dst_reg.is_gpr64() && s.is_gpr64() => {
                    Some(Effect::Copy { dst, src: src? })
                }
                // A 32-bit copy of a value that fits in 32 bits is the
                // same 64-bit value.
                (Some(s), _) if dst_reg.is_gpr32() && s.is_gpr32() => {
                    src_value?.max_within(U32_MAX)?;
                    Some(Effect::Copy { dst, src: src? })
                }
                (None, OpKind::Memory) if dst_reg.is_gpr32() => {
                    self.table_read(state, instr, dst, true)
                }
                _ => None,
            },
            // Only a 64-bit destination sign extends.
            Mnemonic::Movsxd if dst_reg.is_gpr64() => match instr.op1_kind() {
                OpKind::Register => {
                    src_value?.max_within(I32_MAX)?;
                    Some(Effect::Copy { dst, src: src? })
                }
                OpKind::Memory => self.table_read(state, instr, dst, false),
                _ => None,
            },
            // A 16-bit destination keeps the register's upper bits.
            Mnemonic::Movzx if dst_bits >= u32::BITS => {
                let width = match instr.memory_size().size() {
                    0 => src_reg?.size(),
                    n => n,
                };
                let limit = if width == 1 { U8_MAX } else { U16_MAX };
                match src_value {
                    Some(v) if v.max_within(limit).is_some() => {
                        Some(Effect::Copy { dst, src: src? })
                    }
                    Some(_) => Some(Effect::Set(dst, Value::Max(limit))),
                    None if width == 1 => self
                        .byte_table_read(state, instr)
                        .or(Some(Value::Max(limit)))
                        .map(|v| Effect::Set(dst, v)),
                    None => Some(Effect::Set(dst, Value::Max(limit))),
                }
            }
            Mnemonic::And if is_immediate(instr.op1_kind()) => {
                let imm = instr.immediate(1);
                let old = state.values[dst];
                // The immediate is sign extended to the destination: a
                // negative 64-bit mask bounds by its own large value.
                let mask = match dst_bits {
                    32 => imm & U32_MAX,
                    64 => imm,
                    // Bits above an 8 or 16-bit destination stay as they were.
                    _ => return None,
                };
                let max = old
                    .max_within(width_max(dst_bits))
                    .map_or(mask, |m| m.min(mask));
                Some(Effect::Set(dst, Value::Max(max)))
            }
            Mnemonic::Add if dst_reg.is_gpr64() && src_reg.is_some_and(Register::is_gpr64) => {
                let target = match (state.values[dst], src_value?) {
                    (Value::Entry(l), Value::Addr(a)) | (Value::Addr(a), Value::Entry(l))
                        if a == l.table.anchor =>
                    {
                        l
                    }
                    _ => return None,
                };
                Some(Effect::Set(dst, Value::Target(target)))
            }
            // A negative immediate comes sign extended past the compare's
            // width: a larger bound than the compare's, which still holds.
            Mnemonic::Cmp if is_immediate(instr.op1_kind()) => Some(Effect::Flags(Compare {
                reg: dst,
                imm: instr.immediate(1),
                bits: dst_bits,
            })),
            _ => None,
        }
    }

    /// The base and index registers of `instr`'s memory operand, if it is
    /// `[base + index * scale + disp]` with an anchor in `base`, a bounded
    /// index and no segment override; with the anchor and the entries.
    fn table_operand(&self, state: &State, instr: &Instruction) -> Option<(u64, u32)> {
        if instr.segment_prefix() != Register::None
            || !instr.memory_base().is_gpr64()
            || !instr.memory_index().is_gpr64()
        {
            return None;
        }
        let Value::Addr(anchor) = state.values[gpr(instr.memory_base())?] else {
            return None;
        };
        let max = state.values[gpr(instr.memory_index())?].max_within(u64::from(MAX_ENTRIES))?;
        let entries = u32::try_from(max + 1).ok().filter(|&n| n <= MAX_ENTRIES)?;
        Some((anchor, entries))
    }

    /// `instr` loads a dword table entry into `dst`. Its callers pass
    /// only loads that read a dword (`mov r32` and `movsxd r64`), so the
    /// scale is what says the entries are dwords.
    fn table_read(
        &self,
        state: &State,
        instr: &Instruction,
        dst: usize,
        zero_extended: bool,
    ) -> Option<Effect> {
        let (anchor, entries) = self.table_operand(state, instr)?;
        if instr.memory_index_scale() != ENTRY_SCALE {
            return None;
        }
        let table = JumpTable {
            va: anchor.wrapping_add(instr.memory_displacement64()),
            entries,
            anchor,
        };
        Some(Effect::Set(
            dst,
            Value::Entry(Load {
                table,
                zero_extended,
            }),
        ))
    }

    /// `movzx r32, byte [anchor + index + disp]`: a byte table of indices
    /// into a dword table; the largest byte bounds the next index.
    fn byte_table_read(&self, state: &State, instr: &Instruction) -> Option<Value> {
        let (anchor, entries) = self.table_operand(state, instr)?;
        if instr.memory_index_scale() != BYTE_ENTRY_SIZE {
            return None;
        }
        let va = anchor.wrapping_add(instr.memory_displacement64());
        byte_table_max(self.exe, va, entries).map(|max| Value::Max(u64::from(max)))
    }
}

/// The bounds a branch on `cmp reg, imm` puts on `reg`: `ja` and `jae` on
/// the fall-through, `jbe` and `jb` where they go.
fn branch_bounds(instr: &Instruction, c: Compare, taken: &mut State, fall: &mut State) {
    match instr.mnemonic() {
        Mnemonic::Ja => fall.bound(c.reg, c.imm, c.bits),
        Mnemonic::Jae => {
            if let Some(max) = c.imm.checked_sub(1) {
                fall.bound(c.reg, max, c.bits);
            }
        }
        Mnemonic::Jbe => taken.bound(c.reg, c.imm, c.bits),
        Mnemonic::Jb => {
            if let Some(max) = c.imm.checked_sub(1) {
                taken.bound(c.reg, max, c.bits);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use anaconda_loader::testpe::{self, TestPe};

    /// Registers by x64 number.
    const RAX: usize = 0;
    const RCX: usize = 1;
    const RDX: usize = 2;
    /// Bytes of the analysed range in [`with_flow`]'s function.
    const RANGE: u32 = 0x10;
    /// A table address in .rdata, and its file offset.
    const TABLE: u64 =
        TestPe::IMAGE_BASE + TestPe::RDATA_RVA as u64 + testpe::UNWIND_SCRATCH as u64;

    fn table_file() -> usize {
        testpe::rdata_file(testpe::UNWIND_SCRATCH)
    }

    /// Runs `f` on a [`Flow`] over `file`'s .text, for a function of
    /// [`RANGE`] bytes from its start.
    fn with_flow<R>(file: &[u8], f: impl FnOnce(&mut Flow) -> R) -> R {
        let exe = Executable::parse(file).unwrap();
        let code = CodeMap::new(&exe, u64::MAX).unwrap();
        let tables = HashMap::new();
        let mut flow = Flow {
            exe: &exe,
            code: &code,
            tables: &tables,
            begin: TestPe::TEXT_RVA,
            end: TestPe::TEXT_RVA + RANGE,
            info: InstructionInfoFactory::new(),
            decoded: HashMap::new(),
            visits_left: usize::MAX,
        };
        f(&mut flow)
    }

    /// The state after `code`, at the start of `file`'s .text, run
    /// straight through from `start`.
    fn run_in(file: &[u8], code: &[u8], start: State) -> State {
        with_flow(file, |flow| {
            let mut state = start;
            let mut rva = TestPe::TEXT_RVA;
            while rva < TestPe::TEXT_RVA + code.len() as u32 {
                let instr = flow.decode(rva).expect("test code decodes");
                flow.transfer(&mut state, &instr);
                rva += instr.len() as u32;
            }
            state
        })
    }

    /// [`run_in`] a plain test file holding `code`.
    fn run(code: &[u8], start: State) -> State {
        run_in(&TestPe::new().with_code(code).build(), code, start)
    }

    /// Nothing known but `values`.
    fn knowing(values: &[(usize, Value)]) -> State {
        let mut s = State::unknown();
        for &(r, v) in values {
            s.values[r] = v;
        }
        s
    }

    /// A table anchor in rcx and an index of at most 2 in rax.
    fn table_ready() -> State {
        knowing(&[(RCX, Value::Addr(TABLE)), (RAX, Value::Max(2))])
    }

    fn compare(reg: usize) -> Compare {
        Compare {
            reg,
            imm: 3,
            bits: u64::BITS,
        }
    }

    #[test]
    fn a_join_drops_flags_that_differ() {
        let mut a = State::unknown();
        a.flags = Some(compare(RAX));
        let mut b = a.clone();
        assert!(!a.meet(&b));
        b.flags = Some(compare(RCX));
        assert!(a.meet(&b));
        assert_eq!(a.flags, None);
    }

    #[test]
    fn writing_the_compared_register_drops_the_flags() {
        let mut s = State::unknown();
        s.flags = Some(compare(RAX));
        s.set(RCX, Value::Unknown);
        assert_eq!(s.flags, Some(compare(RAX)));
        s.set(RAX, Value::Unknown);
        assert_eq!(s.flags, None);
    }

    /// `cmp eax, 2`
    const CMP_EAX_2: [u8; 3] = [0x83, 0xf8, 0x02];

    #[test]
    fn an_instruction_that_sets_flags_drops_the_compare() {
        // cmp eax, 2; mov ecx, edx: the flags are still the cmp's.
        let s = run(&[&CMP_EAX_2[..], &[0x89, 0xd1]].concat(), State::unknown());
        assert!(s.flags.is_some());
        // cmp eax, 2; add ecx, 1
        let s = run(
            &[&CMP_EAX_2[..], &[0x83, 0xc1, 0x01]].concat(),
            State::unknown(),
        );
        assert_eq!(s.flags, None);
    }

    #[test]
    fn sign_extension_keeps_only_a_non_negative_value() {
        const CDQE: &[u8] = &[0x48, 0x98];
        const MOVSXD_RAX_ECX: &[u8] = &[0x48, 0x63, 0xc1];
        let small = Value::Max(5);
        let any32 = Value::Max(U32_MAX);
        assert_eq!(run(CDQE, knowing(&[(RAX, small)])).values[RAX], small);
        assert_eq!(
            run(CDQE, knowing(&[(RAX, any32)])).values[RAX],
            Value::Unknown
        );
        let s = run(MOVSXD_RAX_ECX, knowing(&[(RCX, small)]));
        assert_eq!(s.values[RAX], small);
        let s = run(MOVSXD_RAX_ECX, knowing(&[(RCX, any32)]));
        assert_eq!(s.values[RAX], Value::Unknown);
    }

    #[test]
    fn only_a_64_bit_movsxd_sign_extends_an_entry() {
        // movsxd rax, dword [rcx+rax*4]
        let s = run(&[0x48, 0x63, 0x04, 0x81], table_ready());
        assert!(matches!(s.values[RAX], Value::Entry(l) if !l.zero_extended));
        // movsxd eax, dword [rcx+rax*4]: a 32-bit write zero extends.
        let s = run(&[0x63, 0x04, 0x81], table_ready());
        assert_eq!(s.values[RAX], Value::Max(U32_MAX));
    }

    #[test]
    fn a_table_read_needs_dword_entries_and_no_segment() {
        // movsxd rax, dword [rcx+rax*8]
        let s = run(&[0x48, 0x63, 0x04, 0xc1], table_ready());
        assert_eq!(s.values[RAX], Value::Unknown);
        // movsxd rax, dword gs:[rcx+rax*4]
        let s = run(&[0x65, 0x48, 0x63, 0x04, 0x81], table_ready());
        assert_eq!(s.values[RAX], Value::Unknown);
    }

    #[test]
    fn a_byte_table_needs_a_byte_scale() {
        let file_with = |code: &[u8]| {
            let mut f = TestPe::new().with_code(code).build();
            f[table_file()..table_file() + 3].copy_from_slice(&[1, 0, 1]);
            f
        };
        // movzx eax, byte [rcx+rax]: the largest of three bytes.
        let code = [0x0f, 0xb6, 0x04, 0x01];
        let s = run_in(&file_with(&code), &code, table_ready());
        assert_eq!(s.values[RAX], Value::Max(1));
        // movzx eax, byte [rcx+rax*4]: not a byte table, only a byte.
        let code = [0x0f, 0xb6, 0x04, 0x81];
        let s = run_in(&file_with(&code), &code, table_ready());
        assert_eq!(s.values[RAX], Value::Max(U8_MAX));
    }

    #[test]
    fn movzx_is_bounded_by_its_source_width() {
        // movzx eax, word [rcx]; movzx eax, byte [rcx]
        let s = run(&[0x0f, 0xb7, 0x01], State::unknown());
        assert_eq!(s.values[RAX], Value::Max(U16_MAX));
        let s = run(&[0x0f, 0xb6, 0x01], State::unknown());
        assert_eq!(s.values[RAX], Value::Max(U8_MAX));
    }

    #[test]
    fn movzx_of_a_register_copies_only_a_value_that_fits() {
        // movzx eax, cl
        const MOVZX_EAX_CL: &[u8] = &[0x0f, 0xb6, 0xc1];
        let s = run(MOVZX_EAX_CL, knowing(&[(RCX, Value::Max(7))]));
        assert_eq!(s.values[RAX], Value::Max(7));
        assert_eq!(s.class[RAX], s.class[RCX]);
        let s = run(MOVZX_EAX_CL, knowing(&[(RCX, Value::Addr(TABLE))]));
        assert_eq!(s.values[RAX], Value::Max(U8_MAX));
        assert_ne!(s.class[RAX], s.class[RCX]);
    }

    #[test]
    fn an_and_mask_bounds_by_the_destination_width() {
        // and rax, 0xf; and rax, -16
        let s = run(&[0x48, 0x83, 0xe0, 0x0f], State::unknown());
        assert_eq!(s.values[RAX], Value::Max(0xf));
        let s = run(
            &[0x48, 0x83, 0xe0, 0xf0],
            knowing(&[(RAX, Value::Max(0x20))]),
        );
        assert_eq!(s.values[RAX], Value::Max(0x20));
        // and al, 3; and ax, 3: the bits above stay as they were.
        let s = run(&[0x24, 0x03], State::unknown());
        assert_eq!(s.values[RAX], Value::Unknown);
        let s = run(&[0x66, 0x83, 0xe0, 0x03], State::unknown());
        assert_eq!(s.values[RAX], Value::Unknown);
    }

    #[test]
    fn an_entry_plus_another_address_is_no_target() {
        let load = Load {
            table: JumpTable {
                va: TABLE,
                entries: 3,
                anchor: TABLE,
            },
            zero_extended: false,
        };
        // add rax, rcx
        const ADD_RAX_RCX: &[u8] = &[0x48, 0x01, 0xc8];
        let entry = (RAX, Value::Entry(load));
        let s = run(ADD_RAX_RCX, knowing(&[entry, (RCX, Value::Addr(TABLE))]));
        assert_eq!(s.values[RAX], Value::Target(load));
        let s = run(
            ADD_RAX_RCX,
            knowing(&[entry, (RCX, Value::Addr(TABLE + 4))]),
        );
        assert_eq!(s.values[RAX], Value::Unknown);
    }

    #[test]
    fn jae_and_jb_bound_one_below_the_immediate() {
        // jae, jb after `cmp rdx, 3`; and after `cmp rdx, 0`.
        for (jcc, on_taken) in [(0x73, false), (0x72, true)] {
            let instr = Decoder::new(BITNESS, &[jcc, 0], DECODER_OPTIONS).decode();
            let (mut taken, mut fall) = (State::unknown(), State::unknown());
            branch_bounds(&instr, compare(RDX), &mut taken, &mut fall);
            let bounded = if on_taken { &taken } else { &fall };
            assert_eq!(bounded.values[RDX], Value::Max(2));
            let (mut taken, mut fall) = (State::unknown(), State::unknown());
            let zero = Compare {
                imm: 0,
                ..compare(RDX)
            };
            branch_bounds(&instr, zero, &mut taken, &mut fall);
            assert_eq!([taken.values[RDX], fall.values[RDX]], [Value::Unknown; 2]);
        }
    }

    #[test]
    fn a_table_has_at_most_the_most_entries() {
        // movsxd rax, dword [rcx+rax*4]
        let code = [0x48, 0x63, 0x04, 0x81];
        with_flow(&TestPe::new().with_code(&code).build(), |flow| {
            let instr = flow.decode(TestPe::TEXT_RVA).unwrap();
            let most = u64::from(MAX_ENTRIES);
            let s = knowing(&[(RCX, Value::Addr(TABLE)), (RAX, Value::Max(most - 1))]);
            assert_eq!(flow.table_operand(&s, &instr), Some((TABLE, MAX_ENTRIES)));
            let s = knowing(&[(RCX, Value::Addr(TABLE)), (RAX, Value::Max(most))]);
            assert_eq!(flow.table_operand(&s, &instr), None);
        });
    }

    #[test]
    fn a_branch_out_of_the_function_has_no_successor() {
        // jmp rel32 to the function's end, then to its last byte.
        let to = |target: u32| {
            let mut code = vec![0xe9];
            code.extend_from_slice(&(target as i32 - 5).to_le_bytes());
            code
        };
        for (target, inside) in [(RANGE, false), (RANGE - 1, true)] {
            let code = to(target);
            with_flow(&TestPe::new().with_code(&code).build(), |flow| {
                let (next, _) = flow.successors(TestPe::TEXT_RVA, &State::unknown());
                assert_eq!(next.len(), usize::from(inside));
            });
        }
    }

    #[test]
    fn an_interrupt_is_assumed_to_return() {
        // int3
        with_flow(&TestPe::new().with_code(&[0xcc, 0x90]).build(), |flow| {
            let (next, _) = flow.successors(TestPe::TEXT_RVA, &State::unknown());
            let to: Vec<u32> = next.iter().map(|&(t, _)| t).collect();
            assert_eq!(to, [TestPe::TEXT_RVA + 1]);
        });
    }

    #[test]
    fn a_join_keeps_the_looser_bound_and_drops_what_differs() {
        let mut a = State::unknown();
        let mut b = State::unknown();
        a.values[0] = Value::Max(3);
        b.values[0] = Value::Max(7);
        a.values[1] = Value::Addr(0x1000);
        b.values[1] = Value::Addr(0x2000);
        assert!(a.meet(&b));
        assert_eq!(a.values[0], Value::Max(7));
        assert_eq!(a.values[1], Value::Unknown);
        assert!(!a.meet(&b));
    }

    #[test]
    fn copies_stay_together_only_where_both_ways_agree() {
        let mut a = State::unknown();
        a.values[5] = Value::Max(0xff);
        a.copy(0, 5);
        a.bound(5, 0x28, 32);
        assert_eq!(a.values[0], Value::Max(0x28));
        let mut b = State::unknown();
        b.values[5] = Value::Max(0xff);
        assert!(a.meet(&b));
        assert_eq!(a.class[0], 0);
        assert_eq!(a.class[5], 5);
    }

    #[test]
    fn a_narrow_compare_bounds_only_a_register_with_known_upper_bits() {
        let mut s = State::unknown();
        s.bound(1, 7, 32);
        assert_eq!(s.values[1], Value::Unknown);
        s.bound(1, 7, 64);
        assert_eq!(s.values[1], Value::Max(7));
        s.values[2] = Value::Max(U32_MAX);
        s.bound(2, 5, 32);
        assert_eq!(s.values[2], Value::Max(5));
        s.values[3] = Value::Max(U32_MAX + 1);
        s.bound(3, 5, 32);
        assert_eq!(s.values[3], Value::Max(U32_MAX + 1));
    }

    #[test]
    fn detaching_the_class_name_renames_the_rest() {
        let mut s = State::unknown();
        s.values[3] = Value::Max(9);
        s.copy(1, 3);
        s.copy(7, 3);
        assert_eq!([s.class[1], s.class[3], s.class[7]], [1, 1, 1]);
        s.set(1, Value::Unknown);
        assert_eq!([s.class[1], s.class[3], s.class[7]], [1, 3, 3]);
    }
}
