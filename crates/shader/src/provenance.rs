//! Where a program's scalar values come from (docs/shader-draw-form.md §10;
//! the shader resources plan, D2 and D5). A report, but for one use:
//! lowering reads it for where an image access's T# is loaded from, by the
//! scalar loads and operations the host runs before the draw
//! ([`ImageSources`], docs/shader-draw-form.md §11.10).
//!
//! One dataflow pass over the cases a survey reaches gives each SGPR dword,
//! at each case, one [`Origin`]: from the launch block, a constant, a dword
//! of a scalar load (a *site*), the return address of a call, a value
//! computed by scalar operations from those only (`Uniform`), or unknown.
//! The same pass follows the low byte of the float mode (MODE bits 7:0)
//! from launch, where it is not known. From the values at each case it
//! counts what the plan needs before scalar loads, resources and calls can
//! be lowered: the base of each load, what reads each load's dwords, where
//! each resource and call target comes from, how a return address is used,
//! the mode each rounding float operation runs under, and the most
//! distinct buffers, images and samplers a shader names.
//!
//! The pass knows only what `anaconda-wave` models and the ISA states
//! (CREDITS.md); anything else it meets gives `Unknown`, never a guess,
//! with what it rests on ([`Leaf`]):
//!
//! - A scalar operation gives `Uniform` only when the interpreter runs it
//!   as a function of its sources (`scalar::PURE`, `s_mulk_i32`,
//!   `s_bfe_u32`, `s_bitset*`, and the `s_cmpk_*`, which write SCC alone)
//!   and every source, SCC included where the
//!   ISA names it as an input, is `Launch`, `Const`, `Uniform` or `Loaded`
//!   through an address that is not unknown. A `Uniform` value names the
//!   instruction that made it, so two different ones meeting where paths
//!   join are `Unknown`, as any two different values are.
//! - A site's dwords carry its [`Address`]: a static chain only when its
//!   base is a launch run, one static site's run or constants and it has
//!   no offset register; the same for the whole draw when every dword of
//!   base and offset is; else unknown, which a tuple holding one of them
//!   is too.
//! - The SOPK compares (`s_cmpk_*`) read their SDST operand and write SCC
//!   only; the SOPK counter waits read it and write nothing; `s_addk_i32`
//!   reads it as well as writing it, and what it writes is `Unknown`.
//! - VCC, EXEC and M0 are not followed: what is read from them is
//!   `Unknown`. So is what a vector instruction writes to an SGPR.
//! - A write to a tuple on a register it cannot start on, or to an SGPR an
//!   index in M0 names (`s_movreld*`, `s_movrelsd_2_b32`), makes every SGPR
//!   `Unknown`.
//! - Behind a call with no callee linked every register and the mode are
//!   `Unknown`, and what is found there is counted as an assumed return,
//!   as the survey counts it.

use crate::container::WritesUnknown;
use crate::emit::{Behind, Reached};
use crate::sample::DESCRIPTOR_NOT_TRACED;
use crate::state::T_DWORDS;
use crate::survey::{count, loads, tallied, Tally};
use anaconda_pipeline::launch::{SlotMask, SLOT_DWORDS};
use anaconda_rdna::table::Field;
use anaconda_rdna::{Encoding, Instruction, Operand, Special, Value};
use anaconda_wave::access::Source;
use anaconda_wave::float::{Basis, Output};
use anaconda_wave::image::{BufferSite, ImageSite, Load, LoadBase, Step, Word, TEXTURE_SGPRS};
use anaconda_wave::input::{Interpolated, Read};
use anaconda_wave::jump::{CALLS, CALL_PLACE, CALL_REGISTER, JUMP_REGISTER};
use anaconda_wave::memory::{ScalarBase, ScalarLoad, DWORD_BYTES};
use anaconda_wave::scalar::{
    exec_op, hardware_register, immediate, mode_write, register_write, Pure, ADD_CONSTANT,
    CLEAR_BIT, CLEAR_BIT_64, COMPARE_CONSTANT, CONDITIONAL_MOVE, CONDITIONAL_MOVE_64,
    COUNTER_WAITS, EXTRACT_FIELD, EXTRACT_SIGNED_FIELD, MODE_REGISTER, MOVE_CONSTANT,
    MULTIPLY_CONSTANT, PURE, SET_BIT, SET_BIT_64,
};
use anaconda_wave::vector::{lanewise, rests_on_half_mode, split, Lanewise, SWAP};
use anaconda_wave::{base_name, Refusal, SGPRS};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::{fmt, iter};

/// The SOPP instructions that set mode fields from an immediate. Where in
/// MODE they put it is not established, so they leave the mode unknown.
const MODE_IMMEDIATES: [&str; 2] = ["s_round_mode", "s_denorm_mode"];
/// The writes of a register to a hardware register.
const REGISTER_FROM_SGPR: &str = "s_setreg_b32";

/// The scalar operations that add SCC to their sources though no operand
/// names it (ISA XML: an implicit SCC input). The selects below and the
/// conditional copies read it as well; `s_cmovk_i32` and the branches
/// also do, and the pass follows no SGPR they write.
pub(crate) const READS_SCC: [&str; 2] = ["s_addc_u32", "s_subb_u32"];
/// The selects: source 0 when SCC is set, source 1 when not.
pub(crate) const SELECTS: [&str; 2] = ["s_cselect_b32", "s_cselect_b64"];
/// The scalar operations, beside [`PURE`], that the interpreter runs as a
/// function of their sources and destination (`scalar.rs`). Of them only
/// `s_addk_i32` writes SCC ([`writes_scc`]). The `s_cmpk_*`, which write
/// nothing else, are followed apart ([`COMPARE_CONSTANT`]).
const READS_DESTINATION: [&str; 6] = [
    MULTIPLY_CONSTANT,
    ADD_CONSTANT,
    CLEAR_BIT,
    CLEAR_BIT_64,
    SET_BIT,
    SET_BIT_64,
];
/// The scalar field extracts, which write SCC (`scalar.rs`).
const EXTRACT_FIELDS: [&str; 2] = [EXTRACT_FIELD, EXTRACT_SIGNED_FIELD];
/// The copies: what they write is what they read.
const COPIES: [&str; 2] = ["s_mov_b32", "s_mov_b64"];
/// The conditional copies: what they write is what they read or what the
/// destination held, by SCC.
pub(crate) const CONDITIONAL_COPIES: [&str; 2] = [CONDITIONAL_MOVE, CONDITIONAL_MOVE_64];
/// The writes to an SGPR an index in M0 names (ISA XML: an implicit M0
/// input to a relatively indexed destination).
const INDEXED_WRITES: [&str; 3] = ["s_movreld_b32", "s_movreld_b64", "s_movrelsd_2_b32"];
/// The jumps to a register's address: a call and a jump.
const JUMPS: [&str; 2] = [CALL_REGISTER, JUMP_REGISTER];

/// The scalar loads and operations between the launch and an image access's
/// T#, its own load among them, that the host runs at most for one: it runs
/// them at each draw.
const STEPS_MOST: usize = 32;
/// The operation [`MULTIPLY_CONSTANT`] is, of its destination and its
/// constant: one of [`PURE`].
const MULTIPLY: &str = "s_mul_i32";

/// What a value rests on that the host cannot work out before a draw, for
/// the log (docs/shader-draw-form.md §12.4 step 108). Of several the last
/// named here is kept: what may be lane data, which no host work can find
/// before the draw, outweighs what the pass could be taught to follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Leaf {
    /// Each dword is followed, but the T# is not one load's eight in order.
    NotOneLoad,
    /// More than [`STEPS_MOST`] loads and operations.
    TooLong,
    /// A scalar instruction or operand not followed.
    Scalar,
    /// M0 or EXEC, which the pass does not follow.
    ExecOrM0,
    /// VCC, which it does not follow either.
    Vcc,
    /// Whatever a call with no callee linked left.
    Call,
    /// A value that differs by the path taken or changes in a loop.
    Paths,
    /// What a vector instruction gave, such as `v_readfirstlane_b32`: lane
    /// data, or a value of the whole draw that only passed through a VGPR,
    /// which the pass does not tell apart.
    Vector,
}

impl Leaf {
    /// Every kind, in order.
    pub(crate) const ALL: [Leaf; 8] = [
        Leaf::NotOneLoad,
        Leaf::TooLong,
        Leaf::Scalar,
        Leaf::ExecOrM0,
        Leaf::Vcc,
        Leaf::Call,
        Leaf::Paths,
        Leaf::Vector,
    ];

    /// What the base of a V# rests on that the host cannot follow
    /// ([`ImageSources::buffer`]), as the draw line names it.
    pub(crate) const fn of_a_base(self) -> &'static str {
        match self {
            Leaf::TooLong => "more than 32 scalar steps",
            Leaf::NotOneLoad | Leaf::Scalar => "a scalar instruction not followed",
            Leaf::ExecOrM0 => "M0 or EXEC",
            Leaf::Vcc => "VCC",
            Leaf::Call => "what a call left",
            Leaf::Paths => "the path taken or a loop",
            Leaf::Vector => "a vector instruction's result",
        }
    }

    /// What an image access whose T# rests on this stops with.
    pub(crate) const fn refusal(self) -> Refusal {
        Refusal::Unestablished(match self {
            Leaf::NotOneLoad => return DESCRIPTOR_NOT_TRACED,
            Leaf::TooLong => {
                "an image access whose T# is more than 32 scalar steps from the launch"
            }
            Leaf::Scalar => "an image access whose T# rests on a scalar instruction not followed",
            Leaf::ExecOrM0 => "an image access whose T# rests on M0 or EXEC",
            Leaf::Vcc => "an image access whose T# rests on VCC",
            Leaf::Call => "an image access whose T# rests on what a call left",
            Leaf::Paths => "an image access whose T# differs by the path taken or in a loop",
            Leaf::Vector => "an image access whose T# rests on a vector instruction's result",
        })
    }
}

/// What an SGPR dword holds, as far as the pass can tell.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Origin {
    /// SGPR `n` of the launch block, unchanged.
    Launch(usize),
    /// A constant.
    Const(u32),
    /// Dword `dword` of scalar load site `site`, whose address is
    /// `address`.
    Loaded {
        site: usize,
        dword: usize,
        address: Address,
    },
    /// Dword `dword` of the return address of the calls at `calls`.
    Link {
        calls: BTreeSet<usize>,
        dword: usize,
    },
    /// Dword `dword` of what the scalar operation at `at` made from values
    /// that are the same for the whole draw: the same for the draw too,
    /// but no chain of loads.
    Uniform { at: usize, dword: usize },
    /// Anything else, among it what lane data, compare masks or EXEC
    /// made, by what it rests on.
    Unknown(Leaf),
}

impl Origin {
    /// What a dword holds where paths with `self` and `other` join: the
    /// value they agree on, the return addresses of all the calls, one
    /// site's dword through the less known address, or unknown, by the last
    /// kind of the two and of [`Leaf::Paths`].
    fn join(&self, other: &Origin) -> Origin {
        match (self, other) {
            (one, two) if one == two => one.clone(),
            (
                Origin::Link { calls, dword },
                Origin::Link {
                    calls: more,
                    dword: same,
                },
            ) if dword == same => Origin::Link {
                calls: calls.union(more).copied().collect(),
                dword: *dword,
            },
            (
                Origin::Loaded {
                    site,
                    dword,
                    address,
                },
                Origin::Loaded {
                    site: one,
                    dword: same,
                    address: other,
                },
            ) if (site, dword) == (one, same) => Origin::Loaded {
                site: *site,
                dword: *dword,
                address: *address.max(other),
            },
            _ => {
                let leaves = [self, other].into_iter().filter_map(Origin::leaf);
                Origin::Unknown(leaves.fold(Leaf::Paths, Leaf::max))
            }
        }
    }

    /// What this rests on that is not known the same for the whole draw;
    /// `None` when a scalar operation from it gives a value that is.
    fn leaf(&self) -> Option<Leaf> {
        match self {
            Origin::Unknown(leaf)
            | Origin::Loaded {
                address: Address::Unknown(leaf),
                ..
            } => Some(*leaf),
            Origin::Link { .. } => Some(Leaf::Scalar),
            Origin::Launch(_)
            | Origin::Const(_)
            | Origin::Uniform { .. }
            | Origin::Loaded { .. } => None,
        }
    }
}

/// What a scalar load's address is, from its base and offset register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Address {
    /// A static chain (plan D1): the base one launch run, one static
    /// site's run or constants, and no offset register.
    Static,
    /// Else the same for the whole draw: each dword of base and offset is.
    Uniform,
    /// Anything else, by what it rests on. The dwords loaded are counted as
    /// uses of the site but are no value the pass can name.
    Unknown(Leaf),
}

/// The class of a register tuple: `launch` (a run of launch SGPRs in
/// order), `loaded` (a run of one site's dwords in order), `const`,
/// `uniform`, `link` (a return address), `unknown`, or `mixed` (values of
/// the first three kinds that are no one run).
fn class(tuple: &[Origin]) -> &'static str {
    let ordered = |of: fn(&Origin) -> Option<(usize, usize)>| {
        let first = tuple.first().and_then(of);
        first.is_some_and(|(key, start)| {
            (start..)
                .zip(tuple)
                .all(|(n, origin)| of(origin) == Some((key, n)))
        })
    };
    let any = |of: fn(&Origin) -> bool| tuple.iter().any(of);
    let link = |origin: &Origin| matches!(origin, Origin::Link { .. });
    if tuple.iter().any(|o| !link(o) && o.leaf().is_some()) {
        "unknown"
    } else if any(link) {
        "link"
    } else if any(|origin| {
        let address = Address::Uniform;
        matches!(origin, Origin::Uniform { .. })
            || matches!(origin, Origin::Loaded { address: at, .. } if *at == address)
    }) {
        "uniform"
    } else if ordered(|origin| match origin {
        Origin::Launch(sgpr) => Some((0, *sgpr)),
        _ => None,
    }) {
        "launch"
    } else if ordered(|origin| match origin {
        Origin::Loaded {
            site,
            dword,
            address: Address::Static,
        } => Some((*site, *dword)),
        _ => None,
    }) {
        "loaded"
    } else if tuple
        .iter()
        .all(|origin| matches!(origin, Origin::Const(_)))
    {
        "const"
    } else {
        "mixed"
    }
}

/// Each dword of a mixed tuple, joined by `+`: a launch SGPR as `s8`, a
/// constant in hex, and anything else by its own class.
fn parts(tuple: &[Origin]) -> String {
    let part = |origin: &Origin| match origin {
        Origin::Launch(sgpr) => format!("s{sgpr}"),
        Origin::Const(value) => format!("{value:#x}"),
        other => class(std::slice::from_ref(other)).to_string(),
    };
    tuple.iter().map(part).collect::<Vec<_>>().join("+")
}

/// MODE bits 7:0 as the pass follows them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// As launched: not known, the same for the whole run.
    Launch,
    /// Set by `s_setreg_imm32_b32` to this.
    Set(u8),
    /// Different on paths that join here.
    NotStatic,
    /// Changed in a way the pass does not follow.
    Unknown,
}

impl Mode {
    fn join(self, other: Mode) -> Mode {
        match (self, other) {
            (one, two) if one == two => one,
            (Mode::Unknown, _) | (_, Mode::Unknown) => Mode::Unknown,
            _ => Mode::NotStatic,
        }
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Mode::Launch => f.write_str("launch"),
            Mode::Set(bits) => write!(f, "{bits:#04x}"),
            Mode::NotStatic => f.write_str("not static"),
            Mode::Unknown => f.write_str("unknown"),
        }
    }
}

/// What the pass knows on entry to a case.
#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    sgprs: Vec<Origin>,
    scc: Origin,
    mode: Mode,
}

impl State {
    /// At the program's first dword: each SGPR as launched; SCC and the
    /// mode not known.
    fn launch() -> State {
        State {
            sgprs: (0..SGPRS).map(Origin::Launch).collect(),
            scc: Origin::Unknown(Leaf::Scalar),
            mode: Mode::Launch,
        }
    }

    /// After a call with no callee linked: nothing known.
    fn unknown() -> State {
        State {
            sgprs: vec![Origin::Unknown(Leaf::Call); SGPRS],
            scc: Origin::Unknown(Leaf::Call),
            mode: Mode::Unknown,
        }
    }

    /// Joins `other` into this; whether anything changed.
    fn join(&mut self, other: &State) -> bool {
        let mode = self.mode.join(other.mode);
        let mut changed = mode != self.mode;
        self.mode = mode;
        let scc = (&mut self.scc, &other.scc);
        let origins = self.sgprs.iter_mut().zip(&other.sgprs).chain([scc]);
        for (mine, theirs) in origins.filter(|(mine, theirs)| mine != theirs) {
            let joined = mine.join(theirs);
            changed |= joined != *mine;
            *mine = joined;
        }
        changed
    }

    /// What operand `op` of `inst` reads, a dword each.
    fn read(&self, inst: &Instruction, op: &Operand) -> Vec<Origin> {
        let not_followed = Origin::Unknown(Leaf::Scalar);
        let unknown = |count: u8| vec![not_followed.clone(); usize::from(count)];
        match op.value {
            Value::Sgpr {
                first,
                count,
                misaligned: false,
            } => {
                let first = usize::from(first);
                (first..first + usize::from(count))
                    .map(|sgpr| self.sgprs.get(sgpr).unwrap_or(&not_followed).clone())
                    .collect()
            }
            Value::Sgpr { count, .. } | Value::Ttmp { count, .. } => unknown(count),
            Value::Special {
                reg: Special::Null,
                count,
            } => vec![Origin::Const(0); usize::from(count)],
            Value::Special { reg, count } => {
                let leaf = match reg {
                    Special::VccLo | Special::VccHi | Special::Vccz => Leaf::Vcc,
                    Special::ExecLo | Special::ExecHi | Special::Execz | Special::M0 => {
                        Leaf::ExecOrM0
                    }
                    _ => Leaf::Scalar,
                };
                vec![Origin::Unknown(leaf); usize::from(count)]
            }
            _ => match Source::of(inst, op) {
                Ok((Source::Constant(bits), wide)) => {
                    let dwords = [bits as u32, (bits >> u32::BITS) as u32];
                    let dwords = if wide { &dwords[..] } else { &dwords[..1] };
                    dwords.iter().map(|&dword| Origin::Const(dword)).collect()
                }
                _ => unknown(1),
            },
        }
    }

    /// Writes `values` to destination `op`, `Unknown` past their end.
    /// Only SGPRs are followed.
    fn write(&mut self, op: &Operand, values: impl Iterator<Item = Origin>) {
        match op.value {
            Value::Sgpr {
                first,
                count,
                misaligned: false,
            } => {
                let first = usize::from(first);
                let values = values.chain(iter::repeat(Origin::Unknown(Leaf::Scalar)));
                for (sgpr, value) in (first..first + usize::from(count)).zip(values) {
                    if let Some(slot) = self.sgprs.get_mut(sgpr) {
                        *slot = value;
                    }
                }
            }
            // Which registers such a write reaches is not established.
            Value::Sgpr { .. } => self.sgprs.fill(Origin::Unknown(Leaf::Scalar)),
            _ => {}
        }
    }

    /// The state after `inst`, at dword `at`; `site` is its number when it
    /// is a scalar load.
    fn step(&mut self, at: usize, inst: &Instruction, site: Option<usize>) {
        let name = base_name(inst.info.name);
        if let Some(site) = site {
            let address = self.address(inst);
            if let Some(data) = inst.operand(Field::Sdata) {
                let loaded = |dword| Origin::Loaded {
                    site,
                    dword,
                    address,
                };
                self.write(data, (0..).map(loaded));
            }
            return;
        }
        let scalar = matches!(
            inst.encoding,
            Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk
        );
        if scalar && self.scalar(at, inst, name) {
            return;
        }
        self.mode = self.mode_after(inst, name);
        let indexed = INDEXED_WRITES.contains(&name);
        let unknown = Origin::Unknown(match inst.encoding {
            _ if indexed || exec_op(inst).is_some() => Leaf::ExecOrM0,
            _ if scalar => Leaf::Scalar,
            Encoding::Smem => Leaf::Scalar,
            _ => Leaf::Vector,
        });
        if indexed {
            self.sgprs.fill(unknown.clone());
        }
        for dst in destinations(inst) {
            self.write(dst, iter::repeat(unknown.clone()));
        }
        if scalar {
            // The operation may set SCC; how is not followed.
            self.scc = unknown;
        }
    }

    /// The address of scalar load `inst`.
    fn address(&self, inst: &Instruction) -> Address {
        let read = |field| {
            inst.operand(field)
                .map_or_else(Vec::new, |op| self.read(inst, op))
        };
        let (base, offset) = (read(Field::Sbase), read(Field::Soffset));
        let register = inst.operand(Field::Soffset).is_some_and(|op| {
            !matches!(
                op.value,
                Value::Special {
                    reg: Special::Null,
                    ..
                }
            )
        });
        if !register && matches!(class(&base), "launch" | "loaded" | "const") {
            return Address::Static;
        }
        let leaf = base.iter().chain(&offset).filter_map(Origin::leaf).max();
        leaf.map_or(Address::Uniform, Address::Unknown)
    }

    /// A scalar operation the pass follows; false for any other.
    fn scalar(&mut self, at: usize, inst: &Instruction, name: &str) -> bool {
        // A counter wait changes no register and not SCC (`COUNTER_WAITS`).
        if COUNTER_WAITS.contains(&name) {
            return true;
        }
        let source = |field| inst.operand(field);
        let Some(dst) = source(Field::Sdst) else {
            return self.computed(at, inst, name);
        };
        if CALLS.contains(&name) {
            let calls = BTreeSet::from([at]);
            let link = (0..).map(|dword| Origin::Link {
                calls: calls.clone(),
                dword,
            });
            self.write(dst, link);
            return true;
        }
        let Some(src0) = source(Field::Ssrc0) else {
            return self.computed(at, inst, name);
        };
        if COPIES.contains(&name) {
            let values = self.read(inst, src0);
            self.write(dst, values.into_iter());
        } else if CONDITIONAL_COPIES.contains(&name) {
            let values = self.selected(at, inst, src0, dst);
            self.write(dst, values.into_iter());
        } else if SELECTS.contains(&name) {
            let Some(src1) = source(Field::Ssrc1) else {
                return false;
            };
            let values = self.selected(at, inst, src0, src1);
            self.write(dst, values.into_iter());
        } else {
            return self.computed(at, inst, name);
        }
        true
    }

    /// A scalar operation the interpreter runs as a function of its
    /// sources: `Uniform` from uniform sources, else `Unknown`, in its
    /// destination and, when it sets it, SCC. False for any other.
    fn computed(&mut self, at: usize, inst: &Instruction, name: &str) -> bool {
        let pure = PURE.iter().find(|(n, _)| *n == name).map(|(_, op)| *op);
        if name == MOVE_CONSTANT {
            let (Some(dst), Ok(constant)) = (inst.operand(Field::Sdst), immediate(inst)) else {
                return false;
            };
            self.write(dst, iter::once(Origin::Const(i32::from(constant) as u32)));
            return true;
        }
        // A compare with a constant reads its SDST operand and writes none.
        let compares = name.starts_with(COMPARE_CONSTANT);
        let reads_destination = compares || READS_DESTINATION.contains(&name);
        if pure.is_none() && !EXTRACT_FIELDS.contains(&name) && !reads_destination {
            return false;
        }
        let dst = inst.operand(Field::Sdst);
        let mut sources: Vec<Origin> = [Field::Ssrc0, Field::Ssrc1]
            .iter()
            .filter_map(|&field| inst.operand(field))
            .chain(dst.filter(|_| reads_destination))
            .flat_map(|op| self.read(inst, op))
            .collect();
        if READS_SCC.contains(&name) {
            sources.push(self.scc.clone());
        }
        let leaf = sources.iter().filter_map(Origin::leaf).max();
        let made = |dword| leaf.map_or(Origin::Uniform { at, dword }, Origin::Unknown);
        if let Some(dst) = dst.filter(|_| !compares) {
            self.write(dst, (0..).map(made));
        }
        if writes_scc(name) {
            // SCC is a result of its own, after the destination's dwords.
            self.scc = made(SCC_DWORD);
        }
        true
    }

    /// What a copy chosen by SCC gives: `first` when SCC is set, `second`
    /// when not. Where they agree, that; where SCC is the same for the
    /// whole draw and both are, `Uniform`; else what either path gives, as
    /// where two paths join.
    fn selected(
        &self,
        at: usize,
        inst: &Instruction,
        first: &Operand,
        second: &Operand,
    ) -> Vec<Origin> {
        let second = self.read(inst, second);
        let made = |(dword, (one, two)): (usize, (Origin, &Origin))| {
            let leaf = [&self.scc, &one, two].into_iter().filter_map(Origin::leaf);
            match (one.join(two), leaf.max()) {
                (Origin::Unknown(_), None) => Origin::Uniform { at, dword },
                // No path differs here: what the choice rests on says why.
                (Origin::Unknown(_), Some(leaf)) => Origin::Unknown(leaf),
                (agreed, _) => agreed,
            }
        };
        let pairs = self.read(inst, first).into_iter().zip(&second);
        pairs.enumerate().map(made).collect()
    }

    /// The mode after `inst`.
    fn mode_after(&self, inst: &Instruction, name: &str) -> Mode {
        if MODE_IMMEDIATES.contains(&name) {
            return Mode::Unknown;
        }
        if name == REGISTER_FROM_SGPR {
            return match hardware_register(inst) {
                Some(bits) if bits.id != MODE_REGISTER => self.mode,
                _ => Mode::Unknown,
            };
        }
        let Some((bits, literal)) = register_write(inst) else {
            return self.mode;
        };
        if bits.id != MODE_REGISTER {
            return self.mode;
        }
        let Ok((covered, written)) = mode_write(bits, literal) else {
            return Mode::Unknown;
        };
        match self.mode {
            _ if covered == u8::MAX => Mode::Set(written),
            Mode::Set(old) => Mode::Set(old & !covered | written),
            _ => Mode::Unknown,
        }
    }
}

/// The dword of a scalar operation's result that SCC is, apart from the
/// destination's: no destination has this many.
const SCC_DWORD: usize = usize::MAX;

/// Whether a scalar operation of the interpreter's table sets SCC: each
/// sets it for every input or for none.
fn sets_scc(op: Pure) -> bool {
    op(0, 0, false).1.is_some()
}

/// Whether the scalar operation named `name` that the interpreter runs as
/// a function of its sources writes SCC: one of [`PURE`] that sets it, a
/// field extract, `s_addk_i32` (its signed overflow), or a compare with a
/// constant.
pub(crate) fn writes_scc(name: &str) -> bool {
    let pure = PURE.iter().find(|(n, _)| *n == name);
    pure.map_or(
        EXTRACT_FIELDS.contains(&name)
            || name == ADD_CONSTANT
            || name.starts_with(COMPARE_CONSTANT),
        |(_, op)| sets_scc(*op),
    )
}

/// The operands `inst` writes: a scalar load's data, none for a SOPK
/// compare or counter wait, both of an exchange, or the destinations before an
/// instruction's sources. A source taken for one is only made `Unknown`.
pub(crate) fn destinations(inst: &Instruction) -> Vec<&Operand> {
    match inst.encoding {
        Encoding::Smem => inst.operand(Field::Sdata).into_iter().collect(),
        Encoding::Sopk if reads_sdst_only(base_name(inst.info.name)) => Vec::new(),
        _ if base_name(inst.info.name) == SWAP => inst.operands.iter().collect(),
        _ => split(inst).0.iter().collect(),
    }
}

/// Whether SOPK opcode `name` only reads its SDST operand: a compare,
/// which writes SCC alone, or a counter wait, which writes nothing (ISA
/// XML).
fn reads_sdst_only(name: &str) -> bool {
    name.starts_with(COMPARE_CONSTANT) || COUNTER_WAITS.contains(&name)
}

/// What reads a register tuple.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    /// An image instruction's resource.
    Image,
    /// An image instruction's sampler.
    Sampler,
    /// A buffer instruction's resource, or a scalar buffer load's.
    Buffer,
    /// A scalar load's base address.
    Address,
    /// A call's or a jump's target.
    Jump,
    /// A copy: what it reads moves on.
    Copy,
    /// A scalar operation.
    Scalar,
    /// A vector operation: the same value in every lane.
    Data,
    /// Anything else.
    Other,
}

impl Use {
    /// Its name in the survey line.
    fn name(self) -> &'static str {
        match self {
            Use::Image => "image",
            Use::Sampler => "sampler",
            Use::Buffer => "buffer",
            Use::Address => "address",
            Use::Jump => "jump",
            Use::Copy => "copy",
            Use::Scalar => "scalar",
            Use::Data => "data",
            Use::Other => "other",
        }
    }

    /// What reads operand `op` of `inst`.
    fn of(inst: &Instruction, name: &str, op: &Operand) -> Use {
        let copy = COPIES.contains(&name) || CONDITIONAL_COPIES.contains(&name);
        match (inst.encoding, op.field) {
            (Encoding::Mimg, Field::Srsrc) => Use::Image,
            (Encoding::Mimg, Field::Ssamp) => Use::Sampler,
            (Encoding::Mubuf | Encoding::Mtbuf, Field::Srsrc) => Use::Buffer,
            (Encoding::Smem, Field::Sbase) if name.starts_with("s_buffer_") => Use::Buffer,
            (Encoding::Smem, Field::Sbase) => Use::Address,
            (Encoding::Sop1, Field::Ssrc0) if JUMPS.contains(&name) => Use::Jump,
            (Encoding::Sop1, _) if copy => Use::Copy,
            (Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk, _) => Use::Scalar,
            (
                Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p,
                _,
            ) => Use::Data,
            _ => Use::Other,
        }
    }
}

/// The operands `inst` reads, with what reads them.
pub(crate) fn reads<'a>(
    inst: &'a Instruction,
    name: &'a str,
) -> impl Iterator<Item = (&'a Operand, Use)> {
    let written = destinations(inst);
    let reads_destination = name == SWAP || READS_DESTINATION.contains(&name);
    inst.operands
        .iter()
        .filter(move |op| reads_destination || !written.iter().any(|dst| std::ptr::eq(*dst, *op)))
        .map(move |op| (op, Use::of(inst, name, op)))
}

/// The most distinct register tuples a shader names as each kind of
/// resource, counting only tuples of one launch run, one site's run or
/// constants (shader resources plan D6, Q14).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Most {
    /// Buffer descriptors: memory regions.
    pub regions: usize,
    /// Image descriptors.
    pub images: usize,
    /// Sampler descriptors.
    pub samplers: usize,
}

/// What the provenance pass found in a program, counted as the survey
/// counts (`~A` of `xN` behind a call with no callee linked).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Provenance {
    /// Each scalar load, as `<mnemonic> <base class> -> <uses>`: the class
    /// of its base tuple and what reads its dwords, joined by `+`.
    pub sites: Tally,
    /// Each resource tuple an instruction reads, as `<kind> <class>`.
    pub resources: Tally,
    /// Each call and register jump, as `<mnemonic> <target class>`.
    pub calls: Tally,
    /// Each read of a return address by something but a copy or a return,
    /// as `read by <mnemonic>`.
    pub links: Tally,
    /// The mode at each float operation whose result rests on it
    /// ([`rounds`]).
    pub modes: Tally,
    /// The most distinct static resource tuples.
    pub most: Most,
}

/// The scalar loads of `cases`, each dword numbered as a site.
fn sites_of(cases: &BTreeMap<usize, Reached>) -> BTreeMap<usize, usize> {
    cases
        .iter()
        .filter(|(_, reached)| reached.case.inst.as_ref().is_some_and(is_load))
        .enumerate()
        .map(|(site, (&at, _))| (at, site))
        .collect()
}

/// The dword of each site of `sites` ([`sites_of`]), by its number: the
/// inverse map, so a site is found without a search.
fn site_dwords(sites: &BTreeMap<usize, usize>) -> Vec<usize> {
    // Sites are numbered in dword order from 0, so the keys are in place.
    sites.keys().copied().collect()
}

/// Where the image accesses of `cases`, a lowering's, load their T#s, and its
/// buffer writes have their V#s' bases from: the pass, run once for them all.
pub(crate) struct ImageSources<'a> {
    cases: &'a BTreeMap<usize, Reached>,
    site_dwords: Vec<usize>,
    states: BTreeMap<usize, State>,
}

impl<'a> ImageSources<'a> {
    pub(crate) fn of(cases: &'a BTreeMap<usize, Reached>) -> Self {
        let sites = sites_of(cases);
        ImageSources {
            cases,
            states: flow(cases, &sites),
            site_dwords: site_dwords(&sites),
        }
    }

    /// Where the access at dword `at` loads its T#, from SGPR `texture` on:
    /// one scalar load's run of eight dwords, and the scalar loads and
    /// operations that make its address, each the same for the whole draw
    /// back to the launch SGPRs and constants. Else what the T# rests on that
    /// is not.
    ///
    /// Not [`loaded_whole`], which takes a load at an offset register for none:
    /// the passes over a table's slots rest on that, and would book what
    /// goes through any slot to the first.
    pub(crate) fn site(&self, at: usize, texture: usize) -> Result<ImageSite, Leaf> {
        let state = self.states.get(&at).ok_or(Leaf::NotOneLoad)?;
        let t = state.sgprs.get(texture..texture + T_DWORDS);
        let t = t.ok_or(Leaf::NotOneLoad)?;
        if let Some(leaf) = t.iter().filter_map(Origin::leaf).max() {
            return Err(leaf);
        }
        let (site, first) = one_run(t).ok_or(Leaf::NotOneLoad)?;
        let mut walk = Walk::of(self);
        let Step::Load(whole) = walk.instruction(self.site_dwords[site])? else {
            return Err(Leaf::NotOneLoad);
        };
        // Its own eight dwords, so that one T# is one image however much its
        // load reads beside it.
        let past = first as u32 * DWORD_BYTES as u32;
        let load = Load {
            offset: whole.offset.checked_add(past).ok_or(Leaf::Scalar)?,
            count: TEXTURE_SGPRS,
            ..whole
        };
        let steps = walk.steps.into();
        Ok(ImageSite { steps, load })
    }

    /// Where the buffer write at dword `at` has the base of its V#, in SGPR
    /// `descriptor` and the next, from: the steps that make the two, as
    /// [`site`](ImageSources::site)'s, or what one rests on that is not the
    /// same for the whole draw.
    pub(crate) fn buffer(&self, at: usize, descriptor: usize) -> Result<BufferSite, Leaf> {
        let state = self.states.get(&at).ok_or(Leaf::Scalar)?;
        let held = state.sgprs.get(descriptor..descriptor + 2);
        let [low, high] = held.ok_or(Leaf::Scalar)? else {
            return Err(Leaf::Scalar);
        };
        let mut walk = Walk::of(self);
        let base = [walk.word(low)?, walk.word(high)?];
        let steps = walk.steps.into();
        Ok(BufferSite { steps, base })
    }
}

/// The walk from an image access's T#, or a buffer write's V#, back to the
/// launch: the steps its address is made in, each instruction's once.
struct Walk<'a> {
    sources: &'a ImageSources<'a>,
    steps: Vec<Step>,
    /// The step of each instruction walked, by its dword.
    made: BTreeMap<usize, u8>,
    /// Instructions whose sources are being walked. Each is a step to come, so
    /// counting them keeps the walk no deeper than the list is long.
    open: usize,
}

impl<'a> Walk<'a> {
    fn of(sources: &'a ImageSources<'a>) -> Self {
        Walk {
            sources,
            steps: Vec::new(),
            made: BTreeMap::new(),
            open: 0,
        }
    }

    /// Where the host takes `origin` from, its steps added to the list.
    fn word(&mut self, origin: &Origin) -> Result<Word, Leaf> {
        let (at, dword) = match *origin {
            Origin::Launch(sgpr) => return Ok(Word::Launch(sgpr as u8)),
            Origin::Const(value) => return Ok(Word::Constant(value)),
            Origin::Loaded {
                address: Address::Static | Address::Uniform,
                site,
                dword,
            } => (self.sources.site_dwords[site], dword),
            Origin::Uniform { at, dword } => (at, dword),
            _ => return Err(origin.leaf().unwrap_or(Leaf::Scalar)),
        };
        let step = match self.made.get(&at) {
            Some(&step) => step,
            None => {
                let made = self.instruction(at)?;
                let step = self.steps.len() as u8;
                self.steps.push(made);
                self.made.insert(at, step);
                step
            }
        };
        Ok(match dword {
            SCC_DWORD => Word::Scc(step),
            dword => Word::Of(step, dword as u8),
        })
    }

    /// The dwords operand `field` of `inst` reads in `state`, a constant 0
    /// for each past its end.
    fn words<const N: usize>(
        &mut self,
        state: &State,
        inst: &Instruction,
        field: Field,
    ) -> Result<[Word; N], Leaf> {
        let mut words = [Word::Constant(0); N];
        if let Some(op) = inst.operand(field) {
            for (word, origin) in words.iter_mut().zip(state.read(inst, op)) {
                *word = self.word(&origin)?;
            }
        }
        Ok(words)
    }

    /// The step the instruction at dword `at` is: a scalar load, or an
    /// operation the host runs as the interpreter does, each a function of
    /// its sources.
    fn instruction(&mut self, at: usize) -> Result<Step, Leaf> {
        self.open += 1;
        if self.steps.len() + self.open > STEPS_MOST {
            return Err(Leaf::TooLong);
        }
        let case = self.sources.cases.get(&at);
        let inst = case.and_then(|reached| reached.case.inst.as_ref());
        let found = inst.zip(self.sources.states.get(&at));
        let (inst, state) = found.ok_or(Leaf::Scalar)?;
        let name = base_name(inst.info.name);
        let step = if is_load(inst) {
            let load = ScalarLoad::of(inst, name).map_err(|_| Leaf::Scalar)?;
            let base = match load.base {
                ScalarBase::Pointer(_) => {
                    LoadBase::Pointer(self.words(state, inst, Field::Sbase)?)
                }
                ScalarBase::Descriptor(_) => {
                    LoadBase::Descriptor(self.words(state, inst, Field::Sbase)?)
                }
            };
            let [register] = self.words(state, inst, Field::Soffset)?;
            Step::Load(Load {
                base,
                offset: load.offset,
                register,
                count: load.count,
            })
        } else if name == MULTIPLY_CONSTANT {
            let factor = immediate(inst).map_err(|_| Leaf::Scalar)?;
            let factor = [i32::from(factor) as u32, 0].map(Word::Constant);
            Step::Operation {
                name: MULTIPLY,
                sources: [self.words(state, inst, Field::Sdst)?, factor],
                scc: Word::Constant(0),
            }
        } else {
            // shortcut: no `s_bitset*`, `s_cmov*`, `s_cmpk_*`, `s_addk_i32`
            // or `s_bfe_i32`; run them here once a run's stops ask for a
            // scalar instruction.
            let pure = PURE.iter().map(|(name, _)| *name);
            let mut run = pure.chain([EXTRACT_FIELD]);
            let name = run.find(|run| *run == name).ok_or(Leaf::Scalar)?;
            let scc = match READS_SCC.contains(&name) || SELECTS.contains(&name) {
                true => self.word(&state.scc)?,
                false => Word::Constant(0),
            };
            Step::Operation {
                name,
                sources: [
                    self.words(state, inst, Field::Ssrc0)?,
                    self.words(state, inst, Field::Ssrc1)?,
                ],
                scc,
            }
        };
        self.open -= 1;
        Ok(step)
    }
}

/// The scalar load site whose run of dwords in order `tuple` is, and which of
/// them is the first.
fn one_run(tuple: &[Origin]) -> Option<(usize, usize)> {
    let Some(&Origin::Loaded {
        site,
        dword: first,
        address,
    }) = tuple.first()
    else {
        return None;
    };
    let one_run = (first..).zip(tuple).all(|(dword, origin)| {
        *origin
            == Origin::Loaded {
                site,
                dword,
                address,
            }
    });
    one_run.then_some((site, first))
}

/// Where a descriptor was loaded whole ([`loaded_whole`]): off the launch
/// SGPR `sgpr`, at byte `offset`.
struct LoadedWhole {
    sgpr: usize,
    offset: u64,
}

/// Where the descriptor `tuple` was loaded, by `cases`, their sites'
/// dwords ([`site_dwords`]) and the pass's `states`: one scalar load's
/// run of its dwords in order, with no offset register, whose base's low
/// half is a launch SGPR unchanged. `None` otherwise.
fn loaded_whole(
    cases: &BTreeMap<usize, Reached>,
    site_dwords: &[usize],
    states: &BTreeMap<usize, State>,
    tuple: &[Origin],
) -> Option<LoadedWhole> {
    let (site, first) = one_run(tuple)?;
    let (load, base) = site_load(cases, site_dwords, states, site)?;
    if load.soffset.is_some() {
        return None;
    }
    let [Origin::Launch(sgpr), _] = base.as_slice() else {
        return None;
    };
    Some(LoadedWhole {
        sgpr: *sgpr,
        offset: u64::from(load.offset) + first as u64 * DWORD_BYTES,
    })
}

/// The scalar load of site `site` of `cases` (at `site_dwords[site]`) and
/// what its base reads by the pass's `states`, or `None` when the site is
/// not found or not a scalar load.
fn site_load(
    cases: &BTreeMap<usize, Reached>,
    site_dwords: &[usize],
    states: &BTreeMap<usize, State>,
    site: usize,
) -> Option<(ScalarLoad, Vec<Origin>)> {
    let site_at = *site_dwords.get(site)?;
    let inst = cases.get(&site_at)?.case.inst.as_ref()?;
    let load = ScalarLoad::of(inst, base_name(inst.info.name)).ok()?;
    let base = states
        .get(&site_at)?
        .read(inst, inst.operand(Field::Sbase)?);
    Some((load, base))
}

/// The bytes of a descriptor table slot, as the launch numbers its slots
/// (`anaconda_pipeline::launch::table_slots`).
const TABLE_SLOT_BYTES: u64 = SLOT_DWORDS as u64 * DWORD_BYTES;

/// The slots of the descriptor tables at the launch SGPRs `tables` that a
/// buffer instruction `cases` (a survey's) can reach reads its descriptor
/// from, as `(table SGPR, slot)`: each slot a descriptor loaded whole off
/// a table at a static offset covers. A descriptor loaded off any other
/// launch SGPR, at any offset, is taken to be in no table slot. `None`
/// when a buffer descriptor may come from a table slot the pass cannot
/// name: one loaded off a table at an offset register, through a base
/// that is no launch SGPR, or not loaded at all, or anything
/// [`writes_within_tables`] does not follow (an instruction not decoded,
/// a jump or call to a register, a path behind a call with no callee
/// linked). So a slot outside the set is one the program reads no buffer
/// from through its table, whatever it holds, unless it takes a scalar
/// or global load's address from it: that is no descriptor and is not
/// followed.
// shortcut: a launch SGPR that is no table is assumed not to alias a
// table's records. Once the view heap's base is loaded into its own
// launch SGPR (the kind 5 view heap, compute replay plan PR B), a load
// off it can read a named slot's record; a slot that holds no buffer is
// then still refused by the wave, counted, not read wrong. Revisit then.
pub(crate) fn table_slots_read_as_buffers(
    cases: &BTreeMap<usize, Reached>,
    tables: &BTreeSet<usize>,
) -> Option<BTreeSet<(usize, u64)>> {
    let sites = sites_of(cases);
    let states = flow(cases, &sites);
    let site_dwords = site_dwords(&sites);
    let mut slots = BTreeSet::new();
    for (at, reached) in cases {
        let inst = reached.case.inst.as_ref()?;
        let name = base_name(inst.info.name);
        let unfollowed = JUMPS.contains(&name)
            || reached.behind == Behind::Call
            || reached.case.adds() == Behind::Call;
        if unfollowed {
            return None;
        }
        let state = states.get(at)?;
        for (op, _) in reads(inst, name).filter(|(_, kind)| *kind == Use::Buffer) {
            let tuple = state.read(inst, op);
            match loaded_whole(cases, &site_dwords, &states, &tuple) {
                Some(whole) if tables.contains(&whole.sgpr) => {
                    let bytes = tuple.len() as u64 * DWORD_BYTES;
                    let first = whole.offset / TABLE_SLOT_BYTES;
                    let last = (whole.offset + bytes - 1) / TABLE_SLOT_BYTES;
                    slots.extend((first..=last).map(|slot| (whole.sgpr, slot)));
                }
                Some(_) => {}
                None => {
                    let off_a_table_or_unknown = tuple.iter().any(|origin| {
                        let Origin::Loaded { site, .. } = origin else {
                            return true;
                        };
                        let base =
                            site_load(cases, &site_dwords, &states, *site).map(|(_, base)| base);
                        !matches!(
                            base.as_deref(),
                            Some([Origin::Launch(sgpr), ..]) if !tables.contains(sgpr)
                        )
                    });
                    if off_a_table_or_unknown {
                        return None;
                    }
                }
            }
        }
    }
    Some(slots)
}

/// The bytes of a buffer descriptor (V#).
const V_BYTES: u64 = 4 * DWORD_BYTES;

/// Whether `name`, an instruction of a memory encoding, writes memory: a
/// store or an atomic.
fn writes_memory(name: &str) -> bool {
    name.contains("store") || name.contains("atomic")
}

/// The program's write slots by table, when every write to memory that
/// `cases` (a survey's) can reach goes through a buffer descriptor loaded
/// whole off one of the launch SGPRs `tables` (each a descriptor table's
/// address), at a static offset that starts a slot and ends within the
/// table's first `reach` bytes (docs/shader-draw-form.md §12.4 steps 18,
/// 33 and 34): for each SGPR of `tables`, a mask with bit
/// `offset / TABLE_SLOT_BYTES` set for each store through that table, 0
/// for a table no store goes through. Then what the program may write is
/// named by those slots of those tables only. A host's record starts its
/// slot, so a descriptor loaded at any other offset is not one. Why not,
/// for anything the pass cannot follow: an instruction not decoded, a
/// jump or call to a register or a path behind a call with no callee
/// linked, a flat, global or scalar write, a buffer write through any
/// other descriptor, or one at an offset that starts no slot or whose
/// slot is past those read.
// shortcut: image writes (MIMG) are taken to write no buffer: the texels
// stay in the host's texture, so a buffer over the same memory reads what
// was there before, as one over a draw's target does (§11.10, Limits).
// Write them back, or mark the buffers stale, once a run shows such a read.
pub(crate) fn writes_within_tables(
    cases: &BTreeMap<usize, Reached>,
    tables: &BTreeSet<usize>,
    reach: u64,
) -> Result<BTreeMap<usize, SlotMask>, WritesUnknown> {
    let sites = sites_of(cases);
    let states = flow(cases, &sites);
    let site_dwords = site_dwords(&sites);
    let mut slots: BTreeMap<usize, SlotMask> =
        tables.iter().map(|&sgpr| (sgpr, SlotMask::NONE)).collect();
    for (at, reached) in cases {
        let inst = reached
            .case
            .inst
            .as_ref()
            .ok_or(WritesUnknown::NotDecoded)?;
        let name = base_name(inst.info.name);
        let unfollowed = JUMPS.contains(&name)
            || reached.behind == Behind::Call
            || reached.case.adds() == Behind::Call;
        if unfollowed {
            return Err(WritesUnknown::NotFollowed);
        }
        match inst.encoding {
            Encoding::Mubuf | Encoding::Mtbuf if writes_memory(name) => {
                let whole = inst
                    .operand(Field::Srsrc)
                    .zip(states.get(at))
                    .and_then(|(op, state)| {
                        loaded_whole(cases, &site_dwords, &states, &state.read(inst, op))
                    })
                    .filter(|whole| tables.contains(&whole.sgpr))
                    .ok_or(WritesUnknown::NotOffATable)?;
                if whole.offset % TABLE_SLOT_BYTES != 0 {
                    return Err(WritesUnknown::NoSlot(whole.offset));
                }
                let past = WritesUnknown::PastRead(whole.offset);
                if whole.offset + V_BYTES > reach {
                    return Err(past);
                }
                // A slot past the mask's bits cannot be named.
                let slot = u16::try_from(whole.offset / TABLE_SLOT_BYTES).map_err(|_| past)?;
                let bit = SlotMask::bit(slot).ok_or(past)?;
                let mask = slots.entry(whole.sgpr).or_default();
                *mask = mask.union(bit);
            }
            Encoding::Flat | Encoding::Global | Encoding::Smem if writes_memory(name) => {
                return Err(WritesUnknown::MemoryWrite)
            }
            _ => {}
        }
    }
    Ok(slots)
}

/// Runs the pass over `cases`, a survey's.
pub(crate) fn trace(cases: &BTreeMap<usize, Reached>) -> Provenance {
    let sites = sites_of(cases);
    let states = flow(cases, &sites);
    let mut found = Provenance::default();
    let mut used = vec![BTreeSet::new(); sites.len()];
    let mut bases = Vec::new();
    let mut distinct: [BTreeSet<Vec<Origin>>; 3] = Default::default();
    for (at, reached) in cases {
        let (Some(inst), Some(state)) = (&reached.case.inst, states.get(at)) else {
            continue;
        };
        let assumed = reached.behind == Behind::Call;
        let name = base_name(inst.info.name);
        for (op, kind) in reads(inst, name) {
            let tuple = state.read(inst, op);
            for origin in tuple.iter().filter(|_| kind != Use::Copy) {
                if let Origin::Loaded { site, .. } = origin {
                    used[*site].insert(kind.name());
                }
            }
            let class = class(&tuple);
            if op.field == Field::Sbase && sites.contains_key(at) {
                // A launch base names its first SGPR, and a mixed one each
                // dword's launch SGPR or constant, so a survey can tell which
                // launch source (§9.9 step 8) a site reads through.
                let base = match tuple.first() {
                    Some(Origin::Launch(sgpr)) if class == "launch" => format!("launch s{sgpr}"),
                    _ if class == "mixed" => format!("mixed {}", parts(&tuple)),
                    _ => class.to_string(),
                };
                bases.push((*at, inst.info.name, base, assumed));
            }
            let returns = name == JUMP_REGISTER && is_return(&tuple);
            if class == "link" && kind != Use::Copy && !returns {
                count(&mut found.links, format!("read by {name}"), assumed);
            }
            let resource = match kind {
                Use::Buffer => Some(0),
                Use::Image => Some(1),
                Use::Sampler => Some(2),
                Use::Jump => {
                    count(&mut found.calls, format!("{name} {class}"), assumed);
                    None
                }
                _ => None,
            };
            if let Some(resource) = resource {
                let kind = kind.name();
                count(&mut found.resources, format!("{kind} {class}"), assumed);
                if matches!(class, "launch" | "loaded" | "const") {
                    distinct[resource].insert(tuple);
                }
            }
        }
        if name == CALL_PLACE {
            count(&mut found.calls, format!("{name} place"), assumed);
        }
        if rounds(inst, name) {
            count(&mut found.modes, state.mode.to_string(), assumed);
        }
    }
    for (at, mnemonic, base, assumed) in bases {
        let uses: Vec<&str> = used[sites[&at]].iter().copied().collect();
        let uses = if uses.is_empty() {
            "unused".to_string()
        } else {
            uses.join("+")
        };
        count(
            &mut found.sites,
            format!("{mnemonic} {base} -> {uses}"),
            assumed,
        );
    }
    let [regions, images, samplers] = distinct.map(|tuples| tuples.len());
    found.most = Most {
        regions,
        images,
        samplers,
    };
    found
}

/// Whether `inst` is a scalar load: a site.
fn is_load(inst: &Instruction) -> bool {
    inst.encoding == Encoding::Smem && loads(inst)
}

/// Whether `tuple` is one return address whole: its two dwords in order.
fn is_return(tuple: &[Origin]) -> bool {
    match tuple {
        [Origin::Link { calls, dword: 0 }, Origin::Link {
            calls: same,
            dword: 1,
        }] => calls == same,
        _ => false,
    }
}

/// Whether `inst` is a float operation whose result rests on the mode:
/// one that rounds, or a stand-in's (`float::Basis`), an interpolation
/// among them (`input::INTERPOLATED_AS`), the mixed-precision fused
/// multiply-adds (`anaconda_wave::mix`), which round their result, one with
/// an output modifier (`float::Output`), and arithmetic of half floats or of
/// doubles, a conversion or a pack (`vector::rests_on_half_mode`).
fn rounds(inst: &Instruction, name: &str) -> bool {
    let mixes = anaconda_wave::mix::result(name).is_some();
    let vector = matches!(
        inst.encoding,
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p
    );
    let interpolates =
        matches!(Interpolated::of(inst, name), Ok(read) if !matches!(read.read, Read::Mov(_)));
    mixes
        || interpolates
        || vector
            && (rests_on_half_mode(name)
                || matches!(lanewise(name), Some((Lanewise::Float(op), _))
                    if op.basis != Basis::Exact || Output::of(inst).omod != 0))
}

/// The state on entry to each case of `cases` that a path from the first
/// dword reaches; `sites` numbers the scalar loads.
fn flow(
    cases: &BTreeMap<usize, Reached>,
    sites: &BTreeMap<usize, usize>,
) -> BTreeMap<usize, State> {
    flow_steps(cases, sites).0
}

/// [`flow`], and how many cases it took up to get there.
fn flow_steps(
    cases: &BTreeMap<usize, Reached>,
    sites: &BTreeMap<usize, usize>,
) -> (BTreeMap<usize, State>, usize) {
    let mut states = BTreeMap::from([(0, State::launch())]);
    let mut steps = 0;
    // Lowest dword first, so that a join waits for the paths before it. Last
    // in, first out, the second arm of each if-else ran all behind it again.
    let mut work = BTreeSet::from([0]);
    while let Some(at) = work.pop_first() {
        steps += 1;
        let (Some(reached), Some(state)) = (cases.get(&at), states.get(&at)) else {
            continue;
        };
        let Some(inst) = &reached.case.inst else {
            continue;
        };
        let mut after = state.clone();
        after.step(at, inst, sites.get(&at).copied());
        // What follows a call with no callee is an assumed return.
        let unknown = (reached.case.adds() == Behind::Call).then(State::unknown);
        let next = unknown.as_ref().unwrap_or(&after);
        let edges = reached.successors.iter().map(|&to| (to, next));
        for (to, state) in edges.chain(reached.called.map(|to| (to, &after))) {
            let changed = match states.entry(to) {
                Entry::Vacant(new) => {
                    new.insert(state.clone());
                    true
                }
                Entry::Occupied(mut old) => old.get_mut().join(state),
            };
            if changed {
                work.insert(to);
            }
        }
    }
    (states, steps)
}

/// The pass's parts of the survey line, each after ` | ` when it holds
/// something: `sites:`, `resources:`, `calls:`, `link:`, `mode:`, `most:`.
impl fmt::Display for Provenance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (name, tally) in [
            ("sites: ", &self.sites),
            ("resources: ", &self.resources),
            ("calls: ", &self.calls),
            ("link: ", &self.links),
            ("mode: ", &self.modes),
        ] {
            tallied(f, name, tally)?;
        }
        let Most {
            regions,
            images,
            samplers,
        } = self.most;
        if self.most != Most::default() {
            write!(
                f,
                " | most: regions {regions}, images {images}, samplers {samplers}"
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
