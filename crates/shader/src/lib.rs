//! `anaconda-shader`: the shader translator (design.md §3, wave64; §5
//! step 5).
//!
//! [`lower`] turns a decoded RDNA2 wave64 program into a host compute
//! shader, as HLSL any Direct3D 12 driver compiles ([`PROFILE`]). One host
//! thread runs one console wave, lane by lane, so the result is the same on
//! every host: no host wave size, lane order or driver decides it. A lane
//! mask is a pair of dwords, the two wave32 halves of design §3, and each
//! instruction reads every lane before it writes one.
//!
//! The shader is exact or it stops: it does what `anaconda-wave` does for
//! every instruction that crate runs, by that crate's own operand rules,
//! opcode tables and lane patterns, and stops by name ([`Stop`]) where the
//! interpreter refuses. Its tests run the same programs on both and compare
//! every register.
//!
//! Each wave's registers are a run of dwords in one buffer ([`Layout`]). A
//! wave that stopped did not do its work; reading its outcome counts
//! `Hatch::ShaderStopped`.
//!
//! [`lower`] gives the wave form: a whole wave of 64 lanes. A draw runs
//! each vertex or pixel in a host invocation of its own, as a wave
//! launched with that one lane; [`lower_lane`] gives that lowering, the
//! draw form (docs/shader-draw-form.md). It is the same lowering with a
//! state and lane loops of the one lane, and it stops where the
//! interpreter refuses such a wave (`anaconda_wave::launch`).
//!
//! [`container::read`] gives the program of a shader as the title hands it
//! to pipeline creation.

#![deny(missing_docs)]

pub mod container;
mod draw;
mod emit;
mod state;

pub use anaconda_wave::export::ColourFormat;
pub use draw::{
    ColourTarget, DrawError, DrawStop, Launch, Linkage, PARAMETERS_OUT, PIXEL_PROFILE, PIXEL_STOPS,
    VERTEX_PROFILE, VERTEX_STOPS,
};
pub use state::{memory_image, Layout, Slot, Stop};

use anaconda_measure::{Hatch, HatchTally};
use anaconda_rdna::ErrorKind;
use anaconda_wave::lanes::{
    BANK_LANES, DPP8_LANES, PERMLANE_SELECT_BITS, PERMUTE_LANE_BYTES, ROW_LANES,
};
use anaconda_wave::memory::{BASE_HIGH, NO_BOUND, RAW_DWORDS, STRIDE_ONE, STRIDE_SHIFT};
use anaconda_wave::scalar::NOT_FOUND;
use anaconda_wave::{Error, HALF_LANES, LANES, QUAD_LANES};
use emit::{Emitter, NO_LANE};
use state::{Status, AT, EXEC, SCC, STATUS, STEPS, VCC};
use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::fmt::Write;

/// The lowered shader's entry point.
pub const ENTRY: &str = "main";
/// The profile the lowered shader compiles for: no host wave operations
/// and no 64-bit integers, so every Direct3D 12 driver runs it.
pub const PROFILE: &str = "cs_5_0";

/// What [`Lowered::stops_by_name`] calls a word that does not decode.
pub const UNDECODED: &str = "(undecoded word)";
/// What it calls a program that runs past its last dword: no `s_endpgm`
/// on the way, or an instruction the end cuts.
pub const PAST_END: &str = "(ran past the program end)";
/// What it calls a branch outside the program.
pub const BRANCH_OUTSIDE: &str = "(branch outside the program)";
/// What it calls a stop that is not a reason of the program's.
const NO_REASON: &str = "(not a reason)";

/// The helpers every lowered shader starts with.
const PRELUDE: &str = include_str!("prelude.hlsl");
/// Spaces a nested block is indented by.
const INDENT: usize = 4;

/// What running a lowered program exactly costs, by what it was lowered to
/// (design §3: the exact form is costly, and its cost is measured).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cost {
    /// Instructions with a lowering.
    pub instructions: u32,
    /// Of those, the ones that loop over the wave's 64 lanes.
    pub lane_loops: u32,
    /// Of those, the ones that move a value between lanes.
    pub cross_lane: u32,
}

/// A program as a host shader.
#[derive(Clone, Debug)]
pub struct Lowered {
    /// The shader: HLSL for [`PROFILE`], entry point [`ENTRY`]. Its
    /// bindings are `RWStructuredBuffer<uint> waves : register(u0)`, the
    /// waves' states end to end, and `StructuredBuffer<uint> memory :
    /// register(t0)`, the memory every wave is given
    /// ([`memory_image`]); thread `x` of a dispatch runs wave `x`.
    pub hlsl: String,
    /// Where the shader keeps a wave's registers.
    pub layout: Layout,
    /// What the shader costs to run.
    pub cost: Cost,
    /// The constants the program's text uses, before the state it is run on.
    head: String,
    /// The program's text after its state: the prelude, the tables, a
    /// function per instruction and `run`, the whole run.
    program: String,
    /// Why the shader stops, by status number less one.
    reasons: Vec<Stop>,
    step_limit: u32,
}

/// Lowers `program`, run from its first dword. A wave still running after
/// `step_limit` instructions stops there, so a runaway loop cannot hang the
/// GPU (design §3).
///
/// Lowering never fails: where the interpreter would stop, or an
/// instruction has no lowering, the shader stops the wave with that reason
/// ([`Lowered::stops`]) if the wave gets there.
pub fn lower(program: &[u32], step_limit: u32) -> Lowered {
    lowered(program, step_limit, LANES)
}

/// As [`lower`], for a wave launched with lane 0 alone
/// (`Wave64::launched` 1, as `Wave64::alone` gives): the wave of one
/// vertex or pixel of a draw. The state holds only that lane
/// ([`Layout::lanes`]).
pub fn lower_lane(program: &[u32], step_limit: u32) -> Lowered {
    lowered(program, step_limit, 1)
}

/// `program` lowered for waves launched with their first `launched` lanes.
// Only 1 and 64 are public: a launch of a pixel's quad needs more than
// the count (docs/shader-draw-form.md, the quad launch).
fn lowered(program: &[u32], step_limit: u32, launched: usize) -> Lowered {
    let mut emitter = Emitter::new(program, launched);
    let mut cases = BTreeMap::new();
    let mut reached = vec![0];
    while let Some(at) = reached.pop() {
        if let Entry::Vacant(case) = cases.entry(at) {
            case.insert(emitter.case(at, &mut reached));
        }
    }

    let layout = emitter.layout;
    let launched_mask = u64::MAX >> (LANES - launched);
    let mut text = String::new();
    for (name, value) in [
        ("LANES", LANES),
        ("HELD", launched),
        ("LAUNCHED_LOW", launched_mask as u32 as usize),
        ("LAUNCHED_HIGH", (launched_mask >> u32::BITS) as usize),
        ("HALF_LANES", HALF_LANES),
        ("QUAD_LANES", QUAD_LANES),
        ("ROW_LANES", ROW_LANES),
        ("BANK_LANES", BANK_LANES),
        ("DPP8_LANES", DPP8_LANES),
        ("PERMLANE_SELECT_BITS", PERMLANE_SELECT_BITS),
        ("PERMUTE_LANE_BYTES", PERMUTE_LANE_BYTES as usize),
        ("NOT_FOUND", NOT_FOUND as usize),
        ("NO_LANE", NO_LANE as usize),
        ("VCC", VCC),
        ("EXEC", EXEC),
        ("SCC", SCC),
        ("STATUS", STATUS),
        ("AT", AT),
        ("STEPS", STEPS),
        ("WAVE_DWORDS", layout.wave_dwords()),
        ("STEP_LIMIT", step_limit as usize),
        ("ENDED", Status::ENDED as usize),
        ("STEP_LIMITED", Status::STEP_LIMIT as usize),
        ("RUNNING", Status::RUNNING as usize),
        ("NO_CASE", Status::NO_CASE as usize),
        ("STRIDE_SHIFT", STRIDE_SHIFT as usize),
        ("STRIDE_ONE", STRIDE_ONE as usize),
        ("NO_BOUND", NO_BOUND as usize),
        ("RAW_DWORDS", RAW_DWORDS as usize),
        ("BASE_HIGH", BASE_HIGH as usize),
    ] {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    let mut program = String::from(PRELUDE);
    program += &emitter.tables;
    for (at, case) in &cases {
        let _ = write!(
            program,
            "\nuint2 at_{at}()\n{{\nuint go = {at}u;\nuint stop = RUNNING;\n{case}return uint2(go, stop);\n}}\n"
        );
    }
    program += RUN_START;
    for at in cases.keys() {
        let _ = writeln!(program, "case {at}u:\nnext = at_{at}();\nbreak;");
    }
    program += RUN_END;

    Lowered {
        hlsl: indented(&(text.clone() + COMPUTE_STATE + &program + COMPUTE_MAIN)),
        head: text,
        program,
        layout,
        cost: emitter.cost,
        reasons: emitter.reasons,
        step_limit,
    }
}

/// The compute entry's state: the waves' states end to end in `waves`,
/// thread `x` running wave `x`.
const COMPUTE_STATE: &str = "
RWStructuredBuffer<uint> waves : register(u0);
// The first dword of the wave this thread runs.
static uint wave_base;

uint ld(uint index)
{
return waves[wave_base + index];
}

void st(uint index, uint value)
{
waves[wave_base + index] = value;
}
";

/// The compute entry: thread `x` runs wave `x`.
const COMPUTE_MAIN: &str = "
[numthreads(1, 1, 1)]
void main(uint3 wave : SV_DispatchThreadID)
{
wave_base = wave.x * WAVE_DWORDS;
run();
}
";

/// The run of the wave in the state, down to the first case: the wave runs
/// one instruction a turn until it stops, and the step limit is tested
/// before each.
///
/// Each instruction is a function of its own (`at_` and its dword), which
/// gives where the wave goes next and whether it stops, and a case only
/// takes that pair. The switch is marked `[branch]`: left to choose, FXC
/// tries to flatten it and fails ("internal error: l-value expected") on
/// programs with several conditional branches, and on an assignment from
/// inside a block of a case to a variable the loop carries.
///
/// The loop is marked `[fastopt]`, which keeps FXC from unrolling it. With
/// no mark, FXC unrolled the step limit's turns of one short program lowered
/// for one lane (`v_cmpx` then `exp`) and took 136 s over it on CI. With
/// `[loop]`, it refuses that program ("can't unroll loops marked with
/// loop attribute").
const RUN_START: &str = "
void run()
{
uint pc = 0u;
uint steps = 0u;
uint stop = RUNNING;
[fastopt] while (stop == RUNNING)
{
if (steps == STEP_LIMIT)
{
stop = STEP_LIMITED;
}
else
{
steps++;
uint2 next = uint2(pc, NO_CASE);
[branch] switch (pc)
{
";

/// The run after the last case: how it ended, for [`Lowered::outcome`].
const RUN_END: &str = "}
pc = next.x;
stop = next.y;
}
}
st(STATUS, stop);
st(AT, pc);
st(STEPS, steps);
}
";

/// `text` with each line indented by the braces around it.
fn indented(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    let mut depth = 0usize;
    for line in text.lines() {
        let line = line.trim();
        let closes = line.starts_with('}');
        // A line holding a whole `{ ... }` leaves the depth as it was.
        let opens = line.matches('{').count();
        let shuts = line.matches('}').count();
        if closes {
            depth = depth.saturating_sub(1);
        }
        if !line.is_empty() {
            out += &" ".repeat(depth * INDENT);
            out += line;
        }
        out.push('\n');
        depth = (depth + opens).saturating_sub(shuts - usize::from(closes));
    }
    out
}

impl Lowered {
    /// Every reason the shader can stop a wave for, other than the step
    /// limit: what the program holds that the interpreter refuses or the
    /// translator does not lower yet. Empty for a program that runs whole.
    pub fn stops(&self) -> &[Stop] {
        &self.reasons
    }

    /// [`stops`](Lowered::stops) counted by what stops the wave: the
    /// mnemonic of an instruction that is refused or not lowered, or the
    /// kind of fault in the program. This is the list of what the
    /// translator still owes the program, and of the instructions it
    /// lowers that stop for some values a wave can hold.
    pub fn stops_by_name(&self) -> BTreeMap<&str, usize> {
        let mut counts = BTreeMap::new();
        for stop in &self.reasons {
            let name = match stop {
                Stop::Program(Error::Refused { instruction, .. })
                | Stop::NotLowered { instruction, .. } => {
                    instruction.split_whitespace().next().unwrap_or_default()
                }
                Stop::Program(Error::Decode(e)) => match e.kind {
                    ErrorKind::OutOfRange | ErrorKind::Truncated { .. } => PAST_END,
                    _ => UNDECODED,
                },
                Stop::Program(Error::BranchOutside { .. }) => BRANCH_OUTSIDE,
                // The shader gives these for a run, never for a program.
                Stop::Program(Error::StepLimit { .. }) | Stop::NotRun | Stop::BadStatus(_) => {
                    NO_REASON
                }
            };
            *counts.entry(name).or_default() += 1;
        }
        counts
    }

    /// How the wave whose `state` the shader left ran: the number of
    /// instructions, as `Wave64::run` gives it, or why the wave stopped.
    /// A stopped wave keeps the state the last completed instruction left,
    /// and is counted in `tally` as `Hatch::ShaderStopped`.
    ///
    /// Panics when `state` is not one wave's state in this layout.
    pub fn outcome(&self, state: &[u32], tally: &HatchTally) -> Result<u64, Stop> {
        self.layout.check(state);
        let stop = match state[STATUS] {
            Status::ENDED => return Ok(u64::from(state[STEPS])),
            Status::STEP_LIMIT => Stop::Program(Error::StepLimit {
                offset: state[AT] as usize,
                limit: u64::from(self.step_limit),
            }),
            Status::NOT_RUN => Stop::NotRun,
            status => match self.reasons.get((status as usize).wrapping_sub(1)) {
                Some(reason) => reason.clone(),
                None => Stop::BadStatus(status),
            },
        };
        tally.add(Hatch::ShaderStopped);
        Err(stop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_wave::Wave64;

    /// `s_nop 0`.
    const NOP: u32 = 0xbf80_0000;
    /// `s_endpgm`.
    const ENDPGM: u32 = 0xbf81_0000;
    /// `s_branch 5`.
    const BRANCH_5: u32 = 0xbf82_0005;
    const STEP_LIMIT: u32 = 7;

    /// The state of a new wave with `status`, `at` and `steps` as a shader
    /// would leave them.
    fn left(lowered: &Lowered, status: u32, at: u32, steps: u32) -> Vec<u32> {
        let mut state = lowered.layout.store(&Wave64::new());
        (state[STATUS], state[AT], state[STEPS]) = (status, at, steps);
        state
    }

    #[test]
    fn an_outcome_is_the_interpreters_and_every_stopped_wave_is_counted() {
        let program = [NOP, BRANCH_5, ENDPGM];
        let lowered = lower(&program, STEP_LIMIT);
        let outside = Error::BranchOutside {
            offset: 1,
            target: 7,
        };
        assert_eq!(lowered.stops(), [Stop::Program(outside.clone())]);
        assert_eq!(
            Wave64::new().run(&program, u64::from(STEP_LIMIT)),
            Err(outside.clone())
        );

        let tally = HatchTally::new();
        let ended = left(&lowered, Status::ENDED, 2, 3);
        assert_eq!(lowered.outcome(&ended, &tally), Ok(3));
        assert_eq!(tally.get(Hatch::ShaderStopped), 0, "an ended wave is none");

        let stops = [
            (1, Stop::Program(outside)),
            (
                Status::STEP_LIMIT,
                Stop::Program(Error::StepLimit {
                    offset: 2,
                    limit: u64::from(STEP_LIMIT),
                }),
            ),
            (Status::NOT_RUN, Stop::NotRun),
            (2, Stop::BadStatus(2)),
            (Status::RUNNING, Stop::BadStatus(Status::RUNNING)),
        ];
        for (count, (status, stop)) in (1..).zip(stops) {
            let state = left(&lowered, status, 2, 3);
            assert_eq!(lowered.outcome(&state, &tally), Err(stop));
            assert_eq!(tally.get(Hatch::ShaderStopped), count);
        }
    }

    #[test]
    fn only_what_the_program_reaches_is_lowered_and_only_its_vgprs_have_state() {
        // s_branch 1 over v_mov_b32 v9, 7 to v_mov_b32 v1, 7.
        let lowered = lower(&[0xbf82_0001, 0x7e12_0287, 0x7e02_0287, ENDPGM], STEP_LIMIT);
        assert_eq!(lowered.layout.slots(), [Slot::Vgpr(1)]);
        assert!(lowered.stops().is_empty());
        assert_eq!(
            lowered.cost,
            Cost {
                instructions: 3,
                lane_loops: 1,
                cross_lane: 0
            }
        );
        assert!(lowered.hlsl.contains("uint2 at_2()"));
        assert!(!lowered.hlsl.contains("uint2 at_1()"));
    }

    #[test]
    fn a_lowering_for_one_lane_holds_one_lane_and_has_that_waves_stops() {
        use anaconda_wave::launch::{CROSSES_UNLAUNCHED, LANE_NOT_LAUNCHED};
        /// `v_mov_b32 v1, 7`.
        const MOVE: u32 = 0x7e02_0287;
        /// `v_readlane_b32 s0, v0, 40`.
        const READ_LANE: [u32; 2] = [0xd760_0000, 0x0001_5100];
        let program = [MOVE, READ_LANE[0], READ_LANE[1], ENDPGM];
        let refused = |offset, instruction: &str, refusal| {
            Stop::Program(Error::Refused {
                offset,
                instruction: instruction.to_string(),
                refusal,
            })
        };

        let whole = lower(&program, STEP_LIMIT);
        assert_eq!(whole.layout.lanes(), LANES);
        assert!(whole.stops().is_empty());
        assert!(whole.hlsl.contains("static const uint HELD = 64u;"));
        let tests = |hlsl: &str| hlsl.matches("if (outside_launched())").count();
        assert_eq!(tests(&whole.hlsl), 0, "launched whole, no lane is outside");

        let lane = lower_lane(&program, STEP_LIMIT);
        assert_eq!(lane.layout.lanes(), 1);
        assert_eq!(lane.layout.wave_dwords(), state::SLOTS + 1, "v1, one lane");
        assert!(lane.hlsl.contains("static const uint HELD = 1u;"));
        assert!(lane.hlsl.contains("static const uint LAUNCHED_LOW = 1u;"));
        assert!(lane.hlsl.contains("static const uint LAUNCHED_HIGH = 0u;"));
        assert_eq!(
            lane.stops(),
            [
                refused(0, "v_mov_b32_e32 v1, 7", LANE_NOT_LAUNCHED),
                refused(1, "v_readlane_b32 s0, v0, 40", CROSSES_UNLAUNCHED),
            ]
        );
        assert_eq!(tests(&lane.hlsl), 1, "the move's");
        // What comes after an instruction that always stops is not lowered.
        assert!(!lane.hlsl.contains("uint2 at_3()"));

        // An instruction refused whatever the wave holds still stops first
        // for a lane that was not launched, as the interpreter does.
        /// `v_add_f32_e32 v0, v1, v2`.
        const FLOAT_ADD: u32 = 0x0600_0501;
        let lane = lower_lane(&[FLOAT_ADD, ENDPGM], STEP_LIMIT);
        let reasons = lane.stops().iter().map(|stop| match stop {
            Stop::Program(Error::Refused { refusal, .. }) => *refusal,
            other => panic!("{other}"),
        });
        let reasons: Vec<_> = reasons.collect();
        assert_eq!(reasons, [anaconda_wave::Refusal::Opcode, LANE_NOT_LAUNCHED]);
        assert_eq!(tests(&lane.hlsl), 1);
        let high = lowered(&[ENDPGM], STEP_LIMIT, 33);
        assert!(high
            .hlsl
            .contains("static const uint LAUNCHED_LOW = 4294967295u;"));
        assert!(high.hlsl.contains("static const uint LAUNCHED_HIGH = 1u;"));
    }

    #[test]
    fn stops_are_counted_by_the_instruction_or_fault_that_makes_them() {
        /// `v_add_f32_e32 v0, v1, v2`, which the interpreter refuses.
        const FLOAT_ADD: u32 = 0x0600_0501;
        /// No encoding has these high bits.
        const NO_ENCODING: u32 = 0xec44_60cd;
        // Branches lead to each fault: two float adds, a word that does
        // not decode and a branch outside.
        let program = [
            0xbf85_0002, // s_cbranch_scc1 2
            FLOAT_ADD,
            ENDPGM,
            0xbf85_0001, // s_cbranch_scc1 1
            FLOAT_ADD,
            0xbf85_0001, // s_cbranch_scc1 1
            NO_ENCODING,
            BRANCH_5,
        ];
        let lowered = lower(&program, STEP_LIMIT);
        let counts: Vec<_> = lowered.stops_by_name().into_iter().collect();
        assert_eq!(
            counts,
            [(BRANCH_OUTSIDE, 1), (UNDECODED, 1), ("v_add_f32_e32", 2)]
        );
        // No `s_endpgm`, and a literal the end cuts (`s_mov_b32 s0, lit`).
        const MOV_LITERAL: u32 = 0xbe80_03ff;
        for program in [&[0xbf80_0000][..], &[MOV_LITERAL]] {
            let lowered = lower(program, STEP_LIMIT);
            let counts: Vec<_> = lowered.stops_by_name().into_iter().collect();
            assert_eq!(counts, [(PAST_END, 1)], "{program:#x?}");
        }
        assert!(lower(&[ENDPGM], STEP_LIMIT).stops_by_name().is_empty());
    }

    #[test]
    fn blocks_are_indented_by_their_braces() {
        assert_eq!(
            indented("a\n{\nb { c }\n{\nd\n}\n}\ne\n"),
            "a\n{\n    b { c }\n    {\n        d\n    }\n}\ne\n"
        );
    }
}
