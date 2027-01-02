//! Why a run stops before `s_endpgm`. The interpreter is exact or it says
//! why not: nothing is skipped or approximated.

use crate::image;
use anaconda_rdna::{DecodeError, Instruction};
use std::fmt;

/// Why the interpreter gives no result for an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// An opcode the interpreter does not run.
    Opcode,
    /// A modifier it does not apply (SDWA, a VOP3 op_sel bit, an omod,
    /// clamp, abs or neg bit where the opcode is not a float one or has
    /// no such modifier, a source modifier, GDS), named.
    Modifier(&'static str),
    /// An operand it does not model: trap temporaries, apertures, LDS
    /// direct, the POPS wave id, VGPR tuples.
    Operand,
    /// A case whose result on the hardware is not established, described.
    /// No result is given rather than a guess.
    Unestablished(&'static str),
}

impl Refusal {
    /// Whether it is for how the instruction is written, whatever the wave
    /// holds, and not for its opcode alone.
    pub fn of_the_form(&self) -> bool {
        matches!(self, Refusal::Modifier(_) | Refusal::Operand) || *self == image::FORM
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Opcode => f.write_str("opcode not run by the reference interpreter"),
            Refusal::Modifier(name) => write!(f, "modifier not applied: {name}"),
            Refusal::Operand => f.write_str("operand not modelled"),
            Refusal::Unestablished(what) => write!(f, "hardware result not established: {what}"),
        }
    }
}

/// Why a run stopped before `s_endpgm`. The wave keeps the state the last
/// completed instruction left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// A word could not be decoded, or the program ran past its end.
    Decode(DecodeError),
    /// An instruction the interpreter refuses; it wrote nothing.
    Refused {
        /// Dword offset of the instruction.
        offset: usize,
        /// The instruction as llvm-mc prints it, then its words in hex when
        /// it is refused for how it is written ([`Error::refused`]).
        instruction: String,
        /// Why.
        refusal: Refusal,
    },
    /// The step limit was reached: a runaway loop (design §3).
    StepLimit {
        /// Dword offset of the next instruction.
        offset: usize,
        /// Instructions run.
        limit: u64,
    },
    /// A branch to a dword outside the program.
    BranchOutside {
        /// Dword offset of the branch.
        offset: usize,
        /// The dword it branches to.
        target: i64,
    },
    /// Code runs a program cannot be made of, and why (see
    /// [`Code::new`](crate::jump::Code::new)).
    Code(&'static str),
    /// A stop in a callee's code run: its number (from 1) and the stop,
    /// whose offset is in that run.
    InRun {
        /// The code run.
        run: usize,
        /// The stop.
        error: Box<Error>,
    },
}

impl Error {
    /// The stop at `inst`, at dword `offset` of `program`, refused for
    /// `refusal`. One refused for how it is written has its words too: its
    /// text leaves out a bit its opcode has no name for, as op_sel's two
    /// high ones of a `v_permlanex16_b32` (docs/shader-draw-form.md §12.4
    /// step 129).
    pub fn refused(program: &[u32], offset: usize, inst: &Instruction, refusal: Refusal) -> Error {
        let mut instruction = inst.to_string();
        if refusal.of_the_form() {
            let words = &program[offset..offset + inst.dwords];
            let words: Vec<_> = words.iter().map(|w| format!("{w:#010x}")).collect();
            instruction += &format!(" ({})", words.join(" "));
        }
        Error::Refused {
            offset,
            instruction,
            refusal,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Decode(e) => write!(f, "{e}"),
            Error::Refused {
                offset,
                instruction,
                refusal,
            } => write!(f, "dword {offset}: {instruction}: {refusal}"),
            Error::StepLimit { offset, limit } => {
                write!(
                    f,
                    "dword {offset}: still running after {limit} instructions"
                )
            }
            Error::BranchOutside { offset, target } => {
                write!(
                    f,
                    "dword {offset}: branch to dword {target}, outside the program"
                )
            }
            Error::Code(why) => write!(f, "code runs not accepted: {why}"),
            Error::InRun { run, error } => write!(f, "code run {run}: {error}"),
        }
    }
}

impl std::error::Error for Error {}
