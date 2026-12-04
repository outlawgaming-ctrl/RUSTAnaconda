//! Why a run stops before `s_endpgm`. The interpreter is exact or it says
//! why not: nothing is skipped or approximated.

use anaconda_rdna::DecodeError;
use std::fmt;

/// Why the interpreter gives no result for an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// An opcode the interpreter does not run.
    Opcode,
    /// A modifier it does not apply (SDWA, a VOP3 omod or op_sel bit, a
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
        /// The instruction as llvm-mc prints it.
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
