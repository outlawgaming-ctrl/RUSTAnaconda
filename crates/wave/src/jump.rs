//! Jumps between code runs (the shader resources plan, D3).
//!
//! A program is made of code runs ([`Code`]): the main run, which a wave
//! starts at, and the callees, each at the address of its first dword.
//! `s_setpc_b64` and `s_swappc_b64` go to a 64-bit address, which the wave
//! finds among the known entries: the callees' entries and the dwords after
//! the calls it has made to SGPRs (a call to `null` hands over no return
//! address). An address that is neither is refused
//! ([`CODE_NOT_GIVEN`]): no code is assumed to be there.
//!
//! A call (`s_swappc_b64`, `s_call_b64`) writes the return address to its
//! destination pair. The address the console runs the code at is not
//! established, so the wave writes a token instead ([`link`]) that names
//! the dword after the call, and a return to the token goes there. Only a
//! copy or a jump may read a token: any other reader would see the token
//! as a number. Behind the vertex fetch the shader crate's static scan
//! refuses every read of the pair, copies and jumps too (`LinkRead`,
//! `anaconda_shader::input`). The interpreter has no provenance and does
//! not look for such readers; it never sees a token it did not write as a
//! known entry.

use crate::access::Register;
use crate::scalar::{destination, immediate};
use crate::{Error, Flow, Refusal, Wave64};
use anaconda_rdna::table::Field;
use anaconda_rdna::{Instruction, Operand, Value};
use std::collections::BTreeMap;

/// The jump to a register's address, which a return is.
pub const JUMP_REGISTER: &str = "s_setpc_b64";
/// The call to a register's address.
pub const CALL_REGISTER: &str = "s_swappc_b64";
/// The call to a place in the program: the dword after it plus its signed
/// immediate in dwords, as for a branch (CREDITS.md).
pub const CALL_PLACE: &str = "s_call_b64";
/// The calls: the instructions that write a return address.
pub const CALLS: [&str; 2] = [CALL_REGISTER, CALL_PLACE];

/// What the interpreter gives a jump to an address that is no known entry.
pub const CODE_NOT_GIVEN: Refusal =
    Refusal::Unestablished("a jump to an address that is no known code entry");

/// What it gives a call whose return address goes anywhere but SGPRs or
/// `null`: a token in EXEC, VCC or M0 would be read as a number.
pub const LINK_DESTINATION: Refusal =
    Refusal::Unestablished("a return address written to a register other than SGPRs");

/// What it gives a call whose source is a literal. The return address is
/// the instruction's address plus 4 (CREDITS.md); with a literal dword
/// after the instruction word, whether that names the literal or the dword
/// after it is not established.
pub const CALL_LITERAL: Refusal =
    Refusal::Unestablished("a call whose source is a literal: its return address");

/// The high 16 bits of every link token. The value is arbitrary, since no
/// token is read as a number; [`Code::new`] refuses a callee entry that has
/// it, so a token and an entry are never the same address.
const LINK_TAG: u64 = 0x4c4b;
/// Where the tag starts.
const TAG_SHIFT: u32 = 48;
/// Where the run's number starts; the dword offset is below it.
const RUN_SHIFT: u32 = 32;
/// The most code runs a program has: a run's number has the bits between
/// the offset and the tag.
const MOST_RUNS: usize = 1 << (TAG_SHIFT - RUN_SHIFT);

/// The token a call in code run `run` writes as its return address, for
/// the dword `next` after it. The lowering writes the same token.
///
/// Panics when the run or the offset does not fit, which [`Code::new`]
/// rules out for every program.
pub fn link(run: usize, next: usize) -> u64 {
    assert!(run < MOST_RUNS, "code run {run}: more than {MOST_RUNS}");
    let next = u32::try_from(next).expect("a code run's dword offset fits 32 bits");
    LINK_TAG << TAG_SHIFT | (run as u64) << RUN_SHIFT | u64::from(next)
}

/// A place in a program: a code run and a dword offset in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    /// The code run: 0 is the main one, then the callees in order.
    pub(crate) run: usize,
    /// The dword offset in that run.
    pub(crate) at: usize,
}

/// A code run a jump can go to: its dwords, and the address of the first.
#[derive(Clone, Copy, Debug)]
pub struct Callee<'a> {
    /// The address a jump or call names to reach the first dword.
    pub entry: u64,
    /// The run's dwords.
    pub code: &'a [u32],
}

/// A program made of code runs: the main run, which a wave starts at, and
/// the callees a jump can reach.
#[derive(Clone, Debug)]
pub struct Code<'a> {
    main: &'a [u32],
    callees: Vec<Callee<'a>>,
}

impl<'a> Code<'a> {
    /// A program of one run and no callees.
    pub fn main(main: &'a [u32]) -> Code<'a> {
        Code {
            main,
            callees: Vec::new(),
        }
    }

    /// A program of the main run and `callees`. Refused, with
    /// [`Error::Code`], when two callees have one entry, an entry has the
    /// high bits of a link token, there are more runs than a token can
    /// name, or a run is longer than its offsets.
    pub fn new(main: &'a [u32], callees: Vec<Callee<'a>>) -> Result<Code<'a>, Error> {
        if callees.len() >= MOST_RUNS {
            return Err(Error::Code("more code runs than a link token names"));
        }
        let mut runs = std::iter::once(main).chain(callees.iter().map(|callee| callee.code));
        if runs.any(|run| u32::try_from(run.len()).is_err()) {
            return Err(Error::Code("a code run longer than 32-bit offsets"));
        }
        let mut entries = Vec::with_capacity(callees.len());
        for callee in &callees {
            if callee.entry >> TAG_SHIFT == LINK_TAG {
                return Err(Error::Code("a callee entry with the high bits of a link"));
            }
            if entries.contains(&callee.entry) {
                return Err(Error::Code("two callees at one entry"));
            }
            entries.push(callee.entry);
        }
        Ok(Code { main, callees })
    }

    /// The dwords of code run `run`.
    pub(crate) fn run(&self, run: usize) -> &'a [u32] {
        match run {
            0 => self.main,
            _ => self.callees[run - 1].code,
        }
    }

    /// The callees' entries, by address: the entries a wave knows before
    /// it makes a call.
    pub(crate) fn entries(&self) -> BTreeMap<u64, Place> {
        (1..)
            .zip(&self.callees)
            .map(|(run, callee)| (callee.entry, Place { run, at: 0 }))
            .collect()
    }
}

/// Whether `name` (see [`base_name`](crate::base_name)) is one of the jumps
/// and calls this module runs.
pub fn is_jump(name: &str) -> bool {
    [JUMP_REGISTER, CALL_REGISTER, CALL_PLACE].contains(&name)
}

/// Where a call writes its return address: its destination, which must be
/// SGPRs or `null`. `None` for any instruction that is not a call, and for
/// a call to `null`, which hands over no return address: its token is no
/// entry the wave knows. A call with a literal source is refused
/// ([`CALL_LITERAL`]).
pub fn link_destination<'i>(
    inst: &'i Instruction,
    name: &str,
) -> Result<Option<&'i Operand>, Refusal> {
    if !CALLS.contains(&name) {
        return Ok(None);
    }
    if inst
        .operand(Field::Ssrc0)
        .is_some_and(|source| matches!(source.value, Value::Literal(_)))
    {
        return Err(CALL_LITERAL);
    }
    let dst = destination(inst)?;
    match Register::written(inst, dst)? {
        (Register::Sgpr(_), true) => Ok(Some(dst)),
        (Register::Null, true) => Ok(None),
        _ => Err(LINK_DESTINATION),
    }
}

impl Wave64 {
    /// Runs jump or call `inst`, named `name`, as far as where it goes. The
    /// caller writes the link once the target is found.
    pub(crate) fn jump(&self, inst: &Instruction, name: &str) -> Result<Flow, Refusal> {
        link_destination(inst, name)?;
        if name == CALL_PLACE {
            return Ok(Flow::Branch(immediate(inst)?));
        }
        let source = inst.operand(Field::Ssrc0).ok_or(Refusal::Operand)?;
        Ok(Flow::Jump(self.read(inst, source)?))
    }
}

#[cfg(test)]
mod tests;
