//! The survey: what a program needs past its first stops
//! (docs/shader-draw-form.md §10).
//!
//! Lowering follows only what a wave can reach, so it never looks behind an
//! instruction that stops every wave. [`survey`] runs the same worklist in
//! a mode that goes on past such an instruction, and counts what it finds.
//! There is no second decoder and no sweep of the code: only dwords an
//! instruction leads to are decoded, so data in the code is not.
//!
//! What a survey finds behind a stop is not what a wave would do there: the
//! registers the stopped instruction would have written hold something
//! else. Behind a call with no callee linked that is every register, and
//! the path itself is an assumption (that the callee returns to the next
//! dword), so those findings are counted apart ([`Count::assumed`]).
//!
//! A path that goes on past a stop may also walk off the code: into data,
//! or past the program's end. So a fault found behind a stop is counted
//! under its own name ([`BEHIND_A_STOP`]), apart from the faults a wave
//! can reach.

use crate::emit::{reach, Behind, Emitter};
use crate::input::{behind_call, BehindCall, InputRecord};
use crate::provenance::{trace, Provenance};
use crate::{stop_name, Stop};
use anaconda_rdna::table::Field;
use anaconda_rdna::{Hwreg, Image, Instruction, Modifiers, Special, Value, Wave};
use anaconda_wave::export::Kind;
use anaconda_wave::memory::DWORD_BYTES;
use anaconda_wave::scalar::register_write;
use anaconda_wave::Error;
use std::collections::BTreeMap;
use std::fmt;

/// The most first stops a survey's line names in full; the rest are
/// counted. A line is for a run log that holds one for each distinct
/// shader.
const MOST_FIRST_STOPS: usize = 8;
/// The most kinds the line lists of each tally; the rest are counted.
const MOST_KINDS: usize = 48;

/// What comes before the name of a fault that only a path past a stop
/// reaches: the survey may have made it, by walking where no wave goes.
const BEHIND_A_STOP: &str = "behind a stop ";

/// How many instructions of a kind a survey reached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    /// All of them.
    pub all: u32,
    /// Of those, the ones reached only behind a call with no callee
    /// linked, on the assumption that the callee returns.
    pub assumed: u32,
}

/// Counts by kind, in the kinds' order.
pub type Tally = BTreeMap<String, Count>;

/// What [`survey`] found in a program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Survey {
    /// The instructions it reached.
    pub reached: u32,
    /// The stops a wave can reach that stop every wave reaching them, as
    /// [`Stop`] prints them (the instruction with its operands, and why),
    /// in dword order: what lowering alone shows of the program.
    pub first_stops: Vec<String>,
    /// The instructions that stop every wave reaching them (refused, or
    /// not lowered), by mnemonic; and the faults that end a path, by
    /// [`Lowered::stops_by_name`](crate::Lowered::stops_by_name)'s names,
    /// after `behind a stop ` when no wave can reach the fault.
    pub stops: Tally,
    /// Each `s_setreg_imm32_b32`, by `(id, offset, size, literal)`.
    pub set_registers: Tally,
    /// Each image instruction, by mnemonic, dimension number and flags.
    pub images: Tally,
    /// Each `exp`, by target kind, enabled sources, flags and whether it
    /// is lowered or why not.
    pub exports: Tally,
    /// Each scalar memory load, by mnemonic and the flags of its address.
    pub loads: Tally,
    /// Where its scalar loads, resources and call targets come from.
    pub provenance: Provenance,
    /// For a vertex shader with an input record that calls at dword 0,
    /// what the scan behind the call finds ([`crate::input::BehindCall`]).
    pub behind_call: Option<BehindCall>,
}

/// Surveys `program`, run from its first dword as a whole wave of 64 lanes.
pub fn survey(program: &[u32]) -> Survey {
    survey_inputs(program, Wave::Wave64, None)
}

/// [`survey`] of a program compiled for waves of size `wave`, and of a
/// vertex shader whose fetch hands back `record`, if it has one: with the
/// scan behind its call.
pub fn survey_inputs(program: &[u32], wave: Wave, record: Option<&InputRecord>) -> Survey {
    let mut emitter = Emitter::surveying(program, wave);
    let mut cases = reach(&mut emitter);
    // An image sample is lowered by what a first pass found, as
    // `crate::lowered` lowers it.
    if emitter.samples {
        let mut again = emitter.again();
        again.images = Some(crate::sample::facts(&cases, None));
        cases = reach(&mut again);
        emitter = again;
    }
    let mut found = Survey {
        provenance: trace(&cases),
        behind_call: record.and_then(|record| behind_call(&cases, record)),
        ..Survey::default()
    };
    for reached in cases.values() {
        let case = &reached.case;
        let assumed = reached.behind == Behind::Call;
        let stops = &emitter.reasons[case.stops.clone()];
        let always = stops.first().filter(|_| case.always);
        let behind = match reached.behind {
            Behind::Nothing => "",
            Behind::Refusal | Behind::Call => BEHIND_A_STOP,
        };
        for fault in stops.iter().filter(|stop| is_fault(stop)) {
            let name = format!("{behind}{}", stop_name(fault));
            count(&mut found.stops, name, assumed);
        }
        if let Some(stop) = always {
            count(&mut found.stops, stop_name(stop).to_string(), assumed);
        }
        if let Some(stop) = always.filter(|_| reached.behind == Behind::Nothing) {
            found.first_stops.push(stop.to_string());
        }
        let Some(inst) = &case.inst else {
            continue;
        };
        found.reached += 1;
        let (tally, kind) = match inst.modifiers {
            Modifiers::Image(image) => (&mut found.images, image_kind(inst, &image)),
            Modifiers::Export(export) => {
                let target = match Kind::of(export.target) {
                    Some(Kind::Colour) => "mrt".to_string(),
                    Some(Kind::Position) => "pos".to_string(),
                    Some(Kind::Parameter) => "param".to_string(),
                    Some(Kind::Primitive) => "prim".to_string(),
                    None => format!("target {}", export.target),
                };
                let mut kind = format!("{target} en:{:#x}", export.enable);
                flags(
                    &mut kind,
                    &[
                        (export.compr, "compr"),
                        (export.done, "done"),
                        (export.vm, "vm"),
                    ],
                );
                (&mut found.exports, format!("{kind}: {}", outcome(always)))
            }
            Modifiers::Smem { glc, dlc, offset } if loads(inst) => {
                (&mut found.loads, load_kind(inst, glc, dlc, offset))
            }
            _ => match set_register(inst) {
                Some(kind) => (&mut found.set_registers, kind),
                None => continue,
            },
        };
        count(tally, kind, assumed);
    }
    found
}

/// One more of `kind` in `tally`.
pub(crate) fn count(tally: &mut Tally, kind: String, assumed: bool) {
    let count = tally.entry(kind).or_default();
    count.all += 1;
    count.assumed += u32::from(assumed);
}

/// Whether `stop` is a fault of the program, not an instruction's refusal.
fn is_fault(stop: &Stop) -> bool {
    matches!(
        stop,
        Stop::Program(Error::Decode(_) | Error::BranchOutside { .. })
    )
}

/// Whether an instruction is lowered, or why it stops every wave.
fn outcome(always: Option<&Stop>) -> String {
    match always {
        None => "lowered".to_string(),
        Some(Stop::Program(Error::Refused { refusal, .. })) => refusal.to_string(),
        Some(_) => "not lowered yet".to_string(),
    }
}

/// Adds the name of each flag that is set to `kind`.
fn flags(kind: &mut String, named: &[(bool, &str)]) {
    for (_, name) in named.iter().filter(|(set, _)| *set) {
        *kind += " ";
        *kind += name;
    }
}

/// The `(id, offset, size, literal)` of an `s_setreg_imm32_b32`.
fn set_register(inst: &Instruction) -> Option<String> {
    let (Hwreg { id, offset, size }, literal) = register_write(inst)?;
    Some(format!("({id}, {offset}, {size}, {literal:#x})"))
}

/// An image instruction's mnemonic, dimension number and flags.
fn image_kind(inst: &Instruction, image: &Image) -> String {
    let mut kind = format!("{} dim:{}", inst.info.name, image.dim);
    flags(
        &mut kind,
        &[
            (image.unorm, "unorm"),
            (image.glc, "glc"),
            (image.slc, "slc"),
            (image.dlc, "dlc"),
            (image.r128, "r128"),
            (image.tfe, "tfe"),
            (image.lwe, "lwe"),
            (image.a16, "a16"),
            (image.d16, "d16"),
            (image.nsa_dwords != 0, "nsa"),
        ],
    );
    kind
}

/// Whether SMEM instruction `inst` loads: it has a base and a data
/// register, which the cache invalidations and timers do not.
pub(crate) fn loads(inst: &Instruction) -> bool {
    [Field::Sbase, Field::Sdata]
        .iter()
        .all(|&field| inst.operand(field).is_some())
}

/// A scalar load's mnemonic and what its address and registers carry
/// beyond a base and an aligned offset of zero or more: `glc`, `dlc`, an
/// offset register, an offset that is negative or no multiple of a dword,
/// a register tuple on a register it cannot start on. `plain` for none.
fn load_kind(inst: &Instruction, glc: bool, dlc: bool, offset: i32) -> String {
    let null = Value::Special {
        reg: Special::Null,
        count: 1,
    };
    let value = |field| inst.operand(field).map(|operand| &operand.value);
    let soffset = value(Field::Soffset).is_some_and(|value| *value != null);
    let misaligned = [Field::Sbase, Field::Sdata].iter().any(|&field| {
        matches!(
            value(field),
            Some(Value::Sgpr {
                misaligned: true,
                ..
            })
        )
    });
    let mut kind = inst.info.name.to_string();
    let bare = kind.len();
    flags(
        &mut kind,
        &[
            (glc, "glc"),
            (dlc, "dlc"),
            (soffset, "soffset"),
            (offset < 0, "negative"),
            (
                u64::from(offset.unsigned_abs()) % DWORD_BYTES != 0,
                "unaligned",
            ),
            (misaligned, "misaligned"),
        ],
    );
    if kind.len() == bare {
        kind += " plain";
    }
    kind
}

/// The first `most` of `items` joined by `; ` after `name`, and how many
/// more there are; nothing for none.
fn listed(
    f: &mut fmt::Formatter<'_>,
    name: &str,
    most: usize,
    items: impl ExactSizeIterator<Item = String>,
) -> fmt::Result {
    let more = items.len().saturating_sub(most);
    for (place, item) in items.take(most).enumerate() {
        let before = if place == 0 { " | " } else { "; " };
        let name = if place == 0 { name } else { "" };
        write!(f, "{before}{name}{item}")?;
    }
    if more != 0 {
        write!(f, "; and {more} more")?;
    }
    Ok(())
}

/// The survey as one line: the instructions reached, then each part that
/// holds something, after ` | `. A count is `xN`, with `~A` when `A` of
/// the `N` are behind a call with no callee linked. The scan behind a
/// call comes last, as `behind call:`.
impl fmt::Display for Survey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} instructions reached", self.reached)?;
        let first = self.first_stops.iter().cloned();
        listed(f, "first stops: ", MOST_FIRST_STOPS, first)?;
        for (name, tally) in [
            ("stops: ", &self.stops),
            ("setreg: ", &self.set_registers),
            ("image: ", &self.images),
            ("exp: ", &self.exports),
            ("load: ", &self.loads),
        ] {
            tallied(f, name, tally)?;
        }
        write!(f, "{}", self.provenance)?;
        match &self.behind_call {
            Some(scan) => write!(f, " | behind call: {scan}"),
            None => Ok(()),
        }
    }
}

/// The first kinds of `tally` with their counts, as a part named `name`.
pub(crate) fn tallied(f: &mut fmt::Formatter<'_>, name: &str, tally: &Tally) -> fmt::Result {
    let counts = tally.iter().map(|(kind, count)| {
        let assumed = match count.assumed {
            0 => String::new(),
            assumed => format!("~{assumed}"),
        };
        format!("{kind} x{}{assumed}", count.all)
    });
    listed(f, name, MOST_KINDS, counts)
}

#[cfg(test)]
mod tests;
