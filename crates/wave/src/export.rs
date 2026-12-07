//! What a vertex or pixel shader's wave hands on: its exports.
//!
//! `exp` sends up to four dwords per lane to a target: a colour (`mrt0`
//! ..`mrt7`), a position (`pos0`..`pos3`), a parameter the pixel shaders
//! interpolate (`param0`..`param31`) or a mesh shader's primitive (`prim`,
//! one dword, read by [`mesh`](crate::mesh)). What the hardware makes of the
//! dwords (two half floats each with `compr`, the valid mask with `vm`) is
//! the consumer's to establish, so an export is recorded as the
//! instruction gives it: its fields, the lanes active and each source's
//! dword in each of those lanes.

use crate::access::vgpr;
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{
    Export, Instruction, Modifiers, Value, EXP_MRT_LAST, EXP_PARAM_FIRST, EXP_PARAM_LAST,
    EXP_POS_FIRST, EXP_PRIM,
};

/// Sources of an export.
pub const SOURCES: usize = 4;
/// Position targets: `pos0`..`pos3`.
const POSITIONS: u8 = 4;
/// The one channel a primitive export enables: x.
const PRIMITIVE_ENABLE: u8 = 1;

/// What the interpreter gives an export to a target already exported, or
/// one after the `done` export of its kind: what the hardware does then
/// is not established.
pub const REPEATED: Refusal = Refusal::Unestablished(
    "a second export to one target, or one after the done export of its kind",
);

/// What the interpreter gives a primitive export that enables a channel
/// other than x, or no channel, or has `compr` or `vm`: what the hardware
/// makes of those is not established.
pub const PRIMITIVE_FIELDS: Refusal =
    Refusal::Unestablished("a primitive export of other than its x channel alone");

/// The kinds of export target; `done` ends the exports of one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `mrt0`..`mrt7`.
    Colour,
    /// `pos0`..`pos3`.
    Position,
    /// `param0`..`param31`.
    Parameter,
    /// `prim`.
    Primitive,
}

impl Kind {
    /// The kind of export target `target`; `None` for the targets not
    /// modelled (`mrtz`, `null`, `pos4` and those with no name).
    pub fn of(target: u8) -> Option<Kind> {
        match target {
            0..=EXP_MRT_LAST => Some(Kind::Colour),
            t if (EXP_POS_FIRST..EXP_POS_FIRST + POSITIONS).contains(&t) => Some(Kind::Position),
            EXP_PARAM_FIRST..=EXP_PARAM_LAST => Some(Kind::Parameter),
            EXP_PRIM => Some(Kind::Primitive),
            _ => None,
        }
    }
}

/// An `exp` instruction: its fields, its target's kind, and the VGPR each
/// source reads (`None` for `off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The instruction's fields.
    pub how: Export,
    /// Its target's kind.
    pub kind: Kind,
    /// The VGPR of each source, as the decoder gives them: with `compr`,
    /// sources 0 and 1 name one register and 2 and 3 another.
    pub sources: [Option<u8>; SOURCES],
}

impl Plan {
    /// The plan of EXP instruction `inst`, or why it is not run.
    pub fn of(inst: &Instruction) -> Result<Plan, Refusal> {
        let Modifiers::Export(how) = inst.modifiers else {
            return Err(Refusal::Opcode);
        };
        let kind = Kind::of(how.target).ok_or(Refusal::Operand)?;
        if kind == Kind::Primitive && (how.compr || how.vm || how.enable != PRIMITIVE_ENABLE) {
            return Err(PRIMITIVE_FIELDS);
        }
        if inst.operands.len() != SOURCES {
            return Err(Refusal::Operand);
        }
        let mut sources = [None; SOURCES];
        for (source, op) in sources.iter_mut().zip(&inst.operands) {
            *source = match op.value {
                Value::Off => None,
                _ => Some(vgpr(op)?),
            };
        }
        Ok(Plan { how, kind, sources })
    }
}

/// An export as the program made it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exported {
    /// The instruction's fields.
    pub how: Export,
    /// EXEC when it ran.
    pub lanes: u64,
    /// Each source's dword by lane: 0 in a lane not active and for `off`.
    pub values: [[u32; LANES]; SOURCES],
}

impl Wave64 {
    /// An EXP instruction.
    pub(crate) fn export(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        let plan = Plan::of(inst)?;
        let done = |e: &Exported| e.how.done && Kind::of(e.how.target) == Some(plan.kind);
        if self.exports.contains_key(&plan.how.target) || self.exports.values().any(done) {
            return Err(REPEATED);
        }
        let mut values = [[0; LANES]; SOURCES];
        for (column, source) in values.iter_mut().zip(plan.sources) {
            let Some(reg) = source else { continue };
            for (lane, value) in column.iter_mut().enumerate() {
                if self.exec >> lane & 1 == 1 {
                    *value = self.vgpr(reg, lane);
                }
            }
        }
        let exported = Exported {
            how: plan.how,
            lanes: self.exec,
            values,
        };
        self.exports.insert(plan.how.target, exported);
        Ok(())
    }
}

/// The export format a colour target is given, as the console's
/// `SPI_SHADER_COL_FORMAT` field names it for that target (values as AMD's
/// gfx10 register layout gives them, `SPI_SHADER_EX_FORMAT` in Mesa's
/// `src/amd/registers/gfx10.json`). It says which dwords of an export hold
/// which channels, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ColourFormat {
    /// `SPI_SHADER_32_R`: red in dword 0.
    R32,
    /// `SPI_SHADER_32_GR`: red and green in dwords 0 and 1.
    Gr32,
    /// `SPI_SHADER_32_AR`: red in dword 0 and, from gfx10 on, alpha in
    /// dword 1.
    Ar32,
    /// `SPI_SHADER_32_ABGR`: the four channels in dwords 0 to 3.
    Abgr32,
    /// `SPI_SHADER_FP16_ABGR`, compressed: red and green as half floats in
    /// dword 0 (red low), blue and alpha in dword 1.
    Abgr16Float,
    /// `SPI_SHADER_UNORM16_ABGR`, compressed as [`ColourFormat::Abgr16Float`]
    /// is, each channel an unsigned 16-bit fraction of 65535.
    Abgr16Unorm,
    /// `SPI_SHADER_UINT16_ABGR`, compressed as [`ColourFormat::Abgr16Float`]
    /// is, each channel an unsigned 16-bit integer handed on as its bits.
    Abgr16Uint,
}

impl ColourFormat {
    /// The format a field value names; the 16-bit signed integer and signed
    /// normalised formats, and a target that takes no export (`SPI_SHADER_ZERO`), are
    /// refused until a shader is seen to use them.
    pub fn of(field: u32) -> Result<ColourFormat, Refusal> {
        match field {
            1 => Ok(ColourFormat::R32),
            2 => Ok(ColourFormat::Gr32),
            3 => Ok(ColourFormat::Ar32),
            4 => Ok(ColourFormat::Abgr16Float),
            5 => Ok(ColourFormat::Abgr16Unorm),
            7 => Ok(ColourFormat::Abgr16Uint),
            9 => Ok(ColourFormat::Abgr32),
            _ => Err(FORMAT),
        }
    }

    /// The field value that names the format: what [`ColourFormat::of`]
    /// reads.
    pub fn field(self) -> u32 {
        match self {
            ColourFormat::R32 => 1,
            ColourFormat::Gr32 => 2,
            ColourFormat::Ar32 => 3,
            ColourFormat::Abgr16Float => 4,
            ColourFormat::Abgr16Unorm => 5,
            ColourFormat::Abgr16Uint => 7,
            ColourFormat::Abgr32 => 9,
        }
    }

    /// For each enable bit (source), the channel its dword holds; a
    /// compressed format's two dwords each hold two channels.
    fn channels(self) -> [Option<usize>; SOURCES] {
        match self {
            ColourFormat::R32 => [Some(0), None, None, None],
            ColourFormat::Gr32 => [Some(0), Some(1), None, None],
            ColourFormat::Ar32 => [Some(0), Some(ALPHA), None, None],
            ColourFormat::Abgr32 => [Some(0), Some(1), Some(2), Some(ALPHA)],
            ColourFormat::Abgr16Float | ColourFormat::Abgr16Unorm | ColourFormat::Abgr16Uint => {
                [Some(0), Some(0), Some(2), Some(2)]
            }
        }
    }
}

/// The alpha channel.
const ALPHA: usize = 3;
/// A compressed export's sources: dword 0 is source 0's register and
/// dword 1 source 2's (sources 1 and 3 name the same registers).
const COMPRESSED_DWORDS: [usize; 2] = [0, 2];

/// What [`meaning`] gives a colour target whose export format is not run.
pub const FORMAT: Refusal = Refusal::Unestablished("a colour export format not seen in a shader");
/// What it gives an export whose fields its format or kind does not take:
/// `compr` where the format is not compressed or the reverse, a channel
/// outside the format, no channel at all, or a position missing one.
pub const FIELDS: Refusal =
    Refusal::Unestablished("export fields its format or target kind does not take");
/// What it gives a primitive export: its meaning is the mesh group's,
/// read by [`mesh::assemble`](crate::mesh::assemble), not one lane's.
pub const PRIMITIVE: Refusal =
    Refusal::Unestablished("a primitive export read as one lane's output");
/// What it gives a lane not active at a position or parameter export, or
/// at a colour export without `vm`.
pub const INACTIVE: Refusal =
    Refusal::Unestablished("a lane not active at an export that does not discard it");

/// What one lane hands on through one export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// A position: x, y, z, w as single floats.
    Position([u32; SOURCES]),
    /// A parameter's dwords, by channel; `None` where it is not enabled.
    Parameter([Option<u32>; SOURCES]),
    /// A colour as single floats, red to alpha; `None` where the export
    /// gives no value.
    Colour([Option<u32>; SOURCES]),
    /// The pixel is discarded: not active at a colour export with `vm`.
    Discard,
}

/// What lane `lane` hands on through `exported`, a colour export read by
/// `format` (ignored for the other kinds). Only `pos0` of the positions is
/// a position the host draws with: the others (point size, layer, clip
/// distances) are refused until they are needed. A primitive is refused
/// ([`PRIMITIVE`]): it is the group's, not the lane's.
pub fn meaning(exported: &Exported, lane: usize, format: ColourFormat) -> Result<Output, Refusal> {
    let how = exported.how;
    let active = exported.lanes >> lane & 1 == 1;
    let value = |source: usize| exported.values[source][lane];
    let enabled = |source: usize| how.enable >> source & 1 == 1;
    match Kind::of(how.target).ok_or(Refusal::Operand)? {
        Kind::Primitive => Err(PRIMITIVE),
        Kind::Colour if !active => how.vm.then_some(Output::Discard).ok_or(INACTIVE),
        _ if !active => Err(INACTIVE),
        Kind::Position if how.target != EXP_POS_FIRST => Err(FIELDS),
        Kind::Position if how.compr || how.enable != 0xf => Err(FIELDS),
        Kind::Position => Ok(Output::Position(std::array::from_fn(value))),
        Kind::Parameter if how.compr => Err(FIELDS),
        Kind::Parameter => Ok(Output::Parameter(std::array::from_fn(|source| {
            enabled(source).then(|| value(source))
        }))),
        Kind::Colour => colour(exported, lane, format),
    }
}

/// An active lane's colour through `format`.
fn colour(exported: &Exported, lane: usize, format: ColourFormat) -> Result<Output, Refusal> {
    let how = exported.how;
    let compressed = matches!(
        format,
        ColourFormat::Abgr16Float | ColourFormat::Abgr16Unorm | ColourFormat::Abgr16Uint
    );
    let single = |half: u32| match format {
        ColourFormat::Abgr16Unorm => (half as f32 / f32::from(u16::MAX)).to_bits(),
        ColourFormat::Abgr16Uint => half,
        _ => half_to_single(half as u16),
    };
    let channels = format.channels();
    let outside = (0..SOURCES).any(|s| how.enable >> s & 1 == 1 && channels[s].is_none());
    if how.compr != compressed || how.enable == 0 || outside {
        return Err(FIELDS);
    }
    let mut out = [None; SOURCES];
    if compressed {
        // Each dword is enabled by its two bits, both or neither.
        for (pair, source) in COMPRESSED_DWORDS.into_iter().enumerate() {
            let bits = how.enable >> (2 * pair) & 0b11;
            match bits {
                0 => {}
                0b11 => {
                    let dword = exported.values[source][lane];
                    out[2 * pair] = Some(single(dword & 0xffff));
                    out[2 * pair + 1] = Some(single(dword >> 16));
                }
                _ => return Err(FIELDS),
            }
        }
    } else {
        for (source, channel) in channels.into_iter().enumerate() {
            if let Some(channel) = channel.filter(|_| how.enable >> source & 1 == 1) {
                out[channel] = Some(exported.values[source][lane]);
            }
        }
    }
    Ok(Output::Colour(out))
}

/// The single float of half float `half`, exactly: every half float is a
/// single float, a NaN keeps its payload in the high mantissa bits.
pub fn half_to_single(half: u16) -> u32 {
    const HALF_MANTISSA: u32 = 10;
    const MANTISSA_SHIFT: u32 = 23 - HALF_MANTISSA;
    const HALF_EXPONENT_MAX: u32 = 0x1f;
    // Single bias 127 less half bias 15.
    const REBIAS: u32 = 112;
    let sign = u32::from(half >> 15) << 31;
    let exponent = u32::from(half >> HALF_MANTISSA) & HALF_EXPONENT_MAX;
    let mantissa = u32::from(half) & ((1 << HALF_MANTISSA) - 1);
    let magnitude = match (exponent, mantissa) {
        (0, 0) => 0,
        // A denormal half is a normal single: shift the leading one up.
        (0, m) => {
            let shift = m.leading_zeros() - (u32::BITS - HALF_MANTISSA - 1);
            let m = (m << shift) & ((1 << HALF_MANTISSA) - 1);
            (REBIAS + 1 - shift) << 23 | m << MANTISSA_SHIFT
        }
        (HALF_EXPONENT_MAX, m) => 0xff << 23 | m << MANTISSA_SHIFT,
        (e, m) => (e + REBIAS) << 23 | m << MANTISSA_SHIFT,
    };
    sign | magnitude
}
