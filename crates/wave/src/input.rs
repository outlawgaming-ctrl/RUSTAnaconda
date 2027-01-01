//! What a pixel shader's wave is given: the attributes of the primitive
//! each lane's pixel belongs to, and its barycentrics.
//!
//! An attribute channel has three values per primitive
//! (docs/shader-draw-form.md §11.3): P0, its value at vertex 0, and P10
//! and P20, the differences of vertices 1 and 2 from it. The hardware
//! keeps them in the data share, set up per primitive; here they are
//! given to the wave ([`setup`] makes P10 and P20 from three vertex
//! values). `v_interp_mov_f32 vD, pK, attrN.c` gives each active lane one
//! of them; `v_interp_p1_f32 vD, vI, attrN.c` gives `I * P10 + P0` and
//! `v_interp_p2_f32 vD, vJ, attrN.c` gives `J * P20 + D`, each rounded
//! once ([`INTERPOLATED_AS`]).
//!
//! The data share holds two half floats in a dword of an attribute the
//! pixel stage interpolates as half floats (the parameter's
//! `FP16_INTERP_MODE`, CREDITS.md): P0, P10 and P20 are then each a pair,
//! each half its own ([`setup_halves`]), and a read takes the low one, or
//! the high one where it says `high`. `v_interp_p1ll_f16 vD, vI, attrN.c`
//! gives `I * P10 + P0` as a single float, and `v_interp_p2_f16 vD, vJ,
//! attrN.c, vS` gives `J * P20 + S` as a half float in the low word of D,
//! or the high one by op_sel's bit 3, the other word kept.
//!
//! The hardware finds the attribute data through M0, which the program sets
//! from the primitive mask it was launched with. How M0 addresses that data
//! is not established, so the wave is handed the per-lane values and its
//! primitive mask, and an attribute is read only while M0 holds that mask.

use crate::access::vgpr;
use crate::float::{self, Op};
use crate::sdwa::{Field, SubDword};
use crate::vector::{half_rounded, split, widened};
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{Encoding, InputMods, Instruction, Modifiers, Value};

/// Attributes a pixel shader can read: attr0..attr31.
pub const ATTRIBUTES: u8 = 32;
/// Channels of an attribute: x, y, z, w.
pub const CHANNELS: u8 = 4;

/// The float opcode whose row every interpolation with a barycentric runs
/// as: a fused multiply-add, rounded once. That the console rounds them
/// once is not established, so a program that holds one counts as
/// approximate (`Hatch::ShaderApproximate`), as a stand-in does. The
/// half-float two rest on two more steps the count covers: the single float
/// is rounded to nearest even though the title's programs set the half-float
/// round mode to zero for them (one unit in its last place), and
/// `v_interp_p2_f16`'s is then rounded again, to a half float, by that mode.
pub const INTERPOLATED_AS: &str = "v_fma_f32";

/// What the interpreter gives an attribute read in a wave with a lane
/// active whose M0 is not the primitive mask it was given.
pub const NOT_THE_PRIM_MASK: Refusal =
    Refusal::Unestablished("an attribute read with M0 not the wave's primitive mask");

/// Which of an attribute channel's three per-primitive values: the
/// VINTRP parameter field's numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Param {
    /// Vertex 1's value less vertex 0's.
    P10 = 0,
    /// Vertex 2's value less vertex 0's.
    P20 = 1,
    /// Vertex 0's value.
    P0 = 2,
}

impl Param {
    /// Every parameter, in field order.
    pub const ALL: [Param; 3] = [Param::P10, Param::P20, Param::P0];

    /// The parameter a VINTRP parameter field names, if any.
    pub fn of(field: u16) -> Option<Param> {
        Param::ALL.into_iter().find(|p| *p as u16 == field)
    }
}

/// What a VINTRP instruction reads besides its attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    /// `v_interp_mov_f32`: a copy of the parameter.
    Mov(Param),
    /// `v_interp_p1_f32`: `I * P10 + P0`, I in VGPR `i`.
    P1 {
        /// The VGPR that holds I.
        i: u8,
    },
    /// `v_interp_p2_f32`: `J * P20 + D`, J in VGPR `j` and D the
    /// destination's value before the instruction.
    P2 {
        /// The VGPR that holds J.
        j: u8,
    },
    /// `v_interp_p1ll_f16`: `I * P10 + P0`, a single float of the half
    /// floats in one word of P10 and P0.
    P1Half {
        /// The VGPR that holds I.
        i: u8,
        /// The word of P10 and P0.
        word: Field,
    },
    /// `v_interp_p2_f16`: `J * P20 + S`, a half float, of the half float in
    /// one word of P20 and the single float S.
    P2Half {
        /// The VGPR that holds J.
        j: u8,
        /// The VGPR that holds S.
        sum: u8,
        /// The word of P20.
        word: Field,
        /// The word of D that is written.
        to: Field,
    },
}

/// Where a VGPR lane's value comes from, followed only in a wave given
/// its barycentrics' derivatives ([`Wave64::give_barycentric_derivatives`]),
/// so an image sample can take its coordinates' gradients from them
/// ([`crate::image`]). Any write to the lane other than the chain's
/// clears it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    /// I, as the wave was given it.
    I,
    /// J, as the wave was given it.
    J,
    /// `v_interp_p1_f32` of this attribute channel with I as given:
    /// `I * P10 + P0`.
    P1 {
        /// The attribute.
        attr: u8,
        /// Its channel.
        chan: u8,
    },
    /// `v_interp_p2_f32` of this channel with J as given, onto that
    /// channel's [`Tag::P1`]: `J * P20 + I * P10 + P0`, a value linear in
    /// I and J.
    P2 {
        /// The attribute.
        attr: u8,
        /// Its channel.
        chan: u8,
    },
}

/// An interpolation instruction: what it reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interpolated {
    /// The VGPR written.
    pub dst: u8,
    /// The attribute read.
    pub attr: u8,
    /// Its channel, 0..4 for x, y, z, w.
    pub chan: u8,
    /// What else it reads.
    pub read: Read,
}

impl Interpolated {
    /// The read of interpolation instruction `inst`, named `name` (see
    /// [`base_name`](crate::base_name)), or why it is not run. The f32
    /// forms are run in their VINTRP encoding only, and of the f16 forms
    /// `v_interp_p1lv_f16`, for a data share of another generation, is not.
    pub fn of(inst: &Instruction, name: &str) -> Result<Interpolated, Refusal> {
        let half = inst.encoding == Encoding::Vop3 && HALF_FORMS.contains(&name);
        if inst.encoding != Encoding::Vintrp && !half {
            return Err(Refusal::Opcode);
        }
        let (dst, source, attribute, sum) = match inst.operands.as_slice() {
            [dst, source, attribute] => (dst, source, attribute, None),
            [dst, source, attribute, sum] => (dst, source, attribute, Some(sum)),
            _ => return Err(Refusal::Operand),
        };
        let (attr, chan) = match attribute.value {
            Value::Attr { attr, chan } if attr < ATTRIBUTES && chan < CHANNELS => (attr, chan),
            _ => return Err(Refusal::Operand),
        };
        let (word, to) = if half {
            half_words(inst)?
        } else {
            (Field::DWORD, Field::DWORD)
        };
        let read = match (name, &source.value, sum) {
            ("v_interp_mov_f32", Value::InterpParam(field), None) => {
                Read::Mov(Param::of(*field).ok_or(Refusal::Operand)?)
            }
            ("v_interp_p1_f32", _, None) => Read::P1 { i: vgpr(source)? },
            ("v_interp_p2_f32", _, None) => Read::P2 { j: vgpr(source)? },
            (P1_HALF, _, None) if to == Field::LOW_WORD => Read::P1Half {
                i: vgpr(source)?,
                word,
            },
            (P2_HALF, _, Some(sum)) => Read::P2Half {
                j: vgpr(source)?,
                sum: vgpr(sum)?,
                word,
                to,
            },
            _ => return Err(Refusal::Operand),
        };
        Ok(Interpolated {
            dst: vgpr(dst)?,
            attr,
            chan,
            read,
        })
    }

    /// The parameters the instruction reads.
    pub fn params(&self) -> &'static [Param] {
        match self.read {
            Read::Mov(Param::P10) => &[Param::P10],
            Read::Mov(Param::P20) => &[Param::P20],
            Read::Mov(Param::P0) => &[Param::P0],
            Read::P1 { .. } | Read::P1Half { .. } => &[Param::P10, Param::P0],
            Read::P2 { .. } | Read::P2Half { .. } => &[Param::P20],
        }
    }

    /// The word of the attribute's dword the instruction reads as a half
    /// float; `None` for one that reads the dword.
    pub fn half(&self) -> Option<Field> {
        match self.read {
            Read::P1Half { word, .. } | Read::P2Half { word, .. } => Some(word),
            Read::Mov(_) | Read::P1 { .. } | Read::P2 { .. } => None,
        }
    }

    /// How the result is written where it is not the whole dword.
    pub fn placed(&self) -> Option<SubDword> {
        match self.read {
            Read::P2Half { to, .. } => Some(SubDword::half_result(to)),
            _ => None,
        }
    }
}

/// The half-float forms that are run, both of the VOP3 encoding.
const P1_HALF: &str = "v_interp_p1ll_f16";
const P2_HALF: &str = "v_interp_p2_f16";
const HALF_FORMS: [&str; 2] = [P1_HALF, P2_HALF];

/// Whether `inst`, named `name`, is an interpolation: a VINTRP instruction,
/// or a half-float form, whose encoding is VOP3.
pub fn interpolates(inst: &Instruction, name: &str) -> bool {
    inst.encoding == Encoding::Vintrp || HALF_FORMS.contains(&name)
}

/// op_sel's bit for the destination: its high word is written.
const OP_SEL_DESTINATION: u8 = 1 << 3;

/// The word of the attribute's dword half-float form `inst` reads, the high
/// one where it says `high`, and the word of its destination op_sel picks.
/// Any other modifier is refused.
fn half_words(inst: &Instruction) -> Result<(Field, Field), Refusal> {
    let Modifiers::Vop3 {
        clamp,
        omod,
        op_sel,
        high,
        ..
    } = inst.modifiers
    else {
        return Err(Refusal::Opcode);
    };
    let (_, sources) = split(inst);
    let changed = sources.iter().any(|op| op.input != InputMods::default());
    let refused = [
        (clamp, "clamp"),
        (omod != 0, "omod"),
        (op_sel & !OP_SEL_DESTINATION != 0, "op_sel"),
        (changed, "source abs, neg or sext"),
    ];
    match refused.iter().find(|(set, _)| *set) {
        Some((_, name)) => Err(Refusal::Modifier(name)),
        None => Ok((Field::word(high), Field::word(op_sel != 0))),
    }
}

/// The float row p1 and p2 run ([`INTERPOLATED_AS`]).
pub fn interpolation_op() -> Op {
    float_op(INTERPOLATED_AS)
}

fn float_op(name: &str) -> Op {
    let (_, op) = float::OPS
        .iter()
        .find(|(n, _)| *n == name)
        .expect("a float opcode of the table");
    *op
}

/// An attribute channel's P0, P10 and P20 from its values at vertices 0,
/// 1 and 2: `[v0, v1 - v0, v2 - v0]`, each difference run as
/// `v_sub_f32`'s row, so a NaN or a denormal in or out is refused as that
/// row refuses it (`float::NAN`, `float::DENORMAL`).
pub fn setup([v0, v1, v2]: [u32; 3]) -> Result<[u32; 3], Refusal> {
    let sub = float_op("v_sub_f32").run;
    Ok([v0, sub([v1, v0, 0])?, sub([v2, v0, 0])?])
}

/// [`setup`] of an attribute channel interpolated as half floats: each word
/// of the dwords is a channel of its own, whose differences are rounded to
/// half floats, to nearest even (a single float holds more than twice a half
/// float's digits, so rounding by way of one gives the same).
pub fn setup_halves(vertices: [u32; 3]) -> Result<[u32; 3], Refusal> {
    let mut made = [vertices[0], 0, 0];
    for word in [Field::LOW_WORD, Field::HIGH_WORD] {
        let [_, p10, p20] = setup(vertices.map(|v| widened(word.read(v, false))))?;
        for (to, difference) in made[1..].iter_mut().zip([p10, p20]) {
            *to |= half_rounded(difference, false) << word.shift;
        }
    }
    Ok(made)
}

impl Wave64 {
    /// Gives the wave its barycentrics' screen derivatives, `lanes[lane]`
    /// each lane's bits in [`crate::image::DERIVATIVES`] order, as a
    /// pixel's launch gives them, and marks VGPR `first` as I and the next
    /// as J in every lane ([`Tag`]). Call it after setting those VGPRs:
    /// a later write to one clears its mark.
    ///
    /// Panics when `first` is the last VGPR.
    pub fn give_barycentric_derivatives(
        &mut self,
        first: u8,
        lanes: [[u32; crate::image::DERIVATIVES]; LANES],
    ) {
        self.barycentric_derivatives = Some(Box::new(lanes));
        let j = first.checked_add(1).expect("J after I");
        self.tags.insert(first, [Some(Tag::I); LANES]);
        self.tags.insert(j, [Some(Tag::J); LANES]);
    }

    /// Each lane's barycentric derivatives, if the wave was given them
    /// ([`Wave64::give_barycentric_derivatives`]).
    pub fn barycentric_derivatives(&self) -> Option<&[[u32; crate::image::DERIVATIVES]; LANES]> {
        self.barycentric_derivatives.as_deref()
    }

    /// Where lane `lane` of VGPR `reg` comes from, if followed.
    pub(crate) fn tag(&self, reg: u8, lane: usize) -> Option<Tag> {
        self.tags.get(&reg).and_then(|lanes| lanes[lane])
    }

    /// Marks lane `lane` of VGPR `reg` as coming from `tag`.
    pub(crate) fn set_tag(&mut self, reg: u8, lane: usize, tag: Tag) {
        self.tags.entry(reg).or_insert([None; LANES])[lane] = Some(tag);
    }

    /// Channel `chan` of attribute `attr` as lane `lane` (0..64) reads it
    /// at P0; 0 until it is set, as a register is. Panics on a lane past
    /// 63.
    pub fn attribute(&self, attr: u8, chan: u8, lane: usize) -> u32 {
        self.attribute_param(attr, chan, Param::P0, lane)
    }

    /// Sets what lane `lane` (0..64) reads for channel `chan` of attribute
    /// `attr` at P0. Panics on a lane past 63.
    pub fn set_attribute(&mut self, attr: u8, chan: u8, lane: usize, value: u32) {
        self.set_attribute_param(attr, chan, Param::P0, lane, value);
    }

    /// [`attribute`](Wave64::attribute) of parameter `param`.
    pub fn attribute_param(&self, attr: u8, chan: u8, param: Param, lane: usize) -> u32 {
        self.attributes
            .get(&(attr, chan, param))
            .map_or(0, |lanes| lanes[lane])
    }

    /// [`set_attribute`](Wave64::set_attribute) of parameter `param`.
    pub fn set_attribute_param(
        &mut self,
        attr: u8,
        chan: u8,
        param: Param,
        lane: usize,
        value: u32,
    ) {
        self.attributes
            .entry((attr, chan, param))
            .or_insert([0; LANES])[lane] = value;
    }

    /// An interpolation instruction. Every active lane's inputs are read before
    /// any is written, so p2 may write the register it reads.
    pub(crate) fn interpolate(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        let read = Interpolated::of(inst, name)?;
        if self.exec == 0 {
            return Ok(());
        }
        if self.m0 != self.prim_mask {
            return Err(NOT_THE_PRIM_MASK);
        }
        let exec = self.exec;
        let lanes = (0..LANES).filter(|lane| exec >> lane & 1 == 1);
        let (attr, chan) = (read.attr, read.chan);
        let fused = interpolation_op().run;
        let mut results = Vec::with_capacity(LANES);
        let mut tags = Vec::new();
        for lane in lanes {
            // What the lane's result is, decided before any lane is written.
            let chained = |reg: u8, want: Tag| self.tag(reg, lane) == Some(want);
            let tag = match read.read {
                Read::P1 { i } if chained(i, Tag::I) => Some(Tag::P1 { attr, chan }),
                Read::P2 { j }
                    if chained(j, Tag::J) && chained(read.dst, Tag::P1 { attr, chan }) =>
                {
                    Some(Tag::P2 { attr, chan })
                }
                _ => None,
            };
            tags.extend(tag.map(|tag| (lane, tag)));
            let at = |param| self.attribute_param(attr, chan, param, lane);
            let half = |param, word: Field| widened(word.read(at(param), false));
            let value = match read.read {
                Read::Mov(param) => at(param),
                Read::P1 { i } => fused([self.vgpr(i, lane), at(Param::P10), at(Param::P0)])?,
                Read::P2 { j } => fused([
                    self.vgpr(j, lane),
                    at(Param::P20),
                    self.vgpr(read.dst, lane),
                ])?,
                Read::P1Half { i, word } => fused([
                    self.vgpr(i, lane),
                    half(Param::P10, word),
                    half(Param::P0, word),
                ])?,
                Read::P2Half { j, sum, word, .. } => {
                    let single = fused([
                        self.vgpr(j, lane),
                        half(Param::P20, word),
                        self.vgpr(sum, lane),
                    ])?;
                    half_rounded(single, self.half_toward_zero)
                }
            };
            let value = read
                .placed()
                .map_or(value, |sub| sub.place(value, self.vgpr(read.dst, lane)));
            results.push((lane, value));
        }
        for (lane, value) in results {
            self.set_vgpr(read.dst, lane, value);
        }
        // After the writes, which cleared the lanes' tags.
        for (lane, tag) in tags {
            self.set_tag(read.dst, lane, tag);
        }
        Ok(())
    }
}
