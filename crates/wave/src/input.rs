//! What a pixel shader's wave is given: the attributes of the primitive
//! each lane's pixel belongs to.
//!
//! `v_interp_mov_f32 vD, p0, attrN.c` gives each active lane channel `c` of
//! attribute `N` at its primitive's provoking vertex. The hardware finds
//! the attribute data through M0, which the program sets from the
//! primitive mask it was launched with. How M0 addresses that data is not
//! established, so the wave is handed the per-lane values and its
//! primitive mask, and an attribute is read only while M0 holds that mask.

use crate::access::vgpr;
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{Instruction, Value};

/// Attributes a pixel shader can read: attr0..attr31.
pub const ATTRIBUTES: u8 = 32;
/// Channels of an attribute: x, y, z, w.
pub const CHANNELS: u8 = 4;
/// The parameter field of `v_interp_mov_f32` that names `p0`, the
/// provoking vertex's value; `p10` and `p20` are differences.
const P0: u16 = 2;

/// What the interpreter gives an attribute read in a wave with a lane
/// active whose M0 is not the primitive mask it was given.
pub const NOT_THE_PRIM_MASK: Refusal =
    Refusal::Unestablished("an attribute read with M0 not the wave's primitive mask");

/// A `v_interp_mov_f32 vD, p0, attrN.c`: what it reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interpolated {
    /// The VGPR written.
    pub dst: u8,
    /// The attribute read.
    pub attr: u8,
    /// Its channel, 0..4 for x, y, z, w.
    pub chan: u8,
}

impl Interpolated {
    /// The read of VINTRP instruction `inst`, named `name` (see
    /// [`base_name`](crate::base_name)), or why it is not run: the
    /// interpolating opcodes, and the differences `p10` and `p20`.
    pub fn of(inst: &Instruction, name: &str) -> Result<Interpolated, Refusal> {
        if name != "v_interp_mov_f32" {
            return Err(Refusal::Opcode);
        }
        let [dst, parameter, attribute] = inst.operands.as_slice() else {
            return Err(Refusal::Operand);
        };
        match (&parameter.value, &attribute.value) {
            (Value::InterpParam(P0), &Value::Attr { attr, chan })
                if attr < ATTRIBUTES && chan < CHANNELS =>
            {
                Ok(Interpolated {
                    dst: vgpr(dst)?,
                    attr,
                    chan,
                })
            }
            _ => Err(Refusal::Operand),
        }
    }
}

impl Wave64 {
    /// Channel `chan` of attribute `attr` as lane `lane` (0..64) reads it;
    /// 0 until it is set, as a register is. Panics on a lane past 63.
    pub fn attribute(&self, attr: u8, chan: u8, lane: usize) -> u32 {
        self.attributes
            .get(&(attr, chan))
            .map_or(0, |lanes| lanes[lane])
    }

    /// Sets what lane `lane` (0..64) reads for channel `chan` of attribute
    /// `attr`. Panics on a lane past 63.
    pub fn set_attribute(&mut self, attr: u8, chan: u8, lane: usize, value: u32) {
        self.attributes.entry((attr, chan)).or_insert([0; LANES])[lane] = value;
    }

    /// A VINTRP instruction.
    pub(crate) fn interpolate(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        let read = Interpolated::of(inst, name)?;
        if self.exec == 0 {
            return Ok(());
        }
        if self.m0 != self.prim_mask {
            return Err(NOT_THE_PRIM_MASK);
        }
        let exec = self.exec;
        for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
            let value = self.attribute(read.attr, read.chan, lane);
            self.set_vgpr(read.dst, lane, value);
        }
        Ok(())
    }
}
