//! Disassembly text, following llvm-mc's syntax for gfx1030 so the two can
//! be compared after normalizing whitespace.

use crate::instruction::{
    Buffer, Dpp16, Dpp8, Encoding, Export, Flat, Image, Instruction, Modifiers, Sdwa,
};
use crate::operand::{Operand, Special, Value};
use crate::special;
use crate::table::{name_of, Field, ImmFormat, Mods, OpInfo};
use crate::tables;
use std::fmt::{self, Write as _};

impl fmt::Display for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Modifiers::Export(e) = &self.modifiers {
            return export(f, e, &self.operands);
        }
        f.write_str(&mnemonic(self))?;
        let mut first = true;
        for op in &self.operands {
            f.write_str(if first { " " } else { ", " })?;
            first = false;
            operand(f, self, op)?;
        }
        modifiers(f, self)
    }
}

/// The mnemonic, with `_sdwa`/`_dpp` in place of `_e32` for extensions.
fn mnemonic(inst: &Instruction) -> String {
    const E32: &str = "_e32";
    let name = inst.info.name;
    let base = name.strip_suffix(E32).unwrap_or(name);
    // An opcode without operands (`v_nop`) keeps its plain name.
    if inst.info.slots.is_empty() {
        return name.to_string();
    }
    match inst.modifiers {
        Modifiers::Sdwa(_) => format!("{base}_sdwa"),
        Modifiers::Dpp16(_) | Modifiers::Dpp8(_) => format!("{base}_dpp"),
        _ => name.to_string(),
    }
}

fn operand(f: &mut fmt::Formatter<'_>, inst: &Instruction, op: &Operand) -> fmt::Result {
    match (inst.encoding, op.field, &op.value) {
        (Encoding::Sopk | Encoding::Sopp, Field::Imm, Value::Imm(n)) => {
            immediate(f, inst.info, *n as u16)
        }
        // The cache-probe mode of `s_atc_probe`.
        (Encoding::Smem, Field::Imm, Value::Imm(n)) => small(f, *n as u16),
        // A null soffset stands for the immediate offset, unless that is 0.
        (
            Encoding::Smem,
            Field::Soffset,
            Value::Special {
                reg: Special::Null, ..
            },
        ) => match inst.modifiers {
            Modifiers::Smem { offset, .. } if offset != 0 => hex_signed(f, offset),
            _ => write!(f, "{op}"),
        },
        _ => write!(f, "{op}"),
    }
}

/// llvm-mc prints negative scalar memory offsets as `-0x..`.
fn hex_signed(f: &mut fmt::Formatter<'_>, value: i32) -> fmt::Result {
    if value < 0 {
        write!(f, "-0x{:x}", value.unsigned_abs())
    } else {
        write!(f, "0x{value:x}")
    }
}

/// An integer as llvm-mc prints small immediates: decimal up to 64, hex above.
fn small(f: &mut fmt::Formatter<'_>, imm: u16) -> fmt::Result {
    /// The largest integer llvm-mc prints in decimal for `Small` immediates.
    const SMALL_LAST: u16 = 64;
    if imm <= SMALL_LAST {
        write!(f, "{imm}")
    } else {
        write!(f, "0x{imm:x}")
    }
}

fn immediate(f: &mut fmt::Formatter<'_>, info: &OpInfo, imm: u16) -> fmt::Result {
    match info.imm {
        ImmFormat::Hex => write!(f, "0x{imm:x}"),
        ImmFormat::Small => small(f, imm),
        ImmFormat::Waitcnt => f.write_str(&special::waitcnt(imm)),
        ImmFormat::Sendmsg => f.write_str(&special::sendmsg(imm)),
        ImmFormat::Hwreg => f.write_str(&special::hwreg(imm)),
        ImmFormat::Depctr => f.write_str(&special::depctr(imm)),
        ImmFormat::None | ImmFormat::Unsigned | ImmFormat::Branch => write!(f, "{imm}"),
    }
}

fn modifiers(f: &mut fmt::Formatter<'_>, inst: &Instruction) -> fmt::Result {
    let mut out = String::new();
    match &inst.modifiers {
        Modifiers::None | Modifiers::Export(_) => {}
        Modifiers::Smem { glc, dlc, offset } => {
            let soffset_used = !matches!(
                inst.operand(Field::Soffset).map(|o| &o.value),
                Some(Value::Special {
                    reg: Special::Null,
                    ..
                }) | None
            );
            if soffset_used && *offset != 0 {
                out.push_str(" offset:");
                out.push_str(&format!("{}", HexSigned(*offset)));
            }
            // Cache invalidations and timers have no address and no
            // cache-policy bits.
            let addressed =
                inst.info.slot(Field::Sbase).is_some() && inst.info.slot(Field::Sdata).is_some();
            flag(&mut out, *glc && addressed, "glc");
            flag(&mut out, *dlc && addressed, "dlc");
        }
        Modifiers::Vop3 {
            clamp,
            omod,
            op_sel,
            high,
            ..
        } => {
            flag(&mut out, *high, "high");
            vop3_op_sel(&mut out, inst, *op_sel);
            flag(
                &mut out,
                *clamp && inst.info.mods.contains(Mods::CLAMP),
                "clamp",
            );
            if inst.info.mods.contains(Mods::OMOD) {
                output_modifier(&mut out, *omod);
            }
        }
        Modifiers::Vop3p {
            clamp,
            op_sel,
            op_sel_hi,
            neg_lo,
            neg_hi,
        } => vop3p(
            &mut out, inst, *clamp, *op_sel, *op_sel_hi, *neg_lo, *neg_hi,
        ),
        Modifiers::Sdwa(s) => sdwa(&mut out, inst, s),
        Modifiers::Dpp16(d) => dpp16(&mut out, d),
        Modifiers::Dpp8(d) => dpp8(&mut out, d),
        Modifiers::Ds {
            offset0,
            offset1,
            gds,
        } => ds(&mut out, inst, *offset0, *offset1, *gds),
        // Cache invalidations have no operands and print no modifiers.
        Modifiers::Buffer(_) if inst.info.slots.is_empty() => {}
        Modifiers::Buffer(b) => buffer(&mut out, b),
        Modifiers::Image(m) => image(&mut out, inst.info, m),
        Modifiers::Flat(m) => flat(&mut out, m),
    }
    f.write_str(&out)
}

struct HexSigned(i32);

impl fmt::Display for HexSigned {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        hex_signed(f, self.0)
    }
}

fn flag(out: &mut String, on: bool, name: &str) {
    if on {
        out.push(' ');
        out.push_str(name);
    }
}

fn bit_list(out: &mut String, name: &str, mask: u8, count: usize) {
    let items: Vec<String> = (0..count).map(|i| ((mask >> i) & 1).to_string()).collect();
    let _ = write!(out, " {name}:[{}]", items.join(","));
}

fn source_count(inst: &Instruction) -> usize {
    inst.info
        .slots
        .iter()
        .filter(|s| matches!(s.field, Field::Src0 | Field::Src1 | Field::Src2))
        .count()
}

/// VOP3 `op_sel`: one entry per source that takes it, then the destination.
fn vop3_op_sel(out: &mut String, inst: &Instruction, op_sel: u8) {
    const SRC_FLAGS: [Mods; 3] = [Mods::OPSEL0, Mods::OPSEL1, Mods::OPSEL2];
    const DST_BIT: u8 = 3;
    let mods = inst.info.mods;
    let srcs = SRC_FLAGS
        .iter()
        .rposition(|m| mods.contains(*m))
        .map_or(0, |i| i + 1);
    let dst = mods.contains(Mods::OPSEL3);
    let mut supported = 0u8;
    for (i, m) in SRC_FLAGS.iter().enumerate() {
        if mods.contains(*m) {
            supported |= 1 << i;
        }
    }
    if dst {
        supported |= 1 << DST_BIT;
    }
    if op_sel & supported == 0 {
        return;
    }
    let mut mask = op_sel & ((1 << srcs) - 1);
    let mut count = srcs;
    if dst {
        mask |= ((op_sel >> DST_BIT) & 1) << srcs;
        count += 1;
    }
    bit_list(out, "op_sel", mask, count);
}

/// llvm-mc's output modifiers: multiply by 2 or 4, or divide by 2.
fn output_modifier(out: &mut String, omod: u8) {
    match omod {
        1 => out.push_str(" mul:2"),
        2 => out.push_str(" mul:4"),
        3 => out.push_str(" div:2"),
        _ => {}
    }
}

fn vop3p(
    out: &mut String,
    inst: &Instruction,
    clamp: bool,
    op_sel: u8,
    op_sel_hi: u8,
    neg_lo: u8,
    neg_hi: u8,
) {
    let n = source_count(inst);
    let all = (1u8 << n) - 1;
    let packed = inst.info.mods.contains(Mods::OPSELHI_ONE);
    if op_sel & all != 0 {
        bit_list(out, "op_sel", op_sel, n);
    }
    let default_hi = if packed { all } else { 0 };
    if op_sel_hi & all != default_hi {
        bit_list(out, "op_sel_hi", op_sel_hi, n);
    }
    if packed {
        if neg_lo & all != 0 {
            bit_list(out, "neg_lo", neg_lo, n);
        }
        if neg_hi & all != 0 {
            bit_list(out, "neg_hi", neg_hi, n);
        }
    }
    flag(out, clamp && inst.info.mods.contains(Mods::CLAMP), "clamp");
}

const SDWA_SELECTS: [&str; 8] = [
    "BYTE_0", "BYTE_1", "BYTE_2", "BYTE_3", "WORD_0", "WORD_1", "DWORD", "7",
];
const SDWA_UNUSED: [&str; 4] = ["UNUSED_PAD", "UNUSED_SEXT", "UNUSED_PRESERVE", "3"];

fn sdwa(out: &mut String, inst: &Instruction, s: &Sdwa) {
    // An opcode without operands (`v_nop`) prints no selects.
    if inst.info.slots.is_empty() {
        return;
    }
    flag(out, s.clamp, "clamp");
    output_modifier(out, s.omod);
    if inst.encoding != Encoding::Vopc {
        let _ = write!(
            out,
            " dst_sel:{} dst_unused:{}",
            SDWA_SELECTS[usize::from(s.dst_sel)],
            SDWA_UNUSED[usize::from(s.dst_unused)]
        );
    }
    let _ = write!(out, " src0_sel:{}", SDWA_SELECTS[usize::from(s.src0_sel)]);
    if inst.encoding != Encoding::Vop1 {
        let _ = write!(out, " src1_sel:{}", SDWA_SELECTS[usize::from(s.src1_sel)]);
    }
}

fn dpp16(out: &mut String, d: &Dpp16) {
    // The decoder refuses controls without a name.
    if let Some(ctrl) = special::dpp_ctrl(d.ctrl) {
        out.push(' ');
        out.push_str(&ctrl);
    }
    let _ = write!(
        out,
        " row_mask:0x{:x} bank_mask:0x{:x}",
        d.row_mask, d.bank_mask
    );
    flag(out, d.bound_ctrl, "bound_ctrl:1");
    flag(out, d.fi, "fi:1");
}

fn dpp8(out: &mut String, d: &Dpp8) {
    let lanes: Vec<String> = d.lanes.iter().map(u8::to_string).collect();
    let _ = write!(out, " dpp8:[{}]", lanes.join(","));
    flag(out, d.fi, "fi:1");
}

fn ds(out: &mut String, inst: &Instruction, offset0: u8, offset1: u8, gds: bool) {
    let info = inst.info;
    if info.mods.contains(Mods::DS_TWO_OFFSETS) {
        if offset0 != 0 {
            let _ = write!(out, " offset0:{offset0}");
        }
        if offset1 != 0 {
            let _ = write!(out, " offset1:{offset1}");
        }
    } else {
        let offset = inst.modifiers.ds_offset().unwrap_or_default();
        if offset != 0 {
            if info.mods.contains(Mods::DS_SWIZZLE) {
                let _ = write!(out, " offset:{}", special::swizzle(offset));
            } else {
                let _ = write!(out, " offset:{offset}");
            }
        }
    }
    flag(out, gds, "gds");
}

/// MTBUF's default format, which llvm-mc does not print.
const DEFAULT_BUFFER_FORMAT: u8 = 1;

fn buffer(out: &mut String, b: &Buffer) {
    if let Some(format) = b.format {
        if format != DEFAULT_BUFFER_FORMAT {
            match name_of(tables::BUFFER_FORMATS, format) {
                Some(name) => {
                    let _ = write!(out, " format:[{name}]");
                }
                None => {
                    let _ = write!(out, " format:{format}");
                }
            }
        }
    }
    flag(out, b.idxen, "idxen");
    flag(out, b.offen, "offen");
    if b.offset != 0 {
        let _ = write!(out, " offset:{}", b.offset);
    }
    flag(out, b.glc, "glc");
    flag(out, b.slc, "slc");
    flag(out, b.dlc, "dlc");
    flag(out, b.lds, "lds");
    flag(out, b.tfe, "tfe");
}

fn image(out: &mut String, info: &OpInfo, m: &Image) {
    if !info.mods.contains(Mods::RAY) {
        if m.dmask != 0 {
            let _ = write!(out, " dmask:0x{:x}", m.dmask);
        }
        let _ = write!(out, " dim:{}", tables::MIMG_DIMS[usize::from(m.dim)]);
    }
    flag(out, m.unorm && !info.mods.contains(Mods::RAY), "unorm");
    flag(out, m.glc, "glc");
    flag(out, m.slc, "slc");
    flag(out, m.dlc, "dlc");
    flag(out, m.r128 && !info.mods.contains(Mods::RAY), "r128");
    flag(out, m.a16, "a16");
    flag(out, m.tfe, "tfe");
    flag(out, m.lwe, "lwe");
    flag(out, m.d16, "d16");
}

fn flat(out: &mut String, m: &Flat) {
    if m.offset != 0 {
        let _ = write!(out, " offset:{}", m.offset);
    }
    flag(out, m.glc, "glc");
    flag(out, m.slc, "slc");
    flag(out, m.dlc, "dlc");
    flag(out, m.lds, "lds");
}

fn export(f: &mut fmt::Formatter<'_>, e: &Export, sources: &[Operand]) -> fmt::Result {
    write!(f, "exp {}", special::export_target(e.target))?;
    for (i, op) in sources.iter().enumerate() {
        f.write_str(if i == 0 { " " } else { ", " })?;
        write!(f, "{op}")?;
    }
    if e.done {
        f.write_str(" done")?;
    }
    if e.compr {
        f.write_str(" compr")?;
    }
    if e.vm {
        f.write_str(" vm")?;
    }
    Ok(())
}
