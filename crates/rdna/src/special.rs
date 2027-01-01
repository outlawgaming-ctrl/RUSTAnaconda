//! Packed immediates: the text of wait counters, messages, hardware
//! registers, dependency counters and export targets, and the fields and
//! text of DS swizzles and DPP controls.
//!
//! Field layouts were found by setting one bit at a time and reading
//! llvm-mc's text; names come from the generated tables.

use crate::table::name_of;
use crate::tables;

fn field(value: u16, shift: u32, width: u32) -> u16 {
    (value >> shift) & ((1 << width) - 1)
}

// s_waitcnt (gfx10): vmcnt is split into a low and a high part.
const VMCNT_LOW_BITS: u32 = 4;
const VMCNT_HIGH_SHIFT: u32 = 14;
const VMCNT_HIGH_BITS: u32 = 2;
const EXPCNT_SHIFT: u32 = 4;
const EXPCNT_BITS: u32 = 3;
const LGKMCNT_SHIFT: u32 = 8;
const LGKMCNT_BITS: u32 = 6;

/// `s_waitcnt` counters. A counter at its maximum means "do not wait" and is
/// left out, unless all are, when all are printed.
pub fn waitcnt(imm: u16) -> String {
    let vm = field(imm, 0, VMCNT_LOW_BITS)
        | field(imm, VMCNT_HIGH_SHIFT, VMCNT_HIGH_BITS) << VMCNT_LOW_BITS;
    let counters = [
        ("vmcnt", vm, VMCNT_LOW_BITS + VMCNT_HIGH_BITS),
        ("expcnt", field(imm, EXPCNT_SHIFT, EXPCNT_BITS), EXPCNT_BITS),
        (
            "lgkmcnt",
            field(imm, LGKMCNT_SHIFT, LGKMCNT_BITS),
            LGKMCNT_BITS,
        ),
    ];
    counted(&counters)
}

/// Prints `name(value)` for each counter below its maximum, or all of them.
fn counted(counters: &[(&str, u16, u32)]) -> String {
    let waiting: Vec<_> = counters
        .iter()
        .filter(|(_, v, w)| *v != (1 << w) - 1)
        .collect();
    let shown: Vec<_> = if waiting.is_empty() {
        counters.iter().collect()
    } else {
        waiting
    };
    shown
        .iter()
        .map(|(n, v, _)| format!("{n}({v})"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `s_waitcnt_depctr` counters, or the raw value when bits outside every
/// counter are set.
pub fn depctr(imm: u16) -> String {
    let mut known = 0u16;
    let mut counters = Vec::with_capacity(tables::DEPCTR_FIELDS.len());
    for (name, shift, width) in tables::DEPCTR_FIELDS {
        let (shift, width) = (u32::from(*shift), u32::from(*width));
        known |= ((1 << width) - 1) << shift;
        counters.push((*name, field(imm, shift, width), width));
    }
    if imm & !known != 0 {
        return format!("0x{imm:x}");
    }
    counted(&counters)
}

// sendmsg: message id, operation and stream.
const MSG_ID_BITS: u32 = 4;
const MSG_OP_SHIFT: u32 = 4;
const MSG_OP_BITS: u32 = 3;
const MSG_STREAM_SHIFT: u32 = 8;
const MSG_STREAM_BITS: u32 = 2;
/// GS operation 0 (no operation) takes no stream.
const GS_OP_NOP: u16 = 0;
/// The message `MSG_GS_ALLOC_REQ`, with no operation or stream: the whole
/// `s_sendmsg` immediate that asks for a mesh group's vertices and
/// primitives, their counts in M0.
pub const MSG_GS_ALLOC_REQ: u16 = 9;

/// `sendmsg(...)` as llvm-mc prints it: by name when the message, operation
/// and stream are all valid (bits outside the fields are then ignored), by
/// number when they are not but the fields hold the whole value, and as the
/// raw value otherwise.
pub fn sendmsg(imm: u16) -> String {
    let id = field(imm, 0, MSG_ID_BITS);
    let op = field(imm, MSG_OP_SHIFT, MSG_OP_BITS);
    let stream = field(imm, MSG_STREAM_SHIFT, MSG_STREAM_BITS);
    if let Some(text) = named_message(id, op, stream) {
        return text;
    }
    let encoded = id | op << MSG_OP_SHIFT | stream << MSG_STREAM_SHIFT;
    if encoded == imm {
        format!("sendmsg({id}, {op}, {stream})")
    } else {
        imm.to_string()
    }
}

/// The symbolic form, when message, operation and stream are valid.
fn named_message(id: u16, op: u16, stream: u16) -> Option<String> {
    let msg = name_of(tables::SENDMSG_NAMES, id)?;
    let has_ops = tables::SENDMSG_OP_NAMES.iter().any(|(m, _, _)| *m == id);
    if !has_ops {
        return (op == 0 && stream == 0).then(|| format!("sendmsg({msg})"));
    }
    let (_, _, op_name) = tables::SENDMSG_OP_NAMES
        .iter()
        .find(|(m, o, _)| *m == id && *o == op)?;
    // Geometry operations other than "no operation" name a stream.
    let takes_stream = op_name.starts_with("GS_OP_") && op != GS_OP_NOP;
    if takes_stream {
        Some(format!("sendmsg({msg}, {op_name}, {stream})"))
    } else {
        (stream == 0).then(|| format!("sendmsg({msg}, {op_name})"))
    }
}

// hwreg: register id, bit offset and size - 1.
const HWREG_ID_BITS: u32 = 6;
const HWREG_OFFSET_SHIFT: u32 = 6;
const HWREG_OFFSET_BITS: u32 = 5;
const HWREG_SIZE_SHIFT: u32 = 11;
const HWREG_SIZE_BITS: u32 = 5;
const HWREG_FULL_SIZE: u16 = 32;

/// The fields of an `s_getreg_b32` or `s_setreg` immediate: a bit range of
/// a hardware register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hwreg {
    /// The register's number.
    pub id: u16,
    /// The range's first bit.
    pub offset: u16,
    /// Its size in bits, 1 to 32.
    pub size: u16,
}

impl Hwreg {
    /// The fields of `imm`.
    pub fn of(imm: u16) -> Hwreg {
        Hwreg {
            id: field(imm, 0, HWREG_ID_BITS),
            offset: field(imm, HWREG_OFFSET_SHIFT, HWREG_OFFSET_BITS),
            size: field(imm, HWREG_SIZE_SHIFT, HWREG_SIZE_BITS) + 1,
        }
    }
}

/// `hwreg(...)`: the register's name (or number), and the bit range unless
/// it is the whole register.
pub fn hwreg(imm: u16) -> String {
    let Hwreg { id, offset, size } = Hwreg::of(imm);
    let name = name_of(tables::HWREG_NAMES, id).map_or_else(|| id.to_string(), str::to_string);
    if offset == 0 && size == HWREG_FULL_SIZE {
        format!("hwreg({name})")
    } else {
        format!("hwreg({name}, {offset}, {size})")
    }
}

// ds_swizzle_b32 offsets.
const SWIZZLE_QUAD_PERM_BIT: u16 = 1 << 15;
const SWIZZLE_LANE_BITS: u32 = 2;
const SWIZZLE_MASK_BITS: u32 = 5;
const SWIZZLE_OR_SHIFT: u32 = 5;
const SWIZZLE_XOR_SHIFT: u32 = 10;
const SWIZZLE_ALL_LANES: u16 = (1 << SWIZZLE_MASK_BITS) - 1;

/// Quad permutations use only the low byte; other values with the quad
/// bit set have no `swizzle(...)` form.
const SWIZZLE_QUAD_PERM_LAST: u16 = SWIZZLE_QUAD_PERM_BIT | 0xff;

/// The lane pattern of a `ds_swizzle_b32` offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Swizzle {
    /// Lane `i` of each quad reads the quad's lane `lanes[i]`.
    QuadPerm([u8; 4]),
    /// Lane `i` of each group of 32 reads lane `((i & and) | or) ^ xor`.
    BitMasks {
        /// Lane-id bits kept.
        and: u8,
        /// Lane-id bits set.
        or: u8,
        /// Lane-id bits inverted.
        xor: u8,
    },
}

impl Swizzle {
    /// The pattern of `offset`, or `None` for a value with the quad bit set
    /// above the low byte, which llvm-mc gives no `swizzle(...)` form.
    pub fn from_offset(offset: u16) -> Option<Swizzle> {
        if offset & SWIZZLE_QUAD_PERM_BIT != 0 {
            return (offset <= SWIZZLE_QUAD_PERM_LAST)
                .then(|| Swizzle::QuadPerm(quad_lanes(offset)));
        }
        let mask = |shift| field(offset, shift, SWIZZLE_MASK_BITS) as u8;
        Some(Swizzle::BitMasks {
            and: mask(0),
            or: mask(SWIZZLE_OR_SHIFT),
            xor: mask(SWIZZLE_XOR_SHIFT),
        })
    }
}

/// The four 2-bit lane selects of a quad permutation, lane 0 first.
fn quad_lanes(bits: u16) -> [u8; 4] {
    std::array::from_fn(|i| field(bits, i as u32 * SWIZZLE_LANE_BITS, SWIZZLE_LANE_BITS) as u8)
}

fn lane_list(lanes: [u8; 4]) -> String {
    lanes.map(|l| l.to_string()).join(",")
}

/// A `ds_swizzle_b32` offset as `swizzle(...)`, or in decimal when it has no
/// such form.
pub fn swizzle(offset: u16) -> String {
    let (and, or, xor) = match Swizzle::from_offset(offset) {
        None => return offset.to_string(),
        Some(Swizzle::QuadPerm(lanes)) => {
            return format!("swizzle(QUAD_PERM,{})", lane_list(lanes))
        }
        Some(Swizzle::BitMasks { and, or, xor }) => (u16::from(and), u16::from(or), u16::from(xor)),
    };
    if and == SWIZZLE_ALL_LANES && or == 0 && xor.is_power_of_two() {
        return format!("swizzle(SWAP,{xor})");
    }
    if and == SWIZZLE_ALL_LANES && or == 0 && (xor + 1).is_power_of_two() && xor > 0 {
        return format!("swizzle(REVERSE,{})", xor + 1);
    }
    if xor == 0 {
        let group = (!and & SWIZZLE_ALL_LANES) + 1;
        if group.is_power_of_two()
            && group > 1
            && or < group
            && and == SWIZZLE_ALL_LANES - (group - 1)
        {
            return format!("swizzle(BROADCAST,{group},{or})");
        }
    }
    // Each lane-id bit becomes (bit & and | or) ^ xor: a constant where the
    // and bit is clear or the or bit set, else kept ('p') or inverted ('i').
    let mut pattern = String::with_capacity(SWIZZLE_MASK_BITS as usize);
    for i in (0..SWIZZLE_MASK_BITS).rev() {
        let (a, o, x) = ((and >> i) & 1, (or >> i) & 1, (xor >> i) & 1);
        pattern.push(match (a, o, x) {
            (1, 0, 0) => 'p',
            (1, 0, 1) => 'i',
            _ if o ^ x == 1 => '1',
            _ => '0',
        });
    }
    format!("swizzle(BITMASK_PERM,\"{pattern}\")")
}

// DPP16 controls.
const DPP_QUAD_PERM_LAST: u16 = 0xff;
const DPP_ROW_SHL: u16 = 0x100;
const DPP_ROW_SHR: u16 = 0x110;
const DPP_ROW_ROR: u16 = 0x120;
const DPP_ROW_MIRROR: u16 = 0x140;
const DPP_ROW_HALF_MIRROR: u16 = 0x141;
const DPP_ROW_SHARE: u16 = 0x150;
const DPP_ROW_XMASK: u16 = 0x160;
const DPP_ROW_GROUP: u16 = 0x10;

/// A DPP16 lane movement (`dpp_ctrl`). Lanes move only within their row
/// of 16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DppCtrl {
    /// `quad_perm`: lane `i` of each quad reads the quad's lane `lanes[i]`.
    QuadPerm([u8; 4]),
    /// `row_shl`: each lane reads the lane this many above it in its row.
    RowShl(u8),
    /// `row_shr`: each lane reads the lane this many below it in its row.
    RowShr(u8),
    /// `row_ror`: as `row_shr`, wrapping around the row.
    RowRor(u8),
    /// `row_mirror`: lane `i` of a row reads lane `15 - i`.
    RowMirror,
    /// `row_half_mirror`: lane `i` of each half row reads lane `7 - i`.
    RowHalfMirror,
    /// `row_share`: every lane of a row reads the row's lane of this number.
    RowShare(u8),
    /// `row_xmask`: lane `i` of a row reads lane `i ^ mask`.
    RowXmask(u8),
}

impl DppCtrl {
    /// The control `ctrl` names, or `None` for a value llvm-mc flags as
    /// invalid.
    pub fn from_bits(ctrl: u16) -> Option<DppCtrl> {
        let group = ctrl & !(DPP_ROW_GROUP - 1);
        let amount = (ctrl & (DPP_ROW_GROUP - 1)) as u8;
        Some(match ctrl {
            0..=DPP_QUAD_PERM_LAST => DppCtrl::QuadPerm(quad_lanes(ctrl)),
            DPP_ROW_MIRROR => DppCtrl::RowMirror,
            DPP_ROW_HALF_MIRROR => DppCtrl::RowHalfMirror,
            _ if amount != 0 && group == DPP_ROW_SHL => DppCtrl::RowShl(amount),
            _ if amount != 0 && group == DPP_ROW_SHR => DppCtrl::RowShr(amount),
            _ if amount != 0 && group == DPP_ROW_ROR => DppCtrl::RowRor(amount),
            _ if group == DPP_ROW_SHARE => DppCtrl::RowShare(amount),
            _ if group == DPP_ROW_XMASK => DppCtrl::RowXmask(amount),
            _ => return None,
        })
    }
}

/// A DPP16 control as llvm-mc names it, or `None` for a value llvm-mc flags
/// as invalid.
pub fn dpp_ctrl(ctrl: u16) -> Option<String> {
    Some(match DppCtrl::from_bits(ctrl)? {
        DppCtrl::QuadPerm(lanes) => format!("quad_perm:[{}]", lane_list(lanes)),
        DppCtrl::RowShl(n) => format!("row_shl:{n}"),
        DppCtrl::RowShr(n) => format!("row_shr:{n}"),
        DppCtrl::RowRor(n) => format!("row_ror:{n}"),
        DppCtrl::RowMirror => "row_mirror".to_string(),
        DppCtrl::RowHalfMirror => "row_half_mirror".to_string(),
        DppCtrl::RowShare(n) => format!("row_share:{n}"),
        DppCtrl::RowXmask(n) => format!("row_xmask:{n}"),
    })
}

// Export targets.
/// The last colour target, `mrt7`; `mrt0` is 0.
pub const EXP_MRT_LAST: u8 = 7;
const EXP_MRTZ: u8 = 8;
/// The target that takes no data, `null`.
pub const EXP_NULL: u8 = 9;
/// The first position target, `pos0`.
pub const EXP_POS_FIRST: u8 = 12;
const EXP_POS_LAST: u8 = 16;
/// The primitive target, `prim`: a mesh shader's connectivity.
pub const EXP_PRIM: u8 = 20;
/// The first parameter target, `param0`.
pub const EXP_PARAM_FIRST: u8 = 32;
/// The last parameter target, `param31`.
pub const EXP_PARAM_LAST: u8 = 63;

/// An export target's name.
pub fn export_target(target: u8) -> String {
    match target {
        0..=EXP_MRT_LAST => format!("mrt{target}"),
        EXP_MRTZ => "mrtz".to_string(),
        EXP_NULL => "null".to_string(),
        EXP_POS_FIRST..=EXP_POS_LAST => format!("pos{}", target - EXP_POS_FIRST),
        EXP_PRIM => "prim".to_string(),
        EXP_PARAM_FIRST..=EXP_PARAM_LAST => format!("param{}", target - EXP_PARAM_FIRST),
        _ => format!("invalid_target_{target}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waitcnt_prints_counters_below_their_maximum() {
        assert_eq!(waitcnt(0), "vmcnt(0) expcnt(0) lgkmcnt(0)");
        assert_eq!(waitcnt(0xffff), "vmcnt(63) expcnt(7) lgkmcnt(63)");
        assert_eq!(waitcnt(0x3f70), "vmcnt(0)");
        assert_eq!(waitcnt(0xc07f), "lgkmcnt(0)");
        assert_eq!(waitcnt(0x4000), "vmcnt(16) expcnt(0) lgkmcnt(0)");
    }

    #[test]
    fn sendmsg_names_known_messages() {
        assert_eq!(sendmsg(0x3), "sendmsg(MSG_GS_DONE, GS_OP_NOP)");
        assert_eq!(sendmsg(0x22), "sendmsg(MSG_GS, GS_OP_EMIT, 0)");
        assert_eq!(sendmsg(0x1), "sendmsg(MSG_INTERRUPT)");
        assert_eq!(sendmsg(0x11), "sendmsg(1, 1, 0)");
        assert_eq!(sendmsg(0x0), "sendmsg(0, 0, 0)");
        assert_eq!(sendmsg(0x80), "128");
        assert_eq!(sendmsg(0x13f), "sendmsg(15, 3, 1)");
        assert_eq!(sendmsg(MSG_GS_ALLOC_REQ), "sendmsg(MSG_GS_ALLOC_REQ)");
    }

    #[test]
    fn hwreg_shows_range_unless_whole() {
        assert_eq!(hwreg(0xf801), "hwreg(HW_REG_MODE)");
        assert_eq!(hwreg(0x20c1), "hwreg(HW_REG_MODE, 3, 5)");
        assert_eq!(hwreg(0xf800), "hwreg(0)");
        let fields = |id, offset, size| Hwreg { id, offset, size };
        assert_eq!(Hwreg::of(0x20c1), fields(1, 3, 5));
        assert_eq!(Hwreg::of(0xffff), fields(63, 31, 32));
        assert_eq!(Hwreg::of(0), fields(0, 0, 1));
    }

    #[test]
    fn swizzle_patterns() {
        assert_eq!(swizzle(0x80e4), "swizzle(QUAD_PERM,0,1,2,3)");
        assert_eq!(swizzle(0x0907), "swizzle(BITMASK_PERM,\"01pip\")");
        assert_eq!(swizzle(0x401f), "swizzle(SWAP,16)");
        assert_eq!(swizzle(0x1c1f), "swizzle(REVERSE,8)");
        assert_eq!(swizzle(0x003c), "swizzle(BROADCAST,4,1)");
        // The or bit wins over the and bit, and the xor bit flips a constant.
        assert_eq!(swizzle(0x0062), "swizzle(BITMASK_PERM,\"00011\")");
        assert_eq!(swizzle(0x0420), "swizzle(BITMASK_PERM,\"00000\")");
        assert_eq!(swizzle(0x8100), "33024");
    }

    #[test]
    fn swizzle_offsets_have_their_fields() {
        assert_eq!(
            Swizzle::from_offset(0x80b1),
            Some(Swizzle::QuadPerm([1, 0, 3, 2]))
        );
        assert_eq!(
            Swizzle::from_offset(0x401f),
            Some(Swizzle::BitMasks {
                and: 0x1f,
                or: 0,
                xor: 0x10
            })
        );
        assert_eq!(Swizzle::from_offset(0x8100), None);
    }

    #[test]
    fn dpp_controls_have_their_fields() {
        assert_eq!(
            DppCtrl::from_bits(0x1b),
            Some(DppCtrl::QuadPerm([3, 2, 1, 0]))
        );
        assert_eq!(DppCtrl::from_bits(0x111), Some(DppCtrl::RowShr(1)));
        assert_eq!(DppCtrl::from_bits(0x12f), Some(DppCtrl::RowRor(15)));
        assert_eq!(DppCtrl::from_bits(0x150), Some(DppCtrl::RowShare(0)));
        assert_eq!(DppCtrl::from_bits(0x16f), Some(DppCtrl::RowXmask(15)));
        assert_eq!(DppCtrl::from_bits(0x100), None);
    }

    #[test]
    fn dpp_controls() {
        let name = |c| dpp_ctrl(c).unwrap_or_else(|| panic!("{c:#x}"));
        assert_eq!(name(0xe4), "quad_perm:[0,1,2,3]");
        assert_eq!(name(0x101), "row_shl:1");
        assert_eq!(name(0x11f), "row_shr:15");
        assert_eq!(name(0x123), "row_ror:3");
        assert_eq!(name(0x140), "row_mirror");
        assert_eq!(name(0x153), "row_share:3");
        assert_eq!(name(0x163), "row_xmask:3");
        // Shifts by 0, and values outside every group, have no name.
        for invalid in [0x100, 0x110, 0x120, 0x130, 0x142, 0x178, 0x1ff] {
            assert_eq!(dpp_ctrl(invalid), None, "{invalid:#x}");
        }
    }
}
