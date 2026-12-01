"""Generates crates/rdna/src/tables.rs by querying LLVM llvm-mc 18.

    python3 -I tools/rdna-tables/gen_tables.py --out crates/rdna/src/tables.rs

The table is written to a temporary file next to --out and renamed over it
only when generation succeeds, so a failed run leaves the committed table as
it was. An llvm-mc other than version 18 is refused unless --any-llvm-version
is given.

Method (see CREDITS.md): for every encoding the opcode field is swept and
each word is disassembled with `llvm-mc -triple=amdgcn -mcpu=gfx1030
--disassemble`. An opcode is valid when llvm-mc decodes one of a few base
words for it. Its operands are then found by difference: each register field
of the base word is set to register 12 in turn, and the one printed operand
that changes to register 12 belongs to that field; its printed range gives the
operand's size in dwords. The same probes in wave64 mode show which operands
are lane masks (one dword in wave32, two in wave64). Name tables (hardware
registers, messages, buffer formats, image dims, dependency counters) are
read the same way from llvm-mc's text. Further sweeps record how each
operand prints constants (literal classes, 1/(2*pi) style), which modifier
bits print, and how image data and address sizes follow dmask, d16, tfe,
a16, dim and NSA; the image rule is checked against every probe before the
table is written.

Only llvm-mc's output is used. No LLVM source and no AMD manual text or table
is read or copied. The encoding layouts the probes are built from (prefixes,
opcode and register field positions, modifier bit positions) were worked out
by hand from llvm-mc -show-encoding output; they are not generated, and the
llvm-mc cross-check tests in crates/rdna check them. The output is deterministic: probes are made in a fixed
order and every table is sorted by opcode.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile

# Run with `python3 -I`, which leaves the script's folder off the path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llvm_mc  # noqa: E402

# ---------------------------------------------------------------------------
# Probe values
# ---------------------------------------------------------------------------

# A register number every field can hold: a multiple of 4, so 64-bit and
# 128-bit SGPR tuples stay aligned, and far from the zero of the base word.
PROBE_REG = 12
# Source-operand codes (9-bit source fields).
SRC_VGPR_BASE = 256
SRC_LITERAL = 255
SRC_INV_2PI = 248
# SMEM sbase counts SGPR pairs; buffer and image resources count quads.
SGPR_PAIR = 2
SGPR_QUAD = 4
# SGPR code meaning "no register" (null) on gfx10.
SGPR_NULL = 0x7D
LITERAL_PROBE = 0x12345678

# Encoding layouts: each encoding's fixed prefix and where its opcode sits.
# These were worked out by hand from llvm-mc -show-encoding output (assembling
# one instruction of each encoding) and are checked by the probes below:
# a wrong prefix or opcode position finds no opcodes. The same values are
# named in crates/rdna/src/decode.rs, where the llvm-mc cross-check tests
# check them again.
SCALAR_PREFIX, SCALAR_PREFIX_SHIFT = 0b10, 30
SOPK_PREFIX, SOPK_PREFIX_SHIFT = 0b1011, 28
SOP_PREFIX_SHIFT = 23
SOP1_PREFIX, SOPC_PREFIX, SOPP_PREFIX = 0x17D, 0x17E, 0x17F
VOP_PREFIX_SHIFT = 25
VOP1_PREFIX, VOPC_PREFIX = 0x3F, 0x3E
VOP3P_PREFIX, VOP3P_PREFIX_SHIFT = 0xCC, 24
WIDE_PREFIX_SHIFT = 26
VOP3_PREFIX = 0b110101
VINTRP_PREFIX = 0b110010
DS_PREFIX = 0b110110
FLAT_PREFIX = 0b110111
MUBUF_PREFIX = 0b111000
MTBUF_PREFIX = 0b111010
MIMG_PREFIX = 0b111100
SMEM_PREFIX = 0b111101
# Opcode field shifts (bit 0 of the opcode).
SOP2_OP_SHIFT = SOPK_OP_SHIFT = 23
SOP1_OP_SHIFT = 8
SOPC_OP_SHIFT = SOPP_OP_SHIFT = 16
SMEM_OP_SHIFT = 18
VOP2_OP_SHIFT = 25
VOP1_OP_SHIFT = 9
VOPC_OP_SHIFT = 17
VOP3_OP_SHIFT = VOP3P_OP_SHIFT = VINTRP_OP_SHIFT = 16
DS_OP_SHIFT = MUBUF_OP_SHIFT = FLAT_OP_SHIFT = 18
MTBUF_OP_SHIFT = 16
MTBUF_OP_HIGH_SHIFT = 21
MIMG_OP_SHIFT = 18
FLAT_SEG_SHIFT = 14
# SMEM soffset, FLAT saddr.
SMEM_SOFFSET_SHIFT = 25
FLAT_SADDR_SHIFT = 16
# VOP3 and VOP3P source fields in the second dword.
VOP3_SRC1_SHIFT, VOP3_SRC2_SHIFT = 9, 18


def bits(value, shift):
    return value << shift


def sop2(op):
    return [[bits(SCALAR_PREFIX, SCALAR_PREFIX_SHIFT) | bits(op, SOP2_OP_SHIFT)]]


def sopk(op):
    return [[bits(SOPK_PREFIX, SOPK_PREFIX_SHIFT) | bits(op, SOPK_OP_SHIFT)]]


def sop1(op):
    return [[bits(SOP1_PREFIX, SOP_PREFIX_SHIFT) | bits(op, SOP1_OP_SHIFT)]]


def sopc(op):
    return [[bits(SOPC_PREFIX, SOP_PREFIX_SHIFT) | bits(op, SOPC_OP_SHIFT)]]


def sopp(op):
    return [[bits(SOPP_PREFIX, SOP_PREFIX_SHIFT) | bits(op, SOPP_OP_SHIFT)]]


def smem(op):
    head = bits(SMEM_PREFIX, WIDE_PREFIX_SHIFT) | bits(op, SMEM_OP_SHIFT)
    return [[head, bits(SGPR_NULL, SMEM_SOFFSET_SHIFT)], [head, 0]]


def vop2(op):
    return [[bits(op, VOP2_OP_SHIFT) | SRC_VGPR_BASE], [bits(op, VOP2_OP_SHIFT)]]


def vop1(op):
    head = bits(VOP1_PREFIX, VOP_PREFIX_SHIFT) | bits(op, VOP1_OP_SHIFT)
    return [[head | SRC_VGPR_BASE], [head]]


def vopc(op):
    head = bits(VOPC_PREFIX, VOP_PREFIX_SHIFT) | bits(op, VOPC_OP_SHIFT)
    return [[head | SRC_VGPR_BASE], [head]]


# v_cmpx in VOP3 form names exec_lo as its destination.
SGPR_EXEC_LO = 0x7E
# Every VOP3/VOP3P source a VGPR (v0).
VOP3_VGPR_SOURCES = SRC_VGPR_BASE | bits(SRC_VGPR_BASE, VOP3_SRC1_SHIFT) | bits(SRC_VGPR_BASE, VOP3_SRC2_SHIFT)


def vop3(op):
    head = bits(VOP3_PREFIX, WIDE_PREFIX_SHIFT) | bits(op, VOP3_OP_SHIFT)
    return [[head, 0], [head, VOP3_VGPR_SOURCES], [head | SGPR_EXEC_LO, 0]]


def vop3p(op):
    head = bits(VOP3P_PREFIX, VOP3P_PREFIX_SHIFT) | bits(op, VOP3P_OP_SHIFT)
    return [[head, 0], [head, VOP3_VGPR_SOURCES]]


def vintrp(op):
    return [[bits(VINTRP_PREFIX, WIDE_PREFIX_SHIFT) | bits(op, VINTRP_OP_SHIFT)]]


# DS global wave sync opcodes decode only with the gds bit set.
DS_GDS_BIT = 17


def ds(op):
    head = bits(DS_PREFIX, WIDE_PREFIX_SHIFT) | bits(op, DS_OP_SHIFT)
    return [[head, 0], [head | bits(1, DS_GDS_BIT), 0]]


def mubuf(op):
    return [[bits(MUBUF_PREFIX, WIDE_PREFIX_SHIFT) | bits(op, MUBUF_OP_SHIFT), 0]]


MTBUF_OP_LOW_BITS = 3


def mtbuf(op):
    low = op & ((1 << MTBUF_OP_LOW_BITS) - 1)
    high = op >> MTBUF_OP_LOW_BITS
    return [[bits(MTBUF_PREFIX, WIDE_PREFIX_SHIFT) | bits(low, MTBUF_OP_SHIFT), bits(high, MTBUF_OP_HIGH_SHIFT)]]


MIMG_OP_LOW_BITS = 7
MIMG_DMASK_SHIFT = 8
MIMG_DMASK_BITS = 4
MIMG_DMASK_ALL = (1 << MIMG_DMASK_BITS) - 1
MIMG_UNORM_BIT = 12
MIMG_R128_BIT = 15


# Ray intersection opcodes take a full dmask, unorm and a 128-bit resource.
MIMG_RAY_BITS = bits(MIMG_DMASK_ALL, MIMG_DMASK_SHIFT) | bits(1, MIMG_UNORM_BIT) | bits(1, MIMG_R128_BIT)


def mimg(op):
    low = op & ((1 << MIMG_OP_LOW_BITS) - 1)
    high = op >> MIMG_OP_LOW_BITS
    head = bits(MIMG_PREFIX, WIDE_PREFIX_SHIFT) | bits(low, MIMG_OP_SHIFT) | high
    return [[head | bits(1, MIMG_DMASK_SHIFT), 0], [head | MIMG_RAY_BITS, 0]]


def flat_seg(seg):
    def make(op):
        head = bits(FLAT_PREFIX, WIDE_PREFIX_SHIFT) | bits(op, FLAT_OP_SHIFT) | bits(seg, FLAT_SEG_SHIFT)
        return [[head, bits(SGPR_NULL, FLAT_SADDR_SHIFT)]]

    return make


# Register fields: (name, word, shift, width in bits, unit).
# unit: "reg" (the field is the register number), "src" (a 9-bit source
# code), "ssrc" (an 8-bit scalar source code, constants included),
# "pair"/"quad" (the field counts SGPR pairs or quads).
F_SDST = ("Sdst", 0, 16, 7, "reg")
F_SSRC0 = ("Ssrc0", 0, 0, 8, "ssrc")
F_SSRC1 = ("Ssrc1", 0, 8, 8, "ssrc")
F_SDATA = ("Sdata", 0, 6, 7, "reg")
F_SBASE = ("Sbase", 0, 0, 6, "pair")
F_SOFFSET_SMEM = ("Soffset", 1, 25, 7, "reg")
F_VDST_VOP = ("Vdst", 0, 17, 8, "reg")
F_VSRC1 = ("Vsrc1", 0, 9, 8, "reg")
F_SRC0_VOP = ("Src0", 0, 0, 9, "src")
F_VDST_VOP3 = ("Vdst", 0, 0, 8, "reg")
F_SDST_VOP3 = ("Sdst", 0, 8, 7, "reg")
F_SRC0 = ("Src0", 1, 0, 9, "src")
F_SRC1 = ("Src1", 1, 9, 9, "src")
F_SRC2 = ("Src2", 1, 18, 9, "src")
F_VDST_INTRP = ("Vdst", 0, 18, 8, "reg")
F_VSRC_INTRP = ("Vsrc", 0, 0, 8, "reg")
F_DS_ADDR = ("Addr", 1, 0, 8, "reg")
F_DS_DATA0 = ("Data0", 1, 8, 8, "reg")
F_DS_DATA1 = ("Data1", 1, 16, 8, "reg")
F_DS_VDST = ("Vdst", 1, 24, 8, "reg")
F_BUF_VDATA = ("Vdata", 1, 8, 8, "reg")
F_BUF_SRSRC = ("Srsrc", 1, 16, 5, "quad")
F_BUF_SOFFSET = ("Soffset", 1, 24, 8, "reg")
F_MIMG_VADDR = ("Vaddr", 1, 0, 8, "reg")
F_MIMG_SSAMP = ("Ssamp", 1, 21, 5, "quad")
F_FLAT_ADDR = ("Addr", 1, 0, 8, "reg")
F_FLAT_DATA = ("Data", 1, 8, 8, "reg")
F_FLAT_SADDR = ("Saddr", 1, 16, 7, "reg")
F_FLAT_VDST = ("Vdst", 1, 24, 8, "reg")

ENCODINGS = [
    # name, opcode count, base-word maker, register fields
    ("SOP2", 0x60, sop2, [F_SDST, F_SSRC0, F_SSRC1]),
    ("SOPK", 0x1D, sopk, [F_SDST]),
    ("SOP1", 0x100, sop1, [F_SDST, F_SSRC0]),
    ("SOPC", 0x80, sopc, [F_SSRC0, F_SSRC1]),
    ("SOPP", 0x80, sopp, []),
    ("SMEM", 0x100, smem, [F_SDATA, F_SBASE, F_SOFFSET_SMEM]),
    ("VOP2", 0x3E, vop2, [F_VDST_VOP, F_VSRC1, F_SRC0_VOP]),
    ("VOP1", 0x100, vop1, [F_VDST_VOP, F_SRC0_VOP]),
    ("VOPC", 0x100, vopc, [F_VSRC1, F_SRC0_VOP]),
    ("VOP3", 0x400, vop3, [F_VDST_VOP3, F_SDST_VOP3, F_SRC0, F_SRC1, F_SRC2]),
    ("VOP3P", 0x80, vop3p, [F_VDST_VOP3, F_SRC0, F_SRC1, F_SRC2]),
    ("VINTRP", 0x4, vintrp, [F_VDST_INTRP, F_VSRC_INTRP]),
    ("DS", 0x100, ds, [F_DS_VDST, F_DS_ADDR, F_DS_DATA0, F_DS_DATA1]),
    ("MUBUF", 0x100, mubuf, [F_BUF_VDATA, F_BUF_SRSRC, F_BUF_SOFFSET]),
    ("MTBUF", 0x10, mtbuf, [F_BUF_VDATA, F_BUF_SRSRC, F_BUF_SOFFSET]),
    ("MIMG", 0x100, mimg, [F_BUF_VDATA, F_MIMG_VADDR, F_BUF_SRSRC, F_MIMG_SSAMP]),
    ("FLAT", 0x80, flat_seg(0), [F_FLAT_VDST, F_FLAT_ADDR, F_FLAT_DATA]),
    ("SCRATCH", 0x80, flat_seg(1), [F_FLAT_VDST, F_FLAT_ADDR, F_FLAT_DATA, F_FLAT_SADDR]),
    ("GLOBAL", 0x80, flat_seg(2), [F_FLAT_VDST, F_FLAT_ADDR, F_FLAT_DATA, F_FLAT_SADDR]),
]

# Encodings whose operands can be lane masks (VOPC results, carries, ...).
VECTOR_ALU = {"VOP1", "VOP2", "VOPC", "VOP3", "VOP3P"}
SCALAR = {"SOP1", "SOP2", "SOPC", "SOPK"}

# ---------------------------------------------------------------------------
# Text parsing
# ---------------------------------------------------------------------------

COMMENT = re.compile(r"/\*.*?\*/")
REG = re.compile(r"^(v|s|ttmp)(?:(\d+)|\[(\d+):(\d+)\])$")
FLAT_GLC_BIT = 16


def split_operands(text):
    """Splits llvm-mc text into (mnemonic, operands, modifiers).

    Operands are separated by ", " at bracket depth 0; modifiers follow the
    last operand after a space.
    """
    name, _, rest = COMMENT.sub("", text).partition(" ")
    parts, depth, cur = [], 0, ""
    for ch in rest:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    modifiers = []
    if parts:
        last, depth, cut = parts[-1], 0, None
        for i, ch in enumerate(last):
            if ch in "[(":
                depth += 1
            elif ch in "])":
                depth -= 1
            elif ch == " " and depth == 0:
                cut = i
                break
        if cut is not None:
            parts[-1] = last[:cut]
            modifiers = last[cut + 1 :].split(" ")
    return name, parts, modifiers


def parse_reg(token):
    """(kind, first, count) of a register token, or None."""
    token = token.split("/*")[0]
    m = REG.match(token)
    if not m:
        return None
    if m.group(2) is not None:
        return m.group(1), int(m.group(2)), 1
    first, last = int(m.group(3)), int(m.group(4))
    return m.group(1), first, last - first + 1


def set_field(words, field, value):
    _, word, shift, width, _ = field
    mask = ((1 << width) - 1) << shift
    out = list(words)
    out[word] = (out[word] & ~mask) | ((value << shift) & mask)
    return out


def field_test_values(field):
    unit = field[4]
    if unit == "src":
        return [SRC_VGPR_BASE + PROBE_REG, PROBE_REG]
    if unit == "pair":
        return [PROBE_REG // SGPR_PAIR]
    if unit == "quad":
        return [PROBE_REG // SGPR_QUAD]
    return [PROBE_REG]


# ---------------------------------------------------------------------------
# Opcode discovery and operand slots
# ---------------------------------------------------------------------------


def discover(encoding, count, maker, wave64):
    """{op: base words} of every opcode llvm-mc decodes, and its text."""
    candidates = [(op, words) for op in range(count) for words in maker(op)]
    results = llvm_mc.disassemble([w for _, w in candidates], wave64)
    found, clean = {}, set()
    for (op, words), result in zip(candidates, results):
        if op in clean or result is None:
            continue
        text, used = result
        if op in found and "/*" in text:
            continue
        if used > len(words):
            # A mandatory literal (v_fmaak, s_setreg_imm32): pin its value.
            words = words + [LITERAL_PROBE]
        found[op] = words
        if "/*" not in text:
            # llvm-mc marks operands it would not accept in assembly with a
            # comment; prefer a base word without one.
            clean.add(op)
    return found


def slot_map(encoding, fields, bases, wave64):
    """For each opcode, its printed operands mapped to fields."""
    ops = sorted(bases)
    texts = dict(zip(ops, llvm_mc.disassemble([bases[op] for op in ops], wave64)))
    probes, keys = [], []
    for op in ops:
        for field in fields:
            for value in field_test_values(field):
                probes.append(set_field(bases[op], field, value))
                keys.append((op, field[0]))
    results = llvm_mc.disassemble(probes, wave64)
    claimed = {op: {} for op in ops}
    for (op, fname), result in zip(keys, results):
        if result is None or texts[op] is None:
            continue
        _, base_ops, _ = split_operands(texts[op][0])
        _, new_ops, _ = split_operands(result[0])
        if len(base_ops) != len(new_ops):
            continue
        changed = [i for i, (a, b) in enumerate(zip(base_ops, new_ops)) if a != b]
        if len(changed) != 1:
            continue
        i = changed[0]
        reg = parse_reg(new_ops[i])
        if reg is None or reg[1] != PROBE_REG or i in claimed[op]:
            continue
        if fname in claimed[op].values():
            continue
        claimed[op][i] = fname
        claimed[op].setdefault(("width", i), (reg[0], reg[2]))
    return texts, claimed


# Fields that can hold inline constants and literals.
CONSTANT_UNITS = ("src", "ssrc")

# Literal values that tell llvm-mc's literal printing classes apart.
LITERAL_PROBES = [
    0, 5, 0xFFFFFFF0, 0xFFFFFFEF, 64, 65, 0x3F800000, 0xBF800000, 0x3E22F983,
    0x3FF00000, 0xBFF00000, 0x3FC45F30, 0x3C00, 0xBC00, 0x3118, 0x12345678,
    0xFFF0, 0xFFFF3C00,
]
INLINE_INT_FIRST, INLINE_INT_LAST = -16, 64
F32_NAMES = {
    0x3F000000: "0.5", 0xBF000000: "-0.5", 0x3F800000: "1.0", 0xBF800000: "-1.0",
    0x40000000: "2.0", 0xC0000000: "-2.0", 0x40800000: "4.0", 0xC0800000: "-4.0",
    0x3E22F983: "0.15915494",
}
F16_NAMES = {
    0x3800: "0.5", 0xB800: "-0.5", 0x3C00: "1.0", 0xBC00: "-1.0", 0x4000: "2.0",
    0xC000: "-2.0", 0x4400: "4.0", 0xC400: "-4.0", 0x3118: "0.15915494",
}
F64_HIGH_NAMES = {
    0x3FE00000: "0.5", 0xBFE00000: "-0.5", 0x3FF00000: "1.0", 0xBFF00000: "-1.0",
    0x40000000: "2.0", 0xC0000000: "-2.0", 0x40100000: "4.0", 0xC0100000: "-4.0",
}


def signed(value, width):
    return value - (1 << width) if value >> (width - 1) else value


def small_int(value):
    return INLINE_INT_FIRST <= value <= INLINE_INT_LAST


def lit_i32f32(v):
    if small_int(signed(v, 32)):
        return str(signed(v, 32))
    return F32_NAMES.get(v, f"0x{v:x}")


def lit_f16(v):
    half = v & 0xFFFF
    if small_int(signed(half, 16)):
        return str(signed(half, 16))
    return F16_NAMES.get(half, f"0x{half:x}")


def lit_i16(v):
    half = v & 0xFFFF
    return str(signed(half, 16)) if small_int(signed(half, 16)) else f"0x{half:x}"


def lit_v2f16(v):
    if small_int(signed(v, 32)):
        return str(signed(v, 32))
    return F16_NAMES.get(v, f"0x{v:x}")


def lit_f64(v):
    return "0" if v == 0 else F64_HIGH_NAMES.get(v, f"0x{v:x}")


def lit_i64(v):
    return str(v) if 0 <= v <= INLINE_INT_LAST else f"0x{v:x}"


def lit_hex(v):
    return f"0x{v:x}"


# Literal printing classes, tried in order; the Rust side has the same ones.
LITERAL_CLASSES = [
    ("I32F32", lit_i32f32),
    ("F16", lit_f16),
    ("I16", lit_i16),
    ("V2F16", lit_v2f16),
    ("F64", lit_f64),
    ("I64", lit_i64),
    ("Hex", lit_hex),
]


def has_literal_k(words):
    """Whether a base word ends in its own literal constant (`v_fmamk_f32`)."""
    return words[-1] == LITERAL_PROBE


def with_literal(words, value):
    """`words` reading `value` as their literal: an opcode with a literal
    constant shares it with a literal source."""
    if has_literal_k(words):
        return words[:-1] + [value]
    return words + [value]


def literal_k_classes(bases, wave64=False):
    """How each opcode's own literal constant prints: its literal class."""
    ops = sorted(op for op, words in bases.items() if has_literal_k(words))
    probes = [bases[op] for op in ops]
    for op in ops:
        probes.extend(with_literal(bases[op], value) for value in LITERAL_PROBES)
    results = llvm_mc.disassemble(probes, wave64)
    base_texts, rest = results[: len(ops)], results[len(ops):]
    classes = {}
    for n, op in enumerate(ops):
        if base_texts[n] is None:
            raise SystemExit(f"{op:#x}: base word {bases[op]} with a literal constant stopped decoding")
        _, operands, _ = split_operands(base_texts[n][0])
        index = next((i for i, t in enumerate(operands) if t.startswith(f"0x{LITERAL_PROBE:x}")), None)
        if index is None:
            raise SystemExit(f"{op:#x}: no literal 0x{LITERAL_PROBE:x} among the operands of {base_texts[n][0]!r}")
        seen = {}
        for v, value in enumerate(LITERAL_PROBES):
            result = rest[n * len(LITERAL_PROBES) + v]
            if result is not None:
                seen[value] = split_operands(result[0])[1][index]
        matches = [name for name, show in LITERAL_CLASSES if all(show(v) == t for v, t in seen.items())]
        if not matches:
            raise SystemExit(f"{op:#x}: no literal class prints its constant {seen}")
        classes[op] = matches[0]
    return classes


def const_styles(encoding, bases, claimed, wave64=False):
    """How each source operand prints constants: (inline style, literal class).

    The 1/(2*pi) inline constant prints short ("Short"), in double precision
    ("Long") or as half-precision bits ("Half"). Literals are printed by the
    first class in LITERAL_CLASSES that reproduces llvm-mc's text for every
    value in LITERAL_PROBES.
    """
    fields = {f[0]: f for e, _, _, fl in ENCODINGS if e == encoding for f in fl}
    probes, keys = [], []
    for op, slots in claimed.items():
        srcs = [fields[f] for i, f in slots.items() if not isinstance(i, tuple) and fields[f][4] == "src"]
        for i, fname in slots.items():
            if isinstance(i, tuple) or fields[fname][4] not in CONSTANT_UNITS:
                continue
            # Other sources as SGPR 0 (the base word) and as VGPR 0: llvm-mc
            # refuses some constants next to a scalar source.
            backgrounds = [bases[op], bases[op]]
            for other in srcs:
                if other[0] != fname:
                    backgrounds[1] = set_field(backgrounds[1], other, SRC_VGPR_BASE)
            for b, background in enumerate(backgrounds):
                probes.append(set_field(background, fields[fname], SRC_INV_2PI))
                keys.append((op, i, b, "inline"))
                for value in LITERAL_PROBES:
                    probes.append(with_literal(set_field(background, fields[fname], SRC_LITERAL), value))
                    keys.append((op, i, b, value))
    found = {}
    for key, result in zip(keys, llvm_mc.disassemble(probes, wave64)):
        if result is not None:
            _, operands, _ = split_operands(result[0])
            op, i = key[0], key[1]
            if i < len(operands):
                found[key] = operands[i]
    styles = {}
    for op, i, b, what in keys:
        if what != "inline" or b != 0:
            continue
        inline = found.get((op, i, 0, "inline")) or found.get((op, i, 1, "inline"), "")
        style = "Short"
        if inline.startswith("0.15915494309189532"):
            style = "Long"
        elif inline.startswith("0x3118"):
            style = "Half"
        seen = {}
        for b in (0, 1):
            for value in LITERAL_PROBES:
                if (op, i, b, value) in found:
                    seen.setdefault(value, found[(op, i, b, value)])
        literal = "I32F32"
        if seen:
            matches = [name for name, show in LITERAL_CLASSES if all(show(v) == t for v, t in seen.items())]
            if not matches:
                raise SystemExit(f"{encoding} {op:#x} operand {i}: no literal class prints {seen}")
            literal = matches[0]
        styles[(op, i)] = (style, literal)
    return styles


# Probed modifier bits of VOP3/VOP3P, by name: (word, bit).
VOP3_MOD_BITS = {
    "clamp": (0, 15),
    "omod": (1, 27),
    "abs0": (0, 8),
    "abs1": (0, 9),
    "abs2": (0, 10),
    "neg0": (1, 29),
    "neg1": (1, 30),
    "neg2": (1, 31),
    "opsel0": (0, 11),
    "opsel1": (0, 12),
    "opsel2": (0, 13),
    "opsel3": (0, 14),
}
# VOP3 interpolation: bit 8 of src0, next to the attribute, reads the high
# half. llvm-mc text with an attribute (attrN.c) marks these opcodes.
INTERP_MOD_BITS = {
    "interp_high": (1, 8),
}
ATTR_TEXT = re.compile(r"\battr\d+\.[xyzw]\b")
BUFFER_MOD_BITS = {
    "tfe": (1, 23),
    "lds": (0, 16),
}
# GLOBAL and SCRATCH loads that can write LDS instead of a VGPR.
FLAT_MOD_BITS = {
    "lds": (0, 13),
}
VOP3P_MOD_BITS = {
    "clamp": (0, 15),
    "opsel0": (0, 11),
    "neg0": (1, 29),
    "neghi0": (0, 8),
    "opselhi0": (1, 27),
}


def modifier_support(bases, mod_bits, wave64=False):
    """Which modifier bits llvm-mc prints for each opcode."""
    ops = sorted(bases)
    base_texts = dict(zip(ops, llvm_mc.disassemble([bases[op] for op in ops], wave64)))
    probes, keys = [], []
    for op in ops:
        for name, (word, bit) in mod_bits.items():
            words = list(bases[op])
            words[word] ^= 1 << bit
            probes.append(words)
            keys.append((op, name))
    support = {op: set() for op in ops}
    for (op, name), result in zip(keys, llvm_mc.disassemble(probes, wave64)):
        if result is not None and base_texts[op] is not None and result[0] != base_texts[op][0]:
            # A negate on an integer source prints as sign extension.
            if name.startswith("neg") and "sext(" in result[0] and "sext(" not in base_texts[op][0]:
                name = "sext" + name[len("neg"):]
            support[op].add(name)
    return support


# SDWA and DPP16 extension dwords of VOP1/VOP2/VOPC, with every select at
# DWORD and the identity quad permutation, and their modifier bits.
SRC_SDWA = 249
SRC_DPP16 = 250
SRC_DPP8 = 233
SDWA_DWORD_SELECT = 6
SDWA_DST_SEL_SHIFT, SDWA_SRC0_SEL_SHIFT, SDWA_SRC1_SEL_SHIFT = 8, 16, 24
SDWA_BASE = (
    bits(SDWA_DWORD_SELECT, SDWA_DST_SEL_SHIFT)
    | bits(SDWA_DWORD_SELECT, SDWA_SRC0_SEL_SHIFT)
    | bits(SDWA_DWORD_SELECT, SDWA_SRC1_SEL_SHIFT)
)
# VOPC has no destination select (its bits hold sdst); VOP1 has no src1,
# and llvm-mc refuses a src1 select there.
SDWA_BASE_VOPC = bits(SDWA_DWORD_SELECT, SDWA_SRC0_SEL_SHIFT) | bits(SDWA_DWORD_SELECT, SDWA_SRC1_SEL_SHIFT)
SDWA_BASE_VOP1 = bits(SDWA_DWORD_SELECT, SDWA_DST_SEL_SHIFT) | bits(SDWA_DWORD_SELECT, SDWA_SRC0_SEL_SHIFT)
SDWA_BASES = {"VOP1": SDWA_BASE_VOP1, "VOP2": SDWA_BASE, "VOPC": SDWA_BASE_VOPC}
# DPP8 dword with every lane reading lane 0 and src0 v0.
DPP8_BASE = 0
DPP_IDENTITY_QUAD_PERM = 0xE4
DPP_CTRL_SHIFT = 8
DPP_ALL_BANKS, DPP_BANK_MASK_SHIFT, DPP_ROW_MASK_SHIFT = 0xF, 24, 28
DPP16_BASE = (
    bits(DPP_IDENTITY_QUAD_PERM, DPP_CTRL_SHIFT)
    | bits(DPP_ALL_BANKS, DPP_BANK_MASK_SHIFT)
    | bits(DPP_ALL_BANKS, DPP_ROW_MASK_SHIFT)
)
DPP_MOD_BITS = {"neg0": 20, "abs0": 21, "neg1": 22, "abs1": 23}
SDWA_MOD_BITS = {"sext0": 19, "neg0": 20, "abs0": 21, "sext1": 27, "neg1": 28, "abs1": 29, "clamp": 13, "omod": 14}


def extension_support(encoding, bases):
    """Which extensions (DPP16, DPP8, SDWA) each VOP1/2/C opcode takes, and
    which DPP and SDWA modifiers llvm-mc prints for it.

    An opcode takes an extension when llvm-mc decodes its base word with
    src0 asking for it and a plain extension dword (identity selects and
    permutation, src0 v0).
    """
    ops = sorted(bases)
    sdwa_base = SDWA_BASES[encoding]
    probes, keys = [], []
    for op in ops:
        head = set_field(bases[op][:1], F_SRC0_VOP, SRC_DPP16)
        probes.append(head + [DPP16_BASE])
        keys.append((op, None))
        for name, bit in DPP_MOD_BITS.items():
            probes.append(head + [DPP16_BASE | (1 << bit)])
            keys.append((op, ("dpp", name)))
        head = set_field(bases[op][:1], F_SRC0_VOP, SRC_SDWA)
        probes.append(head + [sdwa_base])
        keys.append((op, "sdwa"))
        for name, bit in SDWA_MOD_BITS.items():
            probes.append(head + [sdwa_base | (1 << bit)])
            keys.append((op, ("sdwa", name)))
        probes.append(set_field(bases[op][:1], F_SRC0_VOP, SRC_DPP8) + [DPP8_BASE])
        keys.append((op, "dpp8"))
        # An opcode without operands (v_nop) takes only an all-zero dword.
        for kind, code in (("dpp16", SRC_DPP16), ("sdwa", SRC_SDWA)):
            probes.append(set_field(bases[op][:1], F_SRC0_VOP, code) + [0])
            keys.append((op, ("zero", kind)))
    texts = dict(zip(keys, llvm_mc.disassemble(probes)))
    found = {(op, kind): set() for op in ops for kind in ("dpp", "sdwa")}
    for (op, key), result in texts.items():
        if not isinstance(key, tuple) or key[0] == "zero" or result is None:
            continue
        base = texts[(op, None) if key[0] == "dpp" else (op, "sdwa")]
        if base is not None and result[0] != base[0]:
            name = key[1]
            # DPP has no sign-extension bit: a negate on an integer source
            # prints as one.
            if key[0] == "dpp" and name.startswith("neg") and "sext(" in result[0] and "sext(" not in base[0]:
                name = "dpp_sext" + name[len("neg"):]
            found[(op, key[0])].add(name)
    support = {}
    for op in ops:
        dpp, sdwa = found[(op, "dpp")], found[(op, "sdwa")]
        # The decoder keeps one set of source-modifier flags for both
        # extensions, so where both decode they must agree.
        if texts[(op, None)] is not None and texts[(op, "sdwa")] is not None:
            shared = set(DPP_MOD_BITS)
            if dpp & shared != sdwa & shared:
                raise SystemExit(f"{encoding} {op:#x}: DPP {sorted(dpp)} and SDWA {sorted(sdwa)} modifiers differ")
        support[op] = dpp | sdwa
        for flag, key in (("dpp16", (op, None)), ("dpp8", (op, "dpp8")), ("sdwa", (op, "sdwa"))):
            if texts[key] is not None or texts.get((op, ("zero", flag))) is not None:
                support[op].add(flag)
        # An opcode without operands that still decodes with an extension
        # dword (v_nop); others ignore the src0 field (v_clrexcp).
        dpp_text = texts[(op, None)]
        # (A text with no operands parses its first modifier as one.)
        if dpp_text is not None and all(":" in t for t in split_operands(dpp_text[0])[1]):
            support[op].add("bare_extensions")
    return support


def flat_returns(bases, wave64=False):
    """FLAT atomics that gain a returned vdst operand when glc is set."""
    ops = sorted(bases)
    probes = []
    for op in ops:
        words = list(bases[op])
        words[0] |= 1 << FLAT_GLC_BIT
        probes.append(set_field(words, F_FLAT_VDST, PROBE_REG))
    base_texts = llvm_mc.disassemble([bases[op] for op in ops], wave64)
    out = {}
    for op, base, result in zip(ops, base_texts, llvm_mc.disassemble(probes, wave64)):
        if result is None or base is None:
            continue
        _, b_ops, _ = split_operands(base[0])
        _, r_ops, _ = split_operands(result[0])
        if len(r_ops) == len(b_ops) + 1:
            reg = parse_reg(r_ops[0])
            if reg and reg[1] == PROBE_REG:
                out[op] = reg[2]
    return out


# MIMG fields probed for the address size.
MIMG_DIM_SHIFT = 3
MIMG_DIM_COUNT = 8
MIMG_A16_WORD, MIMG_A16_BIT = 1, 30
# Gathers, MSAA loads and ray tests return four dwords whatever the dmask.
MIMG_FIXED_DATA_DWORDS = 4


MIMG_DMASK_COUNT = 1 << MIMG_DMASK_BITS
MIMG_TFE_BIT = 16
MIMG_D16_BIT = 31
MIMG_NSA_SHIFT = 1
MIMG_NSA_MAX_DWORDS = 3
# Address registers of the NSA dwords in probes: distinct, so none is
# mistaken for another.
NSA_PROBE_DWORD = 0x23222120


def data_wanted(dmask, tfe, data4, d16=0):
    """Data dwords llvm-mc asks for: a dword per dmask bit (four for
    gathers), halved and rounded up with d16, plus one for tfe."""
    components = MIMG_FIXED_DATA_DWORDS if data4 else max(1, bin(dmask).count("1"))
    return (components + 1) // 2 + tfe if d16 else components + tfe


def mimg_data_shapes(bases, data4):
    """For each image opcode: (data dword counts llvm-mc has, the count it
    falls back to for any other, whether d16 decodes).

    llvm-mc decodes an image instruction as a default form and then picks the
    form with the data and address sizes the fields ask for. Atomics have
    only one or two data sizes; when the fields ask for another, nothing is
    picked and the default form (its data and address sizes) is printed.
    """
    ops = sorted(bases)
    probes, keys = [], []
    for op in ops:
        for dmask in range(MIMG_DMASK_COUNT):
            for tfe in (0, 1):
                for d16 in (0, 1):
                    words = list(bases[op])
                    words[0] = (words[0] & ~bits(MIMG_DMASK_ALL, MIMG_DMASK_SHIFT)) | dmask << MIMG_DMASK_SHIFT | tfe << MIMG_TFE_BIT
                    words[1] |= d16 << MIMG_D16_BIT
                    probes.append(set_field(words, F_BUF_VDATA, PROBE_REG))
                    keys.append((op, dmask, tfe, d16))
    allowed = {op: set() for op in ops}
    fallback = {op: set() for op in ops}
    d16_ok = {op: False for op in ops}
    for (op, dmask, tfe, d16), result in zip(keys, llvm_mc.disassemble(probes)):
        if result is None:
            continue
        d16_ok[op] |= bool(d16)
        reg = parse_reg(split_operands(result[0])[1][0])
        if not reg or reg[1] != PROBE_REG:
            continue
        if reg[2] == data_wanted(dmask, tfe, op in data4, d16):
            allowed[op].add(reg[2])
        else:
            fallback[op].add(reg[2])
    shapes = {}
    for op in ops:
        if len(fallback[op]) > 1:
            raise SystemExit(f"MIMG {op:#x}: several fallback data sizes {sorted(fallback[op])}")
        default = min(fallback[op] or allowed[op])
        shapes[op] = (allowed[op], default, d16_ok[op])
    return shapes


VGPR_COUNT = 256
# Address table entry for a dim whose address count no form holds.
MIMG_TOO_MANY = 0xFF


def detecting_fields(allowed, fallback, data4):
    """(dmask, tfe) asking for a data size llvm-mc has a form for and that
    differs from the fallback, so the printed data size shows whether a form
    was picked. Without one, any size llvm-mc has."""
    choices = [(d, t) for d in range(MIMG_DMASK_COUNT) for t in (0, 1) if data_wanted(d, t, data4) in allowed]
    telling = [c for c in choices if data_wanted(c[0], c[1], data4) != fallback]
    return (telling or choices)[0]


def failing_fields(allowed, d16_ok, data4):
    """(dmask, tfe, d16) asking for a data size llvm-mc has no form for, or
    None."""
    for d16 in (0, 1) if d16_ok else (0,):
        for dmask in range(MIMG_DMASK_COUNT):
            for tfe in (0, 1):
                if data_wanted(dmask, tfe, data4, d16) not in allowed:
                    return dmask, tfe, d16
    return None


def image_probe(words, dmask, tfe, a16, dim, nsa, d16=0):
    out = list(words)
    out[0] = (out[0] & ~bits(MIMG_DMASK_ALL, MIMG_DMASK_SHIFT)) | dmask << MIMG_DMASK_SHIFT | tfe << MIMG_TFE_BIT
    out[0] |= dim << MIMG_DIM_SHIFT | nsa << MIMG_NSA_SHIFT
    out[MIMG_A16_WORD] |= a16 << MIMG_A16_BIT | d16 << MIMG_D16_BIT
    out = set_field(set_field(out, F_MIMG_VADDR, PROBE_REG), F_BUF_VDATA, PROBE_REG)
    return out + [NSA_PROBE_DWORD] * nsa


def image_sizes(text):
    """(data dwords, address count) of an image instruction's text."""
    _, operands, _ = split_operands(text)
    data = parse_reg(operands[0])
    m = re.search(r"\[(v[^\]]*)\]", text)
    if m:
        return (data[2] if data else 0), len(m.group(1).split(","))
    reg = parse_reg(operands[1]) if len(operands) > 1 else None
    return (data[2] if data else 0), (reg[2] if reg else 0)


# Image flags probed one at a time from the base word: (word, bit). The
# order is the bit order of ImageShape's `required` and `forbidden` masks.
MIMG_FLAG_BITS = [
    ("unorm", 0, MIMG_UNORM_BIT),
    ("glc", 0, 13),
    ("slc", 0, 25),
    ("dlc", 0, 7),
    ("r128", 0, MIMG_R128_BIT),
    ("tfe", 0, 16),
    ("lwe", 0, 17),
    ("a16", MIMG_A16_WORD, MIMG_A16_BIT),
]


def mimg_flags(bases):
    """{op: (required, forbidden)}: masks over MIMG_FLAG_BITS of the flags
    llvm-mc refuses to see cleared (required) or set (forbidden), each
    changed alone from the base word."""
    ops = sorted(bases)
    probes = []
    for op in ops:
        for _, word, bit in MIMG_FLAG_BITS:
            words = list(bases[op])
            words[word] ^= 1 << bit
            probes.append(set_field(words, F_BUF_VDATA, PROBE_REG))
    results = llvm_mc.disassemble(probes)
    out = {}
    for n, op in enumerate(ops):
        required = forbidden = 0
        for f, (_, word, bit) in enumerate(MIMG_FLAG_BITS):
            if results[n * len(MIMG_FLAG_BITS) + f] is None:
                if bases[op][word] >> bit & 1:
                    required |= 1 << f
                else:
                    forbidden |= 1 << f
        out[op] = (required, forbidden)
    return out


def mimg_layout(bases, data4, data_shapes, ray):
    """For each image opcode: (address counts by a16*8+dim, the address
    count of the default form, NSA caps by NSA dword count).

    Address counts are what the dim asks for: 0 where llvm-mc refuses the
    dim, MIMG_TOO_MANY where no form holds that many. An NSA form holds 2 up
    to its cap; the default NSA form prints exactly the cap. The rule is
    checked against every probe.
    """
    ops = sorted(bases)
    probes, keys = [], []
    fields = {}
    for op in ops:
        allowed, fallback, _ = data_shapes[op]
        if op in ray:
            # Ray tests take the full dmask of their base word only.
            dmask, tfe = (bases[op][0] >> MIMG_DMASK_SHIFT) & MIMG_DMASK_ALL, 0
        else:
            dmask, tfe = detecting_fields(allowed, fallback, op in data4)
        fields[op] = (dmask, tfe)
        for nsa in range(MIMG_NSA_MAX_DWORDS + 1):
            for a16 in (0, 1):
                for dim in range(MIMG_DIM_COUNT):
                    probes.append(image_probe(bases[op], dmask, tfe, a16, dim, nsa))
                    keys.append((op, nsa, a16, dim))
        # A data size with no form, or data registers past the last VGPR,
        # show the default form's addresses.
        failing = failing_fields(allowed, data_shapes[op][2], op in data4)
        for a16 in (0, 1):
            for dim in range(MIMG_DIM_COUNT):
                if failing:
                    dmask, tfe, d16 = failing
                    probes.append(image_probe(bases[op], dmask, tfe, a16, dim, 0, d16))
                else:
                    words = image_probe(bases[op], dmask, tfe, a16, dim, 0)
                    last_fit = VGPR_COUNT - data_wanted(dmask, tfe, op in data4)
                    probes.append(set_field(words, F_BUF_VDATA, last_fit + 1))
                keys.append((op, "fail", a16, dim))
    printed = {}
    for key, result in zip(keys, llvm_mc.disassemble(probes)):
        if result is not None:
            printed[key] = image_sizes(result[0])
    out = {}
    for op in ops:
        _, fallback, _ = data_shapes[op]
        wanted_data = data_wanted(*fields[op], op in data4)

        def picked(key):
            return key in printed and printed[key][0] == wanted_data

        caps = []
        for nsa in range(1, MIMG_NSA_MAX_DWORDS + 1):
            counts = [v[1] for k, v in printed.items() if k[0] == op and k[1] == nsa]
            caps.append(max(counts, default=0))
        address = []
        fallback_address = set()
        for a16 in (0, 1):
            for dim in range(MIMG_DIM_COUNT):
                key = (op, 0, a16, dim)
                if key not in printed:
                    address.append(0)
                elif picked(key) or wanted_data == fallback:
                    address.append(printed[key][1])
                else:
                    fallback_address.add(printed[key][1])
                    found = [printed[(op, n, a16, dim)][1] for n in range(1, MIMG_NSA_MAX_DWORDS + 1) if picked((op, n, a16, dim))]
                    address.append(found[0] if found else MIMG_TOO_MANY)
        for (o, nsa, a16, dim), sizes in printed.items():
            if o == op and nsa == "fail":
                fallback_address.add(sizes[1])
        if len(fallback_address) > 1:
            raise SystemExit(f"MIMG {op:#x}: several default address counts {sorted(fallback_address)}")
        default_address = min(fallback_address, default=1)
        for (o, nsa, a16, dim), sizes in printed.items():
            if o != op or nsa == "fail":
                continue
            want = address[a16 * MIMG_DIM_COUNT + dim]
            ok = want != MIMG_TOO_MANY if nsa == 0 else 2 <= want <= caps[nsa - 1]
            expect = (wanted_data, want) if ok else (fallback, default_address if nsa == 0 else caps[nsa - 1])
            if sizes != expect:
                raise SystemExit(f"MIMG {op:#x} nsa {nsa} a16 {a16} dim {dim}: printed {sizes}, rule says {expect}")
        # No probe printed the default form: llvm-mc refuses instead.
        out[op] = (address, default_address, caps, bool(fallback_address))
    return out


def mimg_data_sizes(bases):
    """Data dwords with the base word's dmask for each image opcode."""
    ops = sorted(bases)
    probes = [set_field(bases[op], F_BUF_VDATA, PROBE_REG) for op in ops]
    out = {}
    for op, result in zip(ops, llvm_mc.disassemble(probes)):
        if result is None:
            continue
        _, operands, _ = split_operands(result[0])
        reg = parse_reg(operands[0]) if operands else None
        if reg and reg[1] == PROBE_REG:
            out[op] = reg[2]
    return out


DS_OFFSET_PROBE = 0x0101


def ds_offset_shapes(bases):
    """DS opcodes with two 8-bit offsets, or a swizzle pattern, instead of one."""
    ops = sorted(bases)
    probes = [[bases[op][0] | DS_OFFSET_PROBE] + bases[op][1:] for op in ops]
    out = {}
    for op, result in zip(ops, llvm_mc.disassemble(probes)):
        text = result[0] if result else ""
        if "offset0:" in text:
            out[op] = "ds_two_offsets"
        elif "swizzle(" in text:
            out[op] = "ds_swizzle"
    return out


def ds_gds_and_offset(bases):
    """DS opcodes that need gds, refuse gds, or refuse an offset."""
    ops = sorted(bases)
    probes = []
    for op in ops:
        head = bases[op][0]
        probes.append([head & ~bits(1, DS_GDS_BIT)] + bases[op][1:])
        probes.append([head | bits(1, DS_GDS_BIT)] + bases[op][1:])
        probes.append([head | DS_OFFSET_PROBE] + bases[op][1:])
    results = llvm_mc.disassemble(probes)
    out = {}
    for n, op in enumerate(ops):
        without, with_gds, with_offset = results[3 * n : 3 * n + 3]
        flags = out.setdefault(op, set())
        if without is None and with_gds is not None:
            flags.add("ds_gds_required")
        if with_gds is None and without is not None:
            flags.add("ds_no_gds")
        if with_offset is None:
            flags.add("ds_no_offset")
    return out


# ---------------------------------------------------------------------------
# Operand classes: which kinds of register or constant each operand takes
# ---------------------------------------------------------------------------

# One code per class, in the order of `OperandClass` in crates/rdna (checked
# there against OPERAND_CLASS_NAMES). A class's bit in a slot's mask is set
# when llvm-mc decodes the opcode's base word, with that code in the slot's
# field, without flagging it.
OPERAND_CLASSES = [
    ("Sgpr", PROBE_REG),
    ("VccLo", 106),
    ("VccHi", 107),
    ("Ttmp", 108),
    ("M0", 124),
    ("Null", 125),
    ("ExecLo", 126),
    ("ExecHi", 127),
    ("InlineInt", 129),
    ("Aperture", 235),
    ("PopsExitingWaveId", 239),
    ("InlineFloat", 242),
    ("Vccz", 251),
    ("Execz", 252),
    ("Scc", 253),
    ("LdsDirect", 254),
    ("Literal", SRC_LITERAL),
    ("Vgpr", SRC_VGPR_BASE + PROBE_REG),
]
ALL_CLASSES = (1 << len(OPERAND_CLASSES)) - 1
# How many scalar codes one step of a field covers.
FIELD_SCALE = {"reg": 1, "src": 1, "ssrc": 1, "pair": SGPR_PAIR, "quad": SGPR_QUAD}


def operand_classes(encoding, bases, claimed, wave64=False):
    """{(op, slot index): mask} of the operand classes llvm-mc accepts in each
    scalar or source slot. A class the field cannot hold is left out."""
    fields = {f[0]: f for e, _, _, fl in ENCODINGS if e == encoding for f in fl}
    probes, keys = [], []
    for op, slots in claimed.items():
        for i, fname in slots.items():
            if isinstance(i, tuple) or claimed[op][("width", i)][0] != "s" and fields[fname][4] not in CONSTANT_UNITS:
                continue
            field = fields[fname]
            scale = FIELD_SCALE[field[4]]
            for c, (_, code) in enumerate(OPERAND_CLASSES):
                if code % scale or code // scale >= 1 << field[3]:
                    continue
                words = set_field(bases[op], field, code // scale)
                probes.append(with_literal(words, LITERAL_PROBE) if code == SRC_LITERAL else words)
                keys.append((op, i, c))
    flags = {}
    for key, result in zip(keys, llvm_mc.disassemble(probes, wave64)):
        if result is not None:
            flags[key] = result[0].count("/*")
    # Some opcodes have no base word llvm-mc leaves unflagged (an operand
    # with register rules of its own elsewhere), so a class is accepted when
    # its probe decodes with no more flags than the slot's best probe.
    fewest = {}
    for (op, i, _), count in flags.items():
        fewest[(op, i)] = min(count, fewest.get((op, i), count))
    masks = {}
    for op, i, c in keys:
        masks.setdefault((op, i), 0)
        if (op, i, c) in flags and flags[(op, i, c)] == fewest[(op, i)]:
            masks[(op, i)] |= 1 << c
    return masks


# ---------------------------------------------------------------------------
# Immediate formats of SOPP and SOPK
# ---------------------------------------------------------------------------

IMM_LARGE = 0xFFFE
IMM_SMALL = 0x3


def imm_formats(encoding, bases):
    """How the 16-bit immediate prints: a named format or a number style.

    Two probes tell the number styles apart: "Unsigned" prints both values in
    decimal, "Hex" both in hex, and "Small" small values in decimal and large
    ones in hex.
    """
    ops = sorted(bases)
    texts = {}
    for value in (IMM_LARGE, IMM_SMALL):
        probes = [[w | value if i == 0 else w for i, w in enumerate(bases[op])] for op in ops]
        for op, result in zip(ops, llvm_mc.disassemble(probes)):
            texts[(op, value)] = result[0] if result else ""
    base_texts = dict(zip(ops, llvm_mc.disassemble([bases[op] for op in ops])))
    out = {}
    for op in ops:
        name, operands, mods = split_operands(texts[(op, IMM_LARGE)] or base_texts[op][0])
        _, small_ops, _ = split_operands(texts[(op, IMM_SMALL)] or base_texts[op][0])
        tail = " ".join(operands + mods)
        large, small = (operands or [""])[-1], (small_ops or [""])[-1]
        if "hwreg(" in tail:
            fmt = "Hwreg"
        elif name.startswith("s_waitcnt_depctr"):
            fmt = "Depctr"
        elif name == "s_waitcnt":
            fmt = "Waitcnt"
        elif name.startswith("s_sendmsg"):
            fmt = "Sendmsg"
        elif not (operands or mods):
            fmt = "None"
        elif name.startswith("s_cbranch") or name in ("s_branch", "s_call_b64") or "subvector_loop" in name:
            fmt = "Branch"
        elif (large, small) == (str(IMM_LARGE), str(IMM_SMALL)):
            fmt = "Unsigned"
        elif (large, small) == (f"0x{IMM_LARGE:x}", f"0x{IMM_SMALL:x}"):
            fmt = "Hex"
        elif (large, small) == (f"0x{IMM_LARGE:x}", str(IMM_SMALL)):
            fmt = "Small"
        else:
            raise SystemExit(f"{encoding} op {op:#x}: unknown immediate format in {large!r} / {small!r}")
        out[op] = fmt
    return out


# ---------------------------------------------------------------------------
# Name tables
# ---------------------------------------------------------------------------

HWREG_ID_COUNT = 64
HWREG_SIZE_SHIFT = 11
HWREG_FULL = bits(31, HWREG_SIZE_SHIFT)  # size - 1 = 31: the whole register, so only the name prints
# SOPK s_getreg_b32, SOPP s_sendmsg and s_waitcnt_depctr opcodes (from the sweeps).
S_GETREG_OP = 0x12
S_SENDMSG_OP = 0x10
S_WAITCNT_DEPCTR_OP = 0x23


def hwreg_names():
    probes = [sopk(S_GETREG_OP)[0][0] | HWREG_FULL | i for i in range(HWREG_ID_COUNT)]
    probes = [[w] for w in probes]
    names = []
    for i, result in enumerate(llvm_mc.disassemble(probes)):
        m = re.search(r"hwreg\((HW_REG_[A-Z0-9_]+)\)", result[0]) if result else None
        if m:
            names.append((i, m.group(1)))
    return names


SENDMSG_ID_COUNT = 16
SENDMSG_OP_SHIFT = 4
SENDMSG_OP_COUNT = 8


def sendmsg_names():
    """(id, name) of messages, and (id, op, name) of their operations."""
    probes = []
    for msg in range(SENDMSG_ID_COUNT):
        for op in range(SENDMSG_OP_COUNT):
            probes.append([sopp(S_SENDMSG_OP)[0][0] | msg | bits(op, SENDMSG_OP_SHIFT)])
    msgs, ops = {}, {}
    for i, result in enumerate(llvm_mc.disassemble(probes)):
        msg, op = divmod(i, SENDMSG_OP_COUNT)
        m = re.search(r"sendmsg\((MSG_[A-Z0-9_]+)(?:, ([A-Z][A-Z0-9_]+))?", result[0]) if result else None
        if m:
            msgs[msg] = m.group(1)
            if m.group(2):
                ops[(msg, op)] = m.group(2)
    return sorted(msgs.items()), sorted((k[0], k[1], v) for k, v in ops.items())


DEPCTR_BITS = 16


def depctr_fields():
    """(name, shift, width) of each s_waitcnt_depctr counter, from single bits."""
    head = sopp(S_WAITCNT_DEPCTR_OP)[0][0]
    probes = [[head | bits(1, b)] for b in range(DEPCTR_BITS)]
    zero = llvm_mc.disassemble([[head]])[0]
    if zero is None:
        raise SystemExit(f"s_waitcnt_depctr 0 ({head:#010x}) does not decode")
    zero = zero[0]
    order = re.findall(r"(depctr_[a-z_]+)\(", zero)
    lows, highs = {}, {}
    for b, result in enumerate(llvm_mc.disassemble(probes)):
        if result is None:
            continue
        for name, value in re.findall(r"(depctr_[a-z_]+)\((\d+)\)", result[0]):
            if int(value):
                lows.setdefault(name, b - (int(value).bit_length() - 1))
                highs[name] = b
        present = set(re.findall(r"(depctr_[a-z_]+)\(", result[0]))
        for name in order:
            if name not in present and result[0] != f"s_waitcnt_depctr 0x{1 << b:x}":
                lows.setdefault(name, b)
                highs[name] = b
    return [(name, lows[name], highs[name] - lows[name] + 1) for name in order]


MTBUF_FORMAT_SHIFT = 19
MTBUF_FORMAT_COUNT = 1 << 7


def mtbuf_formats():
    probes = [[mtbuf(0)[0][0] | bits(f, MTBUF_FORMAT_SHIFT), 0] for f in range(MTBUF_FORMAT_COUNT)]
    out = []
    for f, result in enumerate(llvm_mc.disassemble(probes)):
        m = re.search(r"format:\[([A-Z0-9_]+)\]", result[0]) if result else None
        if m:
            out.append((f, m.group(1)))
    return out


def mimg_dims():
    # image_load (opcode 0) with dmask 1, one probe per dim.
    probes = [[mimg(0)[0][0] | bits(d, MIMG_DIM_SHIFT), 0] for d in range(MIMG_DIM_COUNT)]
    names = []
    for d, r in enumerate(llvm_mc.disassemble(probes)):
        m = re.search(r"dim:([A-Z0-9_]+)", r[0]) if r else None
        if m is None:
            raise SystemExit(f"MIMG dim {d}: no dim name in llvm-mc's answer {r!r}")
        names.append(m.group(1))
    return names


# ---------------------------------------------------------------------------
# Rust output
# ---------------------------------------------------------------------------

FIXED_TOKENS = {"vcc_lo": "Vcc", "vcc": "Vcc"}
INTRP_PARAMS = {"p10", "p20", "p0"}
ATTR = re.compile(r"^attr\d+\.[xyzw]$")


def register_file(encoding, fname, kind):
    """V, S or Src (a 9-bit source code that names its own register file)."""
    units = {f[0]: f[4] for e, _, _, fl in ENCODINGS if e == encoding for f in fl}
    if units.get(fname) in CONSTANT_UNITS:
        return "Src"
    return "V" if kind == "v" else "S"


def build_slots(encoding, op, text32, claimed32, claimed64, styles, classes):
    name, operands, mods = split_operands(text32)
    slots = []

    def other(fname, width=0, lane=False, file="None", style=("Short", "I32F32")):
        slots.append((fname, width, lane, style, file, ALL_CLASSES))

    for i, token in enumerate(operands):
        if i in claimed32[op]:
            fname = claimed32[op][i]
            kind, width = claimed32[op][("width", i)]
            w64 = claimed64.get(op, {}).get(("width", i), (kind, width))[1]
            lane = encoding in VECTOR_ALU | SCALAR and w64 != width
            file = register_file(encoding, fname, kind)
            accepts = classes.get((op, i), ALL_CLASSES)
            slots.append((fname, width, lane, styles.get((op, i), ("Short", "I32F32")), file, accepts))
        elif token == "gds" and encoding == "DS":
            # A DS opcode without operands parses its gds modifier as one.
            continue
        elif token in FIXED_TOKENS:
            other(FIXED_TOKENS[token], 1, True)
        elif token in INTRP_PARAMS:
            other("InterpParam")
        elif ATTR.match(token):
            other("Attr")
        elif token == "off" and encoding in ("MUBUF", "MTBUF"):
            other("Vaddr", file="V")
        elif token == "off" and encoding in ("SCRATCH", "GLOBAL"):
            if i == len(operands) - 1:
                other("Saddr", file="S")
            else:
                other("Addr", file="V")
        elif token.startswith(f"0x{LITERAL_PROBE:x}"):
            other("Literal", 1, style=("Short", styles[(op, "K")]))
        elif encoding in ("SOPK", "SOPP", "SMEM"):
            other("Imm")
        else:
            raise SystemExit(f"{encoding} {op:#x}: unmapped operand {i} {token!r} in {text32!r}")
    return name, slots, mods


def rust_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def emit_slot(slot):
    fname, width, lane, (inline, literal), file, accepts = slot
    lane_s = "true" if lane else "false"
    accepts_s = "A::ALL" if accepts == ALL_CLASSES else f"A({accepts:#07x})"
    return f"s(F::{fname}, R::{file}, {width}, {lane_s}, C::{inline}, L::{literal}, {accepts_s})"


# The llvm-mc major version CREDITS.md names as the tables' source.
LLVM_MAJOR = 18


def llvm_version(allow_other):
    """llvm-mc's version text; exits unless it is LLVM_MAJOR or allow_other."""
    try:
        proc = subprocess.run([llvm_mc.LLVM_MC, "--version"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"cannot run {llvm_mc.LLVM_MC} --version: {e}")
    m = re.search(r"LLVM version (\d+)\.(\d+)\.(\d+)", proc.stdout)
    if m is None:
        raise SystemExit(f"no LLVM version in {llvm_mc.LLVM_MC} --version:\n{proc.stdout}")
    if int(m.group(1)) != LLVM_MAJOR and not allow_other:
        raise SystemExit(
            f"the tables come from llvm-mc {LLVM_MAJOR}, but {llvm_mc.LLVM_MC} is {m.group(0)}; "
            "set LLVM_MC to an llvm-mc 18, or pass --any-llvm-version"
        )
    return m.group(0)


def write_atomically(path, text):
    """Writes `text` to a temporary file beside `path` and renames it over
    `path`, so `path` is never left half written."""
    folder = os.path.dirname(os.path.abspath(path))
    fd, temp = tempfile.mkstemp(dir=folder, prefix=".tables-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="\n") as f:
            f.write(text)
        os.replace(temp, path)
    except BaseException:
        os.unlink(temp)
        raise


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="the tables.rs to write (replaced only on success)")
    parser.add_argument(
        "--any-llvm-version",
        action="store_true",
        help=f"allow an llvm-mc other than version {LLVM_MAJOR} (the result is not what CREDITS.md describes)",
    )
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    write_atomically(args.out, generate(llvm_version(args.any_llvm_version)))


def generate(llvm_version):
    """The whole tables.rs text."""
    out = []
    w = out.append
    w("// @generated by tools/rdna-tables/gen_tables.py. Do not edit by hand.")
    w("//")
    w("// Regenerate with:")
    w("//     python3 -I tools/rdna-tables/gen_tables.py --out crates/rdna/src/tables.rs")
    w("//")
    w(f"// Opcode numbers, mnemonics and operand shapes were found by querying LLVM")
    w(f"// llvm-mc (-triple=amdgcn -mcpu=gfx1030; {llvm_version.replace('LLVM version', 'version')}) with probe words.")
    w("// No LLVM source and no AMD manual text was copied. See CREDITS.md.")
    w("")
    w("use crate::table::{s, Accepts as A, Field as F, ImageShape, ImmFormat as I, InlineStyle as C, LiteralClass as L, Mods as M, OpInfo, RegFile as R};")
    w("")

    summary = []
    for encoding, count, maker, fields in ENCODINGS:
        bases = discover(encoding, count, maker, False)
        texts32, claimed32 = slot_map(encoding, fields, bases, False)
        claimed64 = {}
        if encoding in VECTOR_ALU | SCALAR:
            bases64 = {op: words for op, words in bases.items()}
            texts64, claimed64 = slot_map(encoding, fields, bases64, True)
        styles = const_styles(encoding, bases, claimed32)
        classes = operand_classes(encoding, bases, claimed32)
        for op, literal in literal_k_classes(bases).items():
            styles[(op, "K")] = literal
        mods = {}
        if encoding == "VOP3":
            mods = modifier_support(bases, VOP3_MOD_BITS)
            interp = {op: words for op, words in bases.items() if ATTR_TEXT.search(texts32[op][0])}
            for op, found in modifier_support(interp, INTERP_MOD_BITS).items():
                mods[op] |= found
        elif encoding == "VOP3P":
            mods = modifier_support(bases, VOP3P_MOD_BITS)
        elif encoding == "MUBUF":
            mods = modifier_support(bases, BUFFER_MOD_BITS)
        elif encoding == "MTBUF":
            # MTBUF has no lds bit: its format field is there.
            mods = modifier_support(bases, {"tfe": BUFFER_MOD_BITS["tfe"]})
        imm = imm_formats(encoding, bases) if encoding in ("SOPP", "SOPK") else {}
        returns = flat_returns(bases) if encoding in ("FLAT", "SCRATCH", "GLOBAL") else {}
        if encoding in ("FLAT", "SCRATCH", "GLOBAL"):
            mods = modifier_support(bases, FLAT_MOD_BITS)
        literal_k = {op for op, words in bases.items() if has_literal_k(words)}
        if encoding in ("VOP1", "VOP2", "VOPC"):
            mods = extension_support(encoding, bases)
        if encoding == "DS":
            for op, flag in ds_offset_shapes(bases).items():
                mods.setdefault(op, set()).add(flag)
            for op, flags in ds_gds_and_offset(bases).items():
                mods.setdefault(op, set()).update(flags)
        if encoding == "VOP3P":
            for op in bases:
                if "op_sel_hi:" in texts32[op][0]:
                    # op_sel_hi defaults to all ones: zero bits print.
                    mods.setdefault(op, set()).add("opselhi_one")
        if encoding == "MIMG":
            data = mimg_data_sizes(bases)
            data4 = {op for op in bases if data.get(op) == MIMG_FIXED_DATA_DWORDS}
            for op in bases:
                flags = mods.setdefault(op, set())
                if op in data4:
                    flags.add("data4")
                if "dim:" not in texts32[op][0]:
                    flags.add("ray")
            data_shapes = mimg_data_shapes(bases, data4)

        w(f"/// {encoding} opcodes ({len(bases)} valid in llvm-mc's sweep of {count}).")
        w(f"pub(crate) const {encoding}: &[OpInfo] = &[")
        for op in sorted(bases):
            text = texts32[op]
            if text is None:
                raise SystemExit(f"{encoding} {op:#x}: base word stopped decoding")
            name, slots, _ = build_slots(encoding, op, text[0], claimed32, claimed64, styles, classes)
            flags = set(mods.get(op, ()))
            if op in returns:
                slots = [("Vdst", returns[op], False, ("Short", "I32F32"), "V", ALL_CLASSES)] + slots
                flags.add("glc_returns")
            if op in literal_k:
                flags.add("literal_k")
            if not flags:
                mods_s = "M::NONE"
            elif len(flags) == 1:
                mods_s = f"M::{next(iter(flags)).upper()}"
            else:
                mods_s = "M::of(&[" + ", ".join(f"M::{m.upper()}" for m in sorted(flags)) + "])"
            fmt = imm.get(op, "None")
            slot_s = ", ".join(emit_slot(x) for x in slots)
            w(f"    OpInfo {{ op: {op:#05x}, name: {rust_str(name)}, slots: &[{slot_s}], mods: {mods_s}, imm: I::{fmt} }},")
        w("];")
        w("")
        summary.append((encoding, len(bases), count))

        if encoding == "MIMG":
            ray = {op for op in bases if "dim:" not in texts32[op][0]}
            layout = mimg_layout(bases, data4, data_shapes, ray)
            flags = mimg_flags(bases)
            w("/// Image shapes by opcode; see `ImageShape`.")
            w("pub(crate) const MIMG_SHAPES: &[ImageShape] = &[")
            for op in sorted(layout):
                a, default_address, caps, has_fallback = layout[op]
                required, forbidden = flags[op]
                allowed, default, d16 = data_shapes[op]
                mask = sum(1 << n for n in allowed)
                w(
                    f"    ImageShape {{ op: {op:#05x}, address: [{a[:8]}, {a[8:]}], data_sizes: {mask:#04x}, "
                    f"data_fallback: {default}, address_fallback: {default_address}, "
                    f"d16: {'true' if d16 else 'false'}, nsa_caps: {caps}, "
                    f"has_fallback: {'true' if has_fallback else 'false'}, required: {required:#04x}, forbidden: {forbidden:#04x} }},"
                )
            w("];")
            w("")

    w("/// Hardware register names for `hwreg(...)`, by id.")
    w("pub(crate) const HWREG_NAMES: &[(u16, &str)] = &[")
    for i, n in hwreg_names():
        w(f"    ({i}, {rust_str(n)}),")
    w("];")
    w("")
    msgs, msg_ops = sendmsg_names()
    w("/// Message names for `sendmsg(...)`, by id.")
    w("pub(crate) const SENDMSG_NAMES: &[(u16, &str)] = &[")
    for i, n in msgs:
        w(f"    ({i}, {rust_str(n)}),")
    w("];")
    w("")
    w("/// Message operation names for `sendmsg(...)`, by message id and operation.")
    w("pub(crate) const SENDMSG_OP_NAMES: &[(u16, u16, &str)] = &[")
    for i, o, n in msg_ops:
        w(f"    ({i}, {o}, {rust_str(n)}),")
    w("];")
    w("")
    w("/// `s_waitcnt_depctr` counters in print order: (name, shift, width).")
    w("pub(crate) const DEPCTR_FIELDS: &[(&str, u8, u8)] = &[")
    for n, sh, wd in depctr_fields():
        w(f"    ({rust_str(n)}, {sh}, {wd}),")
    w("];")
    w("")
    w("/// MTBUF unified buffer format names, by format number.")
    w("pub(crate) const BUFFER_FORMATS: &[(u8, &str)] = &[")
    for f, n in mtbuf_formats():
        w(f"    ({f}, {rust_str(n)}),")
    w("];")
    w("")
    w("/// Image dimension names, by the 3-bit dim field.")
    w("pub(crate) const MIMG_DIMS: [&str; 8] = [")
    for n in mimg_dims():
        w(f"    {rust_str(n)},")
    w("];")
    w("")
    w("/// Operand class names, in the bit order of the slots' `Accepts` masks.")
    w("#[cfg(test)]")
    w("pub(crate) const OPERAND_CLASS_NAMES: &[&str] = &[")
    for n, _ in OPERAND_CLASSES:
        w(f"    {rust_str(n)},")
    w("];")
    w("")
    w("/// Opcodes found per encoding: (encoding, valid opcodes, opcode values swept).")
    w("pub(crate) const SWEEP_SUMMARY: &[(&str, u16, u16)] = &[")
    for e, n, c in summary:
        w(f"    ({rust_str(e)}, {n}, {c}),")
    w("];")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main(sys.argv[1:])
