"""Batch disassembly through LLVM llvm-mc, used by gen_tables.py.

Many probes go to one llvm-mc process. llvm-mc reads its input as one byte
stream and, after an invalid encoding, warns with the input line and column
and resynchronises four bytes on. So each probe sits on its own line, and the
next line holds filler `s_nop 0` words and a numbered marker
(`s_movk_i32 s97, <index>`). A probe is valid when llvm-mc gives no warning on
its line and prints one instruction followed only by fillers before the next
marker; the fillers it did not print were taken as a literal constant.

-show-encoding is not used here: it shows llvm-mc's re-encoding, which can
differ from the input (an inline constant may come back as a literal).

llvm-mc 18 crashes on a few words. A crash ends its output, so every probe
after the crashing one would read as refused; a batch that crashes is split
in halves until the crashing probe is alone, and that probe is reported as
refused with a note on stderr.

Only llvm-mc's output is used: no LLVM source is read or copied.
"""

import concurrent.futures
import os
import re
import subprocess
import sys

LLVM_MC = os.environ.get("LLVM_MC", "llvm-mc")
TRIPLE = "amdgcn"
CPU = "gfx1030"

# s_nop 0: a 4-byte instruction that is never part of a probe's answer.
FILLER = 0xBF800000
FILLER_TEXT = "s_nop 0"
FILLERS_PER_PROBE = 3
# s_movk_i32 s97, simm16: SOPK opcode 0, the simm16 field carries the index.
# No probe writes s97, so a probe never prints a marker.
MARKER_SDST = 97
MARKER_BASE = 0xB0000000 | (MARKER_SDST << 16)
MARKER_INDEX_LIMIT = 1 << 16
MARKER_TEXT = re.compile(rf"^s_movk_i32 s{MARKER_SDST}, (0x[0-9a-f]+|\d+)$")
WARNING = re.compile(r"^<stdin>:(\d+):\d+: warning:")
PROBES_PER_PROCESS = 4000


def wave_attr(wave64):
    return "+wavefrontsize64" if wave64 else "+wavefrontsize32"


def _bytes_of(words):
    out = []
    for word in words:
        out.extend((word >> shift) & 0xFF for shift in (0, 8, 16, 24))
    return out


def _hex_line(words):
    return ",".join(f"0x{b:02x}" for b in _bytes_of(words))


# What llvm-mc prints when it crashes, before it dies.
CRASH_BANNER = "PLEASE submit a bug report"


class Crashed(Exception):
    """llvm-mc crashed on a batch."""


def _run_chunk(probes, wave64):
    """Results for one llvm-mc run; raises Crashed when llvm-mc crashed."""
    lines = []
    for index, words in enumerate(probes):
        lines.append(_hex_line(words))
        lines.append(_hex_line([FILLER] * FILLERS_PER_PROBE + [MARKER_BASE | index]))
    proc = subprocess.run(
        [LLVM_MC, f"-triple={TRIPLE}", f"-mcpu={CPU}", f"-mattr={wave_attr(wave64)}", "--disassemble"],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
    )
    if proc.returncode < 0 or CRASH_BANNER in proc.stderr:
        raise Crashed()
    if proc.returncode != 0:
        raise SystemExit(f"llvm-mc --disassemble exited with {proc.returncode}:\n{proc.stderr[:2000]}")
    warned = set()
    for line in proc.stderr.splitlines():
        match = WARNING.match(line)
        if match:
            warned.add(int(match.group(1)))
    blocks = [[] for _ in probes]
    current = 0
    for line in proc.stdout.splitlines():
        text = line.strip()
        if not text or text.startswith("."):
            continue
        marker = MARKER_TEXT.match(text)
        if marker:
            current = int(marker.group(1), 0) + 1
            continue
        if current < len(probes):
            blocks[current].append(text)
    results = []
    for index, (words, block) in enumerate(zip(probes, blocks)):
        probe_line = 2 * index + 1
        if probe_line in warned or not block or any(t != FILLER_TEXT for t in block[1:]):
            results.append(None)
            continue
        fillers_left = len(block) - 1
        if fillers_left > FILLERS_PER_PROBE:
            results.append(None)
            continue
        results.append((block[0], len(words) + FILLERS_PER_PROBE - fillers_left))
    return results


def _run_or_bisect(probes, wave64):
    """_run_chunk, halving the batch around a crash until the crashing probe
    is alone; that probe reads as refused."""
    try:
        return _run_chunk(probes, wave64)
    except Crashed:
        if len(probes) == 1:
            words = " ".join(f"{w:08x}" for w in probes[0])
            sys.stderr.write(f"note: llvm-mc crashed on [{words}]; counted as refused\n")
            return [None]
        half = len(probes) // 2
        return _run_or_bisect(probes[:half], wave64) + _run_or_bisect(probes[half:], wave64)


def disassemble(probes, wave64=False):
    """Disassembles each probe (a list of 32-bit words).

    Returns, per probe, None when llvm-mc rejects it (or crashes on it), or
    (text, dwords) where dwords counts the words the instruction used (a
    literal adds one).
    """
    if PROBES_PER_PROCESS > MARKER_INDEX_LIMIT:
        raise SystemExit(f"PROBES_PER_PROCESS {PROBES_PER_PROCESS} exceeds the marker's {MARKER_INDEX_LIMIT} indices")
    chunks = [probes[i : i + PROBES_PER_PROCESS] for i in range(0, len(probes), PROBES_PER_PROCESS)]
    with concurrent.futures.ThreadPoolExecutor() as pool:
        parts = list(pool.map(lambda c: _run_or_bisect(c, wave64), chunks))
    return [r for part in parts for r in part]
