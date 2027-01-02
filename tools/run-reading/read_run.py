"""Answers every "To read from the next run" of docs/shader-draw-form.md from
one run's log, as numbers.

    python -I tools/run-reading/read_run.py <log> [--before <older log>]

The log is the host's captured stderr, as UTF-8; `anaconda-host.log` has only
the host's stamped lines and is refused. Reads the log once, a line at a time,
and prints one line for each row of ROWS, in step order; with --before the
older log's answer stands beside it.
It prints our own words, numbers, opcodes and host reasons: never a line of
the log, a path or a quoted name. A new step's question is a new row with a
sample of the host's line in test_read_run.py, which fails for a step that
has no row and for a row that has no sample.
"""

import argparse
import re
import sys
from collections import Counter

# What a hole of a template takes. A template is a log line's text as the
# host's source writes it, with these for its placeholders; `{=text}` is a
# fixed text where the source has a placeholder, `{_}` is anything, and `{|}`
# is nothing, where the host puts a line together from two texts.
HOLES = {
    "{_}": r".*?",
    "{|}": "",
    "{n}": r"(\d+(?:\.\d+)?)",
    "{some}": r"([1-9]\d*)",
    # Of milliseconds: ten seconds or more.
    "{long}": r"(\d{5,})",
    "{time}": r"(\d+ totalling \d+ ms, longest \d+ ms)",
    "{size}": r"([\d.]+ [KM]iB)",
    "{hex}": r"((?:0x)?[0-9a-f]+)",
    "{word}": r"(\w+)",
    "{list}": r"([^;]*)",
    "{why}": r"(.*?)",
    "{shape}": r"(1D|3D|array slices|cube)",
    # Up to the end of the vertex's part of a `draw entries:` line, or of the line.
    "{half}": r"(.*?)(?=(?:, waves of \d+ lanes)?\), pixel |$)",
    "{entry}": r"(.*?)(?=(?:, waves of \d+ lanes)?\)(?:[,;] |$))",
}
HOLE = re.compile(r"\{[\w|]+\}")
FIXED = re.compile(r"\{=([^}]*)\}")

SURVEY_SWITCH = "ANACONDA_SHADER_SURVEY"
NO_SURVEY = f"not in this log: needs {SURVEY_SWITCH}=1"
SURVEY_OK = "ok in "
# How the host ends a list it cut (`listed` in crates/shader/src/survey.rs).
SURVEY_CUT = re.compile(r"and \d+ more")
NO_END = "not in this log: the run has no end lines"
NO_LINE = "no such line"

# The widest entry of an answer that lists some, and the most it names: the
# list is what most steps ask for, so few are left out.
WIDEST_LABEL = 100
MOST_RANKED = 20
MOST_OTHERS = 2

# The first of these is where the scene starts: no menu of the runs read
# dispatched a mesh.
# shortcut: stands for app state 11, until the host logs the app's state.
SCENE = (
    "a mesh dispatch is refused while it compiles",
    "replay: {=direct mesh dispatches} refused so far",
    "first made draw: {_}mesh groups {n} in {n} passes",
    "indirect mesh argument at ",
)
# The host's own lines say their time, the memory lines the frame, and the
# replay line comes only when the run ends.
STAMP = re.compile(r"\[\S+ +(\d+\.\d+)\] ")
FRAME = "[measure] memory: {_}frame {n}"
END = "[measure] replay: "

# A name of an entry's `stops at:` list, `opcode`, `opcode (reason)` or
# `(reason)`, before its count. No reason holds a `]`, which ends the
# instruction that may stand behind a count.
ENTRY_STOP = re.compile(r" (?:(\w+)(?: \(([^\]]*?)\))?|\(([^\]]*?)\)) x\d+")
# Quoted names, a quote with no end taking the rest. A `'` in a word is none.
QUOTED = re.compile(r'''"[^"]*(?:"|$)|`[^`]*(?:`|$)|(?<!\w)'.*?(?:'(?!\w)|$)''')

# What a mnemonic ends with for its encoding.
ENCODED = ("", "_e32", "_e64", "_sdwa", "_dpp")

# Texts the ways of reading look for in a captured one.
NO_STOP = "no stop reached"
MADE = "first made dispatch"
STOPPED = " stopped at "
UNESTABLISHED = "hardware result not established: "
SURVEY_STOPS = ("first stops: ", "stops: ", "exp: ")
TWO_WORDED = "stopped, writes unknown"


def clean(text, numbers=True):
    """`text` without quoted names and addresses and up to its first path, a
    path's end being unknown; and with `numbers` false without any number, so
    that lines that differ by those count as one."""
    text = QUOTED.sub("(name)", text)
    text = re.sub(r"\S*[\\/].*", "(path)", text)
    if not numbers:
        text = re.sub(r"0x[0-9a-f]+|\b\d+(\.\d+)?\b", "#", text)
    return re.sub(r"0x[0-9a-f]{6,}", "#", text)


def cut(text, widest):
    """`text`, at most `widest` letters of it."""
    return text if len(text) <= widest else text[: widest - 2] + ".."


def ranked(labels):
    """How many `labels`, and the most frequent with their counts."""
    counts = Counter(labels)
    said = [f"{n} x {cut(label, WIDEST_LABEL)}" for label, n in counts.most_common(MOST_RANKED)]
    if len(counts) > MOST_RANKED:
        said.append(f"{len(counts) - MOST_RANKED} more kinds")
    return f"{sum(counts.values())}: {'; '.join(said)}" if said else "0"


# The ways of reading. Each takes a row's hits, `(in the scene, seconds,
# frame, captured texts)` in log order, the row's names, and the log's facts.


def last(hits, names, facts):
    """The last line's captured texts, each after its name."""
    if not hits:
        return NO_LINE
    texts = hits[-1][3]
    return ", ".join(f"{name} {text}".strip() for name, text in zip(names, texts))


def lines(hits, names, facts):
    """How many lines, and how many of them in the scene."""
    return f"{len(hits)} ({sum(hit[0] for hit in hits)} in the scene)"


def gone(hits, names, facts):
    """Lines that must be gone."""
    return f"{len(hits)} LEFT" if hits else "0 ok"


def hatch(hits, names, facts):
    """An escape hatch's count, which only the run's end logs, and only
    when it is not 0."""
    if not facts["ended"]:
        return NO_END
    return hits[-1][3][0] if hits else "0"


def hatch_gone(hits, names, facts):
    """An escape hatch whose count must be 0."""
    count = hatch(hits, names, facts)
    return {NO_END: NO_END, "0": "0 ok"}.get(count, f"{count} LEFT")


def sums(hits, names, facts):
    """How many lines, with the sum and the most of each captured number, or
    the most alone of one named so."""
    if not hits:
        return NO_LINE
    columns = zip(*[[float(text) for text in hit[3]] for hit in hits])
    said = [
        f"{name} {max(c):.0f}" if name.startswith("most ")
        else f"{name} {sum(c):.0f}, most {max(c):.0f}"
        for name, c in zip(names, columns)
    ]
    return f"{len(hits)} lines: " + "; ".join(said)


def by(hits, names, facts):
    """The captured texts by how often they came, numbers aside."""
    return ranked(clean(" ".join(hit[3]), numbers=False) for hit in hits)


def forms(hits, names, facts):
    """The captured texts by how often they came."""
    return ranked(clean(" ".join(hit[3])) for hit in hits)


def ids(hits, names, facts):
    """The different first numbers captured."""
    numbers = sorted({int(hit[3][0]) for hit in hits})
    first = [str(number) for number in numbers[:MOST_RANKED]]
    if len(numbers) > MOST_RANKED:
        first.append("...")
    return f"{len(numbers)}: {' '.join(first)}" if numbers else "0"


def when(hits, names, facts):
    """When the first line came."""
    if not hits:
        return NO_LINE
    return f"{hits[0][1]:.0f} s, about frame {hits[0][2]}"


def counted(hits, names, facts):
    """How often each name stands in the captured texts."""
    if not hits:
        return NO_LINE
    texts = " ".join(text for hit in hits for text in hit[3])
    return f"{len(hits)} lines: " + ", ".join(f"{name} {texts.count(name)}" for name in names)


def counts_of(text):
    """The counts of a totals line's list, `Reason n, Reason n`."""
    found = re.findall(rf"({TWO_WORDED}|[^,]+?) (\d+)(?:, |$)", text)
    return {name: int(count) for name, count in found}


def tally(hits, names, facts):
    """The named counts of the last totals line, with their rise in the scene
    where some came before it, then the largest others."""
    if not hits:
        return NO_LINE
    menus = [hit for hit in hits if not hit[0]]
    start = counts_of(menus[-1][3][0]) if menus else {}
    end = counts_of(hits[-1][3][0])
    said, absent = [], []
    for name in names:
        if name not in end:
            absent.append(name)
        elif name in start:
            said.append(f"{name} {end[name]} ({end[name] - start[name]} in the scene)")
        else:
            said.append(f"{name} {end[name]}")
    parts = [", ".join(said)] if said else []
    if absent:
        parts.append("no " + ", ".join(absent))
    others = [(count, name) for name, count in end.items() if name not in names]
    most = [f"{name} {count}" for count, name in sorted(others, reverse=True)[:MOST_OTHERS]]
    if len(others) > MOST_OTHERS:
        most.append(f"{len(others) - MOST_OTHERS} more kinds")
    if most:
        parts.append("most others " + ", ".join(most))
    return "; ".join(parts) or "0"


def named(labels, names):
    """Those of `labels` that hold one of `names`, by how often they came:
    without the name where there is but one, which the row has said."""
    found = [label for label in labels if any(name in label for name in names)]
    if len(names) == 1:
        found = [label.replace(f": {names[0]}", "") for label in found]
    return ranked(clean(label) for label in found)


def left(said):
    """What `named` said of stops that must be gone."""
    return "0 ok" if said == "0" else said.replace(":", " LEFT:", 1)


def stop_label(hit):
    """A stop line's stage, opcode and reason, without its operands; of a
    stop that is at no instruction, all it says."""
    stage, what, _lanes = hit[3]
    instruction, _, why = what.partition(": ")
    why = why.replace(UNESTABLISHED, "")
    return f"{stage} {instruction.split(' ')[0]}: {why}" if why else f"{stage} {what}"


def stops(hits, names, facts):
    """The stops a wave reached (one line for each program and place) whose
    stage, opcode or reason holds one of the names."""
    return named(map(stop_label, hits), names)


def no_stops(hits, names, facts):
    """Stops that must be gone."""
    return left(stops(hits, names, facts))


def entries(hits, names, facts):
    """The stops in the entries' own lists whose opcode or reason holds one
    of the names, each once an entry, reached or not."""
    labels = []
    for _, _, _, (stage, listed) in hits:
        if not any(name in listed for name in names):
            continue
        stage = stage.replace("entry", "compute")
        for opcode, why, no_opcode in ENTRY_STOP.findall(listed):
            why = why.replace(UNESTABLISHED, "")
            labels.append(f"{stage} {opcode}: {why}" if why else f"{stage} {opcode or no_opcode}")
    return named(labels, names)


def no_entries(hits, names, facts):
    """Stops of entries that must be gone."""
    return left(entries(hits, names, facts))


def pieces(hits, names, facts):
    """What a failed list ran, by mark: those not shown to have run first."""
    marked = {}
    for _, _, _, (mark, what) in hits:
        marked.setdefault(mark, []).append(clean(what))
    return "; ".join(f"{mark}: {', '.join(marked[mark])}" for mark in sorted(marked)) or "0"


def programs(hits, names, facts):
    """Where each named compute program stopped, and whether it ran a
    dispatch with no stop: it may after one, by which it learns a region."""
    stopped, whole, made = {}, set(), set()
    for _, _, _, (number, said) in hits:
        if NO_STOP in said:
            whole.add(number)
        elif MADE in said:
            made.add(number)
        elif STOPPED in said:
            at = said.partition(STOPPED)[2]
            opcode = re.sub(r"^dword \d+: ", "", at).split(" ")[0]
            stopped.setdefault(number, {})[opcode] = True
    state = {}
    for number in names:
        if number in stopped:
            what = "stops at " + " ".join(stopped[number])
            what += ", no stop in a dispatch" if number in whole else ""
        elif number in whole:
            what = "no stop"
        else:
            what = "made, no stop said" if number in made else "not made"
        state.setdefault(what, []).append(number)
    return "; ".join(f"{' '.join(numbers)} {what}" for what, numbers in state.items())


def surveyed(hits):
    """Each surveyed shader's instructions that stop every wave, and its
    exports, whose targets only their own part names."""
    for hit in hits:
        parts = hit[3][0].split(" | ")
        parts = [part for part in parts if part.startswith(SURVEY_STOPS)]
        yield [entry for part in parts for entry in part.partition(": ")[2].split("; ")]


def survey(hits, names, facts):
    """The names that may not be left among what the survey says stops a
    wave, each with the shaders that hold it; `*` ends a name's start."""
    if not hits:
        return NO_SURVEY
    each = "|".join(re.escape(name).replace(r"\*", r"\w*") for name in names)
    asked = re.compile(rf"(?<!\w)(?:{each})(?:{'|'.join(ENCODED)})(?!\w)")
    found, shortened = Counter(), 0
    for listed in surveyed(hits):
        found.update(sorted({name for entry in listed for name in asked.findall(entry)}))
        shortened += any(SURVEY_CUT.fullmatch(entry) for entry in listed)
    said = [f"{name} {n}" for name, n in found.most_common()]
    said = "LEFT in shaders: " + ", ".join(said) if said else f"{SURVEY_OK}{len(hits)} shaders"
    return f"{said}; the host cut the lists of {shortened}" if shortened else said


def survey_next(hits, names, facts):
    """What stops the surveyed shaders first, by shaders."""
    if not hits:
        return NO_SURVEY
    labels = []
    for listed in surveyed(hits):
        first = [entry.split(": ") for entry in listed if entry.startswith("dword ")]
        labels += {f"{entry[1].split(' ')[0]}: {entry[-1]}" for entry in first}
    return ranked(clean(label) for label in labels)


def by_eye(hits, names, facts):
    """Not in the log: the row's question says all there is."""
    return ""


# Templates that several rows read.
REASONS = "replay: {=%s} refused so far {_}: {list}; State by kind"
SLOTS = "replay: {=%s} refused so far {_}; Marked by list slot: {list}"
STALERS = "replay: {=%s} refused so far {_}; %s by first staler: {list}"
STOP = "{word} stopped at {_}dword {_}: {why} ({n} lanes, first draw)"
# An entry line alone: a surveyed shader's report says `stops at:` too.
ENTRY = "{word} made ({|}stops at:{half}"
PROGRAM = "compute program {n}: {why}"
SURVEY = "survey: {_}, {why}"

HALF_OPS = "add sub mul fma fmac min max trunc rcp sqrt exp sin cos".split()
SHAPES = tuple(f"dim:SQ_RSRC_IMG_{shape}" for shape in ("1D", "3D", "2D_ARRAY"))

# Every question, in the order of its first step: the steps that ask it, what
# is asked, how it is read, the line's template, and the names the way of
# reading looks for.
ROWS = [
    ("70 76", "entries queued at the end (run 330: draw 799, compute 322)", last,
     "compile queue {n} deep (compute {n} DXC {n} FXC, draw {n} DXC {n} FXC",
     ("all", "compute DXC", "FXC", "draw DXC", "FXC")),
    ("70 76", "longest compile wait, ms (run 330: 180 s)", last,
     "longest compile wait {n} ms", ("",)),
    ("70 81 88 104 105 123 124 125", "draws refused", tally, REASONS % "draws",
     ("PipelineCompiling", "ViewHeapUnbound", "Targets", "Barrier", "Marked", "DrawIndirect",
      "MeshIndirectStale")),
    ("70 81 82 88 105 118 127 133", "dispatches refused", tally, REASONS % "dispatches",
     ("PipelineCompiling", "ComputeStoreReadOnly", "Memory", "ComputeGroupShared",
      "ComputeUndescribed", "ComputeGroups", "ComputeIndirectStale")),
    ("70 88 105", "mesh dispatches refused", tally, REASONS % "direct mesh dispatches",
     ("PipelineCompiling",)),
    ("70", "descriptions of plain draws first made", lines,
     "first made draw: {_}, vertices {n}, instances ", ()),
    ("70 93 105", "driver creates on the calling thread", last,
     "calling-thread creates {n} ({n} slow, longest {n} ms)", ("", "slow", "longest ms")),
    ("74", "write surveys on the title's calls", last, "{=compute write surveys} {time}", ("",)),
    ("74 75", "draw entries on the title's calls", last, "{=draw entries} {time}", ("",)),
    ("74 82", "launch lines that name group and thread numbers", lines,
     ", group numbers {_}, thread numbers ", ()),
    ("75", "graphics creates on the title's calls", last, "{=graphics creates} {time}", ("",)),
    ("75", "draw texts dropped, and lowered again", last,
     "{=draw texts dropped} {n}{|}, {=lowered again} {n}", ("", "again")),
    ("75 76", "Rust heap", last, "resident, Rust heap {size}", ("",)),
    ("75 91 122 124 133", "no log line: when the app's states come, which pixels take the quad "
     "form, a T#'s heap index, what each +0x18c's programs do, a program's time on the card",
     by_eye, "", ()),
    ("76", "compute creates on the title's calls", last, "{=compute creates} {time}", ("",)),
    ("76", "lowering on the compile workers", last, "lowering {time}, FXC ", ("",)),
    ("76", "compute programs whose pipeline was asked for", ids,
     "compute program {n}: making the host pipeline from ", ()),
    ("77 86", "mesh waves' compute states made", sums,
     "mesh waves: compute state made in {n} ms from {n} bytes", ("ms", "bytes")),
    ("77 137", "DXC on the compile workers", last, "DXC {time}, driver ", ("",)),
    ("78", "Rust heap at frame 40 (runs 335, 336, 338: 1120 to 1188 MiB)", last,
     "[measure] memory: {|}frame {=40}{|}, host {_} resident, Rust heap {size}", ("",)),
    ("80", "dispatches first made with a region for a root table", ids,
     "compute program {n}{|}: first made dispatch: {_}for root table ", ()),
    ("80", "`root table` refusals", by, ": memory: {|}root table {why}", ()),
    ("80", "where compute programs stop", stops, STOP, ("compute ",)),
    ("80 118", "compute programs widened to eight regions", last,
     "widened {n} (made {n}, longest wait {n} ms, queued {n})",
     ("", "made", "longest wait ms", "queued")),
    ("80 82 86 93 104 111 123 127 134", "list splits (run 334: 4)", last, "list splits {n}, ",
     ("",)),
    ("80 81 123", "first stalers of dispatches refused stale", tally,
     STALERS % ("dispatches", "ComputeIndirectStale"), ("stopped", TWO_WORDED)),
    ("81 123", "first stalers of mesh draws refused stale", tally,
     STALERS % ("draws", "MeshIndirectStale"), ("stopped", TWO_WORDED)),
    ("81 126 128", "draws: slots that marked", tally, SLOTS % "draws",
     ("61", "28", "29", "30", "85", "86")),
    ("81 126 128", "dispatches: slots that marked", tally, SLOTS % "dispatches",
     ("61", "28", "29", "30", "85", "86")),
    ("81 126 128", "mesh dispatches: slots that marked", tally, SLOTS % "direct mesh dispatches",
     ("61", "28", "29", "30", "85", "86")),
    ("81", "not served calls of list method 61", lines,
     "{=command list} {_} method {=61} (vtable +", ()),
    ("81", "indirect reads past unknown work (run 334: 1127176)", hatch,
     "{=IndirectSeenPastUnknown} {n}", ()),
    ("81 130", "entries whose pixel reads an attribute not linked", lines,
     "attribute {n} is not linked", ()),
    ("82", "first made dispatches, and their passes", sums,
     "first made dispatch: groups {_} in {n} passes", ("passes",)),
    ("82 123", "the launch ring has no room", gone,
     "the launch ring has no room for its blocks", ()),
    ("83 125", "barrier records refused (run 334: 99678, 526620, 530905, 153568)", tally,
     REASONS % "barrier records", ("Range", "Barrier", "Resource", "Layout")),
    ("83", "textures made for unordered access too", lines,
     "texture made for {_}{|}, for unordered access too", ()),
    ("83", "textures refused unordered access", by, ", not for unordered access: {why}", ()),
    ("83 87 89 93 102 107 108 122 139", "images not given", by,
     "{=ImageUse} {_} not given: {why}", ()),
    ("83 87 102 110", "placeholder textures bound", hatch, "{=PlaceholderTexture} {n}", ()),
    ("85", "stops at the half-float interpolation or the 64-bit select", no_stops, STOP,
     ("v_interp_p1ll_f16", "s_cselect_b64")),
    ("85", "entries that hold either", no_entries, ENTRY, ("v_interp_p1ll_f16", "s_cselect_b64")),
    ("86 93", "descriptions' `waves given` lines", lines,
     "description {n}{|}: {|}waves given {_}; the first ", ()),
    ("86 93 104", "of those, buffers past the eight regions", lines,
     "description {n}{|}: {|}waves given {_}the entry's regions full", ()),
    ("86 93 141", "descriptions' `memory:` refusals", by, "description {_}: memory: {why}", ()),
    ("86 93 103 104 123 134", "stops at memory not given", stops, STOP,
     ("a load from memory the wave was not given, or not dword-aligned",)),
    ("86 93", "table slots in no commit, passed over", hatch, "{=SlotInNoCommitPassedOver} {n}",
     ()),
    ("86", "title heaps opened", last, "{=title heaps opened} {n} kept in {size}", ("", "in")),
    ("86", "first mesh draw made", when, "first made draw: {_}mesh groups {n} in {n} passes", ()),
    ("86", "GPU waits of executes that made mesh draws", sums,
     "a GPU wait of {n} ms: its execute {_}made {_} dispatches and {some} mesh draws",
     ("ms", "mesh draws")),
    ("87", "compute programs that stop at an image", stops, STOP, ("compute image_",)),
    ("88", "stops at EXEC's upper half in marked programs", stops, STOP,
     ("EXEC's upper half in a wave of 32 lanes",)),
    ("88", "s_and_saveexec_b32", survey, SURVEY, ("s_and_saveexec_b32",)),
    ("88", "lines of entries with waves of 32 lanes", lines, ", waves of 32 lanes", ()),
    ("88 93", "GPU waits", last, "GPU waits {time}", ("",)),
    ("89 90 93 108 139", "textures loaded so far", last,
     "textures loaded so far: {n} of {n} levels, {n} MiB in {n} ms; {n} waits for the staging "
     "ring; {n} replaced after a newer view, {n} let go for room; {n} MiB held",
     ("textures", "levels", "MiB", "ms", "ring waits", "replaced", "let go", "MiB held")),
    ("89 139", "textures loaded on an assumption", hatch, "{=TextureLoadAssumed} {n}", ()),
    ("89 90 131", "by eye: scrambled blocks in a texture, shimmer, blur on slanted ground, and a "
     "seam between the faces of a cube", by_eye, "", ()),
    ("90 98", "sample footprints assumed", hatch, "{=SampleFootprintAssumed} {n}", ()),
    ("90 91", "stops that quads should leave none of", stops, STOP,
     ("ds_swizzle_b32", "an image sample's level of detail from the quad's other lanes",
      "a lane mask written by lanes while a lane the wave does not hold is active")),
    ("91", "stops at (quad-not-read)", gone, "stopped at {_}{=(quad-not-read)}", ()),
    ("92", "v_sin_f32, v_cos_f32", survey, SURVEY, ("v_sin_f32", "v_cos_f32")),
    ("92 95 101 106 110 112 113 114 115 116 117 120 121", "what stops a shader first now",
     survey_next, SURVEY, ()),
    ("93", "pixel stops", stops, STOP, ("pixel ",)),
    ("93 104", "time to find the regions of draws", last, "draw regions {time}", ("",)),
    ("93 137", "ps_6_0 compiles", sums, "{=ps_6_0} compiled by DXC in {n} ms", ("ms",)),
    ("93 105 137", "graphics pipelines: compile and driver", sums,
     "host pipeline {_}: compiled in {n} ms ({_} chars), made in {n} ms",
     ("compile ms", "driver ms")),
    ("93 108 111", "a lost device", gone, "GPU device removed at ", ()),
    ("93 108 111", "what the list that failed held", last,
     "replay: the list that failed made {why}", ("",)),
    ("93 108 111", "pieces of the list that failed", pieces,
     "replay: {=the list that failed}: {|}piece {_} of {_}, {why}: {why}", ()),
    ("93 130", "descriptions with no host pipeline", by,
     "description {_}: no host pipeline: {why}", ()),
    ("94", "entries that hold an undecoded word", entries, ENTRY, ("undecoded word",)),
    ("94 97 132", "entries that hold a modifier not applied", entries, ENTRY,
     ("modifier not applied",)),
    ("95", "the 21 small opcodes", survey, SURVEY,
     ("s_cmpk_*", "v_bfi_b32", "v_med3_u32", "v_med3_i32", "v_pack_b32_f16", "v_fmaak_f32",
      "v_fmamk_f32", "v_fma_legacy_f32", "v_fma_mixlo_f16", "v_fma_mixhi_f16")),
    ("96 141", "vertex fetches refused", by, "; fetch refused: {word}", ()),
    ("96", "by eye: `vertex 0` lines of the new inputs read as positions", by_eye, "", ()),
    ("97", "stage records' dword +0x44 (must be 000000c0)", forms,
     "evidence: record {_} +{=0x44}={hex}", ()),
    ("98", "image_sample_l, image_sample_b", survey, SURVEY, ("image_sample_l", "image_sample_b")),
    ("99", "pixels with more inputs than a stage has", gone, "{n} pixel inputs, a stage has ", ()),
    ("100", "gs_6_0 compiles", sums, "{=gs_6_0} compiled by DXC in {n} ms", ("ms",)),
    ("100", "gs_5_0 compiles", sums, "{=gs_5_0} compiled in {n} ms", ("ms",)),
    ("101", "the twenty opcodes of step 101 and integer compares' SDWA", survey, SURVEY,
     ("v_cmp_class_f32", "v_cmpx_class_f32", "v_alignbit_b32", "v_cube*", "v_lshrrev_b16",
      "v_lshlrev_b16", "v_ashrrev_i16", "v_cvt_pk_u8_f32", "v_lshlrev_b64", "v_lshrrev_b64",
      "v_ashrrev_i64", "v_mul_i32_i24", "v_mul_hi_i32", "v_mul_hi_i32_i24", "v_bfm_b32",
      "s_bfm_b32", "s_abs_i32", "v_cmp_*_u32_sdwa", "v_cmp_*_i32_sdwa", "v_cmpx_*_u32_sdwa",
      "v_cmpx_*_i32_sdwa")),
    ("102", "1D, 3D and 2D array images", survey, SURVEY, SHAPES),
    ("102", "views made that are not plain 2D", by,
     "image at {_}, levels {_} to {_}{|}, {shape}", ()),
    ("103 142", "opcodes reached that nothing runs", by,
     "{word} stopped at {_}dword {_}: {word}{_}: {|}opcode not run by the reference interpreter",
     ()),
    ("103 118 119", "stops at a typed buffer access", stops, STOP,
     ("a typed store of a value its format does not hold exactly", "a typed buffer format",
      "a 16-, 11- or 10-bit float NaN widened by a typed load")),
    ("103 123 134", "what a wave was not given", by, "a wave was not given {_}: {why}", ()),
    # A free-list link is the next slot's number, then zeros.
    ("104", "view heap records by root constant (`no tag`: behind seven 0x0 a free-list link, else "
     "a texture's descriptor or other bytes)", counted,
     "first made: view heap {_} records by root constant: [{why}], {n} more not read (evidence)",
     ("host record", "tag, not exact", "null view", "no tag", "0x0 " * 6 + "0x0] no tag")),
    ("104", "view heaps refused", by, ": memory: {|}the view heap {why}", ()),
    ("104", "descriptions' waves given the view heap", lines,
     "description {n}{|}: {|}waves given {_}from the view heap", ()),
    ("104", "vertex stops", stops, STOP, ("vertex ",)),
    ("105", "title exceptions no handler took (the watchdog's)", gone,
     "title exception {_} that no title handler took", ()),
    ("105", "graphics states made on a worker, ms", sums,
     ", made in {n} ms{|} on a compile worker", ("ms",)),
    ("105", "their bytes and the wait to ask for them", sums,
     "making its graphics state from {n} bytes, {n} ms after it was asked for",
     ("bytes", "ms")),
    ("105 137", "driver time of graphics states", last, "draw driver {time}", ("",)),
    ("105", "host memory resident", last, ", host {size} resident", ("",)),
    ("106", "exports to null", survey, SURVEY, ("target 9", "exp null")),
    ("107", "image_sample_c_lz", survey, SURVEY, ("image_sample_c_lz",)),
    ("107", "where it stops", stops, STOP, ("image_sample_c_lz",)),
    ("108", "stops at a T# the host cannot find", by,
     "{word} stopped at {_}an image access whose T# {|}{why}{|} (", ()),
    ("108", "entries that hold such an access", entries, ENTRY, ("an image access whose T#",)),
    ("108", "view creations by method 61 not served (run 334: 54)", lines,
     "view creation by method {=61} not served", ()),
    ("108", "time to find and read T#s", last, "T#s {time}", ("",)),
    ("110", "a16, image_load_mip, image_get_resinfo", survey, SURVEY,
     ("a16", "image_load_mip", "image_get_resinfo")),
    ("111", "GPU waits inside an execute", last, "{=inside an execute} {time}", ("",)),
    ("111", "the longest GPU submission, ms", last,
     "GPU submission to fence value {_} {|}took {n} ms{|}, the longest yet", ("",)),
    ("111", "GPU submissions unfinished", sums,
     "GPU submission to fence value {_} {|}unfinished after {n} ms", ("ms",)),
    ("111", "pieces of lists that were waited for long", lines, "before that wait", ()),
    ("112", "s_getpc_b64", survey, SURVEY, ("s_getpc_b64",)),
    ("112", "waves that read a program's own address", lines,
     "a wave was not given {=0xc0de}", ()),
    ("113", "half-float arithmetic and compares", survey, SURVEY,
     tuple(f"v_{op}_f16*" for op in HALF_OPS) + ("v_pk_*_f16", "v_cmp_*_f16", "v_cmpx_*_f16")),
    ("113", "stops at a NaN in or out of a half-float opcode", stops, STOP,
     tuple(f"_f16{end}: a NaN in or out of float arithmetic" for end in ENCODED)),
    ("114", "image_atomic_*", survey, SURVEY, ("image_atomic_*",)),
    ("114 116 117 121", "stops that must be gone", no_stops, STOP,
     ("the value an out-of-range atomic returns", "an index in M0 past the program's VGPRs",
      "a read of an LDS dword no wave wrote",
      "a double rounded to a single float while doubles round toward zero")),
    ("115", "64-bit and 16-bit integer compares", survey, SURVEY,
     ("v_cmp_*_u64", "v_cmp_*_i64", "v_cmpx_*_u64", "v_cmpx_*_i64", "v_cmp_*_u16",
      "v_cmp_*_i16")),
    ("116", "v_movrel*", survey, SURVEY, ("v_movrel*",)),
    ("117", "float DPP, 16-bit LDS, v_alignbyte_b32, v_add_nc_u16", survey, SURVEY,
     ("v_add_f32_dpp", "v_min_f32_dpp", "v_max_f32_dpp", "v_add_f16_dpp", "ds_read_u16*",
      "ds_write_b16*", "v_alignbyte_b32", "v_add_nc_u16")),
    ("118", "views by method 18 not served", forms,
     "view creation by method {=18} not served: {_}refused: {why}", ()),
    ("118", "buffers past the most regions, by that number", forms,
     ": memory: {|}the buffer {_} {|}is not whole in the {n} regions", ()),
    ("119 137", "compute pipelines made", sums,
     "compute program {_}: host pipeline made in {n} ms from {n} bytes", ("ms", "bytes")),
    ("120", "image_gather4_lz_o, d16", survey, SURVEY, ("image_gather4_lz_o", "d16")),
    ("121", "doubles, v_swap_b32, packed shifts", survey, SURVEY,
     ("v_add_f64", "v_cvt_f32_f64", "v_swap_b32", "v_pk_lshlrev_b16", "v_pk_lshrrev_b16")),
    ("122", "null views made (ten)", forms, "-> {|}null view of a {|}{why}{|} made", ()),
    ("122", "method 18 refused for no resource (none)", gone,
     "view creation by method {=18} not served: {_}no resource", ()),
    ("122 135", "compute programs", programs, PROGRAM, ("2185", "1040", "1042", "1043")),
    ("122 131", "stops at a T# of another shape or format", stops, STOP,
     ("an image descriptor other than an image of the instruction's shape",)),
    ("123", "learned regions", last,
     "learned regions so far: given {n}, learned {n}, replaced {n}, not learnable {n}; {_}"
     "tables {n} of {n} views, made in {n} us, longest {n} us, beside walks of {n} us",
     ("given", "learned", "replaced", "not learnable", "tables", "views", "us", "longest",
      "walks us")),
    ("123", "the cull's programs", programs, PROGRAM,
     ("653", "654", "655", "656", "657", "658", "659")),
    ("123", "indirect mesh reads after GPU work, counts not 0", lines,
     "indirect mesh read at {_}{|} after GPU work{|}: counts [{some}", ()),
    ("123", "compute programs a wave of which was not given memory", ids,
     "compute program {n}: {_}a wave was not given ", ()),
    ("123", "misses inside a learned commit", gone,
     "a wave was not given {_}: {|}inside learned commit ", ()),
    ("123", "pool twins, and their bytes", last, "pool twins {n} of {hex} bytes",
     ("", "bytes")),
    ("123 132", "programs with v_permlane16_b32, v_permlanex16_b32", programs, PROGRAM,
     ("469", "532", "563", "1275", "1305", "2112", "2396")),
    ("124", "pixel stores with an assumed depth order", hatch, "{=PixelStoreDepthAssumed} {n}",
     ()),
    ("124", "pixel records' dword +0x18c", forms,
     "{=Pixel} shader of {_}: {|}evidence: record {_} +{=0x18c}={hex}", ()),
    ("124", "stops at a memory write while a helper lane is active", stops, STOP,
     ("a memory write by lanes while a lane the wave does not hold is active",)),
    ("125", "barriers taken from the host's state", hatch, "{=BarrierFromHostState} {n}", ()),
    ("125", "depth textures made, by slices", forms,
     "texture made for {_}target resource {_}, {n} slices, {_} for {=Depth} views", ()),
    ("125", "textures in no state to be read: state, mip, slice, needed", forms,
     "its texture is in state {why} at mip level {n} of slice {n}, and the shader needs {hex}", ()),
    ("126 136", "query results", sums,
     "{n} counted, {n} of them 0, the most samples {n}, {n} not known for a shader stop",
     ("counted", "zero", "most samples", "not known")),
    ("126", "query results not known", hatch, "{=QueryResultUnknown} {n}", ()),
    ("127", "buffers that run on past their regions", by,
     "runs on past the regions given for it at {_}: {why}", ()),
    ("127", "pool chunks kept GPU-written (run 334: 65)", last,
     "no section {_}, GPU-written {n}", ("",)),
    ("127", "waves stopped", hatch, "{=ShaderStopped} {n}", ()),
    ("128", "texture copies refused", tally, REASONS % "texture copies",
     ("Marked", "CopyForm", "CopySource", "CopySourceAtAddress", "Barrier")),
    ("128", "texture copies, by what became of them", forms, "a texture copy {why}: ", ()),
    ("129", "draws refused before the host", by, "a draw refused before the host: {word}", ()),
    ("129", "list slots before those draws", forms,
     "a draw refused before the host: {_}, after unrecorded calls at list slots {why}", ()),
    ("129", "dispatches refused, first of each", by, "replay: a dispatch refused as {word}", ()),
    ("129", "by eye: the words in [ ] at v_permlanex16_b32 and images on entry lines", by_eye,
     "", ()),
    ("130 138", "draws' stores assumed", hatch, "{=DrawStoreAssumed} {n}", ()),
    ("130 138", "what vertices or pixels store to is not given", by,
     "what its {_} store to is not given: {why}", ()),
    ("130 138", "draws' stores not followed", by, "; store not followed: {entry}", ()),
    ("130", "indirect flushes", hatch, "{=IndirectFlush} {n}", ()),
    ("131", "stops at a cube map's coordinates", stops, STOP,
     ("a sample of a cube map at coordinates on none of its faces",)),
    ("133", "passes over shared group memory skipped", hatch_gone,
     "{=GroupSharedPassSkipped} {n}", ()),
    ("133", "programs with groups of up to 1,024 threads", programs, PROGRAM,
     ("94", "155", "158", "211", "234", "811", "812", "1228", "2339", "2382", "2678")),
    ("134", "learned commits of draws", last,
     "learned commits of draws so far: learned {n}, replaced {n}, not learnable {n}; tables {n} "
     "of {n} views, {n} commits left out, made in {n} us, longest {n} us",
     ("learned", "replaced", "not learnable", "tables", "views", "left out", "us", "longest")),
    ("135", "tables whose rows name slots past the read ones", gone,
     "rows name {_}, past the {n} slots read of a table", ()),
    ("137", "cs_6_0 compiles", sums, "{=cs_6_0} compiled by DXC in {n} ms", ("ms",)),
    ("137", "compiles by DXC of 10 s or more", sums, " compiled by DXC in {long} ms", ("ms",)),
    ("138", "lines of entries whose pixels store", lines, ", pixel made ({_}; stores", ()),
    ("139 140", "views by method 70 not served (run 339: 30)", forms,
     "view creation by method {=70} not served: {_}refused: {why}", ()),
    ("139 140", "layouts and element sizes not known", forms,
     "the T# at {_} for {_}: {why} is not known", ()),
    ("139", "textures where both the host and the title may have put texels", forms,
     "the texture at {_}: resource {_} was {why}", ()),
]


def compiled(template):
    """`template` as the text a line must hold, its longest fixed piece, and
    the regular expression that reads it. A last `{why}` takes the rest of
    the line."""
    fixed = FIXED.sub(r"\1", template)
    pieces = HOLE.split(fixed)
    pattern = re.escape(pieces[0])
    for hole, piece in zip(HOLE.findall(fixed), pieces[1:]):
        pattern += HOLES[hole] + re.escape(piece)
    return max(pieces, key=len), re.compile(pattern + "$" * fixed.endswith("{why}"))


def read(source):
    """One pass over the lines of `source`: the log's facts, and the hits of
    each template of ROWS."""
    looked = {row[3]: (*compiled(row[3]), []) for row in ROWS if row[3]}
    scene = [compiled(template) for template in SCENE]
    frame_key, frame_line = compiled(FRAME)
    facts = {"lines": 0, "ended": False, "scene": None, "seconds": 0.0, "frame": 0}
    for line in source:
        line = line.rstrip("\r\n")
        facts["lines"] += 1
        stamp = STAMP.match(line)
        if stamp:
            facts["seconds"] = float(stamp[1])
            facts["ended"] = facts["ended"] or END in line
            at = frame_key in line and frame_line.search(line)
            if at:
                facts["frame"] = int(at[1])
        if not facts["scene"] and any(key in line and found.search(line) for key, found in scene):
            facts["scene"] = (facts["lines"], facts["seconds"], facts["frame"])
        for key, found, hits in looked.values():
            if key in line:
                here = (bool(facts["scene"]), facts["seconds"], facts["frame"])
                hits += [(*here, at.groups()) for at in found.finditer(line)]
    return facts, {template: hits for template, (_, _, hits) in looked.items()}


def pace(seconds, frames):
    """Milliseconds a frame; the memory lines say one in many frames."""
    return f"{1000 * seconds / frames:.0f}" if frames > 0 else "no frame said"


def heads(facts):
    """What the log is: its size, its end and its scene."""
    end = "with its end lines" if facts["ended"] else "without end lines"
    size = f"{facts['lines']} lines, {facts['seconds']:.0f} s, {facts['frame']} frames, {end}"
    if not facts["scene"]:
        return size, "none: no mesh dispatch", NO_LINE
    line, seconds, frame = facts["scene"]
    within = pace(facts["seconds"] - seconds, facts["frame"] - frame)
    return (
        size,
        f"line {line}, {seconds:.0f} s, about frame {frame}",
        f"{pace(seconds, frame)} before the scene, {within} in it",
    )


HEADS = (
    ("129", "the log"),
    ("", "scene from the first mesh dispatch (no log line says the app state)"),
    ("90 91 137", "ms a frame"),
)


def answers(facts, hits):
    """The answer of each of HEADS and then of ROWS."""
    rows = [how(hits.get(template, []), names, facts) for _, _, how, template, names in ROWS]
    return [*heads(facts), *rows]


def report(logs):
    """The lines to print for `logs`, each a source of lines: the log, and
    the older one after it if there is one."""
    asked = [*HEADS, *(row[:2] for row in ROWS)]
    each = [answers(*read(log)) for log in logs]
    # The survey's rows with none left are one line.
    surveys = {}
    for (steps, what), *said in zip(asked, *each):
        # ASCII, as any console takes.
        answer = " | before: ".join(said).encode("ascii", "replace").decode()
        if all(text.startswith((NO_SURVEY, SURVEY_OK)) for text in said):
            surveys.setdefault(answer, set()).update(steps.split())
        else:
            yield f"{steps:>5} {what}" + (f": {answer}" if said[0] else "")
    for answer, steps in surveys.items():
        steps = " ".join(sorted(steps, key=int))
        yield f"{steps} opcodes that may not be left in the survey: {answer}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("log")
    parser.add_argument("--before", metavar="OLDER_LOG")
    args = parser.parse_args()
    paths = [path for path in (args.log, args.before) if path]
    logs = [open(path, encoding="utf-8", errors="replace") for path in paths]
    for name, log in zip(("the log", "the older log"), logs):
        # Most rows would read a file without these lines as a clean run.
        if not any("[graphics] " in line for line in log):
            parser.error(f"{name} has no [graphics] line: give the run's captured stderr, as UTF-8")
        log.seek(0)
    for line in report(logs):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
