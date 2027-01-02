"""Unit tests for read_run.py on made-up log lines, and of its table against
the host's source and docs/shader-draw-form.md. No log is needed.

    python3 -I tools/run-reading/test_read_run.py
"""

import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# `python -I` leaves the script folder off sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import read_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STEPS = ROOT / "docs" / "shader-draw-form.md"

# A comment or a literal of Rust, whichever starts first.
LITERAL = re.compile(
    r"""//[^\n]*|/\*.*?\*/|b?r(#*)"(.*?)"\1|"((?:[^"\\]|\\.)*)"|'(?:[^'\\]|\\[^u]|\\u\{\w+\})'""",
    re.S,
)
PLACEHOLDER = re.compile(r"\{[^{}]*\}")
# Ways of reading whose names are texts of the log; of the others they are
# our labels.
LOOKS_FOR_NAMES = (
    read_run.tally, read_run.counted, read_run.stops, read_run.no_stops, read_run.survey
)

MESH = "[graphics] replay: direct mesh dispatches refused so far 1: Marked 1; State by kind: "
END = "[ab 9.000] [measure] replay: dispatches made 3"


def answer(what, *log):
    """What the script answers to the row that asks `what` on `log`."""
    at = [row[1] for row in read_run.ROWS].index(what)
    return read_run.answers(*read_run.read(log))[len(read_run.HEADS) + at]


def refused(what, reasons, slots=""):
    """A totals line of refused `what`."""
    return (
        f"[graphics] replay: {what} refused so far 9: {reasons}; State by kind: ; "
        f"Marked by list slot: {slots}"
    )


def stop(subject, stage, text, lanes=4):
    return f"[graphics] resolve: {subject}: {stage} stopped at {text} ({lanes} lanes, first draw)"


class WaysOfReading(unittest.TestCase):
    def test_last_gives_the_last_lines_numbers(self):
        line = "[measure] x: calling-thread creates {} ({} slow, longest {} ms), y"
        what = "driver creates on the calling thread"
        self.assertEqual(answer(what, line.format(1, 0, 3), line.format(7, 2, 50)),
                         "7, slow 2, longest ms 50")
        self.assertEqual(answer(what), read_run.NO_LINE)

    def test_lines_are_counted_and_those_in_the_scene(self):
        line = "[graphics] resolve: description 4: waves given region 0 at 5; the first 1 answer"
        self.assertEqual(answer("descriptions' `waves given` lines", line, MESH, line, line),
                         "3 (2 in the scene)")

    def test_gone_says_what_is_left(self):
        what = "the launch ring has no room"
        line = "x: arguments refused: the launch ring has no room for its blocks"
        self.assertEqual(answer(what), "0 ok")
        self.assertEqual(answer(what, line, line), "2 LEFT")

    def test_a_hatch_is_read_from_the_runs_end_only(self):
        what = "pixel stores with an assumed depth order"
        self.assertEqual(answer(what, END), "0")
        self.assertEqual(answer(what, "[ab 9.000] PixelStoreDepthAssumed 12", END), "12")
        self.assertEqual(answer(what), read_run.NO_END)
        what = "passes over shared group memory skipped"
        self.assertEqual(answer(what, END), "0 ok")
        self.assertEqual(answer(what, "[ab 9.000] GroupSharedPassSkipped 3", END), "3 LEFT")

    def test_sums(self):
        line = "[graphics] ps_6_0 compiled by DXC in {} ms (1 chars, 2 bytes)"
        self.assertEqual(answer("ps_6_0 compiles", line.format(5), line.format(11)),
                         "2 lines: ms 16, most 11")

    def test_reasons_are_ranked_without_their_numbers(self):
        line = "x: what its vertices store to is not given: {}"
        self.assertEqual(
            answer("what vertices store to is not given", line.format("none at 0x5"),
                   line.format("full"), line.format("none at 0x6")),
            "3: 2 x none at #; 1 x full")

    def test_forms_are_ranked_with_their_numbers(self):
        line = "stops at: (undecoded word: opcode 0x{} is not valid) x1"
        self.assertEqual(answer("undecoded words", line.format("1f"), line.format("20")),
                         "2: 1 x opcode 0x1f is not valid; 1 x opcode 0x20 is not valid")

    def test_ids(self):
        line = "[graphics] compute program {}: making the host pipeline from 9 bytes"
        self.assertEqual(
            answer("compute programs whose pipeline was asked for", line.format(7),
                   line.format(3), line.format(7)),
            "2: 3 7")

    def test_when(self):
        self.assertEqual(
            answer("first mesh draw made", "[ab 2.000] [measure] memory: frame 40, host",
                   "description 2: first made draw: targets [], mesh groups 3 in 1 passes"),
            "2 s, about frame 40")

    def test_counted(self):
        self.assertEqual(
            answer("view heap records by root constant",
                   "first made: view heap 0x0+0x1 records by root constant: [1 host record; "
                   "2 no tag; 3 no tag], 0 more not read (evidence)"),
            "1 lines: host record 1, tag, not exact 0, null view 0, no tag 2")

    def test_totals_say_their_rise_in_the_scene_and_the_others(self):
        log = (
            refused("barrier records", "Barrier 5, Layout 1"),
            MESH,
            refused("barrier records", "Resource 90, Barrier 50, Layout 2, State 1"),
        )
        self.assertEqual(
            answer("barrier records refused (run 334: 99678, 526620, 530905, 153568)", *log),
            "Barrier 50 (45 in the scene), Resource 90, Layout 2 (1 in the scene); no Range; "
            "most others State 1")

    def test_slots_that_marked_are_read_from_their_own_list(self):
        self.assertEqual(
            answer("draws: slots that marked", MESH, refused("draws", "Marked 8", "61 3, 75 5")),
            "61 3; no 28, 29, 30, 85, 86; most others 75 5")

    def test_a_staler_with_a_comma_is_one_name(self):
        line = refused("draws", "Marked 8", "; MeshIndirectStale by first staler: "
                       "stopped, writes unknown 4, stopped 2")
        self.assertEqual(answer("first stalers of mesh draws refused stale", MESH, line),
                         "stopped 2, stopped, writes unknown 4")

    def test_stops_are_named_by_opcode_and_reason(self):
        log = (
            stop("description 3", "pixel", "dword 9: v_mad_x1 v1, v2: operand not modelled"),
            stop("compute program 3", "compute", "dword 9: image_load v1: hardware result not "
                 "established: an invented reason"),
        )
        self.assertEqual(answer("pixel stops", *log), "1: 1 x pixel v_mad_x1: operand not modelled")
        self.assertEqual(answer("compute programs that stop at an image", *log),
                         "1: 1 x compute image_load: an invented reason")

    def test_stops_that_must_be_gone(self):
        what = "stops that must be gone"
        line = stop("compute program 3", "compute", "dword 9: ds_read_b32 v1: hardware result not "
                    "established: a read of an LDS dword no wave wrote")
        self.assertEqual(answer(what), "0 ok")
        self.assertTrue(answer(what, line).startswith("1 LEFT: 1 x compute ds_read_b32: a read"))

    def test_programs_say_where_they_stop(self):
        self.assertEqual(
            answer("compute programs",
                   "x: compute program 2185: no stop reached",
                   stop("compute program 1040", "compute", "dword 1: v_mov_b32 v1, v2: operand"),
                   stop("compute program 1040", "compute", "slot 2"),
                   "x: compute program 1042: first made dispatch: groups [1, 1, 1] in 1 passes"),
            "2185 no stop; 1040 stops at v_mov_b32 slot; 1042 made, no stop said; 1043 not made")

    def test_the_survey_names_what_is_left_by_shaders(self):
        what = "v_movrel*"
        line = "[shader] survey: hardware stage 1, 9 dwords, 9 instructions reached | {}"
        stops = "first stops: dword 1: v_movrels_b32_e32 v1, v2: opcode | stops: v_movrels_b32 x2"
        self.assertEqual(answer(what), read_run.NO_SURVEY)
        self.assertEqual(answer(what, line.format("load: s_load x1")), "ok in 1 shaders")
        self.assertEqual(answer("image_sample_l, image_sample_b",
                                line.format("first stops: dword 1: image_sample_lz v1: opcode")),
                         "ok in 1 shaders")
        self.assertEqual(answer(what, line.format(stops), line.format(stops)),
                         "LEFT in shaders: v_movrels_b32 2, v_movrels_b32_e32 2")
        self.assertEqual(
            answer("v_sin_f32, v_cos_f32", line.format("stops: v_sin_f32_e32 x2; v_sin_f16 x1")),
            "LEFT in shaders: v_sin_f32_e32 1")
        self.assertEqual(answer("exports to null", line.format("exp: target 9 en:0x0: opcode x1")),
                         "LEFT in shaders: target 9 1")
        self.assertEqual(answer("what stops a shader first now", line.format(stops)),
                         "1: 1 x v_movrels_b32_e32: opcode")


class Report(unittest.TestCase):
    LOG = (
        "[ab 1.000] [measure] memory: frame 10, host 1.0 MiB resident, Rust heap 2.0 MiB",
        MESH,
        "[ab 3.000] [measure] memory: frame 20, host 1.0 MiB resident, Rust heap 3.0 MiB",
        "x: description 1: no host pipeline: cannot open C:\\Invented Folder\\Some Name.exe now",
        'x: description 1: no host pipeline: the entry "InventedEntry" has no body',
        END,
    )

    def test_the_heads_say_the_log_and_its_scene(self):
        said = list(read_run.report([self.LOG]))
        self.assertEqual(said[0], "  129 the log: 6 lines, 9 s, 20 frames, with its end lines")
        self.assertTrue(said[1].endswith(": line 2, 1 s, about frame 10"), said[1])
        self.assertEqual(said[2], "90 91 ms a frame: 100 before the scene, 800 in it")

    def test_a_scene_with_no_later_frame_has_no_pace(self):
        said = list(read_run.report([(*self.LOG[:2], END)]))
        self.assertEqual(said[2], "90 91 ms a frame: 100 before the scene, no frame said in it")

    def test_no_path_and_no_quoted_name_is_printed(self):
        said = "\n".join(read_run.report([self.LOG]))
        self.assertIn("cannot open (path)", said)
        self.assertIn("the entry (name) has no body", said)
        for name in ("Invented", "Folder", "Some", "Name.exe"):
            self.assertNotIn(name, said)

    def test_the_older_logs_answer_stands_beside(self):
        said = list(read_run.report([self.LOG, self.LOG[:1]]))
        self.assertIn("75 76 Rust heap: 3.0 MiB | before: 2.0 MiB", said)

    def test_a_log_with_no_survey_says_so_once(self):
        said = [line for line in read_run.report([self.LOG]) if read_run.NO_SURVEY in line]
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0].startswith("88 92 95 98 "), said[0])

    def test_lines_stay_few_and_short(self):
        said = list(read_run.report([self.LOG]))
        self.assertLessEqual(len(said), 150)
        long = "x: a wave was not given 0x5: " + "invented " * 99
        self.assertLess(max(map(len, read_run.report([[long] * 2]))), 300)

    def test_main_reads_files_of_any_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            logs = [Path(folder) / name for name in ("new.log", "old.log")]
            logs[0].write_bytes("\r\n".join(self.LOG).encode() + b"\r\nx \xff\xfe")
            logs[1].write_bytes(b"")
            argv = ["read_run.py", str(logs[0]), "--before", str(logs[1])]
            out = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                self.assertEqual(read_run.main(), 0)
        self.assertIn("the log: 7 lines, 9 s, 20 frames, with its end lines | before: 0 lines",
                      out.getvalue())


def host_source():
    """The host's code without its test modules, and its string literals with
    each placeholder as `{}`."""
    code, literals = [], []
    for path in sorted((ROOT / "crates").glob("**/*.rs")):
        if "tests" in path.parts or path.name == "tests.rs":
            continue
        text = path.read_text(encoding="utf-8").split("#[cfg(test)]\nmod ")[0]
        code.append(text)
        for literal in LITERAL.finditer(text):
            raw, plain = literal[2], literal[3]
            if plain is not None:
                plain = re.sub(r"\\\n\s*", "", plain).replace('\\"', '"')
            literals.append(PLACEHOLDER.sub("{}", raw or plain or ""))
    return "\n".join(code), "\n\0".join(literals)


def missing(rows, code, literals):
    """The fixed texts `rows`, `(way of reading, template, names)`, look for
    that are in no literal of the host: each piece of a template between its
    `{_}` and `{|}`, its placeholders as `{}`, whole in one literal; a `{=text}` and a
    name in one, or as a name in the code."""
    gone = []
    for how, template, names in rows:
        for piece in re.split(r"\{_\}|\{\|\}", template):
            if read_run.HOLE.sub("{}", read_run.FIXED.sub("{}", piece)) not in literals:
                gone.append(piece)
        for text in read_run.FIXED.findall(template):
            if not re.fullmatch(r"\d+|0x[0-9a-f]+", text) and text not in literals + code:
                gone.append(text)
        for name in names if how in LOOKS_FOR_NAMES else ():
            # `stage opcode: reason`, where the stage and the opcode's
            # suffixes are put together by the host.
            name = re.sub(r"^(compute|pixel|vertex) ", "", name)
            for part in name.split(": "):
                whole = how is read_run.counted or part.count(" ") > 1
                pieces = [part] if whole else re.split(r"[* :]|(?=_(?:e32|e64|sdwa|dpp)$)", part)
                looked = literals if whole else code
                gone += [p for p in pieces if not p.isdigit() and p not in looked]
    return gone


class AgainstTheHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code, cls.literals = host_source()

    def test_every_text_of_the_table_stands_in_the_hosts_source(self):
        rows = [row[2:] for row in read_run.ROWS]
        rows += [(None, template, ()) for template in (*read_run.SCENE, read_run.FRAME)]
        self.assertEqual(missing(rows, self.code, self.literals), [])

    def test_every_text_the_ways_of_reading_hold_does_too(self):
        texts = [read_run.END, read_run.NO_STOP, read_run.MADE, read_run.STOPPED,
                 read_run.UNESTABLISHED, read_run.TWO_WORDED, read_run.SURVEY_SWITCH,
                 *read_run.SURVEY_STOPS, "{} totalling {} ms, longest {} ms", "{} KiB", "{} MiB"]
        self.assertEqual([text for text in texts if text not in self.literals], [])

    def test_a_reworded_text_is_found(self):
        literals = self.literals.replace("no title handler took", "nothing took")
        rows = [row[2:] for row in read_run.ROWS]
        self.assertEqual(missing(rows, self.code, literals), [" that no title handler took"])


class AgainstTheSteps(unittest.TestCase):
    def test_every_step_that_asks_the_next_run_is_in_the_table(self):
        asked = set()
        for item in re.split(r"^(?=\d+\. )", STEPS.read_text(encoding="utf-8"), flags=re.M):
            if re.search(r"to\s+read\s+from\s+the\s+next\s+run", item, re.I):
                asked.add(item.partition(".")[0])
        self.assertGreater(len(asked), 50)
        answered = {step for row in read_run.ROWS for step in row[0].split()}
        self.assertEqual(sorted(asked - answered, key=int), [])

    def test_the_rows_are_in_step_order(self):
        first = [int(row[0].split()[0]) for row in read_run.ROWS]
        self.assertEqual(first, sorted(first))


if __name__ == "__main__":
    unittest.main()
