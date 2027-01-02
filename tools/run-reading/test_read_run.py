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
# The most lines a report of one log has: it is read by eye.
MOST_LINES = 160
# Ways of reading whose names are texts of the log; of the others they are
# our labels.
LOOKS_FOR_NAMES = (
    read_run.tally, read_run.stops, read_run.no_stops, read_run.entries, read_run.no_entries,
    read_run.survey,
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
            answer("what vertices or pixels store to is not given", line.format("none at 0x5"),
                   line.format("full"), line.format("none at 0x6")),
            "3: 2 x none at #; 1 x full")

    def test_forms_are_ranked_with_their_numbers(self):
        line = "x: texture made for target resource 0x5: 64x64, {} slices, 1 mips, for Depth views"
        self.assertEqual(answer("depth textures made, by slices", line.format(1), line.format(6),
                                line.format(1)),
                         "3: 2 x 1; 1 x 6")

    def test_kinds_past_the_most_are_counted(self):
        log = [f"replay: a dispatch refused as Invented{n}: x" for n in range(22)]
        said = answer("dispatches refused, first of each", *log)
        self.assertTrue(said.endswith("; 2 more kinds"), said)

    def test_entries_name_their_stops_once_each_and_no_surveys(self):
        what = "entries that hold a modifier not applied"
        stops = "stops at: v_a (modifier not applied: omod) x2 [v_a v1, v2 omod (0x1 0x2)] s_b x1"
        log = (
            f"[shader] draw entries: vertex made ({stops}), pixel made ({stops}); description 3",
            f"[shader] compute program 7: compute entry made ({stops})",
            f"[shader] Pixel shader of 0x5 bytes at 0x6: 9 dwords, 9 instructions lowered, {stops}",
            "[shader] survey: 9 dwords | stops: v_a (modifier not applied: omod) x2",
        )
        self.assertEqual(answer(what, *log), "3: 1 x vertex v_a: omod; 1 x pixel v_a: omod; "
                         "1 x compute v_a: omod")
        self.assertEqual(answer("entries that hold either", *log), "0 ok")

    def test_a_store_not_followed_is_the_same_of_either_stage(self):
        line = "draw entries: vertex made (no stop reached{}), pixel made (no stop reached{}){}"
        lost = "; store not followed: its V# rests on VCC"
        log = (line.format(lost, "", "; description 1; x"),
               line.format("", lost, ", interpolation assumed; description 2; targets [28], x"),
               line.format("", lost + ", waves of 32 lanes", "; description 3; x"))
        self.assertEqual(answer("draws' stores not followed", *log),
                         "3: 3 x its V# rests on VCC")

    def test_the_most_samples_of_query_lines_are_not_added_up(self):
        line = "x: 9 counted, 4 of them 0, the most samples {}, 0 not known for a shader stop"
        said = answer("query results", line.format(55), line.format(5))
        self.assertIn("; most samples 55;", said)

    def test_pieces_not_shown_to_have_run_come_first(self):
        line = "x replay: the list that failed: piece {} of 3, {}: description {}, 2 targets: work"
        self.assertEqual(
            answer("pieces of the list that failed", line.format(1, "ran", 4),
                   line.format(2, "not shown to have run", 5),
                   line.format(3, "not shown to have run", 6)),
            "not shown to have run: description 5, 2 targets: work, description 6, 2 targets: "
            "work; ran: description 4, 2 targets: work")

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

    def test_a_program_may_run_a_dispatch_without_the_stop_it_had(self):
        number = "compute program 653"
        what = "the cull's programs"
        log = (stop(number, "compute", "dword 1: s_invented s1: a load"),
               f"x: {number}: no stop reached (0 lanes, first draw)")
        self.assertTrue(answer(what, *log).startswith(
            "653 stops at s_invented, no stop in a dispatch; 654 "))
        self.assertTrue(answer(what, log[0]).startswith("653 stops at s_invented; 654 "))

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


    def test_a_tally_says_how_many_reasons_it_leaves_out(self):
        said = answer("texture copies refused", refused("texture copies", "A 9, B 4, C 3, D 2"))
        self.assertTrue(said.endswith("; most others A 9, B 4, 2 more kinds"), said)

    def test_a_survey_line_the_host_cut_is_said(self):
        line = "x survey: 9 dwords, 9 instructions reached | {}"
        first = "; ".join(f"dword {n}: ds_invented v{n}: opcode" for n in range(8))
        stops = "; ".join(f"ds_invented{n} x1" for n in range(48))
        image = line.format(f"first stops: {first}; and 1 more | stops: image_sample_c x1")
        kinds = line.format(f"stops: {stops}; and 5 more")
        for what, log in (("1D, 3D and 2D array images", image), ("v_movrel*", kinds)):
            self.assertEqual(answer(what, log, line.format("stops: ds_invented x1")),
                             read_run.SURVEY_OK + "2 shaders; the host cut the lists of 1")


class Report(unittest.TestCase):
    LOG = (
        "[ab 1.000] [measure] memory: frame 10, host 1.0 MiB resident, Rust heap 2.0 MiB",
        MESH,
        "[ab 3.000] [measure] memory: frame 20, host 1.0 MiB resident, Rust heap 3.0 MiB",
        "x: description 1: no host pipeline: cannot open C:\\Invented Folder\\Some Name.exe now",
        'x: description 1: no host pipeline: the entry "InventedEntry" has no body',
        "x: description 1: no host pipeline: the title's 'Invented_PS' of `InventedOther` is it",
        "x: description 1: no host pipeline: what is left of 'Invented",
        END,
    )

    def test_the_heads_say_the_log_and_its_scene(self):
        said = list(read_run.report([self.LOG]))
        self.assertEqual(said[0], "  129 the log: 8 lines, 9 s, 20 frames, with its end lines")
        self.assertTrue(said[1].endswith(": line 2, 1 s, about frame 10"), said[1])
        self.assertEqual(said[2], "90 91 137 ms a frame: 100 before the scene, 800 in it")

    def test_a_scene_with_no_later_frame_has_no_pace(self):
        said = list(read_run.report([(*self.LOG[:2], END)]))
        self.assertEqual(said[2], "90 91 137 ms a frame: 100 before the scene, no frame said in it")

    def test_no_path_and_no_quoted_name_is_printed(self):
        said = "\n".join(read_run.report([self.LOG]))
        self.assertIn("cannot open (path)", said)
        self.assertIn("the entry (name) has no body", said)
        self.assertIn("the title's (name) of (name) is it", said)
        self.assertIn("what is left of (name)", said)
        for name in ("Invented", "Folder", "Some", "Name.exe"):
            self.assertNotIn(name, said)

    def test_the_older_logs_answer_stands_beside(self):
        said = list(read_run.report([self.LOG, self.LOG[:1]]))
        self.assertIn("75 76 Rust heap: 3.0 MiB | before: 2.0 MiB", said)

    def test_a_log_with_no_survey_says_so_once(self):
        said = [line for line in read_run.report([self.LOG]) if read_run.NO_SURVEY in line]
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0].startswith("88 92 95 98 "), said[0])

    def test_a_survey_with_none_left_is_one_line(self):
        said = list(read_run.report([(*self.LOG, "x survey: stage 1, 9 dwords | load: s_load x1")]))
        self.assertEqual(sum(read_run.SURVEY_OK in line for line in said), 1)
        self.assertLessEqual(len(said), MOST_LINES)

    def test_a_damaged_byte_is_printed_as_ascii(self):
        said = list(read_run.report([[refused("draws", "Inven\ufffded 5")]]))
        self.assertTrue(all(line.isascii() for line in said))

    def test_lines_stay_few_and_short(self):
        said = list(read_run.report([self.LOG]))
        self.assertLessEqual(len(said), MOST_LINES)
        long = "x: a wave was not given 0x5: " + "invented " * 99
        self.assertLess(max(map(len, read_run.report([[long] * 2]))), 300)

    def test_main_reads_files_of_any_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            logs = [Path(folder) / name for name in ("new.log", "old.log")]
            logs[0].write_bytes("\r\n".join(self.LOG).encode() + b"\r\nx \xff\xfe")
            logs[1].write_bytes(MESH.encode())
            argv = ["read_run.py", str(logs[0]), "--before", str(logs[1])]
            out = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                self.assertEqual(read_run.main(), 0)
        self.assertIn("the log: 9 lines, 9 s, 20 frames, with its end lines | before: 1 lines",
                      out.getvalue())

    def test_main_refuses_a_file_that_is_not_the_runs_stderr(self):
        stamped = "\n".join(line for line in self.LOG if line.startswith("[ab "))
        lost = "[graphics] replay: GPU device removed at a wait\n"
        with tempfile.TemporaryDirectory() as folder:
            right, wrong = (str(Path(folder) / name) for name in ("run.stderr.txt", "wrong.log"))
            Path(right).write_text("\n".join(self.LOG))
            for held in (stamped.encode(), lost.encode("utf-16"), b""):
                Path(wrong).write_bytes(held)
                for name, paths in (("the log", [wrong]),
                                    ("the older log", [right, "--before", wrong])):
                    out, err = io.StringIO(), io.StringIO()
                    with (mock.patch.object(sys, "argv", ["read_run.py", *paths]),
                          contextlib.redirect_stdout(out), contextlib.redirect_stderr(err),
                          self.assertRaises(SystemExit)):
                        read_run.main()
                    self.assertEqual(out.getvalue(), "")
                    self.assertIn(name + " has no [graphics] line", err.getvalue())


# Lines as the host logs them, for every template of the table, and what the
# rows that read them answer. A tuple is a literal of the host's source, its
# placeholders as written there or as `{}`, whole or with `...` for what is
# left out of it, and then what fills them; a list is what the host writes one
# after the other. So a line of literals the host no longer has is found, and
# a template that does not read the line they make.
TIME = ("{} totalling {} ms, longest {} ms", 3, 40, 20)
TOOK = "3 totalling 40 ms, longest 20 ms"
WHY = ("hardware result not established: {what}", "an invented reason")
AT_VCC = ("hardware result not established: {what}", ("an image access whose T# rests on VCC",))
OMOD = ("modifier not applied: {name}", "omod")
NOT_RUN = ("opcode not run by the reference interpreter",)
WAVE32 = (", waves of 32 lanes",)
DRAWN = ("description {n}", 4)
PROGRAM = ("compute program {n}", 7)


def totals(what, *reasons, slots=(), stalers=""):
    """The totals line of the refused `what`."""
    reasons = [("{why:?} {n}", name, 7) for name in reasons]
    slots = [("{slot} {n}", slot, 5) for slot in slots]
    return ("[graphics] replay: {what} refused so far {}: {}; State by kind: {}; Marked by list "
            "slot: {}{mesh_stale}{also}", (what,), 9, reasons, "", slots, stalers, "")


def stop_line(subject, stage, reason):
    return ("[graphics] resolve: {line} ({lanes} lanes, first draw)",
            ("{}: {name} stopped at {reason}", subject, (stage,), reason), 4)


def refused_at(instruction, refusal):
    return ("dword {offset}: {instruction}: {refusal}", 9, instruction, refusal)


def listed(*stops):
    """An entry's list of stops, each by its name, its count and the first
    instruction refused for how it is written."""
    return [("stops at:",),
            *[[(" {name} x{count}", name, 2), first and (" [{first}]", first)]
              for name, first in stops]]


def texture(access):
    line = ("target resource {resource:#x}: {}x{}, {} slices, {} mips, format {:#x}, for "
            "{kind:?} views", "0x5", 64, 64, 6, 1, "0x1c", "Depth")
    return ("[graphics] resolve: texture made for {line}, state {state:#x}{access}", line, "0x400",
            access)


def view(shape):
    line = ("{handle:#x} -> {of}, format {:#x}, image at {:#x}, {}x{}, levels {} to {}{shape}"
            "{last_dword}", "0x2000", "0x5000", "0x62", "0xd5f060000", 64, 64, 0, 0, shape,
            (", last dword {OTHER_LAST_DWORD:#x}", "0x1"))
    return ("[graphics] frame {}: {made} made, callers {}", 9, line, "title+0x12 title+0x40")


def piece(number, mark, what, work):
    return ("[graphics] replay: {start}: {line}", ("the list that failed",),
            ("piece {} of {of}, {mark}: {what}: {work}", number, 3, (mark,), what, work))


def shader_line(stage, *said):
    return "{stage:?} shader of {len:#x} bytes: {line}", stage, "0x3e0", list(said)


def missed(subject, address, what):
    return ("[graphics] resolve: {what}: {}", subject,
            ("a wave was not given {address:#x}: {what}", address, what))


def unserved_view(method, refused):
    return ("view creation by method {slot} not served: {}", method,
            ["resource 0x50, ", ("refused: {refused}", (refused,))])


def not_known(why, value):
    return ("the T# at {at:#x} for {address:#x}: {why}", "0x5", "0x6", (why, value))


def compiled_by_dxc(profile, took=5):
    return ("[graphics] {target} compiled by DXC in {} ms ({} chars, {} bytes)", (profile,), took,
            10, 20)


MEMORY = [
    ("[measure] memory: ",), ("frame {frame}", 40),
    (", host {resident} resident, Rust heap {}", ("{:.1} MiB", "5.0"), ("{} KiB", 900)),
    (", {name} {count} kept in {}", ("title heaps opened",), 4, ("{:.1} MiB", "8.0")),
    (", {name} {count}", ("draw texts dropped",), 3), (", {name} {count}", ("lowered again",), 2)]
SAMPLES = [
    (("...compile queue {} deep (compute {} DXC {} FXC, draw {} DXC {} FXC, urgent {}, wanted {}), "
      "longest compile wait {} ms, lowering {}, FXC {}, DXC {}, driver {}, idle {}...",
      10, 1, 2, 3, 4, 0, 0, 50, TIME, TIME, TIME, TIME, TIME),
     {"entries queued at the end (run 330: draw 799, compute 322)":
      "all 10, compute DXC 1, FXC 2, draw DXC 3, FXC 4",
      "longest compile wait, ms (run 330: 180 s)": "50",
      "lowering on the compile workers": TOOK, "DXC on the compile workers": TOOK}),
    (("...draw driver {}, calling-thread creates {} ({} slow, longest {} ms), never queued...",
      TIME, 7, 2, 50),
     {"driver creates on the calling thread": "7, slow 2, longest ms 50",
      "driver time of graphics states": TOOK}),
    (("...widened {} (made {}, longest wait {} ms, queued {})", 5, 4, 30, 1),
     {"compute programs widened to eight regions": "5, made 4, longest wait ms 30, queued 1"}),
    (totals("draws", "Marked", slots=[61], stalers=(
        "; MeshIndirectStale by first staler: {}",
        ("{name} {n}", ("stopped, writes unknown",), 4))),
     {"draws refused": "Marked 7 (0 in the scene); no PipelineCompiling, ViewHeapUnbound, "
      "Targets, Barrier, DrawIndirect, MeshIndirectStale",
      "draws: slots that marked": "61 5 (0 in the scene); no 28, 29, 30, 85, 86",
      "first stalers of mesh draws refused stale":
      "stopped, writes unknown 4 (0 in the scene); no stopped"}),
    (totals("dispatches", "Memory", slots=[30], stalers=(
        "; ComputeIndirectStale by first staler: {}", ("{name} {n}", ("stopped",), 4))),
     {"dispatches refused": "Memory 7 (0 in the scene); no PipelineCompiling, "
      "ComputeStoreReadOnly, ComputeGroupShared, ComputeUndescribed, ComputeGroups, "
      "ComputeIndirectStale",
      "dispatches: slots that marked": "30 5 (0 in the scene); no 61, 28, 29, 85, 86",
      "first stalers of dispatches refused stale":
      "stopped 4 (0 in the scene); no stopped, writes unknown"}),
    (totals("direct mesh dispatches", "PipelineCompiling", slots=[85]),
     {"mesh dispatches refused": "PipelineCompiling 7",
      "mesh dispatches: slots that marked": "85 5; no 61, 28, 29, 30, 86"}),
    (totals("barrier records", "Range"),
     {"barrier records refused (run 334: 99678, 526620, 530905, 153568)":
      "Range 7 (0 in the scene); no Barrier, Resource, Layout"}),
    (totals("texture copies", "Barrier"),
     {"texture copies refused":
      "Barrier 7 (0 in the scene); no Marked, CopyForm, CopySource, CopySourceAtAddress"}),
    (("description {}: first made draw: targets [{}], depth {}, {work}, viewport {:?}, scissor "
      "{:?}", 4, "", "none",
      ("{:?}, vertices {}, instances {}, indexed {}", "List", 3, 1, "no"), "None", "None"),
     {"descriptions of plain draws first made": "1 (0 in the scene)"}),
    (("description {}: first made draw: targets [{}], depth {}, {work}, viewport {:?}, scissor "
      "{:?}", 4, "", "none", ("mesh groups {} in {} passes", 130, 3), "None", "None"),
     {"first mesh draw made": "0 s, about frame 0"}),
    (["[measure] ", ("title calls:",),
      *[("{separator} {name} {}", ",", (name,), TIME) for name in
        ("graphics creates", "compute creates", "draw entries", "compute write surveys")]],
     {"write surveys on the title's calls": TOOK, "draw entries on the title's calls": TOOK,
      "graphics creates on the title's calls": TOOK, "compute creates on the title's calls": TOOK}),
    ((", group numbers {group:?}, thread numbers {thread:?}{waves}", '"xy"', '"x"', ""),
     {"launch lines that name group and thread numbers": "1 (0 in the scene)"}),
    (MEMORY,
     {"Rust heap": "900 KiB", "host memory resident": "5.0 MiB",
      "Rust heap at frame 40 (runs 335, 336, 338: 1120 to 1188 MiB)": "900 KiB",
      "title heaps opened": "4, in 8.0 MiB",
      "draw texts dropped, and lowered again": "3, again 2"}),
    (("[graphics] compute program {program}: making the host pipeline from {} bytes", 7, 9),
     {"compute programs whose pipeline was asked for": "1: 7"}),
    (("[graphics] mesh waves: compute state made in {} ms from {} bytes...", 4, 9),
     {"mesh waves' compute states made": "1 lines: ms 4, most 4; bytes 9, most 9"}),
    (("[graphics] resolve: {what}: first made dispatch: groups {:?} in {} passes, region 0 "
      "{base:#x}+{len:#x} from the table at {address:#x}{heap_in_first}, {more}, buffers [{}]{}",
      PROGRAM, "[9, 1, 1]", 2, "0x5", "0x6", "0x7", "",
      ("region {n} {base:#x}+{len:#x} {}", 1, "0x5", "0x6", ("for root table {parameter}", 2)),
      "", ""),
     {"dispatches first made with a region for a root table": "1: 7",
      "first made dispatches, and their passes": "1 lines: passes 2, most 2"}),
    (("{subject}: memory: {why}", DRAWN,
      ("root table {parameter} at {table}{why}", 2, "0x5+0x6", (": {why}", "not opened"))),
     {"`root table` refusals": "1: 1 x # at #+#: not opened",
      "descriptions' `memory:` refusals": "1: 1 x root table # at #+#: not opened"}),
    (stop_line(PROGRAM, "compute", refused_at("s_load_x s1, s2 (0x1 0x2)", WHY)),
     {"where compute programs stop": "1: 1 x compute s_load_x: an invented reason"}),
    (stop_line(DRAWN, "pixel", ("dword {} (0x{:08x}): {}", 9, "ffffffff", (
        "no RDNA2 encoding has these high bits",))),
     {"pixel stops": "1: 1 x pixel no RDNA2 encoding has these high bits"}),
    (stop_line(DRAWN, "pixel", ("dword {offset}: {instruction}: not lowered yet", 0,
                                ("(quad-not-read)",))),
     {"stops at (quad-not-read)": "1 LEFT"}),
    (stop_line(PROGRAM, "compute", refused_at("v_invented v1, v2", NOT_RUN)),
     {"opcodes reached that nothing runs": "1: 1 x compute v_invented"}),
    (stop_line(DRAWN, "pixel", refused_at("image_load v1, v2 (0x1 0x2)", AT_VCC)),
     {"stops at a T# the host cannot find": "1: 1 x pixel rests on VCC"}),
    (["[measure] replay: ", ("list splits {splits}, ", 6),
      [("GPU waits {} totalling {} ms, longest {} ms", 3, 40, 20),
       ("{sep}{} {}", " (", ("inside an execute",), TIME)], "), ",
      ("draw regions {time}, ", TIME), ("T#s {time}, ", TIME)],
     {"list splits (run 334: 4)": "6", "GPU waits": TOOK, "GPU waits inside an execute": TOOK,
      "time to find the regions of draws": TOOK, "time to find and read T#s": TOOK}),
    (("frame {frame}: {kind} {this:#x} method {slot} (vtable +{:#x}) on {thread}", 9,
      ("command list",), "0x5", 61, "0x1e8", "main"),
     {"not served calls of list method 61": "1 (0 in the scene)"}),
    (("attribute {attr} is not linked", 8),
     {"entries whose pixel reads an attribute not linked": "1 (0 in the scene)"}),
    (("{subject}: arguments refused: {why}", PROGRAM,
      ("the launch ring has no room for its blocks",)),
     {"the launch ring has no room": "1 LEFT"}),
    (texture((", for unordered access too",)),
     {"textures made for unordered access too": "1 (0 in the scene)",
      "depth textures made, by slices": "1: 1 x 6"}),
    (texture((", not for unordered access: {why}", "an invented reason")),
     {"textures refused unordered access": "1: 1 x an invented reason"}),
    (("[graphics] resolve: {what}: {image:?} not given: {why}", DRAWN, "ImageUse { site: 1 }",
      ("its texture is in state {state} at mip level {mip} of slice {slice}, and the shader needs "
       "{used:#x}", ("not known",), 2, 7, "0x40")),
     {"images not given": "1: 1 x its texture is in state not known at mip level # of slice #, "
      "and the shader needs #",
      "textures in no state to be read: state, mip, slice, needed": "1: 1 x not known 2 7 0x40"}),
    (("its texture is in state {state} at mip level {mip} of slice {slice}, and the shader needs "
      "{used:#x}", "0x400", 2, 7, "0x40"),
     {"textures in no state to be read: state, mip, slice, needed": "1: 1 x 0x400 2 7 0x40"}),
    (("draw entries: vertex {}, pixel {}",
      ("made ({}{}{}{})",
       listed((("{} ({refusal})", "v_a", OMOD), "v_a v1, v[2:3] omod (0x1 0x2)"), ("v_b", "")),
       ("; fetch refused: {}", ("Format",)),
       ("; store not followed: {why}", ("its V# rests on {}", ("VCC",))), WAVE32),
      ("made ({}{}{}{})",
       listed((("{} ({refusal})", "s_cselect_b64", ("operand not modelled",)), "s_x (0x1)"),
              (("{} ({refusal})", "image_load", AT_VCC), "image_load v1 (0x1 0x2)"),
              (("(undecoded word: {kind})", ("offset is past the end of the program",)), "")),
       "", "; stores", "")),
     {"entries that hold either": "1 LEFT: 1 x pixel s_cselect_b64: operand not modelled",
      "entries that hold an undecoded word":
      "1: 1 x pixel undecoded word: offset is past the end of the program",
      "entries that hold a modifier not applied": "1: 1 x vertex v_a: omod",
      "entries that hold such an access": "1: 1 x pixel image_load rests on VCC",
      "lines of entries with waves of 32 lanes": "1 (0 in the scene)",
      "vertex fetches refused": "1: 1 x Format",
      "draws' stores not followed": "1: 1 x its V# rests on VCC",
      "lines of entries whose pixels store": "1 (0 in the scene)"}),
    (("[shader] compute program {program}: {line}", 7,
      ("compute entry made ({}{})", listed(("s_cselect_b64", "")),
       (", gathers assumed far depth",))),
     {"entries that hold either": "1 LEFT: 1 x compute s_cselect_b64"}),
    (("[graphics] resolve: {subject}: {line}", DRAWN,
      ("waves given {}; the first {low} answer a 32-bit address; {} named buffers, not given "
       "whole: [{}]",
       ("region {n} {base:#x}+{len:#x} {}", 1, "0x5", "0x6", ("from the view heap",)), 1, 2,
       ("walk ended at {at:#x}, the entry's regions full", "0x5"))),
     {"descriptions' `waves given` lines": "1 (0 in the scene)",
      "of those, buffers past the eight regions": "1 (0 in the scene)",
      "descriptions' waves given the view heap": "1 (0 in the scene)"}),
    (("a GPU wait of {} ms: its execute {}", 60,
      ("made {} draws, {} dispatches and {} mesh draws, probed {probes} textures and split its "
       "list {splits} times", 1, 2, 3, 0, 0)),
     {"GPU waits of executes that made mesh draws":
      "1 lines: ms 60, most 60; mesh draws 3, most 3"}),
    (("[graphics] textures loaded so far: {} of {} levels, {} MiB in {} ms; {} waits for the "
      "staging ring; {} replaced after a newer view, {} let go for room; {} MiB held",
      1, 2, 3, 4, 5, 6, 7, 8),
     {"textures loaded so far":
      "textures 1, levels 2, MiB 3, ms 4, ring waits 5, replaced 6, let go 7, MiB held 8"}),
    ((["[shader] ", ("survey: {place}, {found}", ("hardware stage {}, {} dwords", 1, 9),
       [("{} instructions reached", 9),
        ("{before}{name}{item}", " | ", ("first stops: ",),
         refused_at("v_movrels_b32_e32 v1, v2", NOT_RUN)),
        ("{before}{name}{item}", " | ", ("stops: ",), ("{kind} x{}{assumed}", "v_movrels_b32", 2,
                                                       ""))])]),
     {"v_movrel*": "LEFT in shaders: v_movrels_b32 1, v_movrels_b32_e32 1",
      "what stops a shader first now":
      "1: 1 x v_movrels_b32_e32: opcode not run by the reference interpreter"}),
    (compiled_by_dxc("ps_6_0"), {"ps_6_0 compiles": "1 lines: ms 5, most 5"}),
    (compiled_by_dxc("gs_6_0"), {"gs_6_0 compiles": "1 lines: ms 5, most 5"}),
    (("[graphics] {profile} compiled in {} ms ({} chars)", ("gs_5_0",), 5, 10),
     {"gs_5_0 compiles": "1 lines: ms 5, most 5"}),
    (("[graphics] host pipeline {n}: compiled in {} ms ({} + {} chars), made in {} ms{place}, "
      "{asked}", 1, 5, 10, 20, 6, (" on a compile worker",), ""),
     {"graphics pipelines: compile and driver":
      "1 lines: compile ms 5, most 5; driver ms 6, most 6",
      "graphics states made on a worker, ms": "1 lines: ms 6, most 6"}),
    (("[graphics] {whose}: making its graphics state from {bytes} bytes, {} ms after it was asked "
      "for", DRAWN, 9, 3),
     {"their bytes and the wait to ask for them": "1 lines: bytes 9, most 9; ms 3, most 3"}),
    (("GPU device removed at {}: {:#010x} {}", "a fence wait", "0x887a0005", ""),
     {"a lost device": "1 LEFT"}),
    (("[graphics] replay: the list that failed {}{waited}",
      ("made {} draws, {} dispatches and {} mesh draws, probed {probes} textures and split its "
       "list {splits} times", 1, 2, 3, 0, 0), (", after a wait of {} ms", 90)),
     {"what the list that failed held": "1 draws, 2 dispatches and 3 mesh draws, probed 0 textures "
      "and split its list 0 times, after a wait of 90 ms"}),
    (piece(3, "not shown to have run", ("{}, {targets} targets{first}", DRAWN, 2, (
        ", first made draw",)), ("mesh groups {groups} in {passes} passes", 130, 4)),
     {"pieces of the list that failed": "not shown to have run: description 4, 2 targets, first "
      "made draw: mesh groups 130 in 4 passes"}),
    (("[graphics] replay: {start}: {line}", ("before that wait (piece N of N is the next list's)",),
      "piece 1 of 3"),
     {"pieces of lists that were waited for long": "1 (0 in the scene)"}),
    (("[graphics] description {description}: no host pipeline: {e}", 4, "an invented reason"),
     {"descriptions with no host pipeline": "1: 1 x an invented reason"}),
    (shader_line("Pixel", ("evidence: record {:#x} bytes...", "0x1c0"),
                 (" +{at:#x}={value:08x}", "0x44", "000000c0"),
                 (" +{at:#x}={value:08x}", "0x18c", "00000050")),
     {"stage records' dword +0x44 (must be 000000c0)": "1: 1 x 000000c0",
      "pixel records' dword +0x18c": "1: 1 x 00000050"}),
    (("{n} pixel inputs, a stage has {STAGE_REGISTERS}", 33, 32),
     {"pixels with more inputs than a stage has": "1 LEFT"}),
    *[(view(shape), {"views made that are not plain 2D": said}) for shape, said in (
        ("", "0"), ((", 1D",), "1: 1 x 1D"), ((", 3D of {} slices", 4), "1: 1 x 3D"),
        ((", array slices {} to {}", 0, 3), "1: 1 x array slices"),
        ((", cube, faces {} to {}", 0, 5), "1: 1 x cube"))],
    (missed(PROGRAM, "0xc0de00000018", ("inside learned commit {base:#x}+{len:#x} given", 5, 6)),
     {"what a wave was not given": "1: 1 x inside learned commit #+# given",
      "waves that read a program's own address": "1 (0 in the scene)",
      "compute programs a wave of which was not given memory": "1: 7",
      "misses inside a learned commit": "1 LEFT"}),
    (("[graphics] resolve: {what}: first made: view heap {} records by root constant: [{}], {more} "
      "more not read (evidence)", DRAWN, "0x5+0x6",
      [[("record {} (root constant {}[{}]) [{}] {state}", 3, 2, 0, dwords, (state,)), "; "]
       for dwords, state in (("0x1 0x2", "host record"), ("0x1 0x2", "tag, not exact"),
                             ("0x1 0x2", "null view"), ("0x1 0x2", "no tag"),
                             ("0x63" + " 0x0" * 7, "no tag"))], 0),
     {"view heap records by root constant (`no tag`: behind seven 0x0 a free-list link, else a "
      "texture's descriptor or other bytes)":
      "1 lines: host record 1, tag, not exact 1, null view 1, no tag 2, 0x0 0x0 0x0 0x0 0x0 0x0 "
      "0x0] no tag 1"}),
    (("{subject}: memory: {why}", DRAWN, ("the view heap {heap}: {why}", "0x5+0x6", "not opened")),
     {"view heaps refused": "1: 1 x #+#: not opened"}),
    (("title exception {code:#x} at {at:#x} that no title handler took", "0x5", "title+0x6"),
     {"title exceptions no handler took (the watchdog's)": "1 LEFT"}),
    (unserved_view(61, "form not taken"),
     {"view creations by method 61 not served (run 334: 54)": "1 (0 in the scene)"}),
    (unserved_view(18, "no resource"),
     {"views by method 18 not served": "1: 1 x no resource",
      "method 18 refused for no resource (none)": "1 LEFT"}),
    (("{}, the longest yet", ("GPU submission to fence value {} ({} command lists) {state}", 5, 1,
                              ("took {} ms", 300))),
     {"the longest GPU submission, ms": "300"}),
    (("GPU submission to fence value {} ({} command lists) {state}", 5, 1,
      ("unfinished after {} ms", 1000)),
     {"GPU submissions unfinished": "1 lines: ms 1000, most 1000"}),
    (("{subject}: memory: {why}", DRAWN,
      [("the buffer {buffer} of root table {parameter} slot {slot} ", "0x5+0x6", 1, 2),
       ("is not whole in the {} regions its waves are given:", 8), " 0x5+0x6"]),
     {"buffers past the most regions, by that number": "1: 1 x 8"}),
    (("[graphics] compute program {program}: host pipeline made in {} ms from {} bytes", 7, 5, 9),
     {"compute pipelines made": "1 lines: ms 5, most 5; bytes 9, most 9"}),
    (("[graphics] frame {}: {made} made, callers {}", 0,
      ["shader resource view 0x1 -> ", ("null view of a 2D texture array",)], "title+0x12"),
     {"null views made (ten)": "1: 1 x 2D texture array"}),
    (("[graphics] resolve: {line} (0 lanes, first draw)",
      ("{subject}: no stop reached", ("compute program {n}", 2185))),
     {"compute programs": "2185 no stop; 1040 1042 1043 not made"}),
    (("learned regions so far: given {}, learned {}, replaced {}, not learnable {}; default-entry "
      "dispatches stopped for memory not given {}; tables {} of {} views, made in {} us, longest "
      "{} us, beside walks of {} us", 1, 2, 3, 4, 0, 5, 6, 7, 8, 9),
     {"learned regions": "given 1, learned 2, replaced 3, not learnable 4, tables 5, views 6, "
      "us 7, longest 8, walks us 9"}),
    (("indirect mesh read at {:#x}{}: counts [{x}, {y}, {z}], ", "0x5", (" after GPU work",), 3, 1,
      1),
     {"indirect mesh reads after GPU work, counts not 0": "1 (0 in the scene)"}),
    (("..., pool twins {} of {:#x} bytes, fed...", 3, "0x600000"),
     {"pool twins, and their bytes": "3, bytes 0x600000"}),
    (("..., no section {no_section}, GPU-written {gpu_written}, spilled...", 0, 65),
     {"pool chunks kept GPU-written (run 334: 65)": "65"}),
    (("{} counted, {} of them 0, the most samples {}, {} not known for a shader stop", 9, 4, 55, 1),
     {"query results":
      "1 lines: counted 9, most 9; zero 4, most 4; most samples 55; not known 1, most 1"}),
    (("the buffer {buffer} of root table {parameter} slot {slot} runs on past the regions given "
      "for it at {at:#x}: {why}", "0x5+0x6", 1, 2, "0x7", "not opened"),
     {"buffers that run on past their regions": "1: 1 x not opened"}),
    (("a texture copy {why}: {copy}", ("refused as CopyForm, {form}", "an invented form"), "x"),
     {"texture copies, by what became of them": "1: 1 x refused as CopyForm, an invented form"}),
    ([DRAWN, (": a draw refused before the host: {:?}", "Marked"),
      (", targets [{}], depth {}, ", "", "none"), "Draw",
      (", after unrecorded calls at list slots {marks:?}", "[75, 61]")],
     {"draws refused before the host": "1: 1 x Marked",
      "list slots before those draws": "1: 1 x [75, 61]"}),
    (("[graphics] replay: a dispatch refused as {:?}: {dispatch}", "Memory", ""),
     {"dispatches refused, first of each": "1: 1 x Memory"}),
    (("[graphics] resolve: description {description}: what its {lanes} store to is not given: "
      "{why}", 4, "pixels", "an invented reason"),
     {"what vertices or pixels store to is not given": "1: 1 x an invented reason"}),
    (("learned commits of draws so far: learned {}, replaced {}, not learnable {}; tables {} of {} "
      "views, {} commits left out, made in {} us, longest {} us", 1, 2, 3, 4, 5, 6, 7, 8),
     {"learned commits of draws": "learned 1, replaced 2, not learnable 3, tables 4, views 5, left "
      "out 6, us 7, longest 8"}),
    (("rows name {}, past the {SLOTS_READ_MOST} slots read of a table: those stay unread",
      ("table {parameter} slot {}", 2, 599), 512),
     {"tables whose rows name slots past the read ones": "1 LEFT"}),
    (compiled_by_dxc("cs_6_0", 9999),
     {"cs_6_0 compiles": "1 lines: ms 9999, most 9999",
      "compiles by DXC of 10 s or more": read_run.NO_LINE}),
    (compiled_by_dxc("cs_6_0", 10000),
     {"cs_6_0 compiles": "1 lines: ms 10000, most 10000",
      "compiles by DXC of 10 s or more": "1 lines: ms 10000, most 10000"}),
    (compiled_by_dxc("ps_6_0", 37000),
     {"ps_6_0 compiles": "1 lines: ms 37000, most 37000",
      "compiles by DXC of 10 s or more": "1 lines: ms 37000, most 37000"}),
    (unserved_view(70, "form not taken"),
     {"views by method 70 not served (run 339: 30)": "1: 1 x form not taken"}),
    (not_known("texture layout {field:#x}'s element order is not known", "0x105"),
     {"layouts and element sizes not known": "1: 1 x texture layout 0x105's element order"}),
    (not_known("the tiled order of {bytes}-byte elements is not known", 12),
     {"layouts and element sizes not known": "1: 1 x the tiled order of 12-byte elements"}),
    (("the texture at {address:#x}: resource {resource:#x} was {by} there {order} the title's last "
      "view by address; given {given}", "0x5", "0x6", ("put in unordered access",), ("before",),
      ("title memory's bytes",)),
     {"textures where both the host and the title may have put texels":
      "1: 1 x put in unordered access there before the title's last view by address; given title "
      "memory's bytes"}),
    (("{subject}: memory: {why}", DRAWN,
      ("the vertex buffer {buffer} at slot {slot}{why}", "0x5+0x6", 1, (": {why}", "not opened"))),
     {"descriptions' `memory:` refusals": "1: 1 x the vertex buffer #+# at slot #: not opened"}),
    *[(("{h:?} {}\\n", re.findall(r"\w+", template)[0], 3),
       {what: "3 LEFT" if how is read_run.hatch_gone else "3"})
      for _, what, how, template, _ in read_run.ROWS
      if how in (read_run.hatch, read_run.hatch_gone)],
]
# A line for each text that starts the scene.
SCENES = (
    ("[graphics] description {description}: a mesh dispatch is refused while it compiles...", 4),
    totals("direct mesh dispatches", "Marked"),
    ("description {}: first made draw: targets [{}], depth {}, {work}, viewport...", 4, "", "none",
     ("mesh groups {} in {} passes", 130, 3)),
    ("[graphics] frame {}: indirect mesh argument at {:#x}: not read", 9, "0x5"),
)


def host_source():
    """The host's code without its test modules and comments, and its string
    literals as written and with each placeholder as `{}`."""
    code, literals = [], set()
    for path in sorted((ROOT / "crates").glob("**/*.rs")):
        if "tests" in path.parts or path.name == "tests.rs":
            continue
        text = path.read_text(encoding="utf-8").split("#[cfg(test)]\nmod ")[0]
        code.append(LITERAL.sub(lambda at: "" if at[0].startswith("/") else at[0], text))
        for literal in LITERAL.finditer(text):
            raw, plain = literal[2], literal[3]
            if plain is not None:
                plain = re.sub(r"\\\n\s*", "", plain).replace('\\"', '"')
            literals.add(raw or plain or "")
    return "\n".join(code), literals | {PLACEHOLDER.sub("{}", text) for text in literals}


def has(literals, text):
    """Whether `text` is one of `literals`, or part of one where `...` says so."""
    part = text.removeprefix("...").removesuffix("...")
    return text in literals if part == text else any(part in literal for literal in literals)


def said(sample, literals):
    """The line `sample` stands for, and its texts that the host has not."""
    if isinstance(sample, list):
        each = [said(part, literals) for part in sample]
        return "".join(line for line, _ in each), [text for _, gone in each for text in gone]
    if not isinstance(sample, tuple):
        return str(sample), []
    text, *values = sample
    pieces = PLACEHOLDER.split(text.removeprefix("...").removesuffix("..."))
    assert len(values) == len(pieces) - 1, sample
    line, gone = pieces[0], [] if has(literals, text) else [text]
    for value, piece in zip(values, pieces[1:]):
        filled, unknown = said(value, literals)
        line += filled + piece
        gone += unknown
    return line, gone


def unknown_names(rows, code, literals):
    """The names `rows`, `(way of reading, template, names)`, look for that
    the host has not: in no literal, or as no name in its code."""
    texts, gone = "\n\0".join(literals), []
    for how, template, names in rows:
        # A hatch's name is in no literal: the host prints its variant.
        names = (*read_run.FIXED.findall(template), *(names if how in LOOKS_FOR_NAMES else ()))
        for name in names:
            # `stage opcode: reason`, where the stage and the opcode's
            # suffixes are put together by the host.
            name = re.sub(r"^(compute|pixel|vertex) ", "", name)
            for part in name.split(": "):
                whole = part.count(" ") > 1
                parts = [part] if whole else re.split(r"[* :]|(?=_(?:e32|e64|sdwa|dpp)$)", part)
                looked = texts if whole else code
                gone += [p for p in parts if not re.fullmatch(r"\d*|0x\w+", p) and p not in looked]
    return gone


class AgainstTheHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code, cls.literals = host_source()

    def gone(self, literals):
        """The texts of every sample that are not in `literals`."""
        samples = (*(line for line, _ in SAMPLES), *SCENES)
        return [text for sample in samples for text in said(sample, literals)[1]]

    def test_every_text_of_the_samples_stands_in_the_hosts_source(self):
        self.assertEqual(self.gone(self.literals), [])

    def test_every_row_reads_the_hosts_line(self):
        for sample, answers in SAMPLES:
            line = said(sample, self.literals)[0]
            for what, answered in answers.items():
                with self.subTest(what):
                    self.assertEqual(answer(what, line, END), answered, line)

    def test_every_template_has_a_sample(self):
        templates = {row[1]: row[3] for row in read_run.ROWS}
        self.assertEqual(len(templates), len(read_run.ROWS), "a label twice")
        sampled = {templates[what] for _, answers in SAMPLES for what in answers}
        self.assertEqual(set(templates.values()) - sampled, {""})

    def test_each_start_of_the_scene_is_read(self):
        self.assertEqual(len(read_run.SCENE), len(SCENES))
        for template, sample in zip(read_run.SCENE, SCENES):
            with mock.patch.object(read_run, "SCENE", (template,)):
                facts, _ = read_run.read([said(sample, self.literals)[0]])
            self.assertEqual(facts["scene"], (1, 0.0, 0), template)

    def test_the_frame_is_read(self):
        facts, _ = read_run.read(["[ab 1.000] " + said(MEMORY, self.literals)[0]])
        self.assertEqual(facts["frame"], 40)

    def test_every_name_the_rows_look_for_stands_in_it_too(self):
        rows = [row[2:] for row in read_run.ROWS]
        self.assertEqual(unknown_names(rows, self.code, self.literals), [])

    def test_every_text_the_ways_of_reading_hold_does_too(self):
        texts = [read_run.END, read_run.NO_STOP, read_run.MADE, read_run.STOPPED,
                 read_run.UNESTABLISHED, read_run.TWO_WORDED, read_run.SURVEY_SWITCH,
                 *read_run.SURVEY_STOPS, "{} totalling {} ms, longest {} ms", "{} KiB", "{:.1} MiB"]
        self.assertEqual([text for text in texts if not has(self.literals, f"...{text}...")], [])

    def test_a_reworded_text_is_found(self):
        for text, new in (
            (" that no title handler took", " nothing took"),
            # Short, or part of another text, or said by a name in the code.
            ("inside an execute", "in an execute"),
            ("draw entries", "entries of draws"),
            ("lowered again", "made again"),
            ("{image:?} not given: {why}", "{image:?} is not given: {why}"),
            (" {name} x{count}", " {name} {count} times"),
            ("the list that failed", "the failed list"),
            ("stops: ", "stop: "),
            ("{why:?} {n}", "{why:?}: {n}"),
        ):
            with self.subTest(text):
                whole = text in self.literals
                literals = {new if literal == text else literal if whole else
                            literal.replace(text, new) for literal in self.literals}
                self.assertNotEqual(self.gone(literals), [])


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
