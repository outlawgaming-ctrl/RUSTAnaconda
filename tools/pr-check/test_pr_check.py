"""Unit tests for pr_check.py with synthetic pull requests; no network.

    python3 -I tools/pr-check/test_pr_check.py
"""

import base64
import os
import sys
import unittest

# `python -I` leaves the script folder off sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pr_check  # noqa: E402

GOOD_BODY = """What and why.

## Compiled
Yes, with cargo build.

## Unit tested
cargo test -p anaconda-compare.

## Run in game
No.

## Seen by a person
No.
"""

HOOKS = "games/" + "ab" * 32 + "/hooks.toml"
SECRET = "zzforbiddenzz"  # A made-up word that stands in for a denied one.


def pr(title="draw: fewer copies", body=GOOD_BODY, branch="claude/fewer-copies"):
    return {"title": title, "body": body, "head": {"ref": branch, "sha": "headsha"}}


def changed(path, patch="+fn main() {}", status="modified"):
    return {"filename": path, "status": status, "patch": patch}


def run_check(pull=None, files=(), sizes=None, hashes=frozenset(), messages=("draw: fewer copies",)):
    files = list(files)
    if sizes is None:
        sizes = {f["filename"]: 10 for f in files}
    return pr_check.check(pull or pr(), files, sizes, list(messages), hashes)


class PathRules(unittest.TestCase):
    def test_clean_source_passes(self):
        self.assertEqual(run_check(files=[changed("crates/input/src/lib.rs"), changed(HOOKS)]), [])

    def test_game_files_and_outputs_fail(self):
        for path in (
            "a.xvc", "disc/Game.ISO", "pkg.msixvc", "frames/f1.png", "run.log",
            "out.trace", "x.gen.rs", "tools/game.exe", "generated/src/lib.rs",
            "crates/x/generated/a.rs", "captures/a.txt", "saves/slot1",
            "games/" + "ab" * 32 + "/tests/t/expected/f.txt",
        ):
            with self.subTest(path=path):
                self.assertTrue(pr_check.path_problems(path), path)

    def test_docs_png_and_nested_input_crate_pass(self):
        self.assertEqual(pr_check.path_problems("docs/img/layout.png"), [])
        self.assertEqual(pr_check.path_problems("crates/input/src/pad.rs"), [])

    def test_games_paths(self):
        good = ["games/README.md", HOOKS, "games/" + "ab" * 32 + "/tests/boot/test.toml"]
        bad = [
            "games/" + "ab" * 31 + "/hooks.toml",  # short hash
            "games/" + "AB" * 32 + "/hooks.toml",  # upper case
            "games/" + "ab" * 32 + "/notes.txt",
            "games/some-title/hooks.toml",
            "games/" + "ab" * 32 + "/hooks.toml.bak",
        ]
        for path in good:
            self.assertEqual(pr_check.path_problems(path), [], path)
        for path in bad:
            self.assertTrue(pr_check.path_problems(path), path)

    def test_removed_bad_file_passes(self):
        self.assertEqual(run_check(files=[changed("a.xvc", patch=None, status="removed")], sizes={}), [])

    def test_too_many_files_fails(self):
        files = [changed(f"crates/x/f{i}.rs") for i in range(pr_check.API_FILE_LIMIT)]
        self.assertTrue(any("files" in p for p in run_check(files=files)))

    def test_too_many_commits_fails(self):
        messages = ["x"] * pr_check.API_COMMIT_LIMIT
        self.assertTrue(any("commits" in p for p in run_check(messages=messages)))


class SizeRule(unittest.TestCase):
    def test_limit_is_inclusive(self):
        path = "crates/x/data.bin"
        at = run_check(files=[changed(path)], sizes={path: pr_check.MAX_FILE_BYTES})
        over = run_check(files=[changed(path)], sizes={path: pr_check.MAX_FILE_BYTES + 1})
        self.assertEqual(at, [])
        self.assertEqual(len(over), 1)
        self.assertIn("byte limit", over[0])

    def test_unknown_size_fails_closed(self):
        self.assertIn("size unknown", run_check(files=[changed("a.rs")], sizes={})[0])

    def test_blob_without_size_fails_closed(self):
        tree = {"truncated": False, "tree": [{"path": "a.rs", "type": "blob"}]}
        _, files, sizes, _ = pr_check.fetch(Main.fake_get(None, [changed("a.rs")], tree=tree), "o/r", "7")
        self.assertIn("size unknown", run_check(files=files, sizes=sizes)[0])


class PatchRule(unittest.TestCase):
    def test_missing_patch_fails(self):
        for path in ("crates/x/dump.bin", "crates/x/tables.rs"):
            with self.subTest(path=path):
                problems = run_check(files=[changed(path, patch=None)])
                self.assertEqual(len(problems), 1, problems)
                self.assertIn("no diff", problems[0])

    def test_large_text_is_checked_in_full(self):
        clean = dict(changed("crates/x/tables.rs", patch=None), **{pr_check.FULL_TEXT: "pub const A: u8 = 1;"})
        self.assertEqual(run_check(files=[clean]), [])
        secret = dict(changed("crates/x/tables.rs", patch=None), **{pr_check.FULL_TEXT: f"// {SECRET}"})
        problems = run_check(files=[secret], hashes=WordRule.HASHES)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("text of crates/x/tables.rs", problems[0])

    def test_non_text_without_patch_fails(self):
        binary = dict(changed("crates/x/dump.bin", patch=None), **{pr_check.FULL_TEXT: None})
        self.assertIn("not UTF-8 text", run_check(files=[binary])[0])

    def test_doc_image_and_unchanged_rename_pass(self):
        rename = dict(changed("crates/x/b.rs", patch=None, status="renamed"), changes=0)
        self.assertEqual(run_check(files=[changed("docs/img/a.png", patch=None), rename]), [])


class BodyRule(unittest.TestCase):
    def test_good_body_passes(self):
        self.assertEqual(pr_check.section_problems(GOOD_BODY), [])

    def test_missing_or_empty_body(self):
        for body in (None, "", "   \n"):
            self.assertEqual(len(pr_check.section_problems(body)), 1)

    def test_missing_section(self):
        body = GOOD_BODY.replace("## Run in game\nNo.\n", "")
        self.assertEqual(pr_check.section_problems(body), ["body lacks the section heading '## Run in game'"])

    def test_empty_section_and_template_comment(self):
        body = GOOD_BODY.replace("## Compiled\nYes, with cargo build.", "## Compiled\n<!-- what was built -->\n")
        self.assertEqual(pr_check.section_problems(body), ["body section 'Compiled' is empty"])

    def test_heading_level_case_and_colon(self):
        body = GOOD_BODY.replace("## Unit tested", "### unit tested:")
        self.assertEqual(pr_check.section_problems(body), [])

    def test_inline_mention_is_not_a_heading(self):
        body = "Compiled: yes. Unit tested: yes. Run in game: no. Seen by a person: no."
        self.assertEqual(len(pr_check.section_problems(body)), 4)


class WordRule(unittest.TestCase):
    HASHES = frozenset({pr_check.word_hash(SECRET)})

    def test_hash_is_of_lowercased_word(self):
        self.assertEqual(pr_check.word_hash("AbC"), pr_check.word_hash("abc"))

    def test_each_place_is_checked(self):
        places = {
            "title": run_check(pull=pr(title=f"fix {SECRET.upper()}"), hashes=self.HASHES),
            "body": run_check(pull=pr(body=GOOD_BODY + f"\nAbout {SECRET}."), hashes=self.HASHES),
            "branch name": run_check(pull=pr(branch=f"claude/{SECRET}-fix"), hashes=self.HASHES),
            "path": run_check(files=[changed(f"crates/{SECRET}/a.rs")], hashes=self.HASHES),
            "added lines": run_check(files=[changed("a.rs", patch=f"+// {SECRET}_mode")], hashes=self.HASHES),
            "commit message": run_check(messages=["ok", f"fix\n\nfor {SECRET}"], hashes=self.HASHES),
        }
        for place, problems in places.items():
            with self.subTest(place=place):
                self.assertEqual(len(problems), 1, problems)
                self.assertTrue(problems[0].startswith(place), problems)
                # The path is named so the author can find the file; any
                # other message never repeats the word.
                if place != "path":
                    self.assertNotIn(SECRET, problems[0])

    def test_removed_and_context_lines_are_not_checked(self):
        patch = f"--- a/a.rs\n+++ b/a.rs\n-// {SECRET}\n // {SECRET}\n+// clean"
        self.assertEqual(run_check(files=[changed("a.rs", patch=patch)], hashes=self.HASHES), [])

    def test_part_of_a_word_does_not_match(self):
        self.assertEqual(run_check(pull=pr(title=f"{SECRET}x"), hashes=self.HASHES), [])


class HashList(unittest.TestCase):
    def test_parse(self):
        digest = "0" * 64
        self.assertEqual(pr_check.load_hashes(f"# note\n\n{digest}  # trailing\n"), {digest})

    def test_malformed_line_is_an_error(self):
        for line in ("0" * 63, "A" * 64, "plainword"):
            with self.assertRaises(pr_check.CheckError):
                pr_check.load_hashes(line)

    def test_committed_list_is_valid(self):
        with open(pr_check.HASH_LIST, encoding="utf-8") as handle:
            pr_check.load_hashes(handle.read())


class Main(unittest.TestCase):
    ENV = {"GITHUB_TOKEN": "t", "GITHUB_REPOSITORY": "o/r", "PR_NUMBER": "7"}

    def fake_get(self, files, tree=None, pull=None):
        tree = tree if tree is not None else {
            "truncated": False,
            "tree": [{"path": f["filename"], "type": "blob", "size": 5} for f in files],
        }

        def get(path):
            if path.endswith("/pulls/7"):
                return pull if pull is not None else pr()
            if "/files?" in path:
                return files if path.endswith("page=1") else []
            if "/commits?" in path:
                return [{"commit": {"message": "draw: fewer copies"}}] if path.endswith("page=1") else []
            if "/git/trees/headsha" in path:
                return tree
            raise AssertionError(path)

        return get

    def quiet_main(self, env, get):
        stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")
        try:
            return pr_check.main(env, get)
        finally:
            sys.stdout.close()
            sys.stdout = stdout

    def test_clean_pr_exits_0(self):
        self.assertEqual(self.quiet_main(self.ENV, self.fake_get([changed("a.rs")])), 0)

    def test_problem_exits_1(self):
        self.assertEqual(self.quiet_main(self.ENV, self.fake_get([changed("a.xvc")])), 1)

    def test_api_failure_fails_closed(self):
        def broken(path):
            raise pr_check.CheckError("HTTP 500")

        self.assertEqual(self.quiet_main(self.ENV, broken), 2)

    def test_truncated_tree_fails_closed(self):
        get = self.fake_get([changed("a.rs")], tree={"truncated": True, "tree": []})
        self.assertEqual(self.quiet_main(self.ENV, get), 2)

    def test_unexpected_api_shape_fails_closed(self):
        self.assertEqual(self.quiet_main(self.ENV, self.fake_get([], pull={"message": "Not Found"})), 2)
        self.assertEqual(self.quiet_main(self.ENV, lambda path: {"message": "bad"} if "files" in path else pr()), 2)
        commits_bad = self.fake_get([])

        def get(path):
            return [{"sha": "no commit object"}] if "/commits?" in path else commits_bad(path)

        self.assertEqual(self.quiet_main(self.ENV, get), 2)

    def blob_get(self, files, blobs, sizes=None):
        """A fake API whose tree holds `files` with blob shas, and whose
        blobs endpoint serves `blobs` (sha -> bytes); records blob reads."""
        sizes = sizes or {}
        tree = {
            "truncated": False,
            "tree": [
                {"path": f["filename"], "type": "blob", "size": sizes.get(f["filename"], 5), "sha": "sha-" + f["filename"].replace("/", "-")}
                for f in files
            ],
        }
        base = self.fake_get(files, tree=tree)
        reads = []

        def get(path):
            if "/git/blobs/" in path:
                sha = path.rsplit("/", 1)[1]
                reads.append(sha)
                return {"encoding": "base64", "content": base64.b64encode(blobs[sha]).decode()}
            return base(path)

        return get, reads

    def test_large_text_file_is_read_and_checked(self):
        files = [changed("crates/x/tables.rs", patch=None)]
        get, reads = self.blob_get(files, {"sha-crates-x-tables.rs": b"pub const A: u8 = 1;\n"})
        self.assertEqual(self.quiet_main(self.ENV, get), 0)
        self.assertEqual(reads, ["sha-crates-x-tables.rs"])

    def test_large_binary_file_fails(self):
        files = [changed("crates/x/tables.rs", patch=None)]
        get, _ = self.blob_get(files, {"sha-crates-x-tables.rs": b"\xff\xfe\x00binary"})
        self.assertEqual(self.quiet_main(self.ENV, get), 1)

    def test_files_with_a_patch_or_over_the_limit_are_not_read(self):
        files = [changed("a.rs"), changed("crates/x/big.rs", patch=None)]
        get, reads = self.blob_get(files, {}, sizes={"crates/x/big.rs": pr_check.MAX_FILE_BYTES + 1})
        self.assertEqual(self.quiet_main(self.ENV, get), 1)
        self.assertEqual(reads, [])

    def test_api_cannot_supply_the_full_text(self):
        # A file list entry that already carries the key is not trusted.
        planted = dict(changed("crates/x/dump.bin", patch=None), **{pr_check.FULL_TEXT: "clean"})
        get, _ = self.blob_get([planted], {"sha-crates-x-dump.bin": b"\xff\x00"})
        self.assertEqual(self.quiet_main(self.ENV, get), 1)

    def test_fetch_drops_a_planted_full_text_it_did_not_read(self):
        planted = dict(changed("crates/x/big.rs", patch=None), **{pr_check.FULL_TEXT: "clean"})
        get, reads = self.blob_get([planted], {}, sizes={"crates/x/big.rs": pr_check.MAX_FILE_BYTES + 1})
        _, files, _, _ = pr_check.fetch(get, "o/r", "7")
        self.assertEqual(reads, [])
        self.assertNotIn(pr_check.FULL_TEXT, files[0])

    def test_bad_blob_response_fails_closed(self):
        files = [changed("crates/x/tables.rs", patch=None)]
        base = self.fake_get(files, tree={"truncated": False, "tree": [{"path": "crates/x/tables.rs", "type": "blob", "size": 5, "sha": "s"}]})

        def get(path):
            return {"message": "Not Found"} if "/git/blobs/" in path else base(path)

        self.assertEqual(self.quiet_main(self.ENV, get), 2)

    def test_log_safe_escapes_control_characters(self):
        self.assertEqual(pr_check.log_safe("a\n::error::x\r\x1b"), "a\\n::error::x\\r\\x1b")
        self.assertEqual(pr_check.log_safe("crates/x/a.rs"), "crates/x/a.rs")

    def test_missing_environment_fails_closed(self):
        self.assertEqual(self.quiet_main({}, self.fake_get([])), 2)


if __name__ == "__main__":
    unittest.main()
