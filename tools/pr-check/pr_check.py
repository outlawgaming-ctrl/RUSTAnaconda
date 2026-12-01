"""Pull request data check: turns DATA-RULES.md into a red check.

The workflow runs this file from the base commit, so a pull request cannot
change the check that judges it. It reads the pull request only through the
GitHub API and never runs its code.

    python3 -I tools/pr-check/pr_check.py

Needs GITHUB_TOKEN, GITHUB_REPOSITORY and PR_NUMBER; GITHUB_API_URL is
optional. Exit 0: clean. Exit 1: rule problems, listed. Exit 2: the check
could not run (API failure, bad hash list); it fails closed.

Standard library only, so it runs on a bare runner with `python -I`.
"""

import base64
import binascii
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request

# Over this size a changed file fails: real source in this repo stays far
# below it, while game bytes, captures and generated code do not.
MAX_FILE_BYTES = 1024 * 1024

# GitHub lists at most this many files of a pull request; past it the list
# is cut and the check cannot see every path.
API_FILE_LIMIT = 3000
FILES_PER_PAGE = 100
# The same for commits: the API lists at most 250 of a pull request.
API_COMMIT_LIMIT = 250

HASH_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "denied-word-hashes.txt")

# The body sections AGENTS.md asks for under "Say what was checked".
REQUIRED_SECTIONS = ("Compiled", "Unit tested", "Run in game", "Seen by a person")

# Game data by file type (DATA-RULES.md "Never in git", mirrored in
# .gitignore): game files and packages, extracted assets, built binaries,
# captures, logs and traces.
DENIED_SUFFIXES = (
    ".xvc", ".msixvc", ".xvd", ".xsp", ".iso", ".pak", ".data", ".img",
    ".zip", ".7z", ".rar",
    ".dds", ".bk2", ".bik", ".wav", ".ogg", ".opus", ".wem", ".bnk",
    ".dxil", ".dxbc", ".cso", ".spv", ".rdc", ".wpix",
    ".exe", ".dll", ".so", ".pdb",
    ".png", ".log", ".trace",
    ".gen.rs",
)

# Folders of game files, generated code or run output at the repo root, as
# in .gitignore (crates/input is a real crate, so these are root-only).
DENIED_ROOT_DIRS = (
    "game-data", "gamedata", "input", "generated", "gen", "out", "extracted",
    "assets", "build-game", "dist", "captures", "runs", "recordings", "saves",
    "dumps", "shader-dumps", "baselines",
)

# Folders denied at any depth: generated Rust and expected test frames.
DENIED_ANY_DIRS = ("generated", "expected", "target")

# Documentation images are ours; .gitignore allows them too.
ALLOWED_PNG_PREFIX = "docs/"

# games/ holds only its README, per-game hooks and regression test scripts
# (DATA-RULES.md "What per-game config may be in git" and "Tests").
GAMES_PATH = re.compile(
    r"games/(README\.md|[0-9a-f]{64}/hooks\.toml|[0-9a-f]{64}/tests/[A-Za-z0-9_-]+/test\.toml)"
)

HEX_HASH = re.compile(r"[0-9a-f]{64}")
WORD = re.compile(r"[a-z0-9]+")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


class CheckError(Exception):
    """The check could not run; the caller fails closed."""


def load_hashes(text):
    """Parses the hash list: one lowercase SHA-256 per line, `#` comments.

    A malformed line is an error rather than skipped, so a typo cannot
    silently drop a word from the check.
    """
    hashes = set()
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if not HEX_HASH.fullmatch(line):
            raise CheckError(f"hash list line {number} is not a lowercase SHA-256 hex digest")
        hashes.add(line)
    return hashes


def word_hash(word):
    return hashlib.sha256(word.lower().encode("utf-8")).hexdigest()


def is_doc_image(path):
    """Documentation images are the only binary files the repo takes."""
    lower = path.lower()
    return lower.startswith(ALLOWED_PNG_PREFIX) and lower.endswith(".png")


def path_problems(path):
    """Returns the data-rule problems of one added or changed path."""
    lower = path.lower()
    problems = []
    if lower.startswith("games/") and not GAMES_PATH.fullmatch(path):
        problems.append(
            f"{path}: games/ may hold only games/<64 lowercase hex>/hooks.toml "
            "(and README.md, tests/<name>/test.toml)"
        )
    suffix = next((s for s in DENIED_SUFFIXES if lower.endswith(s)), None)
    if suffix and not (suffix == ".png" and is_doc_image(path)):
        problems.append(f"{path}: {suffix} files are game data or run output")
    folders = lower.split("/")[:-1]
    folder = next((d for d in folders if d in DENIED_ANY_DIRS), None)
    if folder is None and folders and folders[0] in DENIED_ROOT_DIRS:
        folder = folders[0]
    if folder:
        problems.append(f"{path}: {folder}/ folders hold generated code or run output")
    return problems


def added_lines(patch):
    """Lines a unified diff adds, without the `+` marker."""
    return [
        line[1:]
        for line in (patch or "").splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]


def section_problems(body):
    """Checks that each required section heading exists and has text under it."""
    if not body or not body.strip():
        return ["pull request body is empty; it needs the sections " + ", ".join(REQUIRED_SECTIONS)]
    sections = {}
    current = None
    for line in HTML_COMMENT.sub("", body).splitlines():
        heading = HEADING.match(line)
        if heading:
            current = heading.group(1).strip().rstrip(":").lower()
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    problems = []
    for name in REQUIRED_SECTIONS:
        text = sections.get(name.lower())
        if text is None:
            problems.append(f"body lacks the section heading '## {name}'")
        elif not "".join(text).strip():
            problems.append(f"body section '{name}' is empty")
    return problems


def word_problems(where, text, hashes):
    """Flags words whose hash is on the list, without printing the word."""
    if not hashes:
        return []
    hits = sorted({w for w in WORD.findall((text or "").lower()) if word_hash(w) in hashes})
    return [f"{where}: contains a denied word (sha256 {word_hash(w)[:12]}...)" for w in hits]


# Key under which `fetch` puts the whole head-commit text of a file whose
# patch GitHub left out. It is not an API field, so the API cannot set it.
FULL_TEXT = "pr_check_full_text"


def needs_full_text(f):
    """Whether a changed file's added text is missing from its patch: GitHub
    leaves the patch out for binary files and very large diffs."""
    return (
        f.get("status") != "removed"
        and f.get("patch") is None
        and f.get("changes") != 0
        and not is_doc_image(f["filename"])
    )


def blob_text(get, repo, sha):
    """The blob's content as UTF-8 text, or None when it is not text."""
    blob = get(f"/repos/{repo}/git/blobs/{sha}")
    if not isinstance(blob, dict) or blob.get("encoding") != "base64" or not isinstance(blob.get("content"), str):
        raise CheckError(f"GitHub API returned no base64 content for blob {sha}")
    try:
        raw = base64.b64decode(blob["content"], validate=False)
    except (binascii.Error, ValueError) as error:
        raise CheckError(f"blob {sha} is not valid base64: {error}") from error
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def check(pr, files, sizes, messages, hashes):
    """Applies every rule to one pull request; returns the problem list.

    `pr` is the API pull request object, `files` the API file list,
    `sizes` maps a path at the head commit to its byte size and `messages`
    are the commit messages (they stay in main's history after a merge).
    """
    problems = section_problems(pr.get("body"))
    if len(messages) >= API_COMMIT_LIMIT:
        problems.append(f"pull request has {API_COMMIT_LIMIT} or more commits; the API cannot list them all")
    for number, message in enumerate(messages, 1):
        problems += word_problems(f"commit message {number}", message, hashes)
    problems += word_problems("title", pr.get("title"), hashes)
    problems += word_problems("body", pr.get("body"), hashes)
    problems += word_problems("branch name", pr.get("head", {}).get("ref"), hashes)
    if len(files) >= API_FILE_LIMIT:
        problems.append(f"pull request changes {API_FILE_LIMIT} or more files; the API cannot list them all")
    for f in files:
        path = f["filename"]
        if f.get("status") == "removed":
            continue  # Removing a file can only help.
        problems += path_problems(path)
        problems += word_problems(f"path {path}", path, hashes)
        problems += word_problems(f"added lines of {path}", "\n".join(added_lines(f.get("patch"))), hashes)
        if needs_full_text(f):
            # GitHub leaves the patch out for binary files and very large
            # diffs. `fetch` then reads the whole file at the head commit:
            # text is checked in full, and anything else cannot be checked,
            # so it fails.
            text = f.get(FULL_TEXT)
            if text is None:
                problems.append(f"{path}: no diff from the API and not UTF-8 text, so it cannot be checked")
            else:
                problems += word_problems(f"text of {path}", text, hashes)
        size = sizes.get(path)
        if not isinstance(size, int):
            problems.append(f"{path}: size unknown at the head commit")
        elif size > MAX_FILE_BYTES:
            problems.append(f"{path}: {size} bytes is over the {MAX_FILE_BYTES} byte limit")
    return problems


def api_getter(api, token):
    """Returns get(path) -> decoded JSON; any failure raises CheckError."""

    def get(path):
        request = urllib.request.Request(
            api + path,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "pr-data-check",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise CheckError(f"GitHub API request {path} failed: {error}") from error

    return get


def fetch(get, repo, number):
    """Reads the pull request, its files, the head commit's blob sizes and
    the commit messages."""
    pr = get(f"/repos/{repo}/pulls/{number}")
    if not isinstance(pr, dict) or "head" not in pr:
        raise CheckError("GitHub API returned no pull request")
    files = []
    page = 1
    while True:
        batch = get(f"/repos/{repo}/pulls/{number}/files?per_page={FILES_PER_PAGE}&page={page}")
        if not isinstance(batch, list):
            raise CheckError("GitHub API returned no file list")
        files += batch
        if len(batch) < FILES_PER_PAGE or len(files) >= API_FILE_LIMIT:
            break
        page += 1
    messages = []
    page = 1
    while True:
        batch = get(f"/repos/{repo}/pulls/{number}/commits?per_page={FILES_PER_PAGE}&page={page}")
        if not isinstance(batch, list):
            raise CheckError("GitHub API returned no commit list")
        messages += [c["commit"]["message"] for c in batch]
        if len(batch) < FILES_PER_PAGE or len(messages) >= API_COMMIT_LIMIT:
            break
        page += 1
    tree = get(f"/repos/{repo}/git/trees/{pr['head']['sha']}?recursive=1")
    if not isinstance(tree, dict) or tree.get("truncated") or "tree" not in tree:
        raise CheckError("GitHub API returned no complete tree of the head commit")
    blobs = {e["path"]: e for e in tree["tree"] if e.get("type") == "blob"}
    sizes = {path: e.get("size") for path, e in blobs.items()}
    for f in files:
        f.pop(FULL_TEXT, None)
        entry = blobs.get(f.get("filename"))
        size = sizes.get(f.get("filename"))
        # Only files within the size limit are read: a larger one fails on
        # size anyway, and reading it would cost the runner for nothing.
        if needs_full_text(f) and entry and isinstance(size, int) and size <= MAX_FILE_BYTES:
            f[FULL_TEXT] = blob_text(get, repo, entry.get("sha"))
    return pr, files, sizes, messages


def log_safe(text):
    """Escapes control characters, such as newlines in a file name, so
    pull request text cannot start a log line that the runner reads as a
    workflow command (`::error::` and the like)."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def main(environ, get=None):
    """Runs the check; returns the process exit code."""
    try:
        missing = [k for k in ("GITHUB_TOKEN", "GITHUB_REPOSITORY", "PR_NUMBER") if not environ.get(k)]
        if missing:
            raise CheckError("missing environment: " + ", ".join(missing))
        with open(HASH_LIST, encoding="utf-8") as handle:
            hashes = load_hashes(handle.read())
        if get is None:
            get = api_getter(environ.get("GITHUB_API_URL", "https://api.github.com"), environ["GITHUB_TOKEN"])
        problems = check(*fetch(get, environ["GITHUB_REPOSITORY"], environ["PR_NUMBER"]), hashes)
    except (CheckError, OSError, KeyError, TypeError) as error:
        print(f"pr-check could not run, failing closed: {log_safe(str(error))}")
        return 2
    if problems:
        print("pr-check found problems (see DATA-RULES.md and AGENTS.md):")
        for problem in problems:
            print(f"  - {log_safe(problem)}")
        return 1
    print("pr-check: no problems")
    return 0


if __name__ == "__main__":
    sys.exit(main(os.environ))
