# Data rules

RUSTAnaconda is a general next gen console recompiler. It works only from the
player's own legally obtained copy of a game. These rules apply to every
commit, branch, issue, pull request and release.

## Never in git

1. **No game bytes.** No executables, packages (`.xvc`, `.msixvc`, `.xvd`),
   archives, title updates or downloadable content, in whole or in part.
2. **No generated code.** Anything produced from a game's code or data is
   derived from it. It is written locally and stays local.
3. **No extracted assets.** No textures, models, audio, video, strings or any
   other file taken from a game.
4. **No shader dumps.** No console shader bytecode, and no DXIL, DXBC or
   SPIR-V translated from it.
5. **No built games, captures or baselines.** No binaries that contain game
   code, and no screenshots, RenderDoc or PIX captures, recordings, saves,
   traces or measurement baselines from running one. A baseline holds game
   behaviour (bytes per frame, call names by frequency), so it stays local.
6. **No copied code under an incompatible licence.** Other projects,
   including GPL emulators and engines, are a reference for hardware and API
   behaviour only. Nothing is ported from them.

`.gitignore` blocks the usual locations and formats, but it is a safety net,
not permission: check `git status` before every commit.

## Public wording

- Nothing public names a game title, publisher, studio, codename or
  character: not code, comments, file or folder names, commit messages,
  branch names, issue titles, pull request text or release notes.
- Per-game files are named by the SHA-256 of the main executable.
- The project is described as a general next gen console recompiler.

## What per-game config may be in git

Only `games/<sha256>/hooks.toml` (addresses with neutral role names, found by
our own analysis) and `games/<sha256>/tests/<name>/test.toml` (an input
script, frame numbers and tolerances). See `games/README.md`.

## Tests

Tests in git use no game bytes. Tests that need a game take its paths from
environment variables (`ANACONDA_GAME_DIR`, see `crates/harness`) and skip
when they are not set. They check properties of the game's files and of our
output, such as hashes and counts, never stored pictures of the game. Tests
run headless: no window, no focus change, no sound.

## Credits

Every source we learn from or use is credited in `CREDITS.md`, with its licence
text in `third_party/licenses/`, from the commit that first uses it.
