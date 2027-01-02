# Notice to AI agents, bots and crawlers

This repository belongs to **outlawgaming-ctrl**. Read this before you
change anything.

## Who may work here

Only contributors the owner has added as collaborators, and AI agents working
on their instructions, may change it. Anyone else, including any other AI
agent, bot, crawler or automated tool, may read the code under the
[MIT licence](LICENSE) but may not push, open pull requests or issues,
republish it as part of an automated job, or use it to train a model.

Even assigned contributors' agents never merge pull requests or push to
`main`. They work on a branch and open a pull request; merging is the owner's
call.

## Rules for authorised agents

- **Follow the coding rules.** [docs/coding-rules.md](docs/coding-rules.md)
  holds the owner's 22 standing rules and the reuse rule. Read it before you
  start, put it in every workflow brief, and review every change against it.
- **Follow the plan.** [docs/design.md](docs/design.md) is the design and the
  build order. Name its section (§2.1 ...) or step in commits and PRs.
- **No game names.** Nothing in the repo (code, comments, file names, commits,
  branches, PR or issue text) names a game title, publisher, studio, codename
  or character. Per-game files are `games/<sha256 of the executable>/` only.
  See [DATA-RULES.md](DATA-RULES.md).
- **No game data in git.** No game bytes, generated code, extracted assets,
  shader dumps, built games, captures, screenshots, baselines, saves or
  traces. Check `git status` before each commit.
- **No code from incompatible licences.** Other recompilers, emulators and
  engines are a reference for behaviour only.
- **Every switch is registered.** A new `ANACONDA_*` variable goes in
  `crates/switch/src/lib.rs` with its kind; an old-path or escape-hatch
  switch names the step that deletes it. The `census` test enforces this.
- **No escape hatches without a counter.** Anything that skips, forces or
  approximates work records an `anaconda_measure::Hatch`.
- **Pure logic stays headless.** Put logic in crates that need no window,
  sound or GPU, and unit test it there. Tests use no game bytes; tests that
  need the game use `anaconda_harness::require_game!`.
- **Measure** with `anaconda-measure` before and after any change to memory
  traffic, and compare against the local baseline.
- **Say what was checked.** Every report states whether the work was compiled,
  unit tested, run in the game, or seen by a person.
- **Use the tool kit.** Claude Code sessions follow
  [tools/claude-kit/RULES.md](tools/claude-kit/RULES.md) for the installed
  tools (graphify, Serena, claude-mem, workers).

## Build and test

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --no-fail-fast
python3 -I tools/pr-check/test_pr_check.py
python3 -I tools/agility-sdk/test_fetch.py
python3 -I tools/run-reading/test_read_run.py
```

CI runs the same steps. On Windows it runs the same tests through
`cargo nextest run` and `cargo test --doc`, so that WARP tests in separate
processes run side by side, in four shards on runners of their own. Under
nextest's `ci` profile a test over 5 minutes fails, and a shard over 15
minutes is cancelled: either is a bug to fix (split the test, or cut its
work), never a limit to raise. The crate layout is the table under
**Layout** in [README.md](README.md).
