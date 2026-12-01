# Coding rules

The owner's standing rules for all work in this repository, by people and
agents alike. [AGENTS.md](../AGENTS.md) points every agent session here.
Put these rules in every workflow brief and use them as a lens in every review.

1. **Plan first.** Work out the problem, its edge cases and the data flow
   before writing code.
2. **Clear names, no magic numbers.** Use descriptive names and give every
   constant a name.
3. **Small, focused functions and modules.** Keep it simple and build nothing
   nobody asked for (KISS, YAGNI).
4. **Don't repeat yourself.** Share helpers, but add no premature abstraction.
   See [Reuse](#reuse).
5. **Comments explain why, not what.**
6. **Handle errors and edge cases explicitly.** Fail with context; no silent
   bugs.
7. **Automated tests** for core logic, boundaries and regressions.
8. **Small, focused commits** with clear messages, on a branch, through
   review.
9. **Format and lint always:** `cargo fmt --check` and
   `cargo clippy --all-targets -- -D warnings`.
10. **Validate untrusted input and protect secrets. Profile before you
    optimize.**
11. **Doc comments** on public functions and types.
12. **One style across crates.** Follow the surrounding code.
13. **The simplest data structure** that fits.
14. **Test edge cases and error paths**, not just the happy path.
15. **Refactor as you go.** Remove duplication when you see it, not only at
    the end.
16. **Avoid globals** (statics, atomics). Pass state explicitly where
    practical.
17. **Record significant changes** in commit messages and pull request text.
18. **One responsibility** per function and type.
19. **Memory efficiency as well as speed:** title memory, system RAM and
    VRAM too. Measure before and after (`anaconda-measure`, see AGENTS.md).
20. **Learn from past mistakes.** Read the pitfalls in the handoff file in the
    local work folder (`ANACONDA_WORK`) and
    [Checking your work](#checking-your-work) before you start.
21. **No escape hatches.** A wait, copy, draw or readback that is skipped,
    forced or approximated is counted as a hatch in `anaconda-measure`, and a
    switch that enables one says which phase deletes it. A timeout that
    "lets the frame go on" is a bug that hides other bugs.
22. **Never spin-wait.** Block on an event, fence or condition variable.

## Reuse

Reuse existing code as much as possible. Never add a parallel copy of a path
(for example a second GPU resolve or upload path next to the existing one):
extend the shared helper instead. Every review looks for duplicated logic,
copied shaders or pipelines, and one-off helpers.

**Why:** the project has to stay easy to work on for the long term, not become
a pile of quick speed fixes.

## Checking your work

Checks that past agent jobs in this repository learned the hard way.

- **A number is about the binary that ran.** Check the build's exit status
  (never filter it away with `| grep`) before you copy the exe or report a
  speed. Copy it with `cp -p`, so its file time is its build time; a plain `cp` shows the copy time.
- **A test run proves only what ran.** Run `cargo test --no-fail-fast`, so one
  failing test binary does not hide the rest, and report a narrower run (`-p`,
  `--test`, a name filter) as exactly that. After changing a shared helper,
  run the tests of every caller, not only the one you were fixing.
- **A test of a guard step must fail without it.** For a cache invalidation,
  an eviction, a bound or each rule of a check, remove the step on purpose,
  run the test, watch it fail, then put the step back.
- **A reviewer's explanation is a hypothesis.** Before an hour of building and
  benchmarking on it, test the mechanism the cheapest way, such as the
  assembly of one unit or a grep of the generated code.
- **The checkout is shared.** Other sessions edit and commit here at the same
  time. Before you discard changes in files you did not edit, read the diff
  and the reflog. Format only the files you touched
  (`rustfmt --edition 2021 <files>`), then check that `git status` lists only
  yours: rustfmt also formats every file a `mod x;` line pulls in.
  `cargo fmt --check` changes nothing.
- **Push what you checked.** Note each branch's SHA before a pre-push check
  and push those SHAs (`git push origin <sha>:refs/heads/<branch>`), or check
  again whatever moved.
- **Simulate a rebase as a rebase.** For a branch cut from an older base:
  `git merge-tree --write-tree --merge-base=<old base> origin/main <branch>`.
  A plain merge-tree reports the old line's conflicts as the branch's. When
  several branches will land one after another, check them against each other
  too.
- **A merged pull request is not code on main.** Base every PR of a stack on
  main and say "merge in order" in each body: GitHub merges a PR whose base is
  another PR's branch into that branch. After a merge, check
  `git merge-base --is-ancestor <merge commit> origin/main`.
- **A handoff's "not done" list goes stale.** Jobs keep running after it is
  written. Before you redo a step, list the work-folder outputs newer than the
  handoff (`ls -lt`).

## Before a pull request to main

Check the branch against these rules: split big commits, name constants, add
missing tests and fold duplicates into shared code. Keep that cleanup
behaviour-neutral, and say in the pull request how it was checked.
