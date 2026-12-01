# Claude Code kit rules for RUSTAnaconda

How sessions and headless workers in this repository use the kit in `tools/claude-kit`. [AGENTS.md](../../AGENTS.md)
points here. The owner's coding rules stay in one place, [docs/coding-rules.md](../../docs/coding-rules.md): the
rules below add the tooling on top and never replace them. `$KIT_DIR` is `tools/claude-kit` in the checkout;
the install also writes `KIT_DIR` and `REPO_DIR` into `~/.claude/settings.json`.

## Every session

1. The cloud Setup script ran the install before you started; its log is `/tmp/claude-kit-setup.log`. If that log is
   missing or ends with a FAIL, run `bash $KIT_DIR/install-all.sh` and read its FAIL lines. Plugins and MCP servers
   it adds load only in sessions started after it. In the session that ran it, use a Skill by reading its SKILL.md
   (`find ~/.claude/plugins/cache -path '*skills/<name>/SKILL.md'`), and hand Serena or claude-mem work to a worker.
2. Work in the checkout (`$REPO_DIR`; Serena is pinned there). Run `graphify update .` there before you explore.
3. Invoke the task-observer skill and run its session-start scan:
   `bash ~/.claude/skills/task-observer/scripts/session-start-scan.sh $SHARED_DIR/task-observer`.
4. At the end of a session: `bash $KIT_DIR/claude-mem-save.sh`, then update the handoff file in the local work folder
   (`ANACONDA_WORK`, coding rule 20).
- Call scripts as `bash x.sh` / `python3 x.py` (mounted folders can drop the execute bit).
- After any change to the kit: `bash $KIT_DIR/check-tools.sh --worker` (expect 0 FAIL).

## Repository rules

- Read [AGENTS.md](../../AGENTS.md), [docs/coding-rules.md](../../docs/coding-rules.md) (22 rules, the reuse rule and
  "Checking your work") and [DATA-RULES.md](../../DATA-RULES.md) before you start. Put all three in every worker brief
  and review every diff against them.
- Work on a branch and open a pull request. Never push to `main`, never merge: merging is the owner's call. Name the
  [docs/design.md](../../docs/design.md) section or build step in each commit and PR.
- No game names, and no game data, generated code, captures, screenshots, baselines, saves, traces, zips or keys in
  git. `graphify-out/` and `.serena/` stay out of git too (ignored and refused by the pre-commit hook).
- Before a PR: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --no-fail-fast` and
  `python3 -I tools/pr-check/test_pr_check.py`. The PR body says what was compiled, unit tested, run in the game, or
  seen by a person.
- Other sessions work in this repository at the same time: keep PRs small and touch only your own branch.
- Notes and reports that should outlive the session go in `$SHARED_DIR` (the project's shared folder), never in git.

## Tools

- **graphify, two ways.**
  - *Graphify cloud* (the claude.ai connector, tools such as `query_graph`, `affected`, `shortest_path`,
    `get_node`, `get_pr_impact`): the hosted graph of the indexed repository, rebuilt on each push. Use it first for
    questions about code that is on GitHub: what a change breaks (`affected`), how two systems connect, and the
    impact of a pull request. It does not see your unpushed edits, and it does not reach headless workers.
  - *Local CLI* (`graphify update .`, then `graphify explain <symbol or file>`, `graphify path <A> <B>`, or
    `graphify query` with a pointed question naming a function or file): the graph of your working tree, built
    offline from code only (`GRAPHIFY_BACKEND=none`). Use it for your own branch and in every worker.
  - Ask a graph before grepping or opening big files, and update the local one after every commit, pull or rebase.
- **Serena** (MCP, tools interface): find_symbol, find_referencing_symbols, get_symbols_overview,
  replace_symbol_body, over rust-analyzer. graphify finds the file or system, Serena then finds the exact symbol.
  Plain Edit only for small in-line changes and files Serena can't parse. If only serena_repl shows, the install is
  broken: fix it first.
- **claude-mem**: search it before re-investigating anything. Its smart_search/smart_outline are not for code: use
  Serena.
- **Context7** (MCP): current docs for a crate or library (wgpu, windows-rs, ...) before guessing its API. Its key
  lives only in `CONTEXT7_API_KEY`.
- **superpowers**: brainstorming, writing-plans, using-git-worktrees, subagent-driven-development,
  test-driven-development, verification-before-completion, systematic-debugging; requesting-code-review for the final
  review. These carry out coding rules 1, 7 and 14.
- **ponytail**: the smallest complete change (rules 3 and 4); a ponytail review on each worker's diff and on the
  final diff of a PR.
- **Caveman**: on for sub-agents and workers only. Replies to the owner stay in full sentences.
- **rtk**: compacts git status, git log and ls only; reads, greps, diffs, `cargo test`, `cargo clippy` and builds stay
  exact. If an output looks cut, re-run it as `rtk bypass <command>`. Write `git --no-pager log ...` when you need
  the log exact.
- **MarkItDown**: convert uploaded PDF, Word, Excel or PowerPoint files with `markitdown <file>` before reading them.
- **impeccable**: web/UI pages only (reports, artifacts). **SkillsMP**: find a skill for a new kind of job.
- **claude-code-setup**: run "recommend Claude Code automations for this project" when the setup is reviewed or a
  new stack arrives; adopt only what the other tools don't already cover.
- **task-observer**: log each correction, tool clash or slow rule with its new-observation.sh into
  `$SHARED_DIR/task-observer` (never the repo). Workers never log: they end with an "OBSERVATIONS:" line and the
  controller logs it. The owner approves every rule change at a review.
- **Syntax hook**: "syntax check failed" after an Edit/Write means fix it now.
- **Commit guard**: the checkout's pre-commit hook refuses archives, C2PA-stamped PNGs, `graphify-out/` and
  line-ending flips. Never bypass it with `--no-verify`. CI's pr-check enforces DATA-RULES.md on top.
- **Browser QA**: Playwright with the preinstalled Chromium; never run `playwright install` in a cloud session.

## Workers (work that fans out)

Only when the owner asks for workers or a workflow: they cost time and tokens.

- Start one with `bash $KIT_DIR/workers/run-worker.sh <worktree> <brief>` (Bash run_in_background, timeout
  7200000). Each gets its own git worktree, Serena pinned to it, Context7, claude-mem, SkillsMP and the local
  graphify. A late change goes in its inbox (`<reports>/inbox-<name>.md`, under a `## <short heading>` line), not a
  stop and `--resume`. Stop one with TaskStop or `bash $KIT_DIR/workers/stop-worker.sh <name>`, never
  `pkill -f <pattern>`.
- Every brief starts from `$KIT_DIR/workers/brief-common-template.md`, which already carries this repository's hard
  rules; fill in its remaining `<...>` lines.
- A worker's first three actions: one claude-mem search; `graphify update .` and one `graphify explain`/`path`;
  Serena get_symbols_overview on each source file it will change.
- Every worker ends with superpowers:verification-before-completion, one reviewer sub-agent (checking the diff
  against docs/coding-rules.md), then ponytail:ponytail-review on its diff, even for a one-line change.
- Before a worker branch goes into a PR: `python3 $KIT_DIR/workers/audit.py <worktree>` (its MISSING line must say
  none) and a ponytail review of its diff.

## Checking claims

- Verify before saying something is NOT in the source: find the exact file it would be in, check it, and search for
  any words the owner quotes. Until then call the claim "unchecked".
- Say "compiled", "unit tested", "run in the game" or "seen by a person" plainly; never call something fixed without
  the check that shows it.
- When a tool is skipped, clashes or misfires: fix the setup, log it with task-observer, and propose the rule change
  (the steps, the line it changes, and a check that it contradicts no other rule). Rules for keys, security and
  deploys need the owner's named approval.
