# Claude Code kit

Installs a set of Claude Code plugins, MCP servers and hooks for work on RUSTAnaconda in Claude Code cloud sessions
(claude.ai/code), checks that they all work side by side, and runs headless workers (background `claude -p`
sessions, each in its own git worktree) with the full tool set. How sessions use it: [RULES.md](RULES.md).

Nothing in here holds a key or a token. You supply your own through environment variables.

## What gets installed

| Tool | What it does | Source |
|---|---|---|
| superpowers | Skills: brainstorming, writing-plans, TDD, systematic-debugging, verification-before-completion, code review | Anthropic plugin directory |
| ponytail | Smallest-complete-change skill and a diff review | github.com/DietrichGebert/ponytail |
| claude-code-setup | Read-only recommender for hooks/skills/MCP servers for a repo | Anthropic plugin directory |
| claude-mem | Memory across sessions (search before re-investigating) | npm `claude-mem` |
| impeccable | UI/web design skill | github.com/pbakaus/impeccable |
| graphify (local) | Code map of the working tree: `graphify explain`, `graphify path`, `graphify query`; code only, offline | pip `graphifyy` |
| Graphify cloud | Hosted graph of the GitHub repo over MCP (`query_graph`, `affected`, `get_pr_impact` ...) | claude.ai connector, see below |
| SkillsMP | MCP search for skills | skillsmp.com (needs an account key) |
| Serena | MCP symbol search and whole-function edits through rust-analyzer | github.com/oraios/serena |
| Caveman | Terse voice for sub-agents and workers only (main session stays normal) | github.com/JuliusBrussee/caveman |
| rtk | Compacts noisy Bash output (git status/log, ls); reads, greps, diffs, builds and tests stay exact | github.com/rtk-ai/rtk |
| task-observer | Logs friction and tool clashes so rules can be improved at a review | github.com/rebelytics/one-skill-to-rule-them-all (pinned, CC BY 4.0) |
| MarkItDown | `markitdown file.pdf` turns PDF/Word/Excel/PowerPoint into Markdown | pip `markitdown` |
| Context7 | MCP: current library docs | mcp.context7.com (key optional) |
| Hooks | Syntax check after every Edit/Write (.py, .js); rtk guard; git pre-commit guard (refuses zips, C2PA-stamped PNGs, graphify-out/, line-ending flips) | this kit |

## Graphify cloud

The hosted server (`https://api.graphify.com/mcp`) signs in with OAuth in a browser and takes no API key, so a
container cannot connect it with `claude mcp add`. It reaches cloud sessions as a claude.ai connector instead:

1. Sign up at app.graphify.com (free plan: 3 indexed repositories), connect GitHub and enable this repository. Wait
   for the first index; later pushes rebuild it.
2. At claude.ai/customize/connectors, add a custom connector with the URL `https://api.graphify.com/mcp` and sign in.
3. Start a new session: the graphify tools show up next to the others.

Headless workers run with `--strict-mcp-config` and never get connectors, so they keep using the local CLI, which
also sees their unpushed edits. `check-tools.sh` checks that api.graphify.com is reachable and that no second
container-level graphify server shadows the connector.

## Settings (environment variables)

All optional. Put them in the cloud environment's variables, never in a file. The Setup script cannot read them;
the sessions can.

| Variable | Meaning | Default |
|---|---|---|
| `SHARED_DIR` | Data that should outlive the container: task-observer log, claude-mem save. Use `/mnt/project-files/claude-kit-data` in project threads | `~/toolkit-data` |
| `CONTEXT7_API_KEY` | Context7 key (free tier works without one, with a monthly quota) | none |
| `SKILLSMP_API_KEY` | SkillsMP account key (without it SkillsMP answers 401) | none |
| `MCP_TIMEOUT` | `120000`: Serena takes longer than the 30 s default to connect | install writes it into `~/.claude/settings.json` |
| `KIT_DIR`, `REPO_DIR` | Where the kit and the pinned checkout live | this folder and the checkout that holds it; install writes both into `~/.claude/settings.json` |
| `GRAPHIFY_BACKEND` | `none`: the local graph is code only and nothing goes to an LLM | install writes it into `~/.claude/settings.json` |

Keys are passed to Claude Code as a literal `${VAR}` header, which Claude expands when it connects, so the value
never lands in `~/.claude.json`. `check-tools.sh` fails if it finds the Context7 key on disk.

## Setup

1. Network: the Default policy with package managers allowed covers npm, PyPI and crates.io. Also allow
   `github.com`, `raw.githubusercontent.com`, `mcp.context7.com`, `skillsmp.com` and `api.graphify.com`.
2. Setup script: paste [cloud-setup-script.sh](cloud-setup-script.sh). It runs the install before Claude starts and
   never fails, so a broken step can't stop sessions from starting. Log: `/tmp/claude-kit-setup.log`.
3. Environment variables: the ones from the table above that you want.
4. Graphify cloud: the three steps above.
5. In a session where the log is missing or shows FAIL lines: `bash $KIT_DIR/install-all.sh`. It ends with
   `check-tools.sh`: one PASS / WARN / FAIL line per tool and per clash, and a non-zero exit if anything failed.
6. After changing anything in the kit: `bash $KIT_DIR/check-tools.sh --worker`. It also starts one headless worker
   that uses every tool in one session (5-8 minutes, some tokens). Expect 0 FAIL.

Run the scripts with `bash x.sh` / `python3 x.py`: some mounted folders drop the executable bit.

Two things on purpose: the install swaps rtk's own Bash hook for `rtk-guard.py`, so don't run `rtk init` again by
hand; and no AI gateway or proxy is ever put in the API path (`ANTHROPIC_BASE_URL`), and `check-tools.sh` fails if one
is.

## Files

- `install-all.sh`: installs everything, then runs the check.
- `cloud-setup-script.sh`: the cloud Setup script.
- `check-tools.sh` / `check_tools.py`: the check (`--worker` adds the all-tools worker, `--quiet` hides PASS lines).
  Drop extra checks in `checks.d/*.sh` printing `PASS|WARN|FAIL <tool>: detail`.
- `hooks/`: `syntax-check.py` (PostToolUse) and `rtk-guard.py` (PreToolUse on Bash).
- `git-hooks/pre-commit`: the commit guard, copied into the checkout's `.git/hooks`.
- `task-observer/`: installer and SessionStart hook. The pinned copy of the skill is cached in `$SHARED_DIR/cache`,
  never in git.
- `workers/run-worker.sh`: start a headless worker in a worktree; `stop-worker.sh` stops one by pid; `audit.py`
  reads a worker's transcript and lists which tools it really called; `brief-common-template.md` is the worker brief
  to copy and fill in (it carries this repository's hard rules); `toolcheck-brief.md` is the brief
  `check-tools.sh --worker` uses.
- `claude-mem-save.sh`: save claude-mem's store to `SHARED_DIR` at the end of a session (install restores it).
- `RULES.md`: how sessions and workers use the kit here.

## Headless workers in short

```bash
git worktree add ~/wt/my-task -b my-task
cp $KIT_DIR/workers/brief-common-template.md ~/wt/my-task.md   # fill in every <...> line, add the task
bash $KIT_DIR/workers/run-worker.sh ~/wt/my-task ~/wt/my-task.md          # from Claude: Bash run_in_background, timeout 7200000
python3 $KIT_DIR/workers/audit.py ~/wt/my-task                            # before a PR: MISSING must say none
```

Log: `~/wt/reports/my-task.log`. A late change goes into `~/wt/reports/inbox-my-task.md` under a `## heading`; the
worker re-reads it before each commit. `--resume` as a third argument sends a follow-up to the same worker.

## Origin

Adapted from the owner's general Claude Code tool kit (2026-12-01): pinned to this repository, Headroom removed,
Graphify cloud added, worker brief filled with this repository's rules.
