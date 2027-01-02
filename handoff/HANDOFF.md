# RUSTAnaconda hand-off (rewritten 2026-12-06 23:15 UTC)

For the next Claude account. Same owner (**mob**), same repo, same Windows PC, same project shared folder.
Read it once, top to bottom, then start at "Next" (section 5). The previous hand-off (2026-12-04) is kept as
**[PF]** `handoff/HANDOFF-2026-12-04.md` (older PC detail, full PR history up to #137, pitfalls).
Every location is labelled **[REPO]**, **[PC]** or **[PF]** (project files, `/mnt/project-files/`).

Main includes PR 250 (triangle strips, merged at hand-off). Built but not on main: dual-source blending
(section 5, item 2; patch saved at **[PF]** `wip/dual-source-blend.patch`).

---

## 1. Labelled locations

| What | Where |
|---|---|
| Repo | **[REPO]** `https://github.com/outlawgaming-ctrl/RUSTAnaconda` (gh: `outlawgaming-ctrl/rustanaconda`), branch `main` |
| Branch a thread pushes to | **[REPO]** `claude/project-thread-<id>` (the draw thread used `claude/project-thread-bva0hq`, one PR at a time) |
| This file | **[PF]** `/mnt/project-files/handoff/HANDOFF.md` and **[REPO]** `handoff/HANDOFF.md` |
| PC-side detail (exact paths, env block, go.sh) | **[PF]** `/mnt/project-files/handoff/pc-side.md` (written by the PC session) |
| Agent rules | **[REPO]** `AGENTS.md`, `DATA-RULES.md`, `docs/coding-rules.md` (22 rules and the reuse rule) |
| Design and build order | **[REPO]** `docs/design.md` (name its § in every commit and PR) |
| Draw form, list replay, pixel stage | **[REPO]** `docs/shader-draw-form.md` (§9 replay, §9.9 steps, §11 pixel) |
| Tool kit rules | **[REPO]** `tools/claude-kit/RULES.md` |
| Local pr-check (the GitHub one never starts) | **[REPO]** `tools/pr-check/pr_check.py` |
| Cloud checkout (container, lost at session end) | `/home/user/RUSTAnaconda` plus worktrees `/home/user/wt*` |
| Design notes | **[PF]** `design/` (`first-draw.md`, `replay-map.md`, `shader-resources.md`, `rect-list.md`, `memory-today.md`, `vertex-fetch.md`, `bcpack-clean-tables.md`) |
| Pixel and image_sample plan | **[PF]** `draw/image-sample-plan.md` |
| Run reports | **[PF]** `runs/runNN/*.md` (latest: `runs/run181/list-slots.md`) |
| Research | **[PF]** `research/learn-from-emulators.md`, `research/projectzero-review.md` |
| Old memory (one fact per file) | **[PF]** `handoff/memory/*.md` |
| Task-observer and claude-mem data | **[PF]** `claude-kit-data/` |
| Title exe copy (game data: never commit or delete) | **[PF]** `scarlett Rust helper.exe` |
| Project memory | claude.ai project memory `/channel_private/*.md` (a new account starts empty; the key facts are copied here) |
| PC | **[PC]** `DESKTOP-52H7JCV`, user `Admin`, RTX 5070, wired Xbox pad |
| PC main folder (Remote Control folder) | **[PC]** `C:\Users\Admin\Desktop\xbox series x games` |
| PC owner's repo clone | **[PC]** `...\xbox series x games\RUSTAnaconda\` |
| PC work dir (`ANACONDA_WORK`): logs `log<N>.stderr.txt`, captures, dumps, `go.sh` | **[PC]** `...\xbox series x games\anaconda-work\` |
| Game folder (`ANACONDA_GAME_DIR`; call it GAME_DIR and never write its name) | **[PC]** inside `...\xbox series x games\`, READ ONLY |
| Save (`ANACONDA_SAVE_DIR` = `...\xbox series x games`, user folder `0009000000000001\`) | **[PC]** READ ONLY, never in git |
| Secrets file: NEVER open, copy or quote | **[PC]** `Desktop\claude tool kit\RustAnaconda\rustanaconda.txt` |
| Other approved PC folders | **[PC]** `C:\Users\Admin\Desktop\claude tool kit\RustAnaconda`, `C:\Users\Admin\src\RustScarlett` (old predecessor) |

---

## 2. Standing rules (all of them)

### Repo rules

- **Never push to `main`.** Branch, then PR.
- **Merge your own PR** (owner rule, 12-06) once Linux CI, the local pr-check and CI's newer clippy pass and the
  change was tested locally.
  - Then watch Windows CI on main, and open a fast fix PR if it goes red. Never leave main red.
  - For HLSL or shader changes, wait for Windows CI too: WARP parity is the only check.
- **PR body**: start with the attribution lines the harness gives. Sections: Summary, Compiled, Unit tested, Run in
  game, Seen by a person. Name the design § in commits and PRs.
- **No game names anywhere**: code, comments, files, commits, branches, PRs. Write addresses as `title+0xOFFSET`.
  Per-game files go only in `games/<sha256 of exe>/`.
- **No game data in git**: no bytes, dumps, logs, captures, PNGs, HLSL dumps or saves. Captures and HLSL dumps don't
  go in **[PF]** either. Run `git status` before every commit.
- **No code from incompatible licences.** GPL emulators are a behaviour reference only. MIT sources are allowed with a
  `CREDITS.md` entry.
- Every `ANACONDA_*` switch is registered in `crates/switch/src/lib.rs` (the census test checks this).
- Every approximation or skip records an `anaconda_measure::Hatch`.
- Pure logic stays headless and is unit tested. No game bytes in tests.
- A list or device method is served only after its call site is read and the logged calls agree (§9.2).
- **Gates before every push**:
  - `cargo fmt --check`
  - `cargo +1.100.1 clippy --all-targets -- -D warnings`. CI uses a newer stable than the container; install it
    with `rustup toolchain install 1.100.1 --profile minimal -c clippy`.
  - Windows-target clippy on stable (1.100.1 has no Windows std):
    `cargo clippy --all-targets --target x86_64-pc-windows-msvc -p anaconda-d3d12 -p anaconda-shader -p anaconda-api -- -D warnings`
  - `cargo test --no-fail-fast`
  - `python3 -I tools/pr-check/test_pr_check.py`
  - Then the local pr-check:
    `SSL_CERT_FILE=/root/.ccr/ca-bundle.crt GITHUB_TOKEN=$(gh auth token) PR_NUMBER=N GITHUB_REPOSITORY=outlawgaming-ctrl/rustanaconda python3 -I tools/pr-check/pr_check.py`
- The GitHub pr-check workflow fails at startup. The owner declined to fix it; don't raise it again.
- **Windows CI** normally takes 3.5 to 4.5 minutes; over 15 minutes is a bug.
  - In emitted HLSL, never use `[branch] switch(pc)` or run-time-indexed static arrays: FXC then takes minutes.
  - Copy the GS `v[]` input into one flat array and use `[loop]` over it. FXC refuses a loop over an array of arrays copied from `v` (X4576), and `[unroll]` takes it up to 24 s (docs/shader-draw-form.md §12.4 step 100).

### Owner's working rules

- **PC runs are headless and must NEVER take focus or come on top.** The owner said STOP on 12-06.
  - Run with `ANACONDA_PRESENT=none`, hidden, no presser.
  - The host window opens with `with_active(false)` (PR 239), and the title's ShowWindow does not activate (PR 240).
  - Only when the owner asks to test: set `ANACONDA_WINDOW_FOCUS=1`, and say so first.
- **Keep only 2 host builds and 2 runs on the PC.** Prune each run.
- **Speed.** No long write-ups after runs: one chat line, then start the next step. Keep the PC busy back to back.
  Fix the largest bucket first, run, repeat.
- **Model.** Opus by default. Use Fable only for truly hard work (hard design, reverse engineering), then switch back.
  "Ultracode" may be used any time hard work needs it, without asking.
- **When the plan fails, test new solutions without asking.**
  - Put them behind off-by-default switches that are registered and counted.
  - Measure, note the departure in the PR, and tell the owner in one line.
  - Ask only for goal-changing or irreversible choices, with a recommended option.
- `ANACONDA_DRAW_PIPELINES` stays off in runs.
- **Look before deleting anything you did not create.** Delete nothing of the owner's other projects. Keep the
  194 GiB `.rar` in Downloads.
- **Licence plan for the BCPack texture decoder** (BC1/BC5/BC7).
  - It was ported with tables from a GPL decoder ("tables as facts"), credited and isolated in
    `crates/bcpack/data/reference/`.
  - Follow-up: rebuild clean tables by measuring. Swap them in and delete the GPL file **only if they decode
    byte-identically** (the owner's pick).
  - Notes: memory `bcpack-*.md` and **[PF]** `design/bcpack-clean-tables.md`.
- **ProjectZero idea is ON HOLD**: catching writes to physical pages with read-only page traps, because GetWriteWatch
  can't see section views. Wait until real textures are on screen and look stale.
- **Memory model.** Title GPU memory is zero-copy in place (OpenExistingHeapFromAddress). The owner watches for
  copybacks and reclassifications.
  - Decision: right after the first picture, start a VRAM tier by copying streamed textures and models when our
    storage code writes them (**[PF]** `design/memory-today.md` §6).
- **Input and menu work** was parked until the picture. The owner unparked it on 12-06 at 22:23.
- **Video decoding is not needed yet.** Don't start it unless the owner says so.
- **Talking to the owner (mob).** Short plain sentences, result first, no time estimates, one reply per real result.
  Call the project a "next gen console recompiler".

---

## 3. Where we are (2026-12-06 23:15 UTC)

### The picture

- **The first picture is on screen.**
  - Run 176 (main `fcbcff5`, PR 243): a slate background (32,32,44) and the white button-prompt bar.
  - Run 177 (`c3115b2`, PR 244): no pixel stops, and the button icons draw.

### Key PRs

| PRs | What they did |
|---|---|
| 227 | `Arc<R>` forwards every Resolve method |
| 231 | Unserved buffer barrier groups served as nothing |
| 232-234 | Slot 15 buffer copies, barrier records |
| 235 | Index buffers in place |
| 236 | GS literal `v[]` |
| 237 | 32-bit addresses across 4 GiB lines |
| 238 | Refusal totals |
| 239 | Setup GS `[unroll]`, window that takes no focus |
| 240 | ShowWindow does not activate |
| 242 | Probe copies the whole subresource |
| 243 | Second memory region for root table 0 (the first picture) |
| 244 | `v_cvt_pkrtz` packs NaN and denormals |
| 245, 247 | Scripted presses, `ANACONDA_INPUT_SCRIPT=BUTTON@FROM-TO` (seconds after GameInputCreate) |
| 246 | List slots 72 (timestamp, 10 MHz) and 74 (wait on memory) served |
| 248 | Scalar loads with an offset SGPR (run 178's 6.0M-lane stop) |
| 249 | Draw totals line logs "Marked by list slot" |

### What the title does

- The title samples the pad from about 32 s.
- **A at about 44 s** leaves the prompt screen. App state `title+0x98f828c` goes 3→6→13→0→9→10→0→11→0.
- Then a black screen, a second movie, and from about 60 s a **timed letterboxed intro**: flat dark panels, likely
  in-engine, mostly drawn through refused pipelines.
- Later presses change nothing.

### Run 181 (`00af7ce`, 120 s)

- **ShaderStopped 2142.** All one stop, fixed by PR 248.
- **DrawDropped 28504.** Refused draws: **Marked 3585**, State 511.
- **State not carried**, as descriptions / lines:
  - dual-source dest factor 16: 1648 / 2512
  - conservative raster: 94
  - depth bounds: 74 / 218
  - depth or stencil with no depth format: 27
  - depth format 118: 13
  - rect cull 3: 6
  - dest factor 17: 3
- **Unserved**:
  - device methods 57 (25k calls), 70, 18, 67, 19, 21
  - list 146 buffer groups, 131, 132, 62
  - queue 35
- **Marked causes** (**[PF]** `runs/run181/list-slots.md`):
  - List slot 20, topology **0x5 triangle strip**: descriptions 47487 (1280x720) and 47494 (full screen), the
    movie-pass draws right after the A press. Fixed by PR 250.
  - Slot 24: non-zero stencil reference. Only 0 is served, and the values are not logged.
  - Slot 51 (+0x198): an "ADSV" record plus an identity matrix, in frame 378.
  - Slot 85 (+0x2a8): looks like CopyTextureRegion of mips 0-3, in frame 378.

### Run 182

- Run 182 (`169b17d`, 240 s, A every 15 s) is the latest, and the PC loop is stopped.
  - The picture freezes at frame 560 (133.6 s).
  - At frames 536-537 the title first uses list methods 61, 39, 146, 86, 28, 29, 26 and 30, device method 71 and
    texture computer slot 9, all unserved.
  - After that about 410 draws a frame are refused as Marked, 284,678 in all. **Serve list 61 and 146 first.**
- PC state, paths, env block and the go.sh/forever.sh commands: **[PF]** `handoff/pc-side.md` (PC copy
  `anaconda-work\handoff\pc-side.md`, scripts in `anaconda-work\pc-scripts`). The builds on disk are `169b17d`
  and `7b52eee`.

---

## 4. Threads and file ownership (old account)

- **Draw thread**, "Get the first picture on screen", owns:
  - list replay
  - the shader translator and draw form (`crates/shader`, `crates/wave`)
  - host pipelines and the pipeline parser (`crates/pipeline`)
  - the d3d12 replay and resolve (`crates/d3d12`)
  - the memory list (`crates/memory`)
  - `crates/api/src/device.rs`, `device/list.rs`, `device/queue.rs`
- **Run thread**, "Fix menu input and storage reads", owns:
  - PC runs over Remote Control (it steers the one PC session with `start_remote_control` and never starts a second)
  - input (`crates/api` input and user code), storage, the video stand-in, the run loop, pacing and present
- **BCPack clean-table fitter**: state is in memory `bcpack-*.md` and **[PF]** `design/bcpack-clean-tables.md`.

---

## 5. Next, in order

1. **PR 250** (triangle strips at slot 20) was merged at hand-off on Linux CI: check Windows CI on main. It unblocks the movie-pass
   draws.
2. **Dual-source blending.** It is built and passed the Linux gates in the cloud worktree `/home/user/wtdual`,
   commit `8eee103` on the local branch `wt-dual` (based on main before PR 248). **It is not pushed.** If the
   container is gone, redo it from this spec:
   - `crates/pipeline/src/carried.rs`:
     - Accept factors 16-19 on target 0 only.
     - Refuse SRC1 colour factors in alpha slots, MIN/MAX operations, and a render-target count other than 1, each
       with a reason.
   - `crates/api/src/shaders.rs`, `entries_of`:
     - When the blend is dual-source, push `formats[0]` again. Export slot 1 (mrt1) is then patched with target 0's
       format and becomes `SV_Target1`.
     - Add the dual flag to the entries cache key.
   - Update `docs/shader-draw-form.md` §9.9 step 9.
   - Add a WARP test in `crates/d3d12/tests/warp.rs`.
   - Wait for Windows CI before merging.
3. **Serve list methods 61 and 146** (the run 182 freeze at frame 560: about 410 Marked draws a frame), then 39,
   86, 28, 29, 26, 30, device 71 and texture computer 9. Read their call sites first.
4. **Run the 240 s headless run on main.** Read the new "Marked by list slot" split on the draws totals line.
5. **Close the top Marked slots**:
   - 24: record and apply a non-zero stencil reference; log the values first.
   - 85: the texture copy region.
   - 51: unknown; read the call site `title+0x50a64b3` first.
6. **Then the State refusals**:
   - depth bounds (slot 70; its floats arrive in xmm1/xmm2, which the trampoline does not capture)
   - conservative raster
   - depth format 118
   - rect cull 3 (done: step 68 draws it with no culling, counted)
   - image_load of a 2D unorm image (description 19574, dword 60)
7. **Unserved device methods** 57, 70, 18, 67 and 19, by call count. The run thread reads their call sites.
8. **Later** (the owner said "not now"):
   - real movie decoding
   - a VRAM tier
   - 60 fps, then 120, behind a switch ("the safe way")
   - a HUD, a double-click app
   - DLSS, frame generation, ray tracing

---

## 6. How a PC run works

- **Who drives it.** The run thread steers one Remote Control session on the PC (`start_remote_control`, folder
  `C:\Users\Admin\Desktop\xbox series x games`). Calling it again steers the same session.
- **What the session does.** `go.sh` in `anaconda-work` fetches the main head, checks it out in the PC scratch clone,
  does an incremental release build (`anaconda-host.exe`) and runs it.
- **Reports.** They come back to the run thread as messages. Shared notes go to **[PF]** `runs/runNN/`.
- **Settings in use (12-06)**:
  - `ANACONDA_PRESENT=none`, hidden, no focus, no presser
  - `ANACONDA_DRAW_REPLAY=1`
  - `ANACONDA_DRAW_RESOLVE`
  - `ANACONDA_DRAW_PROBE=8`
  - `ANACONDA_PLACEHOLDER_FILL=1`
  - `ANACONDA_LIST_UNMARKED=131` (a counted stand-in)
  - `ANACONDA_GAME_DIR` and `ANACONDA_SAVE_DIR` set
  - 240 s runs
  - `ANACONDA_INPUT_SCRIPT`: A@44-44.3, then A every 15 s from 75 to 225, then B@232-232.3
  - captures under `anaconda-work` only
  - `ANACONDA_DRAW_PIPELINES` off
- **Exact command and env block**: **[PF]** `handoff/pc-side.md`.
- **Rules for the PC session**:
  - the game and save folders are read only
  - never touch the secrets file
  - push nothing
  - use its own scratchpad only
  - look before removing anything
  - keep 2 builds and 2 runs
- **Latest run**: 182. The next run is 183.

---

## 7. Pitfalls already paid for

- Treat console API integers at their declared width.
- If title data changes with no write, look for physical-page aliases (#77).
- Refusing a set-up call can be worse than serving it (audio).
- Never give a title list a command buffer: inline fast paths test `list+0x18 < list+0x28/+0x30`.
- Two PRs that each add a `Hatch` break main when merged together. Merge the latest main into the branch and rerun the
  gates before merging.
- The corpus scrapes every `&[0x..]` in `crates/wave/src/tests.rs`: never write test memory in that form.
- WARP tests that draw hold the static `WARP_TURN` lock.
- The container's disk fills up with several worktree `target/` folders. Delete old ones with
  `rm -rf /home/user/wt*/target`.
- Hand findings to the owning thread. Don't edit another thread's files.
