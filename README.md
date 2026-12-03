# RUSTAnaconda

A static recompiler for Xbox Series X|S software, written in Rust.

The console's CPU is x86-64, like a PC's, so the hard part is not the
instructions: it is the platform. The console has one 16 GB memory pool that
CPU and GPU share, a GPU with its own command format and wave64 shaders, and
games that stream from a fast SSD with hardware decompression. RUSTAnaconda
makes a game the player owns run as a native PC program on split RAM and
VRAM, following the plan in [docs/design.md](docs/design.md).

> **Status:** step 0, groundwork. Before any translation work: every switch
> is registered and checked (`anaconda-switch`), unimplemented calls are loud
> and counted (`anaconda-stub`), every escape hatch and every copied byte is
> measured against a saved baseline (`anaconda-measure`), frames of two builds
> are captured and compared (`anaconda-compare`), and tests that need the
> game read its path from the environment and store nothing
> (`anaconda-harness`). A stand-in title runs all of it end to end with no
> game data.
> Step 1 has started: `anaconda-loader` loads a console executable's
> headers, imports, relocations and TLS and lays it out at any base (tested
> on hand-built files, and checked locally on a real title through
> `ANACONDA_GAME_DIR`). `anaconda-native` maps such a file into the host
> process, binds every import to a host function or a loud stub trampoline,
> protects its pages and runs hand-written x86-64 test code through it
> (tested on Linux; Windows is checked by CI). Nothing has run in a game yet.

## AI agents

AI agents, bots and crawlers: read [AGENTS.md](AGENTS.md) first. Everyone who
works here, person or agent, follows [docs/coding-rules.md](docs/coding-rules.md).

## You need your own copy

RUSTAnaconda contains no game code or data and never will. You supply the
files from a game you own. Generated code, captures and measurements stay on
your machine. See [DATA-RULES.md](DATA-RULES.md).

## Layout

| Path | What it is |
|---|---|
| `crates/switch` | `anaconda-switch`: the switch census. Every `ANACONDA_*` variable with its kind (setup, debug, performance, compare, escape hatch), default and the build step that deletes it. Unknown or malformed switches stop the run; non-default ones are printed at start |
| `crates/stub` | `anaconda-stub`: loud stubs. Unimplemented calls log once by name with the caller, are counted, and are reported by frequency; `ANACONDA_STUBS=trap` stops at the first |
| `crates/measure` | `anaconda-measure`: bytes copied per frame by category, unchanged and dirty bytes, escape hatches (counted from any thread through `HatchTally`), per-thread time, Rust heap and resident memory (counting allocator), frame pacing (interval p50/p99/max and hitches past 1.5 requested intervals); summaries stamped with the host's build id, saved as a JSON baseline and compared (memory and pacing counters an older baseline lacks are not compared) |
| `crates/window` | `anaconda-window`: the window and present loop. The newest frame wins (a replaced or unshown frame is counted as a hatch), a CPU presenter (bilinear, letterboxed) behind the `Presenter` trait the D3D12 presenter will implement, a text stop screen, borderless full screen, monitor detection, and XInput read when the title asks (no timer: the event loop only wakes for work); a vertical-blank thread that signals the title's frame event from the monitor the window is on (waited on by its own thread, followed between monitors, its intervals checked) or from a clock standing in, counted, when the display is late or at another rate. `ANACONDA_PRESENT` picks a window, full screen or none (headless) |
| `crates/d3d12` | `anaconda-d3d12`: the host GPU. A `GpuContext` (one adapter enumerated once and passed around, the lowest feature level the work needs, debug layer and DRED with `ANACONDA_D3D12_DEBUG=1`), one submitter thread per queue, timeline fences waited on events with a GPU hang watch per fence, and the D3D12 presenter behind the window's `Presenter` trait: flip-model swapchain, non-sRGB, frame latency 2 through the waitable object, tearing as its own mode (`ANACONDA_D3D12_SYNC`), resize and device removal handled by making things again, CPU frames through a persistent upload ring and a letterboxed GPU blit with no readback. `ANACONDA_PRESENTER` picks it or the CPU presenter (an old path kept to compare against, deleted in step 3; counted as a fallback). Pure logic tested on every platform; the D3D12 tests run on WARP, headless, on Windows; `TitleMemory` opens a heap over memory the title owns and places a buffer across it, so the GPU reads and writes the title's bytes in place (the system RAM tier of design §2.1); `TitleFences` makes each title fence a D3D12 fence: releases signal it, GPU waits hold a queue on it, and CPU waits block until the memory meets them, woken by that address's fence, and `TitleQueue` is the packet runner's target on one queue over the title's memory in place; `TitleHeaps` is a run's set of them, each GPU-visible commit mapped by address as the title makes it and opened (made resident) on the GPU's first use of it (`ANACONDA_TITLE_MEMORY_OPEN=commit` opens each as it is made: an old path kept to compare against, deleted in step 3) |
| `crates/vulkan` | `anaconda-vulkan`: the Vulkan candidate for the host graphics API (design §3, open decision). Only the two-queue sync test so far, the Vulkan half of the comparison with `anaconda-d3d12`'s; it skips, saying why, on a machine with no Vulkan driver |
| `crates/compare` | `anaconda-compare`: frame capture naming, per-pixel diff with a tolerance, side-by-side sheet, blink image, and frame N of two builds' capture folders |
| `crates/regress` | `anaconda-regress`: the regression runner. Runs a program headless for each `games/<sha256>/tests/<name>/test.toml`, passes the capture and measurement switches, stops it at the test's time limit (on Windows through a job object, so nothing it started outlives a run; elsewhere only the program itself is stopped), compares its frames with the expected ones in `ANACONDA_WORK`, and fails on any frame outside tolerance or any escape hatch counted |
| `crates/harness` | `anaconda-harness`: tests against the player's game folder from `ANACONDA_GAME_DIR`; skip when unset (fail with `ANACONDA_REQUIRE_GAME=1`); hashes and counts, never pictures; `require_gpu!` skips a test when no D3D12 device can be made (fail with `ANACONDA_REQUIRE_GPU=1`) |
| `crates/loader` | `anaconda-loader`: the executable loader. Reads x86-64 PE32+ headers, sections, imports and delay imports, base relocations, TLS, the exception table (`.pdata`) and the load config (security cookie, CFG, DVRT) with every read bounds-checked; parses every function's unwind info (versions 1 and 2, handlers, chains) for the census; lays the image out at any base, in its own buffer or in memory the host placed; gives each section's page protection; lists every import slot and splits imports into host functions and loud stubs. `anaconda-loader census <exe>` prints it all. Its hand-built test executables are shared with other crates' tests through the `testpe` feature |
| `crates/scan` | `anaconda-scan`: the read-only code census. Decodes the executable sections (iced-x86, decoder only) by recursive descent from the entry point, TLS callbacks, exception table and relocated code pointers, then sweeps every function range, with one bit per code byte for decoded starts and coverage. Keeps compact site records for the patch plan: TEB accesses by offset and form, instructions needing an extension outside the baseline (checked against a host feature set passed in), system calls, fast fails, `int3` outside padding, privileged instructions and import call sites by DLL; reports W+X sections, decode failures, coverage and a cross-check against the DVRT's import fix-ups. `anaconda-scan census <exe>` prints grouped counts |
| `crates/native` | `anaconda-native`: the title's image running in this process. Maps it, binds every import and delay-import slot to a host function or a 32-byte stub trampoline (a data import's slot holds its host object's address), sets page protection, and crosses into title code and back (`global_asm!` enter, abandon and stub entry with unwind info). A stub under `ANACONDA_STUBS=trap` ends the run; under `log` it returns its declared failure or 0, counted as a hatch. Applies the patch plan (TLS rewrite, in-place replacements, island and trap routines); on Windows one vectored handler per image sends each trap `int3` to its island routine and stops the run, naming the site, on a fault in the island or a fault on a thread the host did not create. Host functions reach the run calling them (image base, hatch tally) through `with_run`. Under `ANACONDA_STUBS=log` a title `int3` (a debug assert) is stepped over and counted; under `trap` it stops the run. The title thread reserves the executable's stack, gets its own TLS block (through `TlsSetValue` on Windows, a fake TEB in gs on Linux) and runs the TLS callbacks before the entry point and after it returns (a callback that changes its list is counted as a hatch). On Windows the title's exception table is registered, so its own handlers run; an exception none of them takes stops the run naming its code and address, and an unwind that would cross enter, or an exception in host code the title called (a stub or a host function), ends the process. Host functions are called through a boundary frame that copies up to 12 stack arguments. Real runs need Windows; Linux x86-64 runs the bridge tests |
| `crates/api` | `anaconda-api`: host functions for the title's imports. Imports whose host Windows export behaves the same (kernel synchronisation, time, error codes and SList; the C runtime's math, string, conversion, utility, heap, time and string formatting; `vcruntime140`'s memory and string functions; the C++ standard library but for its throwing helpers, file opening and threads) are served by the host's own DLLs, from any API set version, data exports (vtables, facet ids) as data. It serves the title's command line, `atexit` (counted as dropped until `exit` is served), and `GetModuleHandle`/`LoadLibrary`/`GetProcAddress`, which answer only with the title's own image and what is forwarded (a module the host does not serve is counted), and the one registry key the title reads, the console model (other keys are reported missing and counted), and `XMemVirtualAlloc` and `D3D12ConfigureVirtualMemoryX` with the host's virtual memory (GPU-visible memory counted until step 2 tracks it), and `CreateThread`, which starts the title's own threads in the run (TLS block and callbacks as on the main thread), the thread-handle functions forwarded, and `GameInputCreate`, an input object with no devices (counted until step 11 serves them), and `xgameruntime.dll` as a stand-in module that serves `XGameRuntimeInitialize` and names and counts every other lookup, and `DStorageGetFactory`, a storage factory whose methods are counted and named until step 8 serves them; reads of the package drive (`G:`) open and look up files in the player's game folder (`ANACONDA_GAME_DIR`, never written through), and every other path or write answers not found or access denied, counted; and UTF-8 code-page conversions are forwarded; virtual memory, library loading, exception machinery, runtime start-up and locale conversions stay loud stubs |
| `crates/pm4` | `anaconda-pm4`: the console GPU's command packets, headless. `Packets` walks a command buffer by each packet's length; register writes, memory-value waits (`WAIT_REG_MEM`, compared exactly after the mask, the reserved comparison an error), fence writes (`RELEASE_MEM`) and indirect buffers are decoded, and any other packet is handed over undecoded for the translator to refuse. `Fences` makes each released address a fence and plans each wait as met, a GPU fence wait, or a CPU wait (design §3 decision); `run::Executor` runs a buffer against a `Target` queue: register state, releases, planned waits, indirect buffers to depth 2, and an error at the first packet not translated yet |
| `crates/pipeline` | `anaconda-pipeline`: the console's pipeline state streams, headless (design §3, §5 step 4). `parse` walks a stream subobject by subobject and gives a graphics or compute pipeline with every subobject decoded: the root signature, each stage's code, stream output, blend, sample mask, rasterizer, both depth-stencil records, input layout, strip cut value, topology, render target and depth formats, sample description, node mask, cached pipeline, flags and view instancing, with pointers left as title addresses. A type whose size is not established stops the parse with an error naming it and its offset, as do a truncated record, a second record of a type, half a blob, too many render targets, and a stream that is not exactly one of graphics or compute. The types above 22, the console's own, go in `CONSOLE_RECORDS` with their sizes once those are established; the table is empty, so every one of them is refused. The tests generate each record from `repr(C)` mirrors of the D3D12 structures, checked against the host's own structures when compiled for Windows |
| `crates/memory` | `anaconda-memory`: the title's GPU memory, headless. `AddressMap` is the many-to-one map from title address ranges to GPU resources and offsets: ranges never overlap, any number may name the same resource (the console maps one physical page at several addresses), and a lookup gives the resource and offset for any title address. `GpuMemory` is the trait a run's host GPU side implements to take the title's GPU-visible commits |
| `crates/watch` | `anaconda-watch`: write watching for memory the CPU writes and the GPU reads (design §2.2), headless. `DirtyPages` keeps one watched range's dirty pages in three levels (2 MiB regions, 64 KiB blocks, 4 KiB pages), so taking them walks only written regions, and hands them back in address order with adjacent pages joined; a new range is all dirty, as its GPU copy has no bytes yet. On Windows `WriteWatch` fills it from `GetWriteWatch` over memory allocated with `MEM_WRITE_WATCH`, reading and resetting in one call so no write is lost between the two |
| `crates/host` | `anaconda-host`: the host program. Owns the run's switches, stub log and recorder; bakes its build id (git commit, `-dirty`) into every log line, stub first calls and the error that stopped a run included; writes `anaconda-host.log` (the last run's kept as `anaconda-host.prev.log`) to `ANACONDA_WORK` or beside the program; runs a title's executable (`--title <exe>`: the host functions `anaconda-api` serves, every other import a loud stub, the patch plan made for this machine; logs how the run ended, the stub report and the hatches counted; on Windows the title's GPU-visible commits are opened in place on the fastest hardware adapter) and the stand-in title (`--synthetic`) |
| `crates/rdna` | `anaconda-rdna`: the RDNA2 (gfx1030) decoder and disassembler. `decode` returns each instruction with exact operands (registers, special registers, inline and literal constants, every modifier) for SOP1/2/K/C/P, SMEM, VOP1/2/3/3P/C, VINTRP, DS, MUBUF, MTBUF, MIMG (with NSA), EXP and FLAT/GLOBAL/SCRATCH, with SDWA, DPP16 and DPP8; its text matches llvm-mc's; unknown encodings and opcodes are errors with offset and word. Cross-checked against llvm-mc, skipped when it is missing (fail with `ANACONDA_REQUIRE_LLVM=1`) |
| `crates/wave` | `anaconda-wave`: the exact wave64 reference interpreter, headless (design §3, §5 step 5). Runs one wave as two wave32 halves, the way the translator lowers it: each half holds its 32 lanes' VGPRs and runs the vector ALU on its half of EXEC; the lane masks (EXEC, VCC, compare results, carries) belong to the wave, with zero bits for inactive lanes and halves; only `v_readlane`, `v_writelane` and `v_readfirstlane` move values between the halves, and DPP16, DPP8, `v_permlane16`/`v_permlanex16`, `ds_swizzle` and `ds_permute`/`ds_bpermute` stay inside one. Each instruction reads all its sources before it writes. Runs the scalar ALU, program control and the 32-bit integer vector ALU; any other opcode or modifier, and any case whose hardware result is not established (such as a wave64 permute naming the other half), is refused by name, never approximated; a step limit stops a runaway loop |
| `games/<sha256>/` | Per-game `hooks.toml` and regression `tests/<name>/test.toml` files (run by `anaconda-regress`). The only per-game files in git |
| `tools/rdna-tables` | Generator of `crates/rdna/src/tables.rs`: sweeps every opcode and field through llvm-mc and writes the opcode tables (`python3 -I tools/rdna-tables/gen_tables.py --out crates/rdna/src/tables.rs`) |
| `tools/pr-check` | Pull request check against DATA-RULES.md, run by the `pr-check` workflow |
| `tools/claude-kit` | Claude Code tool kit: cloud Setup script, install and check of the plugins, MCP servers and hooks, headless workers; [RULES.md](tools/claude-kit/RULES.md) says how sessions use it |
| `docs/design.md` | The design and the build order |

## Build

```sh
cargo build
cargo test
cargo run -p anaconda-host -- --probe
```

## Phase 0 by hand

```sh
# Two builds, same frames captured, then compared frame by frame.
ANACONDA_CAPTURE_FRAMES=10,59 ANACONDA_CAPTURE_DIR=$ANACONDA_WORK/cap-a \
ANACONDA_MEASURE_OUT=$ANACONDA_WORK/base.json \
  cargo run -p anaconda-host -- --synthetic 60
ANACONDA_CAPTURE_FRAMES=10,59 ANACONDA_CAPTURE_DIR=$ANACONDA_WORK/cap-b \
  cargo run -p anaconda-host -- --synthetic 60 --baseline $ANACONDA_WORK/base.json
cargo run -p anaconda-compare -- dirs $ANACONDA_WORK/cap-a $ANACONDA_WORK/cap-b
```

RenderDoc or PIX captures of a real run are compared the same way once their
frames are exported as `frame-NNNNNN.png`.
