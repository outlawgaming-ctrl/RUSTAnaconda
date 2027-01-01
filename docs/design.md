# Design: memory, streaming and the build order

RUSTAnaconda is a static recompiler for next gen console software: a large
current-generation game (installs of 100 to 200 GB) on a console with one
unified memory pool, running as a native PC program. This file is the plan
every change is checked against. Section numbers (§2.1 and so on) are used in
commit messages, pull requests and `anaconda-switch` entries.

## 1. How the console differs from the older ones

| | Older console (PowerPC, small split video memory) | Current-generation console |
|---|---|---|
| CPU | another instruction set, translated in full | x86-64, the same as a PC |
| Memory | split; the GPU reads copies the CPU uploads | one shared pool (about 16 GB) that CPU and GPU both read and write |
| Who places GPU data | the renderer copies it each frame | the game, when it allocates GPU-visible memory through the console's APIs |
| Assets | loaded up front | streamed in real time from a fast SSD with hardware decompression |
| GPU | older fixed formats | compute, mesh shaders, wave64, its own command format |

A PC usually has separate system RAM and VRAM. The job is to make the game's
one shared pool work on that split without copying everything every frame.

## 2. Principles

### 2.1 GPU memory on the GPU, in tiers

- Hook the console's memory and graphics allocation calls. A GPU allocation
  (texture, vertex or index buffer, render target, compute buffer) becomes a
  real GPU resource.
- Keep a fast address → resource table, so translated GPU commands find the
  resource and offset for any title address.
- The home of an allocation is a decision per allocation, not one rule for
  all. On a large card it lives in VRAM, mapped for the CPU through resizable
  BAR where the CPU writes it. On an 8 GB card the title's 16 GB pool cannot
  all be in VRAM, so system RAM is a real tier (see §2.5).
- CPU reads through BAR are slow. Measure how often the CPU reads
  GPU-written pages before moving anything there; a page the CPU reads often
  keeps a RAM home and a tracked readback (§2.3).
- The console maps one physical page at several addresses. The address table
  is many-to-one from the start.

### 2.2 Write watching for shared CPU memory

- Memory that is CPU-side but read by the GPU (per-frame constants, ring
  buffers, staging areas) gets a GPU copy, kept current by OS write watching
  (`GetWriteWatch` / `ResetWriteWatch`, or page protection).
- Hierarchical dirty bits: 2 MB regions, then 64 KB, then 4 KB pages, so the
  per-frame scan walks only touched regions.
- Batch dirty pages into a few large transfers per frame on a copy queue.
- Hashing only for memory that cannot be watched, each use with a
  `shortcut:` comment saying why.

### 2.3 GPU-written memory is first class

- Render targets, compute output, indirect arguments and culling results are
  GPU-owned ranges. Stale CPU data never overwrites them.
- A CPU read of a GPU-owned range is an explicit, tracked readback, and it is
  never dropped because the allocation changed.
- Formats the host cannot render to are converted in one shared place, never
  replaced by a stand-in with the copy skipped.

### 2.4 Streaming

- Serve the console's storage and decompression APIs ourselves. The console's
  formats (zlib, BCPack and others) are not GDeflate, so host DirectStorage's
  GPU decompression does not apply as is: decompress on CPU workers first,
  then in compute shaders where measurement says it pays.
- A per-frame budget with priorities. Fast travel causes bursts of hundreds of
  megabytes; spread them instead of stalling a frame.

### 2.5 Residency and the VRAM budget

- Track each GPU allocation's residency: resident, evicted, in flight.
- Evict least recently used under a budget from the driver, with system RAM
  as the second tier and the SSD as the third.
- A draw that touches a non-resident resource waits for that one transfer or
  uses a correct lower mip. Never a neutral or placeholder texture.
- Sparse or tiled resources for very large textures, where measurement shows
  it helps.

## 3. The GPU side

- Translate the console's GPU command stream: state, barriers, the graphics,
  compute and copy queues, and synchronisation.
- Synchronisation is exact. The game relies on fences and memory-value waits
  at specific places. Every wait blocks until it is met. There is no timeout
  that lets work run anyway, no "unknown comparison counts as met", and no
  force at present. A deadlock is a bug: it is logged with both sides and
  stops the run in tests.
- Shaders: the console's bytecode to the host's, ahead of time where
  possible, with a disk pipeline cache. Every pipeline subobject is parsed,
  including the console-only types (25 and up), whose sizes must be known
  rather than skipped; an unknown one is an error, never "ignore the rest",
  and never a pipeline handed back anyway. Serialized console pipelines
  (graphics and compute) are deserialized, not refused. A draw whose pipeline is
  still compiling is counted, and the count must reach zero with preload.
- wave64: each console wave runs as two host wave32 halves (or one host lane
  for console lanes t and t+32), with exact lane masks and cross-lane
  operations. A program whose record marks it for waves of 32 lanes runs as
  such waves (docs/shader-draw-form.md §12.4 step 88). There is no
  approximate form, not even as a fallback. The
  exact form is known to be costly, so its cost is designed for from the
  start (measured per program, with the translator's choices shared by every
  program) rather than avoided with a cheaper wrong path.
- Streaming and texture switches are judged by what they do, not their
  names: a rule that marks views stale is correctness, a cache of unmapped
  ranges is performance, and only a texture drawn in place of the real one
  is a placeholder.
- Ray tracing: the console's BVH builder library is
  itself a set of compute programs, and titles may traverse the console's
  BVH nodes in their own compute shaders with the GPU's intersect
  instruction, rather than through a host ray tracing API. Serve the builder
  library and emulate the instruction exactly; check the import census
  before planning that step. Lighting is never patched with an ambient term,
  and dark mirrors or probes are a ray tracing bug first, not a format bug.
- GPU results the title reads back (for example a BVH's compacted size) are
  waited for. A result that lands frames late and is read unwaited is a
  sync hatch, counted like a forced wait.
- Guard shader loops so a runaway one cannot hang the GPU.

### Decision: the host graphics API is D3D12

The older recompilers draw through a headless wgpu drawer. This console's
work needs timeline fences, several queues, wave size control, mesh shaders
and placed resources, which wgpu does not all expose. The choice between
Vulkan (through `ash`) and D3D12 (through `windows`) was made from a small
test of each against the two-queue sync test of step 3. Both passed (D3D12 on
WARP, Vulkan on an RTX 5070 across a transfer and a graphics family), so the
test did not decide it. D3D12 was chosen (2026-12-02): `anaconda-d3d12`
already has the device, queues, fences and presenter; the console's own
graphics API is D3D12's shape; and a heap can be opened over memory the
title already owns, so the title's GPU memory can be read in place.
`anaconda-vulkan` keeps only its sync test.

### Decision: a draw runs each vertex and pixel as a wave of one lane

Chosen 2026-12-03. The exact wave64 form is a compute shader that runs a
whole wave, which a draw cannot call once a vertex or a pixel. A draw's
shader runs the same lowering as a console wave launched with that one
lane, checked against the interpreter running that wave, and stops by name
where the program could tell what other lanes shared its wave. A pixel
program that needs its 2x2 block's other pixels runs as a wave of the
block's four lanes instead (its §11.7). The rule, its limits and the build
order are in [shader-draw-form.md](shader-draw-form.md).

### Decision: memory-value waits are fence waits where they can be

Chosen 2026-12-02. Each address the title's GPU work releases a value to
(`RELEASE_MEM`) is a D3D12 fence, and the release also signals it. A wait
on such an address that a fence expresses (the full value at least, or
above, a reference, with values that only rise) is a queue wait on the
fence, so the GPU waits with no CPU stall. Every other wait holds its
queue's submission on the CPU until the memory meets it, woken by fence
completions, never by spinning. Both are real waits; neither has a timeout.

## 4. Lessons carried over

- Measure before building: bytes per frame per category, unchanged bytes,
  dirty bytes, working set per area, in normal play and fast travel.
- Profile per thread. The limit is often the game's own main thread.
- Never spin-wait for the GPU; block on events.
- Fewer passes and fewer per-draw binds; one big buffer with per-draw offsets.
- Keep the old path behind a switch, pixel-compare old and new, then delete
  the old path. A switch with no deletion step is how a project ends up with
  hundreds of them and a launcher that runs something other than what was
  tested (see `anaconda-switch`).
- Soak tests: long sessions and long-distance travel. Streaming and eviction
  bugs appear only there.

## 5. Build order

Each step ends with a soak test once there is a game to soak, and with the
Phase 0 measurement compared against the saved baseline.

0. **Groundwork** (this commit). Every switch registered, with its kind and
   the step that deletes it; non-default switches printed at start. Loud
   stubs with a by-frequency report. Counters for every escape hatch.
   Env-var test harness that stores no game data. Frame capture and
   pixel compare between two builds. A saved measurement baseline.
1. **CPU side.** Load the executable, resolve imports to host functions,
   every unknown import a loud stub. Threads, TLS, exceptions.
2. **Allocation hooks.** GPU allocations become GPU resources in their tier;
   the many-to-one address → resource table; per-game `hooks.toml` format.
3. **Minimal GPU translator with exact sync.** Clear, draw, present, on the
   host API chosen above. Fences block; memory-value waits are real waits.
   Test: a two-queue program that writes then waits, and fails if the order
   is wrong. Done when the sync hatch counters are zero on it.
4. **Pipelines.** Full subobject parsing, graphics and compute, with
   pipelines we generate ourselves for each subobject type as tests. Done
   when the missing-pipeline and dropped-draw counters are zero.
5. **Shaders.** Exact wave64 lowering, tested with generated shaders for each
   wave operation against reference results. Done when the same frame
   matches on NVIDIA and AMD.
6. **GPU-written memory.** Ownership tracking, tracked readbacks, shared
   format conversion.
7. **Shared memory traffic.** Measure CPU reads of GPU-written pages, then
   write watching with hierarchical dirty bits and batched copy-queue uploads.
   Done when bytes copied per frame are down against the baseline with
   pixel-identical frames.
8. **Streaming.** The console's storage APIs on worker threads, then GPU
   decompression; budgets and priorities.
9. **Residency.** Tiers, budget, eviction, per-resource waits.
10. **Lighting and ray tracing.** The game's own path, exact. Done when
    lighting matches a reference capture with no ambient term anywhere.
11. **The rest**, by frequency from the stub report: audio decoder kinds,
    input dispatch and other calls, each with a small test, and only once the
    stub report shows the game calls them.

## 6. Rules on every change

- One fix per change. Old path behind a `compare` switch, compare pixels,
  then delete the old path in the step the switch names.
- Fix the root cause once in shared code, and check every caller first.
- Each new piece of logic gets one small test.
- A shortcut with a known limit gets a `shortcut:` comment saying when to fix
  it properly, and if it skips, forces or approximates work it is a counted
  hatch.
- No game files, screenshots, captures, baselines or shader dumps in git.
- Never spin-wait.
