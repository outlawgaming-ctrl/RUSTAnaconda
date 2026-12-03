# The draw form of a translated shader

[design.md](design.md) §3 (wave64) and §5 step 5. The translator
(`anaconda-shader`) first had one form, the **wave form**: a host compute
thread runs one whole console wave, 64 lanes, and leaves its registers in a
buffer. That form is the reference a GPU can run, but a draw cannot use it:
the host rasteriser calls a vertex shader once a vertex and a pixel shader
once a pixel. This file is the design of the **draw form**, the one a host
vertex or pixel shader is made of, and the order it is built in.

Hardware facts here that are not seen in the title's own shaders are from
the open-source Mesa drivers for the same GPU family (MIT, a reference for
behaviour only). Each is marked where it still has to be seen on the
console.

## 1. The rule: a wave of the lanes the host launched

A host invocation runs the console program as a console wave **launched
with only its own lane**, as lane 0. Everything else is the wave form's:
the same instructions, by the same rules of `anaconda-wave`, with EXEC, VCC
and every scalar register whole. Nothing is reinterpreted "per lane"; a
lane mask is still 64 bits, and a branch on `execz` still asks whether any
lane is active.

The interpreter runs that very wave (`Wave64::launched`, `Wave64::alone`),
and the host shader is checked against it lane by lane, the way the wave
form is checked. So the draw form is exact for the wave it runs. What is
left is whether a lane hands on the same in that wave as in the wave the
console would have put it in. Which lanes share a wave is the console
hardware's choice and is not established, so a result that depends on it
could not be reproduced by any form. A program can see its wave-mates in
these ways, and each is closed or checked:

1. **A lane that was not launched becomes active** (a scalar write to
   EXEC sets its bit, as `s_wqm_b64 exec, exec` does). What its registers
   hold is not established, so a lane instruction run with such a bit in
   EXEC is refused (`launch::LANE_NOT_LAUNCHED`). A lane instruction is
   every instruction but the scalar ones, `v_readfirstlane` included. The
   refusal is at the lane instruction and not at the write: a program may
   set EXEC wide and narrow it again before any lane runs.
2. **An instruction moves a value between lanes or reads the lane's
   number** (DPP, `v_permlane*`, `ds_swizzle/permute/bpermute`,
   `v_readlane`, `v_writelane`, `v_mbcnt_*`). In a wave launched with only
   some lanes it is refused (`launch::CROSSES_UNLAUNCHED`).
   `v_readfirstlane` is not one: with only launched lanes active it reads
   a launched lane. An image sample that takes its level of detail from
   its quad's other lanes joins this list when sampling is lowered.
3. **A lane mask is read as a number** (`s_bcnt1_i32_b64 s0, exec`, a
   compare or an add of VCC, `src_execz` as a value). Refused where the
   instruction reads EXEC or VCC itself (`launch::MASK_AS_NUMBER`);
   moving and combining masks as masks, the `saveexec` family and the
   branches on `execz` and `vccz` are not such a read.
4. **What rule 3 cannot see**: a mask copied to an SGPR and counted
   there, SCC after a mask operation, a launch SGPR that is per wave (a
   lane count). These are not refused. The **packing check** (§6) runs a
   program's lanes alone and together on the interpreter and fails where
   a lane hands on something else. It is a test on the inputs it is
   given, not a proof; a program it fails is not drawn.

The lane is run as lane 0 whatever lane the console would give it. Only
the instructions of 2 and 3 can tell.

A wave of one active lane is the common case here where it is rare on the
console: every killed pixel is a wave with no lane active. What a program
does then (a scalar load, a loop left by a compare) runs for each of them,
and a stop reached that way is counted like any other.

### The quad launch (not built)

A pixel's wave on the console starts with the covered pixels active, and a
program that needs screen-space derivatives adds the other pixels of each
quad itself (`s_wqm`), then reads them with DPP or an image sample. In the
form of one lane such a program stops by rule 1 or 2, by name. Running it
needs a launch of the pixel's quad, which is more than a count of four:

- launched lanes (registers established) and lanes active at launch (the
  covered ones) become two things;
- the host pixel sits at its place in the quad, and its three neighbours'
  inputs are computed by it;
- rule 2 allows a source inside the launched lanes, and `alone` gets a
  quad counterpart, in the interpreter and the emitter together.

## 2. One lowering, two sizes

There is one emitter. A lowering is made for the lanes launched:

| | wave form (`lower`) | draw form (`lower_lane`) |
|---|---|---|
| lanes launched | 64 | 1 |
| a VGPR's state | 64 dwords | 1 dword |
| lane loops and scratch arrays | 64 turns | 1 turn |
| instructions of rules 2 and 3 | lowered | stop |
| EXEC outside the launch | cannot happen | stop at the lane instruction |

`Layout` sizes each slot by the lanes held. The scalar registers, the
status dwords, the program counter loop, memory (`mem_dword`), stops and
`Cost` are unchanged, so an instruction the wave form gains, the draw form
has, unless it is one of rule 2's.

## 3. Entry points

The lowered body reads and writes a wave state through `ld` and `st`. Three
entries give it that state:

- **Compute (`cs_5_0`)**: thread `x` runs the wave whose state is in the
  buffer, as today. For the draw form it is how the tests run it.
- **Vertex (`vs_5_0`)** and **pixel (`ps_5_0`)**: the state is a
  `static uint state[]` of the invocation. The entry writes every dword of
  it (zero where the launch gives nothing), runs the same loop, and turns
  the export slots into the stage's outputs.

What a draw entry is given:

| input | from | into |
|---|---|---|
| launch scalars: the SGPRs the console sets before a wave starts, and the primitive mask | `launch` (t1), the scalar head of a state as `Layout::store` makes it from a `Wave64`; a draw binds its own block by the root descriptor's address | SGPRs, VCC, M0, SCC, `PRIM_MASK` |
| vertex index | `SV_VertexID` (a draw with a base vertex is refused, §4) | the VGPR `Launch::vertex_index` names |
| a flat attribute channel | `nointerpolation uint4` input of the parameter it is linked to | its `Slot::Attribute` |
| memory | `memory` (t0), as the wave form | `mem_dword` |

The launch block is an image of the scalar head of a wave state, so the
host fills it with the code that fills a test's waves. EXEC starts as the
one lane.

What it hands on, each from the interpreter's `Exported` record through one
headless function in `anaconda-wave` (`export::meaning`), so the host
shader and its reference agree on what an export means:

| export | host output |
|---|---|
| `pos0` | `SV_Position`, the four dwords as floats |
| `paramN` | `nointerpolation uint4 PARAMn`, raw dwords |
| `mrtN` | the colour target its slot is mapped to, read by the target's export format: which channels a dword pair holds, and with `compr` whether the 16-bit halves are floats or integers |
| lane not active at a colour export with `vm` | `discard` |

`export::meaning` takes the export format of the target the slot is
mapped to; the caller looks the target up in the slot-to-target map. Both
are console pipeline state (§4). The formats read are `32_R`, `32_GR`,
`32_AR` (alpha in dword 1, as from gfx10), `32_ABGR` and `FP16_ABGR`
(compressed); the 16-bit integer and normalised formats are refused until a
shader is seen to use them.

Refused until established, as stops of their own: an export whose enabled
channels are not the ones its format needs, an export from a lane not
active without `vm`, a vertex program that ends without `pos0` or exports
`pos1`..`pos3` (point size, layer, clip distances), a pixel program that
ends with no colour export, two colour slots for one target (dual-source
blending), more parameters than the host stage has outputs.

## 4. Linking stages, and what is not established

- **Launch map.** In the title's first shaders the vertex index arrives in
  v0, s8/s9 hold the address the vertex shader builds its buffer
  descriptor from, and s10 the primitive mask. That is read off the code,
  not seen in a run. The stage record of the shader container has a
  register map that is not read yet. The map is a parameter of the entry
  (`Launch`), never a constant in the emitter. A launch SGPR found to be
  per wave is a stop.
- **Vertex index.** `SV_VertexID` leaves out the draw's base vertex.
  Whether the console's index register includes it is not established: a
  draw with a base other than 0, or with instances, is refused until it
  is seen.
- **Primitive mask.** Its format is never decoded: the host puts one value
  in the launch SGPR and in `PRIM_MASK`, and the interpreter's rule (an
  attribute is read only while M0 holds that value) carries over.
- **Attribute to parameter.** What a pixel attribute reads is console
  pipeline state that is not parsed yet: a vertex parameter by number, or
  a default value where the vertex stage exported none, with flags (flat
  shading, point sprite). `Linkage` holds one such entry per attribute. A
  pipeline built with the identity map before that state is read is a
  counted hatch with a deletion step.
- **Provoking vertex.** `v_interp_mov_f32 p0` reads the provoking vertex's
  value. The host's is the first vertex of a primitive. A console pipeline
  whose rasteriser state says the last is refused until the host form for
  it is written. An interpolated attribute (`v_interp_p1/p2`, refused
  today) needs all three vertices' values, which a `nointerpolation` input
  does not carry; how they reach the pixel entry is not designed.
- **Position.** `pos0` is clip-space x, y, z, w only under the console
  viewport and clip state D3D assumes (viewport transform on, w as w, z
  from 0 to w). A pipeline whose state says otherwise is refused.
- **Colour conversion.** The host target has the console's format and the
  host converts a float output by the same API family's rules; checked on
  the first real draws, not assumed past them. A NaN is compared as a
  NaN: its payload need not survive an output.

## 5. A lane that stops

A stop is the wave form's: the interpreter's refusal, by name. In a draw
there is no state buffer to read it from, so:

- each pipeline that can stop has a small `RWStructuredBuffer<uint> stops`,
  a count per stop reason, added to with `InterlockedAdd` before any
  `discard`; the host reads it with the frame and counts
  `Hatch::ShaderStopped` (as zero or not zero per reason: how often a
  vertex is shaded is the host's choice);
- a stopped vertex gives a NaN position, which drops its primitives, and a
  stopped pixel is discarded, so a lane that did not do its work draws
  nothing rather than something wrong.

A vertex shader that writes a buffer needs a device of Direct3D feature
level 11_1 or above. The level `D3D12CreateDevice` is given is only the
least it accepts, so the device stays requested at 11_0 (crates/d3d12,
`FEATURE_LEVEL`); the host pipelines check the device's highest level
(`D3D12_FEATURE_FEATURE_LEVELS`) where they are made (step 6). WARP has
12_1.

The buffer has a slot per reason (`Lowered::draw_stop_slots`): the step
limit, an export with no meaning in its stage (what `export::meaning`
refuses, a target the stage has no output for, a missing `pos0` or colour
target), then each of `Lowered::stops` in order. `Lowered::draw_outcome`
reads it back.

`Lowered::stops` still lists every stop a program can reach before it runs.

## 6. Tests

- **Lane by lane on the interpreter** (everywhere): every corpus program
  lowered for one lane has every stop the interpreter gives on lanes
  alone.
- **Lane by lane on a GPU** (Windows CI, WARP): the draw lowering in the
  compute entry, every corpus program, lanes of each world alone, compared
  with the interpreter on `alone(lane)`: registers, exports and how the
  run ended.
- **Packing check** (headless, `launch::packing_difference`): each active
  lane's exports alone equal the same lane's in its whole wave. A world
  whose whole wave stops is not compared, and the test counts the worlds
  it did compare. Run on the hand-written vertex and pixel shapes now; on
  the title's own shaders by the local game test once their launch block
  can be filled (§8 step 6). It compares exports as recorded until
  `export::meaning` exists, then by meaning, so a killed pixel that ends
  early alone is a discard both ways.
- **Draws** (Windows CI, WARP): points and a triangle through a vertex and
  a pixel entry made from the hand-written shapes; the target read back
  matches `export::meaning` of the interpreter's exports, and a stopped
  lane is counted.

## 7. Cost

§3 asks for the cost to be designed for. The draw form's lane loops have
one turn, so a vector instruction costs one lane's work. What remains:

- the program-counter loop (a switch per instruction) and the state
  array, the same in every program, so they are replaced in one place when
  measurement says so: straight-line and structured programs emitted as
  plain code calling the same per-instruction functions;
- the test of EXEC before each lane instruction, left out of a program
  that never writes EXEC wider;
- **late depth test**: a pixel shader that writes the stops buffer cannot
  be skipped for hidden pixels. Every draw entry has the buffer for now,
  since the step limit and an export with no meaning can stop any
  program; leaving it out of programs that provably cannot stop is for
  when measurement asks;
- compile time of the host compiler, measured per program on CI.

`Cost` reports per program.

## 8. Build order

1. `Wave64::launched`, `alone`, the refusals of §1 and the packing check;
   `lower_lane` and the sized `Layout`; the lane-by-lane tests. **Done
   with this file.** The title's ten first shaders lower for one lane with
   no instruction of rules 2 and 3.
2. `export::meaning` in `anaconda-wave`, with tests. **Done.**
3. The `state[]` storage and the vertex and pixel entries (`Launch`,
   `Linkage`); every corpus program compiled in all three profiles on CI,
   with its compile time. **Done:** `Lowered::vertex` and
   `Lowered::pixel` (crates/shader/src/draw.rs). The entries read exports
   by `export::meaning`'s rules in HLSL; a stopped or meaningless lane
   gives a NaN position or is discarded, uncounted until step 5. The WARP
   test prints each entry's compile times past the harness's capture.
4. The draw test on WARP. **Done:** crates/shader/tests/warp/draw.rs
   draws the vertex and pixel shapes as points and a triangle into a
   float target and compares it with `export::meaning` of the
   interpreter's exports; a pixel's inputs follow the vertex's outputs
   by register, so a pixel that skips a parameter is step 6's (done:
   `Linkage::handed_on`).
5. The stops buffer, its hatch count and the feature level. **Done:**
   `stops` in both entries (UAV u0 in the vertex entry, u7 in the pixel
   entry, since a pixel shader's UAVs share registers with its targets, so
   a pixel entry draws to at most seven), `Lowered::draw_stop_slots` and
   `draw_outcome` (one `Hatch::ShaderStopped` per reason reached); the
   WARP draw test draws a vertex that stops and finds it counted under the
   interpreter's reason.
6. `anaconda-api`: host pipelines from the translated shaders in place of
   the pipeline-state stand-ins, with the launch block filled from the
   console's draw state, and the packing check on the title's shaders.
   This step belongs with the run loop's owner. **Begun:** each graphics
   pipeline the title makes gets a run-log line on whether its vertex and
   pixel entries are made (`container::draw_entries`, reported by
   `container::draw_line`), with the launch map,
   a one-to-one attribute linkage, slot `n` to target `n` and export
   formats taken from the target formats all assumed. Under
   `ANACONDA_DRAW_PIPELINES=1` the run's GPU also compiles the entries and
   makes a host pipeline from them (`anaconda_d3d12::gpu::draw`, reached
   through `GpuMemory::draw_pipeline`), once for each description, on a
   device whose highest feature level is at least 11_1; the line names the
   pipeline's number or why it was not made, counted as
   `Hatch::PipelineMissing` (so are entries not made, under that switch).
   The pixel entry takes in every parameter its vertex hands on
   (`Linkage::handed_on`), so its inputs match the vertex's outputs
   register for register. The title's blend, rasteriser and
   depth-stencil state are not carried over yet. The packet reader decodes
   draws and their index and instance state, and `run::Executor` hands each
   to its queue (`Target::draw`). Next: find where the title's command
   lists write their packets (the title fills a list's fields itself), then
   draw each decoded draw with its pipeline, the launch block filled from
   the draw's state.
7. When a real shader needs them: the quad launch, the stage record's
   register map, the console's attribute map, export formats and
   provoking-vertex state.
