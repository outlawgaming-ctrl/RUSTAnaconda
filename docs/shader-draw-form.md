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
lane mask is still the whole wave's (64 bits, or 32 in a pixel marked for
such waves, §12.4 step 88), and a branch on `execz` still asks whether any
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
   some lanes it is refused (`launch::CROSSES_UNLAUNCHED`), but for one
   that moves each quad's values alike and within it, in a wave of whole
   quads (`launch::stays_in_quad`). `v_readfirstlane` is not one: with only
   launched lanes active it reads a launched lane. An image sample that
   takes its level of detail from its quad's other lanes is refused when
   they are not all held (`launch::LOD_FROM_QUAD`), unless its coordinates
   are interpolated on I and J and the wave was given their screen
   derivatives: then each lane's footprint is formed from its own
   interpolation (§11.10).
3. **A lane mask is read as a number** (`s_bcnt1_i32_b64 s0, exec`, a
   compare or an add of VCC, `src_execz` as a value). Refused where the
   instruction reads EXEC or VCC itself (`launch::MASK_AS_NUMBER`);
   moving, combining and selecting masks as masks (`s_cselect_b64 vcc,
   exec, 0`), the `saveexec` family and the branches on `execz` and
   `vccz` are not such a read.
4. **What rule 3 cannot see**: a mask copied to an SGPR and counted
   there, SCC after a mask operation, a launch SGPR that is per wave (a
   lane count). These are not refused. The **packing check** (§6) runs a
   program's lanes alone and together on the interpreter and fails where
   a lane hands on something else. It is a test on the inputs it is
   given, not a proof; a program it fails is not drawn.

A lane run alone is run as lane 0 whatever lane the console would give it;
a quad's pixels are lanes 0 to 3: top left, top right, bottom left and
bottom right. Only the instructions of 2 and 3 can tell.

A wave of one active lane is the common case here where it is rare on the
console: every killed pixel is a wave with no lane active. What a program
does then (a scalar load, a loop left by a compare) runs for each of them,
and a stop reached that way is counted like any other.

### The quad launch

A pixel's wave on the console starts with the covered pixels active, and a
program that needs screen-space derivatives adds the other pixels of each
quad itself (`s_wqm`), then reads them with DPP or an image sample. In the
form of one lane such a program stops by rule 1 or 2, by name. So a pixel
program that needs its neighbours runs as a wave of its whole quad
(§11.7): four lanes launched, of which those covered are active, and the
host pixel's own lane is the one at its place in the quad.

## 2. One lowering, three sizes

There is one emitter. A lowering is made for the lanes launched:

| | wave form (`lower`) | draw form (`lower_lane`) | quad form (`lower_quad`) |
|---|---|---|---|
| lanes launched | 64, or 32 in waves of 32 lanes | 1 | 4 |
| a VGPR's state | a dword a lane | 1 dword | 4 dwords |
| lane loops and scratch arrays | a turn a lane | 1 turn | 4 turns |
| instructions of rule 2 | lowered | stop | lowered where they stay in the quad |
| instructions of rule 3 | lowered | stop | stop |
| EXEC outside the launch | cannot happen | stop at the lane instruction | stop at the lane instruction |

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
| launch scalars: the SGPRs the console sets before a wave starts, and the primitive mask | `launch` (t1), the block `Layout::launch` makes: the scalar head of a state as `Layout::store` makes it from a `Wave64`, then the tail (§9.6); a draw binds its own block by the root descriptor's address | SGPRs, VCC, M0, SCC, `PRIM_MASK` |
| vertex index | `SV_VertexID`, from 0: the draw's start or base vertex moves the fetch's buffer instead (§4) | the VGPR `Launch::vertex_index` names |
| a flat attribute channel | `nointerpolation uint4` input of the parameter it is linked to | its `Slot::Attribute` |
| memory | `memory` (t0), one region's dwords raw, as the wave form, and `memory1` (t3), a draw's second region (its first descriptor table's), read where the first gives nothing (a mesh draw's waves, and an entry whose own launch names a later table or the view heap, read up to eight, §12.4 steps 86, 93 and 104); each region's base and size from the launch block's tail | `mem_dword` |

The launch block is an image of the scalar head of a wave state, so the
host fills it with the code that fills a test's waves. EXEC starts as the
one lane, or in a quad as the lanes of the pixels the host covers (§11.7).

What it hands on, each from the interpreter's `Exported` record through one
headless function in `anaconda-wave` (`export::meaning`), so the host
shader and its reference agree on what an export means:

| export | host output |
|---|---|
| `pos0` | `SV_Position`, the four dwords as floats |
| `paramN` | `nointerpolation uint4 PARAMn`, raw dwords |
| `mrtN` | the colour target its slot is mapped to, read by the target's export format: which channels a dword pair holds, and with `compr` whether the 16-bit halves are floats or integers. The export is the one patched in for the bound target's format (§8 step 6), not the shipped one |
| `null` | nothing: the pixel gives its depth alone, or leaves its targets to the colours it exports (§12.4 step 106) |
| lane not active at the last colour export with `vm`, one to `null` too (`export::valid`) | `discard` |

`export::meaning` takes the export format of the target the slot is
mapped to; the caller looks the target up in the slot-to-target map. Both
are console pipeline state (§4). The formats read are `32_R`, `32_GR`,
`32_AR` (alpha in dword 1, as from gfx10), `32_ABGR` and `FP16_ABGR`
(compressed); the 16-bit integer and normalised formats are refused until a
shader is seen to use them.

Refused until established, as stops of their own: an export whose enabled
channels are not the ones its format needs, an export from a lane not active
that no export with `vm` says is not valid, exports with `vm` that differ
with none of them the `done` one, a vertex program that ends without `pos0`
or exports `pos1`..`pos3` (point size, layer, clip distances), a pixel
program that ends with no colour for a target it is drawn to, or with none
and no export to `null`, two colour slots for one target (dual-source
blending), more parameters than the host stage has outputs.

**Code runs and calls (interpreter built; shader resources PR 10a).**
`anaconda-wave` runs a program made of code runs (`jump::Code`): the main
run, and callees each at the address of its first dword. `s_setpc_b64` and
`s_swappc_b64` go to a 64-bit address found among the known entries, the
callees' entries and the dwords after the calls the wave has made to
SGPRs; any other address is refused (`CODE_NOT_GIVEN`). A call
(`s_swappc_b64`, `s_call_b64`) writes a link token (`jump::link`, naming
the code run and the dword after the call) as its return address, because
the address the console runs code at is not established. A call that
would write it anywhere but SGPRs or `null` is refused, and a call to
`null` hands over no token. A call with a literal source is refused
(`CALL_LITERAL`): the ISA guide's words and pseudo-code disagree on where
its return address is. The interpreter has no provenance, so a
token read as a number is not refused there. Behind the vertex fetch the
scan behind the call refuses a read of the pair before every path has
written it (`LinkRead`, §10, vertex fetch 3, narrowed in 6c). Until the call lowering, the lowering
links no callee: every call stops with `NO_CALLEE` and every
`s_setpc_b64` with `CODE_NOT_GIVEN`. The one exception is a vertex
program lowered with a fetch plan (vertex fetch 6b, §4 vertex inputs):
its `s_swappc_b64` at dword 0 runs the fetch instead and goes on to
dword 1.

### Rectangle lists (built)

The design is design/rect-list.md in the project files: the console draws
a rectangle-list primitive (topology 0x11) from three corners and makes the
fourth itself, the corner opposite the right angle. The host keeps the
vertex entry as it is, three runs per rectangle, and puts a geometry entry
after it that draws each rectangle as two triangles.

The pivot rule is inferred, not stated by any source. It is the one rule
that fits three corner orders that each draw a whole rectangle: Mesa's
r600 `r600_draw_rectangle` (`src/gallium/drivers/r600/r600_pipe_common.c`)
and radv's `nir_gen_rect_vertices` (`src/compiler/nir/nir_builder.c`) both
send the right angle as vertex 0, and the title's two logged rectangle
draws send it as vertex 1. That the fourth corner is made after the vertex
stage, by the rasteriser, is from radeonsi and radv setting a rectangle
list as the output primitive type (`src/gallium/drivers/radeonsi/si_pipe.h`,
`src/amd/vulkan/radv_shader_graphics.h`). These are behaviour references
only; no code was taken from them. No picture has shown the rule on the
console, so corners that are not an axis-aligned right angle are refused.

Built, in `anaconda-shader` (the first step):

- `rect::fourth(corners)` is the reference. Corners are the vertex entry's
  positions as raw dwords. A corner with a NaN component (the vertex
  entry's stop marker) or three corners that cover no area (two equal, or
  all on one x or one y) give `Ok(None)`: dropped and counted nowhere.
  Unequal z or w, or a w not above zero, is `GeometryStop::NotFlat`. Three
  corners where none is an axis-aligned right angle are
  `GeometryStop::NotAligned`. Otherwise it returns the pivot and the fourth
  corner, chosen by selection, each component a bit copy: x of the
  neighbour whose x differs from the pivot's, y of the one whose y
  differs, z and w the pivot's. Equality is float equality done on the
  bits, so +0 equals -0. `Rect::second` gives the second triangle, the
  fourth corner then the pivot's previous and next corners in console
  order, which shares the diagonal with the first and winds the same way.
- `rectangle(handed_on)` is the geometry entry, for `GEOMETRY_PROFILE`
  (`gs_5_0`), entry `main`. It takes `Vertex` as the vertex entry hands it
  on (the same field text) and hands on the same `Vertex`. It does not
  pass `SV_PrimitiveID` through, because no pixel entry reads it yet: a
  vertex entry may hand on `PARAMETERS_OUT` (31) parameters, and position
  and 31 parameters fill all 32 geometry output registers, so a primitive
  id would be a 33rd. A pixel entry that reads it will need the geometry
  entry to refuse a vertex that hands on 31. It makes `rect::fourth`'s choices with the same
  integer comparisons, emits the three corners as given and then
  `Rect::second`, each its own strip (`maxvertexcount(6)`), every vertex
  with vertex 0's parameters (the console's flat read is P0). It counts
  each `GeometryStop` in its own `stops` buffer at UAV register
  `GEOMETRY_STOPS` (u1), one dword per reason in `GeometryStop::slot` order;
  the vertex entry's buffer is not shared, because its length is the
  program's `draw_stop_slots`.

Checked: compiled and unit tested, each guard of `fourth` removed in turn
to see a test fail. The generated text was compiled locally with
glslang as a geometry shader (with no, two and 31 parameters handed on;
glslang does not check Direct3D's register limits), and its body run on lavapipe (as compute,
with only the entry line and `Append` replaced) on about 120,000 corner
sets against `fourth`, bit for bit, with each guard of the shader removed
in turn to see the comparison fail. Not compiled with FXC, not run as a
geometry stage, not run in the game.

The second step carries it to the host (design/rect-list.md §5):

- `anaconda_pipeline::carried` takes topology type 19
  (`TOPOLOGY_RECTANGLE`) as a rectangle pipeline, drawn with cull mode
  none also when its stream asks to cull back faces, and then with the
  front stencil operations on both host faces (§12.4 step 68). It refuses
  by name one that culls front faces, and one that culls none and whose
  stencil operations differ by face. `host_topology` gives the host type,
  triangle, and the description keeps 19 as its mark.
- The api's draw line builds the vertex, geometry and pixel entries for a
  rectangle pipeline (", geometry made for a rectangle list"); the
  geometry entry is `rectangle` of what the vertex entry hands on
  (`DrawEntry::handed_on`), made when the description's pipeline is made,
  and `DrawPipeline::geometry` carries it. `DrawPipelines` compiles it for
  `GEOMETRY_PROFILE` and `draw::pipeline` sets it as the pipeline's GS.
- The draw root signature has a fifth parameter, `GEOMETRY_STOPS_ROOT`, a
  root UAV at `GEOMETRY_STOPS` seen by the geometry stage only;
  `Arguments::geometry_stops` names its buffer, and `GeometryStop::outcome`
  reads it back and counts each reason reached once as
  `Hatch::ShaderStopped`, as `draw_outcome` does for the other stages.
  Only the tests read it back so far: a run's resolver (`Unproven`) gives
  no `Arguments`, so no run binds or reads any stage's stops yet.
- The replay decode hands a draw under the rectangle list on as a
  triangle list, its vertex count the console's, under a rectangle
  pipeline only. It refuses by name a rectangle list under any other
  pipeline (`Unresolved::RectangleTopologyType`), a triangle list under a
  rectangle pipeline (`Unresolved::TrianglesUnderRectangles`) and a
  rectangle list whose vertex count is not a multiple of three
  (`Unresolved::RectangleVertices`); the draw dump names the same.

Checked: compiled for Linux and for Windows (clippy), unit tested, each
of the cull (replaced in §12.4 step 68) and vertex-count guards removed in
turn to see a test fail;
the generated geometry text compiled with glslang. The WARP tests (each
corner order covering each pixel once by additive blending with vertex
0's parameter, a rotated and an unflat rectangle drawing nothing and
counting once, a stopped corner counted as the vertex's stop only) are
compiled, not run here; they run on Windows CI. Not run in the game.

## 4. Linking stages, and what is not established

- **Launch map.** In the title's first shaders the vertex index arrives in
  v0, s8/s9 hold the address the vertex shader builds its buffer
  descriptor from, and s10 the primitive mask. That is read off the code,
  not seen in a run. The stage record's user-SGPR table is read
  (`anaconda_pipeline::launch`, §9.9 step 8): rows of five dwords whose
  kind is the root parameter's type (0 root constants, 1 a root view, 3 a
  descriptor table slot, 4 a static sampler with no SGPR, 5 the view heap's
  base in one SGPR, §12.4 step 104, 6 one SGPR, not known) and whose dword 4
  holds the root parameter in bits 8
  to 15 and the first SGPR in bits 0 to 7. That layout holds in every
  title shader (static 104); its meaning is inferred from the draw dumps.
  The primitive mask's SGPR, the one after the pixel stage's user SGPRs,
  is assumed. The map is a parameter of the entry (`Launch`), never a
  constant in the emitter. A launch SGPR found to be per wave is a stop.
- **Vertex inputs.** A vertex shader with an input that is not a system
  value calls a fetch at dword 0 whose code no container holds
  (design/vertex-fetch.md). Its stage record says what the fetch hands
  back: input entries at +0x78 (input register, used components, first
  VGPR: v4, then four more for each next entry), their count at +0x118,
  and at +0x220 the mask of those VGPRs plus v0 for `SV_VertexID` and v3
  for `SV_InstanceID`. `anaconda_shader::input` reads that record and the
  input signature, refusing by name any record that breaks a rule the
  title's records held; the meaning of each field is inferred (vertex
  fetch 2a: compiled and unit tested, and the game census counts its
  refusals). `input::plan` joins the record to the pipeline's input
  layout by semantic name, without case, and index (vertex fetch 2b),
  for formats 6, 16, 28 and 30 (6c, from run 116), and 2, 10 and 41
  (§12.4 step 96), on any slots (step 141) at offsets that are multiples of
  4, and refuses by name otherwise. Compiled and unit tested, not run in
  the game.
- **Vertex fetch (vertex fetch 6b, lowering built; the api passes the
  layout from vertex fetch 7a).** Given the pipeline's input layout, `container::draw_entries`
  makes the plan, runs the scan behind the call over what the lowering
  reaches (`input::behind_call`), and lowers the vertex program with the
  fetch in place of the call at dword 0 (`lower_lane_fetching`), as
  `anaconda_wave::fetch` runs it: for each active lane, the vertex whose
  index v0 holds at launch is read from the buffer in the launch block's
  header (§9.6), or from each of several (§12.4 step 141), each used component written to its VGPR (v4 on, as the
  record says; the others keep their launch value), a float as it is and
  a normalised byte through a table of the interpreter's 256 bit patterns,
  so no float arithmetic runs in HLSL, an unsigned byte zero-extended, and
  a half float widened as `v_cvt_f32_f16` widens it (§12.4 step 96). Then the link token goes to s[4:5]
  and the wave goes on at dword 1. A lane whose index is past the
  buffer's last vertex stops the wave with `FETCH_RANGE`, a dword not
  given with `NOT_GIVEN`, and, in a wave launched with lane 0 alone, a
  lane active that was not launched with `LANE_NOT_LAUNCHED` first, all
  as named stops of the call. The buffer header's constants and
  `fetch_dword` are emitted with the fetch only, so a program lowered
  without one is unchanged. A refused plan or scan (a way back to dword
  0 is `LinkRead`: a second fetch would read v0 as it is then), or a
  record whose dword 0 is not a call the fetch is lowered in place of
  (`NoCall`), keeps the entry lowered as before, stopped at dword 0 with
  `NO_CALLEE`, and the draw line adds `fetch refused:` and the name.
  Refused inputs are said once, as the inputs' refusal. The api passes
  the layout of the first pipeline seen with a code pair (vertex fetch
  7a): the entries are not keyed on it, so no description renumbers. The
  entries keep that plan and each recorded pipeline is told whether its
  own plan is another (`list::Pipeline::plan_changed`; plans, not
  layouts, are compared, so an element the shader does not read changes
  nothing). The resolver drops a draw of a pipeline of another plan as
  `Unresolved::LayoutChanged`, logged once a description with both
  layout numbers (`list::resolve::fetch_buffers`). Since vertex fetch 7b
  the resolver writes each buffer a fetching entry's plan reads into the
  launch block (§9.6), and drops the draw as
  `Unresolved::VertexBuffer` when a slot is not bound or its view
  cannot be read, or as `Unresolved::FetchRegion` when a root view chose
  the region and a lone buffer is not all in it. A made fetching draw counts
  `Hatch::VertexFetchAssumed`, and its description's first logs vertex 0
  and what is assumed (the plan, the buffer, "host-written fetch").
  Compiled and unit tested on Linux; the lowered fetch against the
  interpreter on every format, in range, past the buffer and past the
  memory is a WARP test, compiled and first run on Windows CI, as is a
  resolver draw that fetches its triangle with no root view.
- **v0, v3 and the input VGPRs at launch.** v0 is the vertex index for
  every vertex wave, fetching or not: the vertex entry writes it when the
  layout holds v0, and a fetching program's layout always does, since
  the fetch reads it. A fetching program drawn with the index anywhere
  but v0 is not made (`DrawError::FetchIndex`). v3 is given
  `SV_InstanceID` when the layout holds it and the index is not there.
  The input VGPRs hold nothing at launch: the fetch writes them.
- **Vertex index.** v0 and v3 leave out the draw's start (or base)
  vertex and start instance, as AMD's drivers launch them on gfx10 and as
  D3D's `SV_VertexID` and `SV_InstanceID` do: the start or base vertex is
  added only where the fetch reads, so the host draws from vertex 0 and
  moves the fetch's buffer on by it (`Buffer::from_vertex`, through
  `Draw::first_vertex`). A negative base vertex, and a start instance
  other than 0, are still refused: the first would read before the view,
  and a title shader may read the second from a user SGPR the host does
  not fill. That v0 is zero based is AMD's and D3D's rule, not read on
  the console; it matters only to a program that reads v0 without the
  fetch.
- **Primitive mask.** Its format is never decoded: the host puts one value
  in the launch SGPR and in `PRIM_MASK`, and the interpreter's rule (an
  attribute is read only while M0 holds that value) carries over. A
  pipeline with no pixel stage is launched with no mask SGPR (§12.4
  step 27).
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

A float instruction has a stop for each refusal its values can bring
(`anaconda_wave::float`): a NaN, a denormal or a result at or below the
smallest normal, zeros of both signs in a minimum, maximum or median or a
clamp of -0, a fraction that rounds to 1.0, a float past the range of the
integer it is converted to, an infinity that the output modifier halves. Each is a slot of the buffer, none to four an
instruction, before its clamp and output modifier (a compare has at most
the denormal's, an integer made a float none), and in a wave the first lane
to refuse names the stop. They
go when the program resource register, which holds the console's float
mode, reaches the launch block (`Launch`); until then a program's float
work is done only for the values whose result does not depend on that
mode.

The small integer operations add one stop of that kind: `s_bfe_u32` of
a field 32 or more bits wide (`anaconda_wave::scalar::FIELD_WIDTH`), a
width the vendor's reference guide gives no mask for. The others have
none. A shift count is its low 5 bits, in `v_lshl_add_u32` as in the
shifts that were there, which the same guide states, so no count stops a
wave. A byte made a float (`v_cvt_f32_ubyte0`..`3`) is exact whatever the
float mode and is not counted as approximate; its clamp and omod stop
every wave by name, as modifiers not applied, and so do the SDWA forms of
`ubyte1` to `3`; `ubyte0` takes SDWA (§12.4 step 112), and all four take DPP
(step 117).
`v_mul_hi_u32` and `s_mulk_i32` are exact. The first instruction batch
(§12.4 step 5) adds 22 integer vector opcodes with no stop of their own:
the minimum, maximum and their three-source forms, unsigned and signed;
the three-source sums, ors and shifts; the 24-bit multiply-adds; the bit
field extracts, whose offset and width are their low 5 bits (a width of 0
gives 0); the byte permute with its sign and constant selectors; and the
bit searches, which give -1 when they find no bit. A VOP3 clamp on any of
them stops a wave by name. The scalar batch adds the bit reversal, the
high products, the minimum and maximum (SCC set when source 0 is chosen;
on equal sources a minimum chooses source 1, a maximum source 0), `s_addk_i32` (SCC the signed overflow) and
`s_bfe_i32`, which stops a wave by name for a field 32 or more bits wide
or one that runs past bit 31. The SOPK counter waits go on to the next
instruction, as `s_waitcnt` does: every memory access that runs has its
whole effect in its own instruction. The sources are in
[CREDITS.md](../CREDITS.md).

The typed load batch runs `buffer_load_format_x` to `xyzw`, whose format
is the descriptor's, and the MTBUF `tbuffer_load_format_x` to `xyzw`,
whose format is the instruction's (`anaconda_wave::memory`). It reads
8-, 16- and 32-bit channels, one to four, as UNORM, SNORM, UINT, SINT or
FLOAT, and since §12.4 step 119 the scaled ones and the packed ones of
2, 10 and 11 bits: 63 of the unified formats. The conversions are exact,
by the Direct3D 11.3 rules (the quotient rounded once; a half float
widened, its subnormals made normal), and the descriptor's channel
selects give 0, 1 (1.0 for a format read as floats) or a channel. The
descriptor shapes and range checks are the dword loads', applied to the
whole element; an element out of range reads 0. Each other case stops a
wave by name: another format (the 14 that step leaves out, and the
invalid ones), a channel select that is reserved or names a channel the
format lacks, an element not aligned to its channel size or straddling
the stride or `num_records` it is checked against, and a NaN of 16 bits
or fewer. The lowering reads a MUBUF load's format through a table of
128 entries (`TYPED_FACTS`) and an MTBUF load's as a constant, moves each
channel down from its byte by constant shifts, and makes the four at once,
by the same arithmetic for every format.

A write of the float mode (`s_setreg_imm32_b32`, the shader resources
plan's D5) runs when it writes only MODE bits 7:0, leaves single floats
rounding to nearest even and does not keep their denormals in results, which
the float work assumes. Of those bits the
shader keeps one field, the round mode of half and double floats (bits
3:2; step 85), as a dword that says whether these round toward zero:
the title's only writes set that field alone, to nearest even or toward
zero (run 82's survey). `v_cvt_f16_f32`, `v_interp_p2_f16`, the
`v_fma_mixlo_f16` and `v_fma_mixhi_f16` of step 95, the half-float
arithmetic of step 113 and the doubles of step 121 round by it, and a launch
is taken to give nearest even (§11.9). The rest of the
denormal fields it does not read: denormals in and out of float arithmetic
stop by value, and a half denormal is kept, counted as approximate. Every
other write stops every wave that reaches it, with the instruction
(its register, bits and literal) in the stop's text
(`anaconda_wave::scalar`): `MODE_ROUND` for a single-float round mode
other than nearest even, `MODE_HALF_ROUND` for a half-float one that is
neither of the two or a write of one of its bits, `MODE_DENORMALS_KEPT` for
a mode that keeps single-float denormals in results (step 97), and
`REGISTER_BITS` for
another register, MODE bits above 7 or a range reaching past them.
`s_setreg_b32` and `s_getreg_b32` are not run. The mode at launch is not
known, so a shader that rounds stays counted as approximate below.

A shader that holds a float result that is not established says so
(`Lowered::approximations`), and each read of a wave's or a draw's outcome
counts it once as `Hatch::ShaderApproximate`, whether or not a lane ran
the instruction. There are six kinds: a result that rounds (sums,
products, the fused multiply-add, the fraction, an integer made a float, a
sum of doubles, a double made a single float),
on the assumption that the console rounds to nearest even; a conversion to
or from a half float, a pack of two, and arithmetic or a compare of them
(step 113), on the assumption that the console keeps half denormals and, in
a conversion, a NaN's payload (`vector::rests_on_half_mode`); a
result with an output modifier, on the assumption that the mode lets it
apply (`float::Output`, step 97); a float made a byte of a dword, on the
assumption that it rounds toward zero and is held to 0 to 255
(`v_cvt_pk_u8_f32`, step 101); a typed load of 16 bits a result, on the
assumption of how the console narrows it (`memory::Typed::narrowed`, step
103); and the
reciprocal and roots, which run as a stand-in for the console's results,
known only to about one unit in the last place: the reciprocal and the
square root correctly rounded, and `v_rsq_f32` as the reciprocal of that
root, never more than one unit from the correctly rounded value. The power
of two and the base-two logarithm (§12.4 step 14) and the sine and the
cosine (step 92) are such stand-ins too, within 0.51 units. No switch turns
either off.

## 6. Tests

- **Lane by lane on the interpreter** (everywhere): every corpus program
  lowered for one lane has every stop the interpreter gives on lanes
  alone.
- **Lane by lane on a GPU** (Windows CI, WARP): the draw lowering in the
  compute entry, every corpus program, lanes of each world alone, compared
  with the interpreter on `alone(lane)`: registers, exports and how the
  run ended.
- **Packing check** (headless, `launch::packing_difference`): each active
  lane's exports alone equal the same lane's in its whole wave, and so do
  the images and the memory all lanes leave (steps 124, 130 and 138), run alone
  one after the other. A program whose lanes reach one texel or dword by
  several instructions may so be reported for the order alone. A world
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
- **Float arithmetic**: the shader works floats out in integers and the
  interpreter with the host's floats, so each checks the other. The
  corpus has worlds of float triples for it (`corpus::FLOAT_TRIPLES`:
  ties, carries, cancellation, exponents 0 to 66 apart, products that
  dominate, are dominated and cancel; `corpus::FLOAT_EDGES`: each refusal
  at its edge and its neighbour, every one a lane run alone; normals from
  a fixed seed). The interpreter's own results are checked against bits
  worked out by hand (`float/tests.rs`); the shader is checked only
  against the interpreter, on the worlds' values.

## 7. Cost

§3 asks for the cost to be designed for. The draw form's lane loops have
one turn, so a vector instruction costs one lane's work, and four for a
pixel run as its whole quad (§11.7 has its measured cost). What remains:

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
- compile time of the host compiler, measured per program on CI;
- **float arithmetic in integers**: a sum, product or fused sum is a few
  hundred integer operations a lane where the host has one float
  instruction, and a reciprocal or root loops 26 times. The host compiler
  inlines the helper into every instruction that calls it, so the text it
  compiles grows with the program's float instructions. Not measured yet:
  the compile time of a title-sized program (tens of fused sums, 64 lanes
  in the wave form) under the host compiler is to be measured on CI
  before such programs are lowered in a run. If it is too long, the float
  helpers are called from one place a step (the instruction leaves its
  operands and an operation number, and one switch after the lane loop's
  fetch runs it), so each is compiled once a program.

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
   pipeline the title makes (since §12.4 step 75, each it draws with) gets a
   run-log line on whether its vertex and pixel entries are made
   (`container::draw_entries`, reported by `container::draw_line`), with the
   launch map,
   a one-to-one attribute linkage, slot `n` to target `n` and export
   formats taken from the target formats all assumed. The shipped pixel
   code holds one format's export whatever the target, and the console
   runtime patches the export in for each bound target's format (the
   pixel record's export table). `container::draw_entries` lowers that
   patched code (`ConsoleShader::patched_program`), never the shipped
   code. A bound target with no patch or no snippet for its format, a
   patch over the identity or past the program, or more than eight
   targets is refused, and the line says the pixel is `not patched` and
   why; a container that does not parse is `not read`. The shortcut: a
   bound target the shader does not write is refused, not left
   unpatched. The `[shader]` line, the survey and the evidence line still
   read the shipped code (the evidence line names where each target is
   patched and the format the code ships, both through one patch window
   check). So the draw line names each made entry's stops, the pixel's
   from the patched code. Compiled and unit tested on synthetic
   containers; not run in the game. Under
   `ANACONDA_DRAW_PIPELINES=1` the run's GPU also compiles the entries and
   makes a host pipeline from them (`anaconda_d3d12::gpu::draw`, reached
   through `GpuMemory::draw_pipeline`), once for each description, on a
   device whose highest feature level is at least 11_1; the line names the
   pipeline's number or why it was not made, counted as
   `Hatch::PipelineMissing` (so are entries not made, under that switch).
   The pixel entry takes in every parameter its vertex hands on
   (`Linkage::handed_on`), so its inputs match the vertex's outputs
   register for register. The title's blend, sample mask, rasteriser and
   depth-stencil state are carried into the host pipeline, or the line
   names why not (§9.9 step 9). The packet reader decodes
   draws and their index and instance state, but no run has found packets
   in the title's lists. Run 42 saw the title write list fields itself. Run
   59's report saw no field set in the first eight close or reset calls it
   logged, and saw the title call list methods the host does not serve.
   Which of these carries the draws is not known. Next: the trace run that
   names each unserved method's arguments and rate, prints list fields at
   draw-shaped calls and checks every close (§9).
7. When a real shader needs them: the stage record's
   register map, the console's attribute map, export formats read from
   the console's pipeline state (now assumed from the target formats;
   the export patch is applied, step 6) and provoking-vertex state.

## 9. List methods and list fields: where draws may come from (step 6)

Status: design. The evidence step (§9.4) is built and was run in the game
(run 62). The recording types (§9.9 step 4) are built, compiled and unit
tested. The list handlers (§9.9 step 5) are built for eleven slots (12,
21, 22, 23, 25, 32, 33, 34, 48, 50 and 52), compiled and unit tested, behind
`ANACONDA_DRAW_REPLAY`, and not run in the game. Pipeline identity (§9.9 step 3) is built, compiled and
unit tested. Pipeline state (§9.9 step 9) is built, compiled and unit
tested. The replayer (§9.9 step 10) is built with the limits that step
names: compiled and unit tested, its WARP test compiled only, and in a run
it refuses every draw and clear. The slot list is from run 59, and run 62 settled part of it
on the trace side (§9.3). §9.9 is the planned order of changes.

### 9.1 What is known

Step 6 assumed the title writes command packets into its lists. No run has
found packets. Two other sources are open, and both stay open until the
trace run (the first run in the game with the logger of §9.4):

- **List methods.** The title calls list, queue and allocator methods that
  the host answers `E_NOTIMPL` (run 59). Each call counts as
  `Hatch::GraphicsNotServed`.
- **List fields.** The title writes a list's fields itself, up to +0x564
  (run 42: a bound pipeline's 32 bytes at +0x544). Run 59's report says the
  first eight close or reset calls it logged showed no field set. Close and
  the slot 139 reset share one handler and one counter, so those eight are
  the first of either, early in the run. The kept run 59 notes hold no close
  line, so this cannot be checked again from them.

Limits of the run 59 evidence:

- Only the first call of each method was logged.
- Only three argument registers were logged (rdx, r8, r9). No stack
  arguments. No float registers.
- A register the call site did not set holds what the last host call left in
  it. One r8, r9 pair repeats over seven methods, six of them in a row.
  Other values repeat across unrelated methods too. The repeating pair's r9
  value also shows up alone, so a lone r9 is not evidence. For most lines
  only rdx is evidence, and for a few rdx and r8.
- The run gave one `GraphicsNotServed` total. Part of it has a log line,
  mostly objects made. Method calls are an unmeasured part of the rest,
  which also holds frame waits. There is no count for any method. The
  numbers are in the run notes.
- The notes say 44 unserved methods were called. They hold lines for 33 (28
  list, 3 queue, 2 allocator). The other 11 are not named.
- Run 59 counted no queue method. Run 60 did, with a debugger, and nothing
  else:
  - The queue's execute-shaped method (slot 35) is called more than once
    between presents, in every frame counted. The count began some time
    after start-up. A frame submits several lists.
  - One thread makes every submit, on one queue.
  - The present, the submits and the start of the frame wait fall close
    together. The wait fills the rest of the frame.
  - Queue slot 31 was called a few times, all before the counted frames, on
    another queue and from another thread. It was not called in a counted
    frame.
  - Run 60 logged no list method and no list field.
  - The counts and times are in the run notes.
- One draw-shaped call was seen, at PC slot 12. Its counts have the shape of
  a full-screen pass. Its rate is unknown. No
  indexed draw and no index buffer call was logged. Whether scene draws come
  through slot 12, a console-only slot, list fields, or not yet at all is
  not known.

Run 62 was the trace run. It logged every list method with its words, in
named frames and in call order:

- Slots 0 to 25 match the PC numbering. Slots 32 to 52 sit four slots
  after the PC's: console slot N fits PC slot N−4 wherever the shape can be
  checked. Above 52 the shift is not constant, and slots 126 to 146 are
  console only.
- Heaps, root signatures, root tables, vertex buffers and render targets
  are bound by methods in that range (§9.3).
- No close or reset in run 62 had a list field set. In that run the lists
  recorded by methods got their draw state by methods, not by fields.
- Run 62 saw no scene draw: only three full-screen draws a frame, at slot
  12. One list is set up once at load, never reset or recorded by any
  method, and submitted every frame.
- Run 63 read that list at a submit. It holds only its vtable; every
  other byte is zero. It carries no packets. The two console-only methods
  that set it up (slots 131 and 132) take sizes and flags as plain numbers,
  no pointer, and the title does not test their result.
- Run 63 read the call sites of slots 12, 21, 22, 23, 25 and 50 and of
  both queue execute sites. At the draw and pipeline sites the title first
  compares one list field with another: a write cursor at +0x18 against a
  limit at +0x28 or +0x30. Below the limit it writes the command into the
  list's buffer itself and calls no method. At or past the limit it calls
  the method. The host leaves every list field zero, so the cursor is never
  below the limit and every command comes as a method call. This is why
  run 42's inline writes are not seen.
- **The host keeps those list fields zero on purpose.** Methods have the PC
  shape and can be checked argument by argument. The inline form is the
  console's own packet stream. So the host never gives a list a command
  buffer, and slots 131 and 132 stay answered without one.
- So the scene's draws are not hidden in a buffer. The title did not draw
  a scene in these 60 second runs. What it waits for is not known.

`anaconda-pm4` stays as it is. Its fences are used. Its draw decoding
(`Target::draw`, `DrawCall`) is not extended. `DrawCall` carries a packet
register map, so it cannot describe a method-recorded draw. Removing it is
the owner's call, after a run has checked every close.

### 9.2 The rule for serving a method

The PC slot order is a hypothesis. It picks a name to test. It never picks a
signature. The console queue is already known to differ: its `Signal`,
`Wait` and `GetTimestampFrequency` sit two slots after the PC's (run 40),
and the list's reset is at slot 139. So the console interfaces insert
methods, and a shift may start at any slot.

A list, queue, allocator or device method is served only when all four hold:

1. The call site's code shows which registers and stack words the title
   sets, and whether it tests the result.
2. A run shows at least four calls whose argument words agree with that.
   They come from more than one frame, and from more than one call site
   where the method has several.
3. The handler checks every argument. A failed check goes to `unserved`
   (counted, `E_NOTIMPL`), as today.
4. The method's effect is real, or its drop is counted by a `Hatch`.

Served so far (§9.9 steps 5 and 11), each with its call site read in
run 63, run 68, run 69, run 78, run 83, run 88 or run 92:

| Slot | Signature |
|---|---|
| list 12 | `DrawInstanced(u32 vertices, u32 instances, u32 start vertex, u32 start instance)`; call site read in run 69; a recorded draw that is not made counts `Hatch::DrawDropped` when its list is executed, or at the list's reset when no execute took it |
| list 13 | `DrawIndexedInstanced(u32 indices, u32 instances, u32 start index, i32 base vertex, u32 start instance)`, the same slot as on the PC; call site read in run 83: one call site, the title's indexed-draw wrapper, which writes 32 bits of each argument, the last two as stack dwords whose high halves are old stack, and does not read a result; 14 logged calls from five frames and two lists agree; every value is taken and recorded as work; replay refuses a draw whose base vertex, instances or start instance the draw rules refuse (no logged call passes a base vertex other than 0), a draw with no index buffer bound (`Unresolved::IndexBuffer`), and a draw whose start index plus indices, times the index size, passes the bound buffer's size (`Unresolved::IndexRange`), each counted `Hatch::DrawDropped`; a draw that passes is issued as `IASetIndexBuffer` and `DrawIndexedInstanced` once the resolver names a host buffer for the index buffer's address |
| list 14 | `Dispatch(u32 x, u32 y, u32 z)`; call site read in run 78: one vtable call site, a wrapper every caller goes through, which passes three 32-bit registers and no stack word, and whose callers cannot read a result; each count must be 1 to 65535; recorded as work and refused at replay, counted `Hatch::DrawDropped` as a draw is |
| list 20 | `IASetPrimitiveTopology(u32 topology)`; call site read in run 78: one register, a zero-extended byte; served for the two values with logged calls only, a triangle list and the console's rectangle list (the console GPU's own primitive number, passed through); a call with any other value stays unserved and records that no topology is set, so no replayed draw uses the one set before it |
| list 21 | `RSSetViewports(u32 count, *const D3D12_VIEWPORT)` |
| list 22 | `RSSetScissorRects(u32 count, *const RECT)` |
| list 23 | `OMSetBlendFactor(*const [f32; 4])` |
| list 24 | `OMSetStencilRef(u32 reference)`, read so; call site read in run 92: the title's pre-draw flush, which sends it once after each list is taken and again when its value changes, and reads no result; served with no command for 0 only, every logged value and the reference a host list starts with; any other value stays unserved and marks the list (first-draw PR N) |
| list 25 | `SetPipelineState(pipeline object)`; a bind that cannot be served (no description number, or no pipeline object) stays unserved and records the unbind, and since §12.4 step 57 it does not mark the list: a bind does no work and writes no buffer, and the recorded unbind already refuses every later draw for no pipeline and every later dispatch as undescribed. With recording off nothing is recorded and the call marks as before |
| list 26 | `ResourceBarrier(u32 count, *const D3D12_RESOURCE_BARRIER)`, the same slot as on the PC; 14 call sites, in six functions, read in the title's executable (§12.4 step 71): every one a scan found that passes a constant count and a record on the stack, which a call built another way would escape; each passes a count of 1 and one record it builds on the stack, unordered access, no flag, a null resource, rest zero, and none tests the result; the 24 calls runs 327, 329 and 330 logged agree, from six of those sites, all in one frame of each run, so item 2's "more than one frame" holds only across the three runs; served with no command for that one record, counted `Hatch::BufferBarrierSkipped` a call, as every dispatch the host makes ends in a barrier on each title region it wrote; any other count or record stays unserved and marks the list |
| list 28, 29 | `BeginQuery(query heap, type, u32 index)` and `EndQuery`, the same arguments (PC slots 52 and 53); run 334 logged 8 calls of each, all on an occlusion heap; served for a sample count of a query in its heap; neither marks its list when it is not served (§12.4 step 126) |
| list 30 | `ResolveQueryData(query heap, type, u32 start, u32 count, buffer, u64 offset)` (PC slot 54); run 334 logged 8 calls, each from query 0 to offset 0, the count a stack dword whose word's high half is old stack; served into a committed buffer, whose results the queue writes once the GPU has run; it does not mark its list when it is not served (§12.4 step 126) |
| list 32 | `SetDescriptorHeaps(u32 count, *const *heap)` (PC slot 28); call site read in run 68 |
| list 33 | `SetComputeRootSignature(root signature object)` (PC slot 29); call site read in run 68 |
| list 34 | `SetGraphicsRootSignature(root signature object)` (PC slot 30); call site read in run 68 |
| list 35 | `SetComputeRootDescriptorTable(u32 index, u64 GPU descriptor handle)` (PC slot 31); call site read in run 78: one call, reached by two paths, the index a zero-extended byte, the handle a full 64-bit value, no other argument; the same function binds root views and constants through other slots, which tells the table from them; the index must be below 64 and, as a host-side guard, the table's first descriptor readable |
| list 36 | `SetGraphicsRootDescriptorTable(u32 index, u64 GPU descriptor handle)` (PC slot 32); call sites read in run 108: two calls in one function, the pre-draw flush's loop over four root tables, which passes the root index as a zero-extended byte and the handle in r8; the second call sets a table again with its last handle when the table is not dirty and mask bit 16 is set; every handle seen (336 debugger hits, 45 logged calls) lies in the first shader-visible CBV/SRV/UAV heap at a multiple of 32, at indexes 0 to 2; served as slot 35 is, the first descriptor read as a host-side guard; the last call's handle at each index passes to the host in `Draw.tables`, and a draw whose launch map names a table it lacks is refused (`Unresolved::RootTable`) |
| list 40 | `SetGraphicsRoot32BitConstants(u32 index, u32 count, *const u32, u32 offset)` (PC slot 36); call site read in run 83: one call site, the pre-draw flush, which passes the index and count as zero-extended bytes, a fixed context buffer, and the offset as a 32-bit 0 on the stack, skips the call for a count of 0 and does not read a result; 7 logged calls from five frames and two lists agree; served for offset 0 only, with a graphics root signature bound whose layout was read at its creation and whose parameter at the index is root constants holding at least the count (1 to 64); the constants are copied at the call; the last call's values at each index pass to the host in `Draw.constants` (§9.9 step 8), and a draw whose launch map names root constants it lacks, or more than were set, is refused (`Unresolved::RootConstants`, counted `Hatch::DrawDropped`) |
| list 44 | a graphics root view, `(u32 index, u64 GPU virtual address)`; call site read in run 78: two arguments, the third register and the stack are leftovers; the view's kind is the root signature's to say, so slot 44 records it from the bound graphics root signature's parameter at that index (§9.9 step 11, first-draw PR G), and records no kind when no graphics root signature is bound, its layout was not read, the index is past its parameters or the parameter there is not a root view; the view's size is not passed; the decode refuses a draw with a UAV or unknown-kind view bound (`Unresolved::RootView`) and passes CBV and SRV views to the host in `Draw.views`; the index must be below 64 and the address not null |
| list 47 | `IASetIndexBuffer(*const D3D12_INDEX_BUFFER_VIEW or null)` (PC slot 43); call site read in run 78: one call site, which passes rdx only, null when no index buffer is set, else a view it builds of `{u64 address, u32 size, u32 format}`, the format R32_UINT (0x2a) for 4-byte indices and R16_UINT (0x39) otherwise, and does not read a result; runs 83, 84 and 86 logged 18 calls from three frames, all from that site: the null ones and 8 with a view, each an R16_UINT view of one buffer per run whose size is not 0; a null view is recorded as an unbind; a view is read once at the call and served for R16_UINT only, the one format with logged calls, a size above 0 and a buffer whose bytes lie inside one region the run's GPU memory tracks; an R32_UINT view and any other view stay unserved and mark the list |
| list 48 | `IASetVertexBuffers(u32 start, u32 count, *const D3D12_VERTEX_BUFFER_VIEW)` (PC slot 44); call site read in run 69, which always starts at slot 0 and passes at least one packed view, so only that form is served |
| list 50 | `OMSetRenderTargets(u32 count, *const CPU handle, BOOL single range, *const CPU handle or null)` (PC slot 46); the 32 bytes behind each render target handle (for a single range, the first only, as the decode refuses a range of more than one) and behind the depth handle are copied when the call is recorded, each with the description of the resource its view names when it holds a device 20 or 21 record over a resource the host made, and zero otherwise, a handle whose bytes cannot be read included; the decode checks each copied record against its resource description again, as the title can overwrite a descriptor's bytes, and the decode refuses a draw whose render or depth target held no view then (`Unresolved::TargetView`, after `RootView`) and hands the host each target's handle, view and resource description (first-draw PR J) |
| list 52 | `ClearRenderTargetView(CPU handle by value, *const [f32; 4], u32 rects, *const RECT)` (PC slot 48); call site read in run 68, which passes no rectangle, so only a whole-target clear is served; the handle's 32 bytes are copied at the call as slot 50's are, and a clear of a target that held no view is refused (`Unresolved::TargetView`) |
| list 70 | depth bounds, `(f32 min, f32 max)` in xmm1 and xmm2, which no logged word carries; call site read in run 92: the title's pre-draw flush, which sends it once after each list is taken and again when its value changes, and reads no result; served with no command for any bounds, because a pipeline that enables the depth bounds test is not carried (`anaconda_pipeline::carried`), so no draw made reads them (first-draw PR N) |
| list 71 | a value write, `(u64 address, u32 value, u32 0, stack dword 0)`; call site read in run 88: one vtable call site, the value zero-extended from a 32-bit register, the third register zeroed whole, only the low dword of the stack word written, and the result not read; 10 logged calls from four frames agree; served for that form only, the address not null, 4-aligned and in committed memory writable as it stands (not code, read-only data or a guard page; checked again at the write, which never lifts a protection); recorded as `Command::WriteValue`, which binds nothing and is not work; the queue's execute writes the 32-bit value on the CPU after the GPU takes the lists, in list order and call order, so a signal queued after the execute sees it (a shortcut: the write lands at submission, not when the host GPU reaches it, as `queue_signal` completes its fence at once); every write counts `Hatch::GraphicsNotServed` once: one made, since its effect is a reading no run has shown and it lands early; one that cannot be made; and one in a list reset before any execute took it; PC candidate `WriteBufferImmediate` (PC slot 66) by meaning, not by slot; that the CPU reads these values is not proven |
| list 75 | a console-only bit of the bound pipeline, `(u32 bit)`; call site read in run 92: the title's pre-draw flush, which sends it once after each list is taken and again when its value changes, and reads no result; served with no command for 0 only, every logged value; 1 stays unserved and marks the list (first-draw PR N) |
| list 85 | `CopyTextureRegion(*const dst location, u32 x, y, z, *const src location, *const box)` (PC slot 16); run 334 logged 8 calls from one call site, whose code is not read: each location is the PC's (the resource, type 0, a subresource index), x, y and z are 0 and the box is null, subresources 0 to 7 of one texture onto the same of another; recorded when both are live and the destination is a texture, which marks nothing; replay makes that form and refuses a part by name; into a buffer it stays unserved and marks the list (§12.4 step 128) |
| list 86 | `CopyResource(dst, src)` (PC slot 17); run 334 logged 8 calls from one call site, whose code is not read: both words are live resources and the rest leftovers; served as slot 85 is, for all of a texture onto one of its size, levels, slices and samples in a format of its family (§12.4 step 128) |
| list 126 | three console-only state bytes, `(u32 byte, *const {u32, u32})`; call site read in run 92: the title's pre-draw flush, which sends it once after each list is taken and again when its value changes, and reads no result; served with no command when all three are 0, every logged value and the value the title's list reset stores; any other value, or a struct the host cannot read, stays unserved and marks the list (first-draw PR N) |
| list 142 | a console-only 64-bit mask, `(u64 mask)`, perhaps a sample or coverage mask; call site read in run 92: the title's pre-draw flush, which sends it once after each list is taken and again when its value changes, and reads no result; served with no command for all ones only, every logged value, which masks nothing as a host pipeline's own sample mask does; any other mask stayed unserved and marked the list (first-draw PR N). Since §12.4 step 57 every value is recorded as `Command::SampleMask`, a state that does no work and marks nothing; replay refuses a draw or mesh dispatch while the mask is not all ones (`Refusal::SampleMask`, `Unresolved::State`, kind "sample mask"), not a clear or a dispatch, and a list starts all ones. The draws' line by state kind names the first four distinct masks that are not all ones the replayed lists set, kept once per replayed mask command |
| list 146 | `Barrier(u32 group count, *const D3D12_BARRIER_GROUP)`, console only (the PC list ends at slot 85); call site read in run 68 and run 78 (registers): `(u32 group count, *const group)`, no other argument; run 86 logged 22 calls from four frames, each with one group, 21 of type 1 (texture) with one or two 64-byte records and one of type 2 (buffer); **record shape at the call site: read in run 88**: two twin flush functions call it, each passing the group count and the group array and nothing else; neither tests the result, and the caller skips a count of 0; the count is 1 in all 22 logged calls; 21 groups are of type 1 (texture) with 1 or 2 records at a stride of 0x40, one is of type 2 (buffer) with 8 records at a stride of 0x28, and none is of type 0 (global: the title writes no such group); every texture record has flags 0 and the all-subresources range; layout 0x1f appears only on the frame target, with sync NONE and access NO_ACCESS on its side, and reads as a present-like layout (an inference); of the 9 resources, 6 are marked as host-made and 3 are unproven; the flush clears the count but not the array, so the host reads only the counted groups; it is served only behind `ANACONDA_DRAW_REPLAY` and not yet merged; served form: 1 group of type 1, 1 to 16 records of 64 bytes (the PC `D3D12_TEXTURE_BARRIER`, its offsets asserted against the SDK at build time), copied at the call, each with flags 0, the full subresource range and a resource object the host made; recorded as `Command::Barrier`, which binds nothing and is not work; replay applies each record in command order, after a mark too, as a legacy barrier on the host resource the resolver names (`Resolve::resource`): a transition for layouts 2, 3, 4 and 6 (render target, unordered access, depth write, shader resource), and 3 to 3 as an unordered access barrier; sync and access are not translated, as a legacy barrier is a full sync; every other layout (`Unresolved::Layout`, layout 0x1f among them), a resource the host names none for (`Unresolved::Resource`), a host failure, or a reset before any execute took the record counts `Hatch::BarrierNotApplied` once per record; a refused record leaves its resource out of step across lists and executes (`Stale`) until a later record has the host move it from the state it holds it in, and every draw and clear with a target on an out-of-step resource is refused (`Unresolved::Barrier`), counted `Hatch::DrawDropped` for draws; an unserved 146 call also records `Command::LostBarrier`, which puts every resource out of step for the run; a record on part of its resource's subresources (27 of the 35 records run 96 logged in frame 900, most of them one subresource) is recorded as read (first-draw PR R) and, since §12.4 step 125, applied to the mips, slices and planes it names, as the host keeps a state for each and the host writes the texture's counts of them into the copied record's padding; only the subresources a refused record names are left out of step, and only a range past the texture's end or of nothing is refused as `Unresolved::Range`, which names none and so leaves the whole texture out of step; a buffer group (type 2) whose 1 to 16 records of 0x28 bytes (the PC `D3D12_BUFFER_BARRIER`) each name a host resource object is recorded as `Command::BufferBarrier` and applied as nothing, as the host keeps no state for title buffers, counted `Hatch::BufferBarrierSkipped` once per record (run 143: one unserved buffer group at frame 300 put every resource out of step and refused 11,235 draws); a record from layout undefined (0xffffffff; run 153 logged it with the discard flag, 1, the only other flag taken) moves the host texture from the state the resolver holds it in (`HostBarrier::Discard`) and brings an out-of-step resource back in step; layouts 5, 7 and 8 map to depth read, copy source and copy dest; since §12.4 step 83 layout 0x13 (the direct queue's generic read) maps to every read state the texture can be in, and a record to undefined asks the host nothing; a texture group holds up to 32 records (run 153 logged 31); a call holds 1 to 4 groups (run 157 logged a buffer group then a texture group in one call), each texture group recorded as its own `Command::Barrier`; global groups and every other form stay unserved and mark the list; layout 0x1f stays refused and counted until a later PR |
| queue 35 | the console's execute, `(u32 count, *const *list, u64 frame token, u32 flags)`, the flags a dword on the stack; both call sites read (run 63 and run 78) and both logged; served for the form of the site that submits a frame's lists only: its flags, 1 to 256 lists made here, none twice, and a frame token device method 80 handed out; the other site's form (other flags, a list no served method records) stays unserved |
| device 18 | `CreateShaderResourceView(resource, *const D3D12_SHADER_RESOURCE_VIEW_DESC, CPU handle by value)`, the PC slot, no stack argument; run 132 logged 256 calls, all with the same callers (the call site's code is not read), each handle a 32-byte slot of the title's shader-visible heap; the title copies the descriptor into its root tables itself, so a pixel shader loads the slot's eight dwords as its T#; a texture's view is served for one form on a host-made render target (run 132's, widened by §12.4 steps 83 and 102): a 2D texture view (dimension 4), a 1D one (2), a 2D array one (5) or a 3D one (8), each of its own union's fields, mapping 0x1688 (the default), any run of mip levels inside the resource, plane 0 (plane 1 for the stencil of R32G8X24 only) and min LOD clamp 0.0 (the union's dwords past those of its dimension are not read); a `MipLevels` of -1 (all levels) is refused, as no logged call passes it; checks: a resource the host made over title memory by `CreateResourceAtAddress` (a committed resource, in host memory, is refused), its address (`Resource.address`) not 0, a texture of one sample of the view's dimension, the slices of an array view inside it (a 2D view of an array is of its first slice), the view's format one of the 32 in the T# format table (ten of them since §12.4 step 89, two since step 139) with the resource's format its own or its typeless family's (R8G8B8A8_UNORM, also over R8G8B8A8_TYPELESS, as `GFX10_FORMAT_8_8_8_8_UNORM`, Mesa's value), a T# that holds the view unchanged (base 256-aligned below 2^48, width and height at most 16384), and the 32 bytes at the handle readable and writable; the host writes a real gfx10.3 T# (`anaconda_memory::list::shader_view`, encoded by `anaconda_wave::image::Texture::words`): base the resource's address, width and height, the view's levels, the format's channel selects, the view's type, an array's first and last slice or a 3D texture's depth, `RESOURCE_LEVEL` 1 and `SW_MODE` linear, since the texels live in the host's own texture and a resolver finds it by the base address; a buffer's view (dimension 1) is served since §12.4 step 118, over a resource the host made over title memory too: a structured, a raw or a typed one in one of 39 formats, its elements inside the buffer, mapping 0x1688; the host writes its own 32-byte buffer record, tagged read-only; a view of no resource is served since §12.4 step 122, for a buffer and those four textures, mapping 0x1688: the host writes a null descriptor of its own, whose log line has a cap of its own; every other form (other dimensions and other formats among them) stays unserved; each view made counts `Hatch::GraphicsNotServed` until a resolver makes a host view from the T#, and is logged as device 20's |
| device 20 | `CreateRenderTargetView(resource, *const D3D12_RENDER_TARGET_VIEW_DESC, CPU handle by value)`, the PC slot, no stack argument; run 86 read its one call site, which builds the PC description on its stack and takes the handle from its own free list; all 256 logged calls come from that site, with a resource and a description never null and handles on a 32-byte grid in one range; served for the one form with four or more logged calls (255 of 256): a 2D texture view (dimension 4) of plane 0, the rest of the description zero; the multisampled form (one call) stays unserved; checks: a resource the host made, a 2D texture of one sample and one slice, the view's format equal to the resource's (a typed view of a typeless resource is refused: the repository has no format family table), the mip below the resource's count (a count of 0 is the full chain), and the 32 bytes at the handle readable and writable; the resource's allow-render-target and allow-depth flags are not checked; the host writes its own tagged 32-byte record (`anaconda_memory::list::target`) into the descriptor; each view made counts `Hatch::GraphicsNotServed` until a resolver makes a host view from it; the first four served calls and each served call of a frame logged in order name their callers |
| device 21 | `CreateDepthStencilView(resource, *const D3D12_DEPTH_STENCIL_VIEW_DESC, CPU handle by value)`, the PC slot, as device 20; run 86 read its one call site and all 256 logged calls come from it, under the same argument shapes; served for no flags with a 2D texture view (dimension 3, 33 calls) or a 2D texture array view (dimension 4, 222 calls, mip, first slice and slice count in the PC layout), the slices inside the resource's array; flags 1, 2 or 3 (one to three calls each) are served since §12.4 step 83, the multisampled form (one call) stays unserved; the other checks, the record and the count are device 20's, except that a depth view may also be a depth format of its typeless resource's family (R32G8X24_TYPELESS as D32_FLOAT_S8X24_UINT, which run 94 logged on description 3's depth target, and R32, R24G8 and R16 typeless as D32_FLOAT, D24_UNORM_S8_UINT and D16_UNORM; first-draw PR O) |
| device 70 | a buffer view at an address, and since §12.4 step 89 a 2D texture view at one (since step 139 also one of an array's slices or of cubes), `(*const D3D12_RESOURCE_DESC, *const view description, *mut descriptor)`, no stack argument; two call sites read in run 78, a third at load is not; of buffers, served for the two forms those sites build only: a structured view and a raw view of dwords over a plain buffer, the elements filling the buffer, the buffer's bytes readable (at most 64 KiB) and the descriptor writable; the host writes its own 32-byte record into the descriptor, and each view made counts `Hatch::GraphicsNotServed` until a root table is decoded; the first four served calls, and each served call of a frame logged in order, name their callers, so a run shows a call from the unread site that passed the checks |

The frame wait, device method 80's op 2, keeps the interval the title sets
at device slot 78, on a host clock until step 3. `ANACONDA_FRAME_HZ=N` makes
each wait last at most 1/N s, only ever shorter than the title's interval
and each such wait counted as `Hatch::FrameIntervalShortened`, to measure how
fast the host can go; frames then run ahead of the title's own timing.

Call-site notes, run logs and argument values stay out of git (DATA-RULES).
Code and docs cite run numbers, slot numbers and proven signatures only. A
slot's signature is added to this section in the change that serves it, with
the run that proved it.

### 9.3 Slots to settle

The run 59 notes list calls at these slots. Each PC name is a candidate
only. PC names for list slots 9 to 79 were checked against the `windows`
crate's vtable declarations. The PC queue ends at slot 18 and the PC
allocator at slot 8. The first-call values and their fit are in the run
notes, not here.

Run 62 settled eleven list slots on the trace side: the words of every
logged call fit the signature below, and a skeptic pass found no other
method that fits as well. Such a slot has a `Command` variant (§9.5). It is
still not served until its call site is read (§9.2 item 1). From slot 32 to
52 the PC name is the one four slots lower.

| Slot | PC method (same slot; N−4 from 32 to 52) | Evidence (run 59 first call; run 62) | What settles it |
|---|---|---|---|
| list 12 | `DrawInstanced` | fits, three of four words seen; run 62 logged all four words of every call: one value set only, three a frame, full-screen passes, one call site; no scene draw seen; **proven by run 69 call site**: `(u32 vertices, u32 instances, u32 start vertex, u32 start instance)`, the start instance a dword on the stack | Served. Whether it carries the scene's draws. |
| list 14 | `Dispatch` | fits for two words; third unconfirmed; run 62: one value set and one call site, once a frame; **proven by run 78 call site**: `(u32 x, u32 y, u32 z)`, the three registers passed straight through one wrapper; one of the wrapper's many callers is logged | Served. A call with other counts. Whether anything calls the slot without the wrapper. |
| list 20 | `IASetPrimitiveTopology` | fits, rdx only; run 62: one of its two values is outside the PC enum; run 68 read the call site: it sets rdx only; **proven by run 78 call site**: the title's own table for the inline form maps the value outside the PC enum to the console GPU's rectangle list, and the vertices of the draws under it are three corners of a rectangle | Served for the two logged values. A draw under the rectangle list replays as a triangle list under a rectangle pipeline's geometry entry (§3, rectangle lists); how the console GPU places the fourth corner is inferred, not seen in a picture, so corners that are not an axis-aligned right angle are counted and not drawn. |
| list 21 | `RSSetViewports` | **settled by run 62**: `(u32 count, *const D3D12_VIEWPORT)` | Served; call site read in run 63. |
| list 22 | `RSSetScissorRects` | **settled by run 62**: `(u32 count, *const RECT)` | Served; call site read in run 63. |
| list 23 | `OMSetBlendFactor` | **settled by run 62**: `(*const [f32; 4])` | Served; call site read in run 63. |
| list 24 | `OMSetStencilRef` | weak (the logged value fits any method); run 62 still saw only one value; run 68 read the call site: one u32 from title state, not proven, its layout is not known; run 92 read it as the pre-draw flush's stencil state, 0 in every logged call | Served for 0 (first-draw PR N). A nonzero call, or the console packet it stands in for. |
| list 25 | `SetPipelineState` | **settled by run 62**: `(pipeline object)` | Served; call site read in run 63. Whether run 42's inline pipeline bytes repeat this bind. Run 88 read the call site that binds a compute pipeline (2 logged calls of that form among the method's 15): the pipeline object now records that the description form (compute only) made it, so that bind is served as a graphics unbind and no longer marks the list (`ComputePipeline` with its program's number since §12.4 step 7, `NoPipeline` when its code was not read); a later draw is refused for no pipeline, and the dispatch after it stays refused as compute. A stream pipeline with no description number stays unserved; since §12.4 step 57 its recorded unbind leaves the list unmarked. |
| list 28, 29, 30 | PC 52 to 54 `BeginQuery`, `EndQuery`, `ResolveQueryData` | the words of every call run 334 logged fit, on heaps made as occlusion heaps; the code around the calls was read in run 76 | Served (§12.4 step 126). A call with another query type. |
| list 32 | PC 28 `SetDescriptorHeaps` | **settled by run 62**: `(u32 count, *const *heap)`; **proven by run 68 call site** | Served. |
| list 33 | PC 29 `SetComputeRootSignature` | **settled by run 62**: `(root signature object)`; **proven by run 68 call site** | Served. No dispatch is served, so nothing reads it yet. |
| list 34 | PC 30 `SetGraphicsRootSignature` | **settled by run 62**: `(root signature object)`; **proven by run 68 call site** | Served. |
| list 35 | PC 31 `SetComputeRootDescriptorTable` | `(u32, u64)` fits a root table, CBV, SRV or UAV alike; **proven by run 78 call site**: `(u32 index, u64 GPU descriptor handle)`; the title builds the table behind the handle, and binds root views and constants through other slots in the same function | Served. The root signature's parameter types. What the descriptors behind the handle hold. |
| list 36 | PC 32 `SetGraphicsRootDescriptorTable` | **settled by run 62**: `(u32 index, u64 GPU descriptor handle)`; run 78 read both call sites: the same three arguments at each, the index set before the second site's call; run 108 hit the second site too (from 42 s, on 4 to 11 lists) and found every handle in heap 0 (served since, §9.9 step 5); the size and layout of the table behind the handle are not known | The table's descriptor count and layout. The root signature's parameter types. |
| list 44 | PC 40 `SetGraphicsRootShaderResourceView` | `(u32, u64)` fits a root table, CBV, SRV or UAV alike; **proven by run 78 call site**: `(u32 index, u64 GPU virtual address)`, the third register a leftover; the kind of view is not proven | Served; the kind is recorded from the bound graphics root signature's parameter at the index, and none when no signature is bound, its layout was not read, the index is past its parameters or the parameter is not a root view (§9.9 step 11, first-draw PR G). The view's byte size, which is not an argument. |
| list 47 | PC 43 `IASetIndexBuffer` | run 62 saw a null view only; run 68 read the call site, not proven; **proven by run 78 call site and run 83 calls**: `(*const D3D12_INDEX_BUFFER_VIEW or null)`, the view built at the site, with 8 logged calls passing one | Served for R16_UINT, the one format with logged calls; R32_UINT stays unserved and marks the list. A logged R32_UINT view. Whether the address names a host buffer the replay can bind. |
| list 48 | PC 44 `IASetVertexBuffers` | **settled by run 62**: `(u32 start, u32 count, *const D3D12_VERTEX_BUFFER_VIEW)`; **proven by run 69 call site**: one call site, start always 0, the count is the number of non-null views, packed with no gap, never 0 at the call | Served, start-0 form only. |
| list 50 | PC 46 `OMSetRenderTargets` | **settled by run 62**: `(u32 count, *const CPU handle, BOOL single range, *const CPU handle or null)` | Served; call site read in run 63. The descriptors behind the handles are device 20 and 21 views (run 86: the handles a draw dump binds are ones those methods filled, and the barrier before the draw names their resources); their bytes are copied at the call. |
| list 52 | PC 48 `ClearRenderTargetView` | **settled by run 62**: `(CPU handle by value, *const [f32; 4], u32 rects, *const RECT)`; **proven by run 68 call site** (no rectangles passed) | Served, whole-target form only; the descriptor's bytes are copied at the call, as slot 50's are. A call with rectangles. |
| list 70, 72, 74, 75 | a meta command name (70), `BuildRaytracingAccelerationStructure` (72), `CopyRaytracingAccelerationStructure` (74), `SetPipelineState1` (75); run 177's call sites read 72 as a timestamp written to memory and 74 as a wait on a 64-bit value (served) | do not fit as logged; candidates like the rest. The title uses ray tracing: `bvh.rs` serves the prebuild sizes of its structure builder. | Call site and four calls. For 72 and 74: the bytes behind the pointers read as build inputs or as structure addresses. For 75: the object kind of the pointer. Call order in a frame. |
| list 85, 86 | PC 16 and 17 `CopyTextureRegion`, `CopyResource` (the PC list ends at slot 85, whose method takes no such words) | the words of every call run 334 logged fit, and so do their locations' bytes; runs 327, 329 and 330 logged the same calls | Served (§12.4 step 128). The sizes and formats of the destinations, which the log does not hold. A call with a box or an offset. |
| list 126, 131, 132, 142, 146 | none (the PC list ends at slot 85 in `windows` 0.61.3) | console only; 146 is served for the texture form (§9.2); run 88 read 146's call sites and records (§9.2); the buffer group is served as nothing (`Hatch::BufferBarrierSkipped`) and layout 0x1f stays refused and counted until a later PR; 131 and 132 are called at load only; 126 is called once a frame with a struct argument | Call site, bytes behind pointers, call order. For 146: what layout 0x1f and the buffer group mean, and whether the 3 unproven resources are host-made. |
| queue 31 | none | console only; a few calls, all before the counted frames, on another queue and thread (run 60); the page mappings (§12.4 steps 60 and 60b): `(u32 batch count, *const batch, u64 registered range address, u32 its page count, u32 fifth)`, the u32 arguments low dwords of their words, the fifth 0 in every logged call and constant 0 at the one call site; a batch is 24 bytes, `u64` title GPU address (64 KiB aligned), `u32` record count and a padding dword, `u64` pointer to that many 12-byte records `[kind, first pool page, page count]`: kind 1 maps pool pages at the batch's cursor, kind 2 unmaps (its pool word 0); the cursor starts at the batch's address and moves on each record's count; **proven by the run's lines and the call site** (step 60b); the title does not read the answer | Served (step 60b), batch by batch, only in a GPU-visible range and off the pool. Kind 1 with a count above 1 is inferred (the title writes none). What the fifth argument means. |
| queue 32 | none | console only; once a frame in run 58; the frame end (`trace::PRESENT_LIKE`), not a partner of queue 31 | Bytes behind both pointers. |
| queue 35 | none (PC `ExecuteCommandLists` is slot 10) | rdx, r8 fit (count, lists); more than once a frame, several lists in all (run 60); **proven by run 78 call site**: `(u32 count, *const *list, u64 frame token, u32 flags)`; the array's entries are list objects of the same trace; both call sites are logged | Served for the form that submits a frame's lists. What the flags mean. What the other site's load-time list holds. |
| device 20, 21 | `CreateRenderTargetView`, `CreateDepthStencilView` (same slots) | the device's served slots up to 16 sit at their PC numbers; **proven by run 86 call sites**: `(resource, *const PC description, CPU handle by value)`; one call site each, 256 logged calls each, none with a null description or resource; the handles fall on a 32-byte grid in one range each and are the ones the draw dumps bind | Served for the forms with four or more logged calls. A typed view of a typeless resource. Whether the console resource description's flags allow the view, which is not checked. |
| device 70 | none | console only; twice a frame; **proven by run 78 call sites** for the buffer form: `(*const resource description, *const view description, *mut descriptor)` | Served for the two forms read. The structured form rests on three logged calls from one call site, fewer than the four the rule asks when taken alone; the method has seven from two sites. The console's format code of the raw form is checked only as not zero: the one value the site passes is a run's value and is not in the repository. The third call site, at load. The console's own descriptor layout, and whether title code reads a descriptor other than to copy it. |
| allocator 8 | `Reset` | unknown | Call site sets no argument. |
| allocator 9 | none | console only | Call site. |

Run 62 found heaps, root signatures and render targets at console slots
32, 33, 34 and 50, four slots after the PC's. It saw no call at the PC
slots of the indexed draw (13), the descriptor heaps (28), the root
signature (30), the index buffer (43) or the render targets (46), nor at
queue slots 10 and 12. Run 78 read slot 47's call site and run 83 logged it passing views, which proved it. Slot 24 is likely
but not settled. Run 69's call site proved slot 12, and run 78's proved
slots 14, 20, 35 and 44, queue slot 35 and device slot 70; it read slots
36 and 146 too and did not prove them (146 is served since for its texture form, its record shape confirmed by run 88's call-site read, §9.2; 36 since run 108 read both its call sites). The kind of view slot 44 binds
stays open. No draw is
replayed before the target binding's call site is read.

### 9.4 Evidence step

The one existing logger (`unserved` in `anaconda-api`'s device module) is
widened. No second logger. No switch: the output is bounded by named
constants. Every line carries its frame number.

- The generic method takes eight words after `this`: three registers and
  five stack words. The stack words sit above the 32-byte shadow space in
  the caller's frame. The caller owns that frame, so reading them cannot
  fault. Words the title did not pass are leftovers. The log cannot tell
  them apart; only the call site can. Eight words cover every PC list method
  at a slot seen in run 59. If a call site shows more, the constant is
  raised.
- A count for each method replaces the named-once bit. The first four calls
  of each method are logged in full: `this`, the thread, all eight words,
  and the callers.
- Each logged word is described. On Windows its first 8 bytes are read
  through the system (`title_bytes`). If they equal one of the host's
  vtables, the line names the object kind. Otherwise its first 64 bytes are
  printed, when all 64 are readable. A word with fewer readable bytes behind
  it is printed as a number. Off Windows no word is read through, because
  tests pass plain numbers.
- The present-like queue method counts frames. In three named frames
  (`ORDER_FRAMES`) every call is logged in full, in call order, up to
  `ORDER_CALLS` calls a frame. A frame lasts until the next present-like
  call, so the cap bounds the log if the title stops presenting. One line
  says when a frame was cut. The count table is printed at the start of
  each named frame. This gives each method
  samples from later frames and other call sites, not only its first four
  calls at load.
- Served methods mark the same trace: list close, list reset (told apart),
  queue signal, queue wait and the frame wait. They are counted in the same
  table. Without them a list cannot be delimited in the order trace. A queue
  signal or wait line carries the fence and the value. The frame wait shares
  its method with unserved ops, which keep their own count for their first
  calls.
- List fields are printed at a call, not only at close: at the first four
  calls of each list method, and in the named frames at each draw-shaped
  call and each close or reset. This shows which fields change between
  draws.
- Every close and reset is checked for set fields. The number with fields
  set is printed with the table. The first eight of them are logged, not the
  first eight calls.
- Queue waits on a fence whose completed value is below the waited value are
  counted. §9.6 needs this number. The first eight unmet waits, and each one
  in a named frame, are logged with the fence, the waited value, the
  completed value and the thread. In a named frame they can be matched with
  the signal and submit lines by fence and thread. Outside one, the signal
  is not logged.
- Every unserved method still answers `E_NOTIMPL`. The title's behaviour
  does not change.

Float registers are not captured. They are added only if a call site shows a
float argument.

The trace run and the call-site reading must answer:

- the signature and rate of every slot, the 11 unnamed ones included;
- how many draw-shaped calls a frame makes, at slot 12 and at each
  console-only slot;
- the object kind of each pointer, and what lies behind each pointer
  payload;
- which list fields are set at a draw, and whether any close has fields set;
- the call order in a frame and what precedes a draw;
- how many threads record (run 60: one thread submits);
- which results the title tests;
- whether any queue wait is unmet when it is made.

### 9.5 Recording

Run 62 saw draw state arrive by methods in the lists recorded by methods,
and no list field set, so no command copies fields.

- `anaconda_memory::list` (headless, no dependencies) holds `Command`, a
  `Copy` enum, and `Recording`: the commands plus one byte arena for copied
  payloads. A variant is added once a run settles its method's signature on
  the trace side (§9.3); serving it still waits for the call site (§9.2
  item 1). `Bound` folds commands into the draw state (pipeline,
  viewport, scissor, root arguments, targets, topology), the compute
  root tables and constants and the bound compute program. A root
  parameter index holds the last table or view bound there, and a
  different root signature drops its root arguments. It is
  the only state fold, and replay uses it. The pipeline command carries whether the
  host carries its state, set by the api side from the description at bind.
  `NoPipeline` records slot 25 called with a pipeline that has no
  description number, or with no pipeline object: the call stays unserved
  (a compute pipeline whose code was not read is the one exception,
  served as this unbind; one whose code was read is served as
  `ComputePipeline`, §12.4 step 7; a mesh pipeline is served as
  `MeshPipeline`, §12), and the
  fold unbinds, so no draw after it uses the pipeline bound before. The
  recorded unbind does not mark the list (§12.4 step 57).
  `draw_refusal` names why a draw cannot be made: no pipeline, no graphics
  root signature, no targets, a start vertex other than 0, more than one
  instance or a start instance other than 0 (§4), or pipeline state the
  host does not carry.
- The list object becomes a typed object in the way resources, heaps and
  fences are: the 4 KiB object first, host fields after it. It holds its
  `Recording` behind one mutex. Reset clears it and keeps its capacity.
  Close keeps it.
- Handlers live in a child module of the device module, so they see its
  private types with no visibility edits. Each served slot costs one named
  constant and one vtable line in the device module. The typed list also
  changes three places there once: the list creator, the close line and the
  reset line.
- Payloads the title passes by pointer (viewports, rectangles, constants)
  are copied at call time through `title_bytes`, with a named byte cap.
  Buffers named by address stay addresses; the GPU reads them at execute.
- The pipeline object becomes typed too. It keeps a description number and
  whether its state is carried: the index of its description (entries,
  target formats, depth format, topology, samples, and the state the host
  carries or why it carries none) in `anaconda-api`'s shader module.
  Descriptions are shared, and `DRAWS` stays the only entry cache.
  Lowering waits for the first draw (§12.4 step 75), from a copy of the
  code, because the title may free its own. `container::draw_entries` lowers the pixel code patched for the
  bound targets' export formats (`ConsoleShader::patched_program`, §8
  step 6), and also hands back each entry's stop table (built, §9.9
  step 3).
- Recording is on only when the run's GPU says it replays lists. Otherwise
  every handler falls to `unserved`: the old path, with the old counts.
- Each recorded draw or dispatch that is not made counts
  `Hatch::DrawDropped` once: when the queue's execute hands its list to
  the replayer and the replayer refuses it, or at the list's reset when no
  execute took it. Work recorded after the list's last execute is counted
  at the reset too. A list executed twice before a reset would count its
  refused work twice; no logged run does that. Work in a list that is
  neither executed nor reset before the run ends is not counted. Methods
  with no real effect yet stay unserved (queries other than an occlusion
  heap's, §12.4 step 126).
- `Command::Barrier` holds slot 146's one texture group's records, 64
  bytes each, copied at the call. It binds nothing and is not work. The
  group and record shape is named once, in
  `anaconda_memory::list::barrier`: the handler checks each record with
  `TextureBarrier::of_record`, and replay decodes it with the same
  function. Each record no execute took counts `Hatch::BarrierNotApplied`
  at the list's reset.

### 9.6 Replay

Replay happens inside the title's execute call on the queue, once that
method is proven.

- `GpuMemory` gains three methods with default bodies that refuse, as
  `draw_pipeline` does: `replays_lists`, `execute(lists)` and `frame()`.
  They take and return plain data.
- `anaconda-api` checks each list pointer by its vtable before use, locks
  the lists in order, and hands their recordings over. It turns the returned
  numbers into hatches.
- No draw is made with host default state. The title's blend, rasteriser and
  depth-stencil state are carried into the host pipeline before the first
  replayed draw. A draw whose description holds state that is not carried is
  refused and counted `Hatch::DrawDropped`.
- The host pipeline is made at first use of a description. The draw waits
  for it and is still drawn. Each such wait is counted: `execute` returns
  the number of draws that waited for a compile, and the run summary prints
  it. The count must reach zero with preload (design §3). A disk cache of
  compiled shaders under `ANACONDA_WORK` (never in git) is the preload.
  Its entries are lowered by the same first use (§12.4 step 75).
  `ANACONDA_DRAW_PIPELINES` keeps its meaning: make every pipeline at
  creation, as a preload check.
- The host side is a replayer owned by `TitleHeaps`. It keeps the
  `GpuContext` alive, shared as an `Arc`, and reuses `Queue`, `Commands`,
  `UploadRing`, `draw::root_signature`, the blit module's resource helpers,
  and the stop counter of the WARP draw test, which moves into the crate so
  the test uses the same code. Step 10 reuses `Queue`, `Commands` and
  `Timeline` only; `UploadRing`, the blit helpers and the stop counter come
  with steps 8 and 12, when something reaches them. The root signature
  arrives with the pipeline, and must have `draw::root_signature`'s layout.
- The pure side (`anaconda_memory::list::replay`) walks each list with
  `Bound`, starting from nothing bound for each list, and decodes each draw
  and whole-target clear. It refuses, with one reason each, a draw
  `draw_refusal` refuses, one with no viewports, scissors or blend factor
  set in its list, and one whose payload is unreadable, ragged, empty, over
  D3D12's count caps, or holds a viewport or rectangle D3D12 does not take
  (the bytes are the title's). It refuses a draw with no topology set in
  its list. A draw under the console's rectangle list is handed on as a
  triangle list under a rectangle pipeline, whose geometry entry makes
  each fourth corner (§3, rectangle lists), and refused by its own reason
  under any other pipeline or for a vertex count that is not whole
  rectangles; a triangle list under a rectangle pipeline is refused too.
  It refuses a draw with a graphics root view bound that is a
  UAV or of unknown kind (`Unresolved::RootView`); CBV and SRV views pass
  to the host in `Draw.views`, with the bound graphics root signature's id
  in `Draw.root_signature` (§9.9 step 11, first-draw PR G). It decodes
  each dispatch for the host and refuses it by name (§12.4 step 8); the
  first real resolver makes it (§12.4 step 9). A single range of more
  than one target is
  refused: only the api side knows the heap's increment.
- A barrier (slot 146) is handed to the host record by record, in command
  order between the draws and clears around it, and after a mark too: it
  reads no bound state, and skipping it would leave the host resource's
  state out of step with the title's for later lists. A record whose
  layouts have no host state is refused (`Unresolved::Layout`), and one
  whose range is past the texture's end or of nothing (`Unresolved::Range`).
  Since §12.4 step 125 all that follows is of each subresource a record
  names, one mip of one slice of one plane, and not of its whole resource.
  One to undefined is taken and asks the host nothing, and its
  subresources stay as they were, in step or out (§12.4 step 83). A refused
  record that changes the layout leaves them out of step with the
  title's; the replayer keeps that (`Stale`) across lists and executes,
  and for its log line the before layout of the first refused record (a
  later refused record, one from undefined included, does not change it).
  One refused as `Range` may have meant any subresource: it leaves the
  whole texture out of step, its layout not known, which the log line
  prints as 0xffffffff. Since §12.4 step 57 a later record whose after
  layout has a host state is handed to the host as
  `HostBarrier::Discard { after }`: from the states the host holds the
  subresources in, so they are back in step once the host applies it
  (counted `Hatch::BarrierFromHostState`); a host refusal leaves them all
  out of step. Since step 125 so is one back to the layout they were left
  in, which until then never reached the host. A later record on an
  out-of-step subresource whose after layout has no host state
  is refused (`Unresolved::Barrier`) without reaching the host, and every
  draw and clear that decodes whole with a render or depth target on an
  out-of-step subresource is refused (`Unresolved::Barrier`): a target's are
  its mip and slices, in the planes its format has, and a depth clear's those
  of the planes it clears. What a shader reads or stores to is asked of the
  resolver instead, which refuses an image not in the state its program needs
  (§12.4 step 83). The replayer logs each refusal reason once a run, and each
  out-of-step resource once for each group of neighbouring subresources left
  alike, with the range of the record that left the first. A barrier call that
  was not recorded (`Command::LostBarrier`) or a span that is not whole
  records puts every resource out of step for the rest of the run. A reset
  drops only records
  no execute took, which the title never ran either, so it leaves nothing
  out of step. `Executed` counts barriers made and refused, and the queue
  counts each refused record `Hatch::BarrierNotApplied` and each record
  applied from the host's state `Hatch::BarrierFromHostState`.
- What a recording cannot name yet comes from a resolver (`Resolve`): the
  host pipeline for a description number, the host view
  behind a title handle, the four buffers of the draw root signature, and
  the host resource behind a title resource object a barrier names
  (`Resolve::resource`). Since step 125 (§12.4) a record moves each
  subresource from the state the resolver says it is in, and from the one
  the barrier's before-layout maps to only where the resolver knows none;
  D3D12 does not check it.
  Every answer defaults to none, and a run uses `Unproven`, which answers
  none, unless `ANACONDA_DRAW_RESOLVE` lists description numbers. Then the
  run uses `DrawResolver` (first-draw PR K, `anaconda_d3d12::gpu::resolve`):
  it names the listed descriptions' pipelines through the run's
  `DrawPipelines`, shared with the heaps that make them at creation,
  refusing a draw whose bound views differ from the pipeline's formats
  (`Unresolved::TargetFormat`), and makes a host texture for each traced
  title resource a target view names, from the resource description the
  view carries, with a descriptor for each view. The texture is the host's
  own (a render target is GPU-owned, §2.3), its earlier contents not
  carried (`Hatch::PlaceholderTexture`), and is made in the state its first
  use needs: render target, depth write, unordered access or copy
  destination. A barrier on a resource with no texture yet is only noted
  (`Held::NotYet`), and the moves to the states noted are owed
  (`Resolve::owed`) and recorded in the next list. A barrier into the
  unordered access state is refused (`Unresolved::Resource`) where the host
  texture does not allow it (§12.4 step 83: a depth texture, or one whose
  title description does not). One shortcut, refusing rather than guessing: so
  is a barrier on a title resource with host textures of two descriptions or
  kinds, whose states are not told apart. Each texture made is logged with its
  title address and size. The shader inputs (`Resolve::arguments`): the launch
  SGPRs from root arguments the description's user-SGPR tables name
  (`anaconda_pipeline::launch`, `list::resolve::launch_sgprs`): root views and
  root constants so far, with the primitive mask's SGPR assumed
  (`Hatch::ShaderApproximate`); `Unresolved::RootConstants` when it names
  constants the draw lacks or more than were set; `Unresolved::RootTable` when
  it names a root table the draw has none bound at (a bound table's SGPR holds
  the low half of its handle: shaders read it as the low half of a base whose
  high half is 0, run 108, and a wave reads a 32-bit address in its memory's 4
  GiB window, `wave::memory::Memory::dword`, while the descriptors the title
  writes hold full bases, run 123; a region across two windows is refused as
  `Unresolved::Memory`, `list::resolve::low_window`);
  `Unresolved::LaunchSgprs` when a table is refused or a view it names is not
  bound. A row of kind 5 takes the low half of the bound view heap's start
  since §12.4 step 104, and with none bound the draw is refused as
  `Unresolved::ViewHeapUnbound`. The row kind not known (6) is 0, assumed and
  logged once per description: what it holds is static 104's first open item,
  and refusing it and kind 5, while neither was known, refused 88 % of
  shaders. The memory buffer is the title region the first root view lies in
  (`Unresolved::Memory` when it lies in none), or, with no root view, the
  region of the first vertex buffer the draw fetches from (vertex fetch 7b,
  `list::resolve::memory_address`); a lone buffer not all inside the region a
  root view chose drops the draw as `Unresolved::FetchRegion`
  (`list::resolve::region_refusal`: it must lie in the first region), while
  several are given regions of their own (§12.4 step 141).
  A draw is given a second region at `memory1` (t3): the title region of the
  bound descriptor table of the least root parameter its launch map names
  (`list::resolve::table_address`), when that is not the first region; a
  table's SGPR holds only its handle's low half, and the descriptors read
  through it point back at the first region, so the wave needs both. When that
  region is not open or is over 4 GiB, it is logged once a description and the
  draw has no second region (a read there stops its lane). A table whose
  handle's low half widens into the first region drops the draw as
  `Unresolved::Memory` (`list::resolve::table_shadowed`, logged once a
  description), since a wave reads the first region first and would take its
  dword instead of the table's. With no second region `memory1` is bound to
  the first's buffer under 0 dwords. A mesh draw, and a draw of a stage whose
  launch names the table of a root parameter other than 0 or the view heap, is
  given a list of up to eight (§12.4 steps 86, 93 and 104). With neither, the
  launch block itself is bound as memory under a region of 0 dwords, so every
  read stops its lane, and the launch block and stop buffers from two mapped
  rings; the stops are read after the list's fence (`Resolve::ran`,
  `Hatch::ShaderStopped`). D3D12 checks nothing a resolver promises (formats,
  the root signature's layout, resource states, lifetimes); the gate (the mark
  below) is built.
- One execute makes one host list, or several where a wait or the bound on
  one cuts it (§12.4 steps 82 and 111). Every made draw sets all the state it
  uses (root signature, pipeline, the four root arguments, targets,
  viewports, scissors, blend factor, topology), so nothing is left from an
  earlier draw or list; the stencil reference stays at the list's reset
  value, because no recorded command sets it. When nothing is made, nothing
  is submitted. The resolved pipelines are kept until the GPU has run the
  list; after a failed D3D12 call they are kept until the replayer drops,
  as the GPU may still run it. A failed D3D12 call is logged once, counts
  what the list held as not made, and stops replay for the run.
- After submitting, execute returns. The next execute, a heap's close and
  the frame's read-back first wait on the timeline fence with an event (no
  spin, no timeout) and then do what waited for the list: probes, stops,
  the resolver's rings, the kept pipelines. The lists' value writes,
  timestamps, query results and signals, and every queue signal the title
  makes, are made by one thread once the GPU has run all the work before them,
  in the order they came; an execute and the frame-token wait first wait for
  those too
  (§12.4 step 23). Before that step execute blocked to its end.
- A list call that was not recorded marks the recording, and every draw,
  clear, dispatch and texture copy after the mark is refused, first among the
  decode's reasons, as `Unresolved::Marked`: the unserved calls include the
  stencil reference, root arguments and barrier forms that are not served, and
  a served call whose check fails leaves the state before it bound. A draw
  would use stale state, and a clear would hit a target whose resource state
  is unknown. The mark lasts to the list's reset, since the dropped call may
  set state any later draw depends on; each slot's first mark is kept, and the
  draw dump names the first of all. This is built (§9.9 step 11).
- Queue waits become real in the same change that first runs work. A queue
  wait on a fence whose completed value is below the waited value is kept on
  the queue. That queue's execute blocks on a condition variable until the
  fence reaches the value. No spin, no timeout. Work never runs before its
  wait is met. If the trace run shows unmet waits, and the same thread
  signals the fence after execute, blocking would deadlock; the queue then
  holds its recordings and replays them when the fence is signalled. The
  trace run's count says whether any wait is unmet. Which thread signals is
  read from a named frame's lines. If the unmet waits all fall outside the
  named frames, that needs another run.
- Launch block: one function in `anaconda-shader` builds it with
  `Layout::store`, the only filler: `Layout::launch` (built, §9.9 step
  7). The block is the scalar head of a state, then a tail: the
  memory region's header at `LAUNCH_REGION` (its base address as a pair,
  then its dwords' count), then the vertex buffer's header at
  `LAUNCH_BUFFER` (`BUFFER_DWORDS` = 4: its address as a pair, its stride
  in bytes, its vertices' count; all zero for a draw with no fetch: the
  lowered fetch reads it (`LAUNCH_BUFFER`, `LAUNCH_BUFFER_STRIDE`,
  `LAUNCH_BUFFER_VERTICES`, emitted from the Rust constants; vertex
  fetch 6b), and `Layout::launch` fills it when given a buffer, which the
  resolver gives `draw_launch` for each draw whose entry fetches, from
  the view at its plan's slot (vertex fetch 7b); those of the buffers after
  the first end a wide draw's block, `launch_buffer`, §12.4 step 141), then
  where each
  entry's list of images starts at `LAUNCH_IMAGES` (0 for none; the lists
  come after all else, §11.10), then the second memory region's header at
  `LAUNCH_REGION1`, shaped as the first's (all zero with none), then at
  `LAUNCH_FIRST_GROUP` the first group of a mesh or compute pass (§12.4
  step 3; 0 for every other draw), then the SGPR a compute pass's group
  numbers start at (0 for every other), then the third region's header at
  `LAUNCH_REGION2` (all zero with none). A compute pass's block goes on
  with the headers of a wide entry's later regions, its dispatch's
  groups in x and in y, and the count and the headers of its table of
  learned commits (§12.4 steps 46, 82 and 123, `Layout::compute_launch`),
  a mesh pass's, and that of a plain draw with an entry given eight
  regions, with the headers of its fourth to eighth regions, the
  count of its regions that answer a 32-bit address (§12.4 steps 86 and
  93, `Layout::wide_launch`) and the one it may write (step 130). Which root argument feeds which SGPR is data on
  `Launch`, read from the stage record's user-SGPR table (step 8). A draw
  whose launch is filled in part by assumption (today the primitive mask's
  SGPR) counts `Hatch::ShaderApproximate`. A draw whose vertex entry
  fetches counts `Hatch::VertexFetchAssumed` (design vertex-fetch.md F8).
- Memory at t0 (built, not yet proven on a GPU, §9.9 step 7): title memory
  in place has no header and is one buffer for each allocation, so t0
  holds one region's dwords raw (`memory_image` in the tests) and its
  header is in the launch block's tail, where `mem_dword` reads it; the
  compute entry binds a block too and reads only its tail. A draw binds
  the one region its buffer address lies in. A read outside it is the
  existing out-of-range stop, counted `Hatch::ShaderStopped`. Which region
  a draw binds is not chosen yet: the resolver gives the address
  (`Arguments::memory`), and `Unproven` gives none. A GPU test must still
  show that a root SRV can read a buffer placed in a heap opened over
  title memory; the gate stays open until Windows CI runs it. The test
  written for it, compiled and not yet run, is the WARP draw test's
  `a_draw_reads_memory_from_a_buffer_placed_over_host_memory`, which
  places the buffer over host memory as `TitleMemory` opens title memory.
  If it fails, the fallback is a copied image, measured.
- Present-like call: `frame()` reads back the shown target: for now the
  first render target of the last draw whose arguments the resolver
  filled, a stand-in until the present-like call is read. Only a 2D 8-bit
  RGBA target of one sample is read (`Frame::from_rows` packs its rows);
  any other is not, and its capture counts `Hatch::CopySkipped`. The stop
  counts are read after each execute (`Resolve::ran`), not here. At the
  present-like call that ends a frame `ANACONDA_CAPTURE_FRAMES` lists, the
  run saves it as a PNG under `ANACONDA_CAPTURE_DIR`, a folder outside the
  repository (DATA-RULES), counted `Hatch::PresentFallback`. The first
  proof is such a captured frame. Showing it in a window comes after,
  through the existing presenter, counted `Hatch::PresentFallback` until
  the presenter takes a GPU texture.

### 9.7 Switches and hatches

- New `ANACONDA_DRAW_REPLAY`: `Kind::Hatch { delete_in_step: 3 }`, a flag,
  off by default. Off is today's path: methods unserved, nothing drawn. On,
  methods are recorded and each draw that is not replayed counts
  `Hatch::DrawDropped`. It is registered in the change that first names it
  in Rust code. When replay becomes the default, that change deletes it with
  the unserved path, or replaces it with a compare choice whose first word
  is the new path.
- `ANACONDA_DRAW_PIPELINES`: kind unchanged. Its text says the pipelines
  carry the title's state and that nothing draws with them until replay
  (step 9).
- One new hatch, `BarrierNotApplied`: a list barrier record (slot 146) the
  host did not apply, counted once per record. Removed in step 3, when the
  resolver names every title resource and every logged layout maps.
  Existing ones count every other skip: `GraphicsNotServed`,
  `DrawDropped`, `PipelineMissing`, `ShaderStopped`, `ShaderApproximate`,
  `PresentFallback`. Draws that waited for a compile are a plain number in
  the run summary, because nothing is skipped.
- `PageMappingCpuVisible`, `PageMappingRemade` and `PageMappingSplit`
  (§12.4 step 60b): a host view made read-write over a title GPU range the
  CPU may not touch, a view made again for the pages of a view outside a
  span unmapped (the host unmaps whole views), and a title GPU range mapped
  as two views because its pool pages do not follow on. All removed in
  step 60c.
- `BarrierFromHostState` (§12.4 step 57): a barrier record that names an
  out-of-step subresource, before step 125 one of a whole resource,
  applied from the host's states to its after state, counted once per
  record applied. The host's contents are the ones its own barriers kept.
  No switch: the old rule only refused more. Removed when no subresource is
  left out of step.
- New `ANACONDA_DRAW_RESOLVE`: `Kind::Hatch { delete_in_step: 4 }` (design §5 step 4: no dropped draws),
  comma-separated description numbers, empty by default, and refused
  without `ANACONDA_DRAW_REPLAY=1`. It turns on `DrawResolver` (§9.6) for those
  descriptions; the draws of every other description are refused and
  counted `Hatch::DrawDropped` as before. Deleted when every description
  resolves.
- New `ANACONDA_LIST_UNMARKED`: `Kind::Hatch { delete_in_step: 3 }`,
  comma-separated list slots, empty by default (first-draw PR M). Run 92
  refused description 3's draw because eight unserved list calls came
  before it on its list (slots 72, 74, 131, 126, 75, 24, 142 and 70), and
  every unserved list call marks its list (`Unresolved::Marked`). An
  unserved call at a listed slot does not mark the list: the draws after it
  replay as if it did nothing, which may be wrong until its call site is
  read (§9.2). Each such call counts `Hatch::ListCallUnmarked`. Slot 146 is
  refused, because an unserved barrier always puts resources out of step.
  A value that does not parse is logged, and every call then marks its
  list. Deleted when those slots are served. Slots 24, 70, 75, 126 and 142
  are served for their logged values (first-draw PR N, §9.2), and 72 (a
  timestamp written to memory) and 74 (a met wait on a 64-bit value) from
  their call sites (run 177), so only 131 still needs it.
- `ANACONDA_DRAW_RESOLVE` also takes inclusive ranges (`1-60000`), and the
  replayer logs once a run, for each description and reason, why the host
  refused a draw that decoded whole (first-draw PR T). Run 100 showed
  description 3 is the title's clear-by-draw: its pixel shader exports
  the vertex colour, (0, 0, 0, 1), which is what every capture held, so
  that draw replays correctly. A range shows which other descriptions get
  how far.
- New `ANACONDA_PLACEHOLDER_FILL`: `Kind::Hatch { delete_in_step: 4 }`, a
  flag, off by default (first-draw PR Q). Run 97 made 147 of description
  3's draws and captured an all-black target, which may be what they wrote
  or the texture's first contents. On, the resolver fills a placeholder
  render target with opaque magenta before the first draw made on it in
  each execute (first-draw PR S: run 99 filled it once a run, so no
  captured frame after the first could show the fill), so
  a capture shows which pixels the draws wrote. Only a placeholder draw's
  target is filled, so what it changes is counted with those draws as
  `Hatch::PlaceholderTexture`. The pipeline's draw line also names the
  carried depth and stencil tests, cull mode and first target's blend and
  write mask. Deleted when target contents are carried.
- New `ANACONDA_SHADER_SURVEY`: `Kind::Debug`, a flag, off by default. On,
  the survey (§10) is made and logged the first time each distinct shader
  is seen, and the shader's own line says what stops it (§12.4 step 72):
  two passes over the shader, so it slows the start. Every pipeline's draw
  entries are then made and their draw line logged at creation, not at the
  first draw (§12.4 step 75). It has no hatch: it
  skips, forces and approximates nothing, and the entries made are the
  same either way.

### 9.8 Not known

- Whether draw state ever arrives by fields the title writes into the list
  (run 42). Run 62 saw it arrive by methods only, in the lists recorded by
  methods.
- Why the title draws no scene in a 60 second run, and what it waits for.
- Whether every inline fast path tests the same two limits. Run 63 read
  two of them.
- Whether slot 12 carries the scene's draws, and how many a frame makes.
  Run 69 proved its signature; it never saw the indexed draw (slot 13)
  called. Run 83 logged and proved slot 13; its draws' start indices look
  like ranges of one index buffer (not proven), which slot 47 binds.
- Which host buffer an index buffer's address names: the replay's resolver
  names none yet, so every indexed draw is refused for its index buffer.
  No logged call passes an R32_UINT view.
- Which kind of root view slot 44 binds.
- How the console GPU makes the fourth corner of a rectangle list. Two
  dumped draws fit the fourth corner as first plus third minus second
  vertex, but that fits the title's corner order only. The host takes the
  corner opposite the right angle (§3, rectangle lists), which is inferred
  and fits Mesa's order too; no picture has shown it.
- Which way a rectangle list faces on the console, and whether it is culled
  by that. The host takes it not to be culled as back-facing (§12.4 step
  68), which is inferred from public drivers and counted
  (`Hatch::RectangleCullAssumed`); other public implementations pass the
  cull mode on, and no hardware text or picture has settled it. A rectangle
  pipeline that culls front faces, or that culls none and whose stencil
  operations differ by face, needs the same answer and is refused. Four of
  run 327's rectangle pipelines test stencil, all with no culling; the log
  does not say whether by face.
- What the 32-byte descriptors the title builds hold, whether title code
  reads one other than to copy it, and where the third call site of
  device method 70 gets its arguments.
- What the flags of the queue's execute mean, and whether a batch is ever
  sent with no frame token.
- Whether any code calls list slot 14, 20, 35 or 44 from a call site that
  was not read.
- How the list's slots shift above slot 52.
- What the user-SGPR rows of kind 6 hold (assumed 0 until known; by the
  programs that have one, the sampler heap's base, §12.4 step 104). Kind 5
  is taken as the view heap's base, inferred from the programs and not from
  a source (§12.4 steps 21 and 104). And what a descriptor table's SGPR
  holds: shaders read it as the low half
  of a base whose high half is 0, and every handle seen lies above 4 GiB
  (run 108; §4, launch map).
- Why some draws' rows do not match the root signature bound at the draw
  (static 104: descriptions whose table slots or static samplers differ
  from the bound signature's ranges).
- Whether one memory region for each draw is enough.
- Whether the title's sampling pixels only read render targets the host
  drew (a texture no made draw drew to holds none of the title's texels,
  `Hatch::PlaceholderTexture`), and whether the console's bilinear weights
  (the sample counts `Hatch::ShaderApproximate`), its level of detail and
  its anisotropic taps (`Hatch::SampleFootprintAssumed`) are the
  interpreter's.
- Whether serving methods changes what the title calls next. Slots may
  appear only once methods succeed.
- Whether the title waits on a queue for a fence it signals later.
- What the present-like call presents.
- The cost of a system read for each pointer payload on the recording path.
  It must be measured with `anaconda-measure`.

### 9.9 Order of changes

This is a plan. Changes 1, 3, 4, 6, 9 and 10 are built. Change 7 is
built, not yet proven on WARP or hardware. Change 5 is built for fifteen
list slots and one device slot, and the hand-over of change 11 is built.
Each later change may be altered by what the runs before it show.
Runs happen on real hardware, and their logs stay out of git.

1. **Trace (this change).** The unserved logger is widened as §9.4 says. The
   last sentences of §8 step 6 are corrected. No slot is served. Proof:
   compiled and unit tested. Clippy ran on Linux, and for the Windows
   target by cross-check; CI runs clippy on Linux only. After it comes the
   trace run, 60 s long, and the reading of the call sites.
2. **Docs, after the trace run.** This section is updated from the trace
   run: slot numbers, proven signatures and run numbers. No argument values
   and no title addresses. The design gains two rules: lists are served
   method by method or from fields, and packets are read only where the
   title writes them. The README rows for the api, pm4 and d3d12 crates are
   updated. The design's sentence on counting a draw whose pipeline is still
   compiling is not changed. Any rewording of it is put to the owner as its
   own item. Proof: read.
3. **Pipeline identity (built).** `container::draw_entries` returns each
   entry's stop table with its HLSL (`DrawEntry`). The shader module keeps
   each description once in `DRAWS`, beside the entries it shares, and its
   number is its place there. A stream with no draw entries gets no number.
   The pipeline object is typed and keeps that number; a compute pipeline
   keeps none (it keeps its program's number since §12.4 step 7). Proof:
   compiled and unit tested. Not run in the game, and memory for each
   pipeline is not measured yet.
4. **Recording types (built).** `anaconda_memory::list` holds `Command`,
   `Span`, `Recording`, `Bound` and `draw_refusal`. `Command` has one
   variant for each slot run 62 settled: 21, 22, 23, 25, 32, 33, 34, 36,
   48, 50 and 52. Slot 12 was not settled then, so there was no draw
   command; step 5 adds it once run 69 proved it. `draw_refusal` takes the
   draw's numbers. The pipeline command carries
   whether the host carries its state, set by the api side from the
   description. A start instance other than 0 and a draw with no graphics
   root signature are refused too. Run 62 saw no list field set, so no
   command copies fields.
   `GpuMemory::replays_lists` is added and answers false. No api edits.
   Proof: compiled and unit tested. Not run in the game.
5. **List handlers (built for slots 12, 13, 14, 20, 21, 22, 23, 25, 32,
   33, 34, 35, 40, 44, 47, 48, 50 and 52).** A child
   module of the device module (`device/list.rs`) holds the typed list and
   the proven state methods; the device module's close and reset handlers
   keep the recording and clear it. `ANACONDA_DRAW_REPLAY` is registered
   (§9.7) and reaches the api as `GpuMemory::replays_lists`. The device
   module gains one constant and one vtable line for each served slot. Its
   list creator, close line, reset line and their tests change once.
   Served are the slots whose signature run 62 settled and whose call site
   run 63, run 68 or run 69 read (§9.2): 21, 22, 23, 25 and 50 (run 63),
   32, 33, 34 and 52 (run 68), and 12 and 48 (run 69). Slot 32 takes only heaps made here, shader
   visible, of distinct CBV/SRV/UAV or sampler type; slots 33 and 34 take
   only root signatures made here, by address; slot 52 is served for a
   whole-target clear only, the one form run 68's call site passes; slot
   48 is served from start slot 0 with 1 to 32 views only, the one form
   run 69's call site passes. Slot 12 records each draw as a `Draw`
   command. Run 78's call sites added four slots: 14 records a `Dispatch`
   whose three counts are each 1 to 65535; 20 records a `Topology` for a
   triangle list or the console's rectangle list and leaves every other
   value unserved; 35 records a `ComputeRootTable` and 44 a
   `GraphicsRootView` whose kind comes from the bound graphics root
   signature's layout (step 11, first-draw PR G), each with an index below
   64. The same run proved
   device method 70 for two buffer view forms: the checks and the host's
   32-byte record are pure (`anaconda_memory::list::view`), the handler
   is the device module's `view` child, and it is served only while lists
   are recorded. Run 83 proved slot 13, the indexed draw: it records a
   `DrawIndexed` with every value. Run 78's call site and run 83's calls
   proved slot 47, the index buffer: a null view records an unbind
   (`IndexBuffer(None)`), and a view is read once at the call and recorded
   for R16_UINT only (R32_UINT has no logged call, so it stays unserved
   and marks the list), a size above 0 and a buffer that lies inside one
   tracked region; replay refuses an indexed draw with none bound
   (`Unresolved::IndexBuffer`) or whose indices pass its size
   (`Unresolved::IndexRange`), after every other reason, and the d3d12
   replayer issues the rest as `IASetIndexBuffer` and
   `DrawIndexedInstanced` with the host buffer its resolver names. The
   draw dump prints the bound index buffer last. Run 83 proved slot 40, graphics root
   constants: a root signature object keeps the layout read from its
   blob, and the handler records a `GraphicsRootConstants` only for a
   root constants parameter of the bound graphics root signature that
   holds the count, at offset 0. Slot 146, the barrier, is served for its
   texture form behind the recording switch, its record shape at the call
   site confirmed by run 88 (§9.2, first-draw PR F); its buffer group and
   layout 0x1f stay refused and counted until a later PR. Slot 36, the
   graphics root table, is served since run 108 read both call sites. Not
   served: slot 24, which run 68 did
   not prove; and every slot §9.3 leaves open. The pipeline
   command carries whether the host carries the pipeline's state (step 9).
   A pipeline with no description
   number (a compute pipeline, or a graphics pipeline whose stream is
   refused when it is made; until §12.4 step 75 also one whose draw entries
   were not made) stays unserved, and so does a pointer that is no
   pipeline; either is recorded as an unbind (`NoPipeline`), so a draw
   after it is refused (a mesh pipeline is now served as `MeshPipeline`,
   §12.4). Proof: compiled and unit tested. Not run in the game. A run
   in the game shows any new slots the title calls once methods succeed,
   and the draws dropped each frame.
6. **Bounded draw dump (built).** With `ANACONDA_DRAW_REPLAY` on, the
   first draw of each of the first 16 distinct pipeline descriptions drawn
   in a run is logged; every other draw logs nothing. The block
   (`anaconda_memory::list::dump`) has one `[graphics]` line for each
   group, with the frame and the list: the draw's four numbers and its
   `draw_refusal` reason; then, from `Bound::fold` of the list's recording
   up to the draw, the pipeline's description number, the root signatures,
   the descriptor heaps, the decoded viewports, scissor rectangles and blend
   factor, each vertex buffer view's address, size and stride, and the
   render targets' count, handles and depth. Each list is cut at 16
   elements and the rest counted. Root tables are the handles slot 36
   recorded; the bytes behind them are not logged.
   Three lines follow the targets: the topology, the graphics root views
   and the compute root tables.
   Addresses are logged as numbers: no helper on the recording side names
   the region an address lies in. Proof: compiled and unit tested. Not run
   in the game. A run in the game answers the target binding for each
   draw; the regions need a region lookup first. Changes 10 to 12 do not start until the target binding is
   known.
7. **Shader: memory header (built, GPU proof not yet run; shader resources
   PR 5).** The header moves from t0 to the tail of the launch block, one
   region as before: `Layout::launch` builds the block, `Region` is the
   header, and `memory_image` is the region's dwords raw. `mem_dword` reads
   the header from the tail, in the compute entry and both draw entries.
   The tail's layout leaves the given bits and dwords of D1's sites after
   the header, empty for now. A GPU test, written and not yet run, is to
   show that a root SRV reads a buffer placed over title memory: the WARP
   draw test draws its points with `memory` a buffer placed in a heap
   opened over a host allocation through `TitleMemory::open`. Proof:
   compiled and unit tested; clippy ran on Linux and for the Windows target
   by cross-check. The corpus's compute entries ran against the interpreter
   on a software Vulkan rasteriser on Linux, outside the repository, and
   all matched; with the memory read moved one dword on purpose they did
   not. The WARP tests, the placed-buffer test among them, are compiled
   only and first run on Windows CI. The hardware test is not run, and the
   write-watched part of the plan's Q15 is not tested. If the GPU refuses,
   the fallback is a copied image, measured, and decided then. Since
   vertex fetch 6a and 6b the tail also holds the vertex buffer's header,
   which the lowered fetch reads (§4, vertex fetch; §9.6); the WARP corpus
   fills it from the interpreter's buffer, and since vertex fetch 7b the
   resolver fills it for each replayed draw whose entry fetches.
8. **Shader: launch sources.** `Launch` gains the SGPR sources as data. The
   SGPR sources feed `Layout::launch`. An assumed map counts
   `Hatch::ShaderApproximate`. Proof: unit tested. The packing check on the
   title's shaders is a `require_game!` test. Built in part: the
   user-SGPR table is parsed into sources of every kind (§4); root
   views fill their pairs and root constants their runs; a descriptor
   table must be bound (slot 36) and leaves its SGPR unwritten; kinds 5
   and 6 are 0 (assumed, logged once per description; kind 5 until §12.4
   step 104); a map with no root
   view reads no memory. Unit tested, the no-view draw by WARP;
   the `require_game!` test counts the maps taken and refused. Not run in
   the game.
9. **Pipeline state.** The title's blend, rasteriser and depth-stencil state
   are carried from the parsed stream into the host pipeline. This comes
   before any replayed draw. A draw whose state is not carried is refused
   and counted `Hatch::DrawDropped`. No new hatch. The
   `ANACONDA_DRAW_PIPELINES` text is corrected. Proof: unit tested, and a
   WARP pipeline test. **Built.** `anaconda_pipeline::carried` gives a
   graphics pipeline's blend, sample mask, rasteriser and depth-stencil
   records as `Carried`, in D3D12's numbers. Fields with no effect (a
   target that does not blend, depth or stencil off) take D3D12's
   defaults, and without independent blending the other targets take
   target 0's state, so pipelines that draw the same compare equal. Every
   one of the 8 blend targets is checked, even past the render target
   count. It refuses by name, never by default: a missing blend, sample
   mask, rasteriser, depth-stencil or topology record; a value D3D12 has no
   meaning for; a logic op, a dual-source factor or a colour factor for
   alpha, forced sample count, conservative rasterisation or depth bounds
   test; a depth format that is not one, or a depth or stencil test with no
   depth format; hull, domain or geometry code, stream output, view
   instancing, pipeline flags, a sample count of 0 or sample quality, a
   topology type other than point, line, triangle or the console's
   rectangle list (19, drawn with no culling; §3, rectangle lists),
   a strip cut value and a console record. The input layout is not
   carried or keyed: its element descs (`anaconda_pipeline::InputElement`)
   are copied inside the title's create call, each distinct layout is
   logged once with a number and the draw line names it, and append-aligned
   offsets over distinct layouts are counted on the log (vertex fetch 1). A name is logged escaped, and
   a refusal is keyed without its address so it is logged once. A layout that cannot be read (more than 32 elements,
   an unreadable array or name, a name with no end within 64 bytes) is
   logged as not read and the pipeline is still described. A fetching
   vertex shader's draw line adds the join of its inputs to that layout
   (`vertex inputs: layout N; POSITION0 -> register 0 -> v4-v6; ...;
   slot 0 reads 24 bytes`), or `refused:` and the refusal's name and
   detail (`anaconda_shader::input::plan`, vertex fetch 2b); a layout not
   read refuses as `Layout`. Log only: the draw is not keyed, lowered or
   counted on it. Compiled and unit tested; not run in the game. The
   description keeps the result, so pipelines that differ only in state
   get different numbers, and the pipeline object keeps whether the state
   is carried for the pipeline command. A description whose state is not
   carried gets a line at creation that says why, makes no host pipeline, and
   under `ANACONDA_DRAW_PIPELINES` counts `Hatch::PipelineMissing` once
   for the pipeline; each draw recorded with it still counts
   `Hatch::DrawDropped`. `anaconda_d3d12::gpu::draw::pipeline` takes the
   state; the presenter's blit and the WARP draw test use
   `anaconda_pipeline::OPAQUE`. The WARP draw test also draws its
   triangle with a write mask of none and with each cull mode, so a field
   that does not reach the host pipeline fails it. That the console
   numbers these enums as D3D12 does is assumed, as for the layouts.
   Compiled and unit tested; the WARP test is compiled, and runs on
   Windows CI. Not run in the game.
10. **Replayer (built).** `GpuMemory::execute` and `frame` are added as
    plain data and refuse by default. `execute` returns the draws and
    clears made, those refused by reason, and the draws that waited for a
    compile. The d3d12 replayer is owned by `TitleHeaps` and keeps the
    `GpuContext` alive (§9.6). Limits:
    - The queue's execute calls `execute` (step 11). The run summary
      prints no waited count yet.
    - In a run the resolver is `Unproven`. Every draw is refused: one with
      no topology set, a rectangle list or triangle list under a pipeline
      of the other kind, or with a UAV or
      unknown-kind root view bound (`Unresolved::RootView`) by the decode,
      while CBV and SRV views pass to the host in `Draw.views` (step 11,
      first-draw PR G), an indexed draw
      with no index buffer bound or one too short for its indices, and
      every other indexed draw because the resolver names no host index
      buffer; behind that, no host
      pipeline is looked up by description number, no view creation is
      served, so no handle names a host view, and the memory, launch and
      stop buffers are not built (steps 8 and 12; step 7 gave the memory
      binding and the launch block their form, not a run's buffers).
      Every clear is
      refused for its target.
    - Vertex buffer views are not decoded: nothing on the host reads them
      yet. (Since vertex fetch 4, design vertex-fetch.md F7: a draw carries
      its views as `Draw::vertex_buffers`, and the resolver logs vertex 0
      of a fetching description's buffer at its first made draw. Since
      vertex fetch 7b the resolver writes the view its plan reads into the
      launch block, and the vertex entry reads it at the host's execute.)
    - `frame` answers none.
    - The WARP test replays two hand-built lists through a test resolver:
      one clear and one triangle list draw are made, a triangle over each
      of three pixels, and it checks the pixels, the
      marker each stage writes to its own stops buffer, each refusal's
      reason, and that the fence wait happened inside `execute`. It runs
      with the debug layer off, so it does not prove the calls valid to
      D3D12. Not exercised: a depth target, more than one target, resource
      state changes, and a context on another device.
    Proof: compiled and unit tested, each guard of the decode removed in
    turn to see its test fail. Clippy ran on Linux, and for the Windows
    target by cross-check. The WARP test is compiled only; it runs on
    Windows CI. Not run in the game.
11. **Queue execute (the hand-over is built).** Run 78 proved queue slot
    35. The device module's `queue` child serves the form that submits a
    frame's lists: it checks the queue, the flags, the frame token and
    every list pointer by its vtable, refuses a list named twice, locks
    the lists in the title's order and hands their recordings to
    `GpuMemory::execute`. Each draw and dispatch the answer counts as
    refused counts `Hatch::DrawDropped` there, and the api no longer
    counts a draw when it is recorded; a recording reset before any
    execute took it counts its draws and dispatches at the reset. A
    refused clear counts nothing until the owner decides its hatch. The
    core is tested with a fake `GpuMemory`. Compiled and unit tested, each
    guard removed in turn to see its test fail. Not run in the game. In a
    run the resolver is still `Unproven`, so nothing is made.
    The gate is built: every list call that goes unserved, a failed
    check in a served slot included, marks the list's recording
    (`Recording::mark`, set in the api's one unserved path), and the
    decode refuses every draw, clear and dispatch after the mark (and, since
    step 128, every texture copy), first among its reasons, as `Unresolved::Marked`. The mark lasts to the
    list's reset, because a dropped call may set state any later draw
    depends on; each slot's first mark is kept, and the draw dump names the
    first. A refused slot 44 call thus no longer leaves an earlier root view
    usable. Compiled and unit tested, each guard removed in turn to see its
    test fail. Not run in the game. The pipelines by description number
    are built (first-draw PR I): `DrawPipelines::described` makes a
    description's host pipeline at its first use through the api's
    `Described` (`anaconda_memory::Descriptions`), with the cache that
    makes pipelines at creation, keeps it, and answers it as
    `Resolve::pipeline` does, `waited` when that use made it. A failure
    is logged once and refused as `Unresolved::PipelineNotMade`. No run
    resolver asks yet: the run's is still `Unproven`. Compiled and unit
    tested on the api side; the WARP test is compiled only, and runs on
    Windows CI. Not run in the game. The target views are built
    (first-draw PR J): device 20 and 21 write a tagged record into the
    title's descriptor for the forms run 86 logged four or more times,
    slots 50 and 52 copy each target's descriptor and resource description
    at the call, and the decode hands the host each target's view or
    refuses the draw or clear as `Unresolved::TargetView`. Compiled and
    unit tested, each guard removed in turn to see its test fail; the WARP
    test and the Windows-only handler test are compiled only. Not run in
    the game. The first run resolver is built (first-draw PR K, part
    one and two): `DrawResolver` behind `ANACONDA_DRAW_RESOLVE` makes the
    listed descriptions' pipelines, host textures and views for targets,
    applies barriers, noting those on a resource with no texture yet, and
    fills the launch SGPRs from the root views the user-SGPR tables name
    (step 8), the memory from the first root view's region, and reads the stops back (§9.6). Compiled
    for Linux and Windows, unit tested; its WARP test is compiled only and
    runs on Windows CI. Not run in the game. The rest of this step is not
    built:
    the resolver that asks, the waited count in the summary and the real
    queue wait. The plan for them: the handler has a pure core, tested
    with a fake `GpuMemory`.
    Also before such a resolver: the decode compares the topology slot 20
    set with the pipeline description's topology type and refuses a draw
    whose two differ. No run has shown the type of a triangle-list draw's
    pipeline, so the pairs are not known yet.
    It maps description numbers to host pipelines, made at first use. It
    turns `execute`'s numbers into hatches: each refused draw counts
    `Hatch::DrawDropped` in place of the api's count at record time; which
    hatch counts a refused clear is the owner's decision. The run summary
    prints the waited count. It blocks on the timeline fence. In the same change the
    queue wait becomes real, as §9.6 says: a condition variable, or deferred
    replay if the trace run showed same-thread signals after execute. A unit
    test checks the order with a wait, an execute on one thread and a signal
    on another. Proof: unit tested. A run in the game, with
    `anaconda-measure` before and after.
12. **Present-like handler.** `frame()` reads back the shown target. Stops
    map to `Hatch::ShaderStopped`. Proof: a run in the game, and a captured
    frame seen by a person. The capture stays out of git. The window path
    comes after, counted `Hatch::PresentFallback`. **Capture built**
    (first-draw PR L, §9.6): the last drawn 8-bit RGBA target is read back
    and saved at the present-like call of each frame
    `ANACONDA_CAPTURE_FRAMES` lists. Compiled for Linux and Windows, unit
    tested; its WARP test runs on Windows CI only. Not run in the game, not
    seen by a person.
13. **Disk cache.** Compiled shaders are cached under `ANACONDA_WORK`. The
    key and path logic is pure and tested. A corrupt file is a miss.
    Compiling happens outside the pipelines lock. Proof: a second run in the
    game shows the waited-for-compile count at zero, and hitches are
    measured.

## 10. The survey: what a shader holds behind its first stops

Status: built, compiled and unit tested, the provenance parts too. Not run
in the game.

Lowering follows only what a wave can reach, and an instruction that stops
every wave has no successor. So the `stops at:` list of a shader's line
(said in a survey run only, §12.4 step 72) is its first stop on each path,
and what lies behind is unseen. The survey
(`anaconda_shader::survey`) shows it, in counts, so the order of the work
on the title's shaders rests on what they hold.

- **One worklist.** The survey is lowering's own worklist (`emit::reach`)
  in a mode that goes on to the dword after an instruction that stops every
  wave: one the interpreter refuses whatever the wave holds, or one with no
  lowering. There is no second decoder and no sweep of the code, so data in
  the code is never decoded. A path ends at a word that does not decode
  (its size is unknown), at the program's end, at a branch outside it, and
  at a refused instruction no wave falls through: `s_setpc_b64`,
  `s_rfe_b64`, `s_endpgm_saved`, `s_endpgm_ordered_ps_done` and
  `s_code_end`.
- **What a finding means.** Behind a stop the registers the stopped
  instruction would have written hold something else, so the survey says
  what instructions are there, never what a wave would do. Behind a call
  with no callee linked (`s_swappc_b64`, `s_call_b64`) that is every
  register, and the path itself assumes the callee returns to the next
  dword: such a finding is an **assumed return**, counted apart, and void
  until the callee is linked. A case reached both behind the call and
  without it is not one. The survey also walks into the place
  `s_call_b64` names, when it is in the program: that code is behind the
  call's refusal, but its registers are the caller's, so it is no assumed
  return.
- **Where it is logged.** Only in a run with `ANACONDA_SHADER_SURVEY=1`
  (§9.7); without it no survey is made. One `[shader]` line the first time
  a shader's code is seen in the run, before that shader's first line, so a
  shader many pipelines share is surveyed and logged once. The line is
  bounded by named constants. The lines are whole in themselves; a run's
  totals are made by adding them up, as there is no line at the run's end.

The line, with each part after the first left out when it holds nothing:

```
[shader] <Stage> shader of <bytes> bytes: survey: hardware stage <n>, <n> dwords, <n> instructions reached | first stops: <stop>; <stop> | stops: <name> xN; ... | setreg: <tuple> xN; ... | image: <form> xN; ... | exp: <form> xN; ... | load: <form> xN; ... | sites: <load> <class> -> <uses> xN; ... | resources: <kind> <class> xN; ... | calls: <call> <class> xN; ... | link: read by <mnemonic> xN; ... | mode: <mode> xN; ... | most: regions <n>, images <n>, samplers <n> | behind call: <result>
```

- A count is `xN`, followed by `~A` when `A` of the `N` are assumed
  returns. Entries of a part are joined by `; `, parts by ` | `.
- **first stops:** each always-stopping instruction a wave can reach, as
  `dword <offset>: <instruction with its operands>: <why>`. These are the
  always-stopping instructions among the stops of the shader's own line,
  with their operands; that line's faults and the stops that depend on a
  wave's values are not among them. At most 8 are named; then
  `and <n> more`.
- **stops:** every instruction that stops every wave, by mnemonic, with the
  modifier or operand where that is what is refused of it
  (`v_cvt_f32_ubyte0_e64 (modifier not applied: omod)`), and the faults that
  end a path under the
  names of the shader's own line (`(undecoded word: VOP2 opcode 0x1f is not
  valid on gfx1030)`, `(ran past the program end)`, `(branch outside the
  program)`). A fault that only a path past a stop reaches has `behind a
  stop ` before its name, as in `behind a stop (ran past the program end)`:
  no wave gets there, and the survey may have made it by walking into data
  or off the code, so it is not counted with the program's own faults.
  Stops that depend on a wave's values are not here: the survey goes on
  past those as lowering does.
- **setreg:** each `s_setreg_imm32_b32` as `(id, offset, size, literal)`:
  the hardware register's number, the first bit and the number of bits
  written, and the literal in hex.
- **image:** each image instruction, run or not, as its mnemonic, `dim:<n>`
  (the instruction's dimension field) and the flags set of `unorm`, `glc`,
  `slc`, `dlc`, `r128`, `tfe`, `lwe`, `a16`, `d16` and `nsa` (extra
  address dwords). Of one that stops every wave, `first stops:` gives the
  shape and the flags too, `stops:` the mnemonic alone. One whose T# the
  host cannot find (§12.4 step 108) is in neither, as the survey does not
  look for T#s: the `stops at:` of the shader's own line and of its entries
  name it.
- **exp:** each export as its target's kind (`mrt`, `pos`, `param`, or
  `target <n>` for one not modelled), `en:<mask>` of its sources, the
  flags set of `compr`, `done` and `vm`, then `: lowered` or why it stops
  every wave. A lowered export still stops a wave that exports its target
  twice; that stop is in the shader's own line.
- **load:** each scalar memory load (`s_load_dword*`,
  `s_buffer_load_dword*`) as its mnemonic and what it carries of `glc`,
  `dlc`, `soffset` (an offset register), `negative` and `unaligned` (its
  immediate offset), `misaligned` (a register tuple on a register it
  cannot start on), or `plain` for none. The interpreter runs and the
  lowering lowers `s_buffer_load_dword` and the plain `s_load_dword` to
  `s_load_dwordx16` (shader resources plan PR 6, D4): a pointer load
  reads its `count` dwords at the SGPR pair's address plus its offset
  (and an offset SGPR's value with its two low bits dropped, as the
  hardware drops them; any other offset register still stops), all before it writes the `count` SGPRs, from the one region the wave
  is given. It stops a wave only by value: `LOAD_POINTER` for a pair with
  its upper 16 bits or low 2 bits set, `NOT_GIVEN` for a dword outside
  the region. It does not look at EXEC, so the stop is the whole wave's.
  Every other form (the flags above, `s_buffer_load_dwordx2` and wider,
  a destination that is not `count` SGPRs) stops every wave by name.
- Each tally lists at most 48 kinds, then `and <n> more`.
- **behind call:** only for a vertex shader whose container holds an
  input record and whose dword 0 is `s_swappc_b64` (vertex fetch 3,
  design vertex-fetch.md F5). The scan behind the call
  (`input::behind_call`) walks what lowering reaches from the call's
  return point: from each case that does not stop every wave to its
  successors. It counts `LinkRead xN` (an instruction that reads s4 or
  s5 before some path has written it, or is an `s_setpc_b64`) and
  `LinkUnchecked xN` (an `s_movrel*` or `v_movrel*`, whose registers an
  index in M0 names), then `FetchReads` with the registers that some path
  may read before it writes them: VCC, SCC, M0, s0-s3, s6, s7, and the
  VGPRs the record does not hand back, v0 (the vertex index) and v3 with
  `SV_InstanceID` aside. With none of them it is `passes`. Then
  `exec read xN`: instructions that name EXEC as an operand before a
  write of it, counted only, since every vector instruction reads EXEC.
  Reads are the provenance pass's source operands plus SCC (branches on
  it, `s_addc_u32`, `s_subb_u32`, the selects, `s_cmov*`), VCC (branches
  on it), M0 (interpolation) and the destination of `v_fmac_f32`. A write counts only when whole: not a
  conditional copy, a misaligned tuple, `v_writelane_b32`, a DPP16 write
  without full row and bank masks and `bound_ctrl`, a
  `v_permlane16_b32` or `v_permlanex16_b32` without op_sel `fi` or
  `bound_ctrl`, or a VGPR write once EXEC may have changed. An instruction that stops every wave
  is looked at for `LinkRead` and `LinkUnchecked` only. Nothing is lowered
  on it yet. The survey's own model (provenance) is unchanged.

### 10.1 Provenance: where scalar loads, resources and calls come from

The parts from `sites:` on come from one dataflow pass
(`provenance.rs`, the shader resources plan's D2 and D5) over the cases
the survey reaches. It is a report, and one reader: lowering an image
access reads it to find where the access's T# is loaded from (§11.10).

- **Values.** Each SGPR dword at each case holds one of: `launch` (the
  launch block's SGPR, unchanged), a constant, `loaded` (a dword of a
  scalar load, a *site*, numbered in dword order), `link` (the return
  address a call wrote), `uniform` (computed by scalar operations from the
  values before, so the same for the whole draw but no chain of loads), or
  `unknown`. Copies (`s_mov_b32`, `s_mov_b64`) carry a value; where paths
  join, equal values stay, two return addresses merge into one of both
  calls, and anything else is `unknown`. A `uniform` value names the
  instruction that made it, so two computations that meet are `unknown`.
- **Sites.** A site's dwords carry its address: a static chain (plan D1)
  when its base is one run of launch SGPRs, of a static site's dwords or
  constants and it has no offset register; `uniform` when every dword of
  base and offset register is the same for the whole draw; else
  `unknown`. A tuple holding such a dword has that class, and its reads
  are still uses of the site. One site's dword that meets itself through
  two addresses keeps the less known, so a load whose base a loop changes
  is `unknown`.
- **What is followed.** A scalar operation is `uniform` only when the
  interpreter runs it as a function of its sources (`scalar::PURE`,
  `s_mulk_i32`, `s_bfe_u32`, `s_bitset*`, and the `s_cmpk_*` for SCC) and
  every source is; SCC is a
  source where the ISA names it as an implicit input (`s_addc_u32`,
  `s_subb_u32`, the selects and `s_cmov*`), and is followed itself. The
  SOPK compares (`s_cmpk_*`) read their SDST operand and write only SCC;
  `s_addk_i32` reads it before it writes it. VCC,
  EXEC and M0 are not followed, so what is read from them is `unknown`, as
  is anything a vector instruction or a scalar operation not listed
  writes. A write to a misaligned tuple or through an M0 index
  (`s_movreld*`, `s_movrelsd_2_b32`) makes every SGPR `unknown`. Behind a
  call with no callee linked every register and the mode are `unknown`,
  and the findings there are assumed returns (`~A`).
- **Mode.** MODE bits 7:0 start as `launch` (not known). An
  `s_setreg_imm32_b32` of register 1 (MODE) that writes bits 0 to 7 sets
  them; one inside them changes a known value and makes a launch one
  `unknown`; one that reaches above bit 7, an `s_setreg_b32` of MODE,
  `s_round_mode` and `s_denorm_mode` make it `unknown`. Writes to other
  registers leave it. Different values on joining paths are `not static`.

The parts, each left out when it holds nothing; a class of a register
tuple is `launch` or `loaded` for one run of launch SGPRs or of one site's
dwords in order, `const`, `uniform`, `link`, `unknown`, or `mixed` for
other static values (as a site's dwords with one overwritten):

- **sites:** each scalar load as `<mnemonic> <class of its base> ->
  <uses>`, a `launch` base followed by its first SGPR (`launch s8`) and a
  `mixed` one by each dword's launch SGPR or constant (`mixed s8+0x1`), so
  a site is tied to the launch source that feeds it (§9.9 step 8), the uses of its dwords joined by `+`: `image` and `sampler` (an
  image instruction's resource and sampler), `buffer` (a buffer
  instruction's resource or a scalar buffer load's), `address` (a scalar
  load's base: a pointer chain), `jump` (a call's or jump's target),
  `scalar` (a scalar operation: plan Q11), `data` (a vector operation),
  `other`, or `unused`. A copy is no use.
- **resources:** each resource tuple an instruction reads, as `image`,
  `sampler` or `buffer` and its class (`loaded` for an image or sampler is
  one whole site run).
- **calls:** each `s_swappc_b64` and `s_setpc_b64` with the class of its
  target (`link` for a return), and each `s_call_b64` as `place`.
- **link:** each read of a return address by anything but a copy or a
  return, as `read by <mnemonic>`.
- **mode:** the mode, as above or its byte in hex, at each float operation
  whose result rests on it (one that rounds or runs a stand-in,
  `float::Basis`, or has an output modifier, `float::Output`).
- **most:** the distinct tuples of class `launch`, `loaded` or `const`
  used as buffer resources (regions), images and samplers.

## 11. Interpolated attributes and helper lanes

This section designs two things. The first is how a pixel program runs `s_wqm_b64 exec, exec` in the one-lane draw form. The second is how it runs `v_interp_p1_f32` and `v_interp_p2_f32`. It replaces the "not designed" in §4 (*Provoking vertex*). It builds the part of §1 (*The quad launch*) that a program needs when it widens EXEC but reads no neighbour. The quad launch, with the neighbours' registers established, is §11.7.

The case that drives this design is a pixel program from a real run. It runs `s_wqm_b64 exec, exec`, then `s_mov_b32 m0, sN`, then `v_interp_p1_f32 v2, v0, attr1.x` at dword 8, then `v_interp_p2_f32`. Today the lane instruction after the `s_wqm` stops with `launch::LANE_NOT_LAUNCHED`. The interpreter also refuses `v_interp_p1/p2` (`Interpolated::of` accepts only `v_interp_mov_f32 p0`).

### 11.1 The split: launch inputs and derived values

The barycentrics I and J and the three vertex values of each parameter are **launch inputs**, like the vertex index. The interpreter is given them. It derives everything else with functions that already exist in `crates/wave/src/float.rs`. The host gets the same inputs from its own pipeline. It then runs the same arithmetic through the prelude's float helpers, which are already checked against `float.rs`. So the host and the interpreter agree bit for bit by construction. The lane-by-lane check stays exact.

The gap between these inputs and the console's is not a gap between host and interpreter. It is counted in two places:

| What is assumed | Counted as |
|---|---|
| Rounding of `v_interp_p1/p2`: one rounding (fused), two roundings or extra precision | `Hatch::ShaderApproximate`: p1 and p2 run the `v_fma_f32` row (`input::INTERPOLATED_AS`), whose basis is not `Basis::Exact` |
| I/J from the host rasteriser, not the console's; I/J in v0/v1 (PERSP_CENTER only); vertex 0..2 order; P10/P20 as correctly rounded fp32 differences, or differences of half floats (§12.4 step 85); the plane through a rectangle's fourth corner; EXEC and the other lanes at the launch of a whole quad (§11.7); the mark of waves of 32 lanes in a pixel's record (§12.4 step 88) | the new `Hatch::InterpolationAssumed`, once per made draw |

Helper lanes need **no hatch**. Every way a helper's unknown values could reach the held lane is refused by name (§11.2). Rule 4 of §1 stays with the packing check, as it does today.

No `ANACONDA_*` switch is added. A pixel program that widens EXEC or interpolates was only ever refused, so there is no old path to keep or compare against. The draws that can carry the new hatch are already reachable only under switches that name their own deletion steps (`ANACONDA_DRAW_PIPELINES`, `ANACONDA_DRAW_RESOLVE`). `InterpolationAssumed` is always counted, as `VertexFetchAssumed` is. If a later change wants to gate it, that switch goes in `crates/switch/src/lib.rs` as `Kind::Hatch` with a real step number (1..`LAST_STEP`, today 11).

### 11.2 Helper lanes in the one-lane form

#### Model

A pixel wave launched with lane 0 has **helper lanes**: the other lanes of each quad that holds a launched lane. The mask is derived from the launch and is not stored:

```
helpers = quad_fill(launched_mask) & !launched_mask
quad_fill(m) = for each 4-lane group with any bit of m set, all 4 bits
```

For `launched = 1` the mask is `0b1110`. For `launched = 64` or 32 (the wave form) and 4 (a quad, §11.7) it is 0. Only a **pixel** launch has helpers. `Wave64` gets a `pixel_quads: bool`, set by a new `Wave64::launched_pixel(n)` and copied by `alone()`. In a vertex wave, the other lanes of a quad are other vertices, not helpers, so `s_wqm` there still stops at `LANE_NOT_LAUNCHED`.

Helper bits may sit in EXEC. Scalar code sees them exactly as the console's wave does for the held lane's quad: `s_wqm` gives `0xF`, and saveexec, `s_and exec` and the `execz` branches see the same bits. **Lane instructions never run a helper.** Both sides narrow EXEC to the held lanes for the length of one lane instruction.

#### Rules

These go in the interpreter (`crates/wave/src/launch.rs`, `Wave64::execute`) and the emitter, the same on both sides.

1. **Rule 1 changes.** `outside_launched()` becomes `exec & !(launched_mask | helpers) != 0`. So `s_mov_b64 exec, -1` followed by a lane instruction is still `LANE_NOT_LAUNCHED`. `s_wqm_b64 exec, exec` from EXEC = 1 is not.
2. **Narrowing.** `fn held_exec(&self) -> u64 { self.exec & self.launched_mask() }`. In `execute`, a lane instruction (`runs_lanes`) runs with `exec = held_exec()`. The removed helper bits are put back afterwards. The put-back is safe because every lane instruction that could write a lane mask while a helper is active is refused (rule 3).
3. **New refusals.** They are checked in `launch_refusal`, only while `exec & helpers != 0`. Each names what the console would have that we do not:
   - `HELPER_MASK`: *a lane mask written by lanes while a lane the wave does not hold is active.* This covers VOPC and VOP3 compares, `v_cmpx_*`, carry-outs (`v_add_co_*` and the like), and any VOP3 whose SDST is a mask. The helper's bit would be the console's compare result. Writing 0 there, as an inactive lane gets, would make VCC and EXEC drift from the console. That drift is the flaw of the skip-and-count variant, so it is refused here.
   - `HELPER_FIRST`: `v_readfirstlane_b32` whose lowest active lane is a helper. Today's emitted form clamps with `min(first_lane(pair(EXEC)), HELD - 1u)` and would silently read lane 0.
   - `HELPER_STORE`: a lane memory write or atomic (MUBUF/MTBUF/MIMG/global stores and atomics, and DS writes), because a helper's side effect would be missing.
4. **Unchanged** in the one-lane form. Rule 2 (DPP, permlane, `ds_*` crossings) stays `CROSSES_UNLAUNCHED`. Rule 3 stays `MASK_AS_NUMBER`. Rule 4 stays the packing check.
5. **Exports.** An export under helpers records `lanes = held_exec()`. On the console, helper pixels' colour writes are dropped too, and the one-lane entry reads only bit 0 (`active()`); a quad's reads its own lane's bit.

`packing_difference` needs no change of shape. The whole-wave run has real lanes where `alone` has helpers, so it compares the two semantics on the inputs it is given. It is a test, not a proof, as §1 says.

#### Emitter

These changes go in `crates/shader/src/lib.rs`, `emit.rs` and `prelude.hlsl`.

- `lower_lane_with(program, step_limit, Launch { pixel_quads: bool })`. `lower_lane` stays as `pixel_quads: false`, and its output is byte for byte unchanged (a guard test). `lib.rs` emits `HELPERS_LOW` and `HELPERS_HIGH` next to `LAUNCHED_LOW` and `LAUNCHED_HIGH`, computed by the same `quad_fill` (one Rust fn shared with the interpreter's constant, in `anaconda-wave`).
- `prelude.hlsl`:
  ```hlsl
  bool outside_launched()
  {
      uint2 exec = pair(EXEC);
      return (exec.x & ~(LAUNCHED_LOW | HELPERS_LOW)) != 0u
          || (exec.y & ~(LAUNCHED_HIGH | HELPERS_HIGH)) != 0u;
  }
  // EXEC as a lane instruction sees it: the held lanes only.
  uint2 lane_exec() { return pair(EXEC) & uint2(LAUNCHED_LOW, LAUNCHED_HIGH); }
  bool helpers_active() { return any(pair(EXEC) & uint2(HELPERS_LOW, HELPERS_HIGH)); }
  ```
  In the wave form, `HELPERS_* = 0` and `LAUNCHED_* = ~0`, and FXC folds both functions away.
- Each of the seven lane-body prologues `uint2 exec = pair(EXEC);` (emit.rs, near lines 545, 580, 600, 673, 982, 1195 and 1250) reads one shared const string, `uint2 exec = lane_exec();`. Branch conditions on `execz` keep the full `pair(EXEC)`.
- `HELPER_MASK`, `HELPER_FIRST` and `HELPER_STORE` are pushed as body refusals with the same pattern as the existing `if (outside_launched())` at emit.rs:392. They are emitted only for the instruction kinds listed in rule 3, and only when `HELPERS_*` is nonzero, so lowerings that cannot have helpers carry no extra text. The readfirstlane test is `nonzero(pair(EXEC)) && first_lane(pair(EXEC)) >= HELD`.
- FXC cost: a few integer compares at the guarded instructions. No new function is inlined, and `HELD` stays 1 in this form.

### 11.3 Interpolation in the interpreter

These changes go in `crates/wave/src/input.rs` and `float.rs`.

#### Hardware model

| Instruction | Result |
|---|---|
| `v_interp_mov_f32 vD, pK, attrN.c` (K = 0, 10, 20) | copy of P0, P10 or P20 |
| `v_interp_p1_f32 vD, vI, attrN.c` | `fused([I, P10, P0])`, rounded once |
| `v_interp_p2_f32 vD, vJ, attrN.c` | `fused([J, P20, D])`, D read before the write |
| `v_interp_p1ll_f16 vD, vI, attrN.c [high]` | `fused([I, P10.half, P0.half])`, a single float |
| `v_interp_p2_f16 vD, vJ, attrN.c, vS [high]` | `fused([J, P20.half, S])`, then rounded to a half float by the mode's half-float rounding, into one word of D; the other word is kept |

`.half` is the low or the `high` word of the dword, a half float. The console sets an attribute up for half floats as a whole (`FP16_INTERP_MODE` of its parameter's control register): each dword of P0, P10 and P20 is then two half floats, each word with its own differences. So the setup of an attribute follows from how the program reads it, and `setup_halves` gives it from the three vertices' dwords, each difference rounded once to a half float, to nearest even.

P10 and P20 are the console's per-primitive LDS values. Here they are **given** to the wave, and filled by a headless setup function.

#### Data

- `pub enum Param { P10 = 0, P20 = 1, P0 = 2 }` holds the VINTRP field values, which are public now; today `P0` is a private const.
- The attribute store key becomes `(attr, chan, Param)`. `attribute()` and `set_attribute()` keep their P0 meaning for existing callers. A new `attribute_param` and `set_attribute_param` reach P10 and P20. `alone()` copies all three.
- `pub fn setup([v0, v1, v2]: [u32; 3]) -> Result<[u32; 3], Refusal>` gives `[v0, sub(v1, v0), sub(v2, v0)]`. `sub` is the run of `float::OPS`' `"v_sub_f32"` row, not a copy, so its NaN and denormal refusals are the existing ones. Tests and the host geometry entry use it.

#### Instructions

`Interpolated::of` returns `Interpolated { dst, attr, chan, read: Read }` with `enum Read { Mov(Param), P1 { i: u8 }, P2 { j: u8 } }`.

- `v_interp_mov_f32` with P10 or P20 is accepted: an exact copy. This replaces the test near tests.rs:843 that refuses it.
- The VINTRP forms of `v_interp_p1_f32` and `v_interp_p2_f32` are accepted.
- `v_interp_p1ll_f16` and `v_interp_p2_f16`, both of the VOP3 encoding, are accepted (step 85) as `Read::P1Half` and `Read::P2Half`. Their clamp, output modifier, source abs and neg, and every op_sel bit but p2's for the destination word are refused by name.
- The VOP3 (`_e64`) forms of the f32 opcodes and `v_interp_p1lv_f16` are refused with `Refusal::Opcode` until one is seen. A test pins that the VOP3 encoding of `v_interp_p1_f32` is refused.

As built, `float::OPS` gains no row. p1 and p2 run the existing `v_fma_f32` row (`input::INTERPOLATED_AS`, `input::interpolation_op`) with `[I, P10, P0]` and `[J, P20, D]`: the same fused arithmetic, rounded once. That row is reached from `interpolate` only through this name, so the VOP3 interp forms cannot reach the `Lanewise::Float` path, and no vector-lookup skip is needed. A program that holds p1 or p2 counts `Hatch::ShaderApproximate` because the row's basis is not `Basis::Exact` (§11.4 `float_gather`).

#### `Wave64::interpolate`, in order

1. `exec` (already narrowed to the held lanes) is 0: do nothing.
2. `m0 != prim_mask` gives `NOT_THE_PRIM_MASK` (unchanged).
3. For each active lane, gather the inputs. For P2, D is read here, so `src == dst` is safe.
4. Run the row for each lane in lane order. The first refusal (`float::NAN`, `float::DENORMAL`, the fused row's own order) stops the wave, as the vector float path does.
5. Write all results.

### 11.4 Interpolation in the lowered program

These changes go in `crates/shader/src/state.rs`, `emit.rs` and `lib.rs`.

- `Slot::Attribute(attr, chan)` becomes `Slot::Attribute(attr, chan, Param)`. `Layout::store` fills it from `wave.attribute_param`. The layout places only the (attr, chan, param) slots the program reads.
- `FLOAT_ALIASES` gains `("v_interp_p1_f32", "v_fma_f32")` and `("v_interp_p2_f32", "v_fma_f32")`. The float unit keeps **one** `float_fma` case for every fma, fmac, p1 and p2 in a program. That is no new inlined helper when the program already has an fma, and one otherwise.
- The float-unit gather text in `vector()`'s `Lanewise::Float` arm (emit.rs near 724-745) moves into `fn float_gather(&mut self, inst, a, b, c, stops) -> String`. Both `vector()` and `interpolated()` call it (reuse rule). It pushes to `approximate` when the row is not `Basis::Exact`, so `ShaderApproximate` counts p1 and p2 with no new code: their row is `v_fma_f32`'s, whose basis is not `Exact`.
- `interpolated()`:
  - Mov reads the `(attr, chan, param)` slot, as P0 is read today.
  - P1 has `a = ld(vI + lane)`, `b = ld(P10 slot + lane)`, `c = ld(P0 slot + lane)`.
  - P2 has `a = ld(vJ + lane)`, `b = ld(P20 slot + lane)`, `c = ld(vD + lane)`.
  - The half-float forms (step 85) read a `Slot::HalfAttribute`, which holds the one word the instruction reads, through `widened_half`, and p2 writes `half_rounded(value, <the mode's dword>)` into its word of vD.
  - The M0 check stays first. It now reads `lane_exec()` (§11.2), the same narrowed mask the interpreter tests.

### 11.5 How the values reach the pixel entry

#### Data layout

The vertex entry is unchanged and hands on `nointerpolation uint4 paramN : PARAMn`. A geometry entry (gs_5_0) sits between the vertex and pixel stages whenever the pixel reads I/J or any P10/P20 slot. It sees all three vertices. It computes the differences **once per primitive** and hands the pixel stage this struct, in this fixed order. One writer, `linked_fields`, gives the GS output struct and the pixel's `Linked`; another, `stage_fields`, the vertex's output and the GS input `Vertex`:

| Field | Semantic | Interpolation | Content |
|---|---|---|---|
| `position` | `SV_Position` | — | as today |
| `flatK`, as many as hold the dwords **the pixel reads** | `FLATk` | `nointerpolation uint4` | the dwords of `Setup::dwords`, four to a register, zeros after the last: each channel read of each parameter's P0 (vertex 0's value), then of each P10, then of each P20 (`setup`'s) |
| `bary` | `BARY` | default (perspective-correct) `float2` | (0,0), (1,0), (0,1) at corners 0, 1, 2 |

A parameter whose differences the pixel reads as half floats (`Setup::halves`, step 85) has eight differences to an edge, two to a channel: the geometry entry widens each word, subtracts, rounds the difference to a half float as `setup_halves` does, and hands both on in the channel's dword, so the dwords are as many as for single floats. The console sets a parameter up one way, so a pixel that reads the differences of one parameter as both is refused (`DrawError::MixedInterpolation`).

The GS passes on only the dwords the pixel reads, not every parameter the vertex hands on. This frees registers: a vertex can hand on up to `PARAMETERS_OUT = 31`, which would leave no room for the differences. The budget at the GS output and at the pixel input is two registers and one for every four dwords, 32 in all (`Setup::inputs`), so a pixel reads up to 120 dwords. Past that the draw is `DrawError::TooManyInputs(n)`. (Until §12.4 step 99 each P0, P10 and P20 of a parameter took a register of its own, whichever channels were read.) The GS output scalars are at most 6 × 32 × 4 = 768, within 1024.

#### Geometry entries (`crates/shader/src/draw.rs`)

- **`triangle(read: &[u8], setup: &[(u8, u8)])`** for triangle lists. It uses `[maxvertexcount(3)]` and takes `triangle Vertex v[3]`. It copies the corners' values into one array, then runs one `[loop]` over a static table of (place among a corner's values, vertex ∈ {1, 2}), with a **single** `float_add` call site, the vertex's value less vertex 0's. (Until §12.4 step 100 the loop was unrolled.) Any `why != 0` counts its reason in the GS stops buffer and drops the primitive. A primitive is never drawn on an unestablished difference. It appends v[0], v[1], v[2] in order. The host's provoking vertex is still v[0], so flat P0 is unchanged.
- **`rectangle(read, setup)`** (the existing entry) takes the same `setup`. A console rectangle is one primitive, so the differences come from the three given corners, and all six vertices carry the same `flatK`. The second strip is `(fourth, corners[(p+2)%3], corners[(p+1)%3])`. Its `bary` values are:
  ```
  bary_fourth = bary[(p+1)%3] + bary[(p+2)%3] - bary[p]
  ```
  These are exact small integers: (1,1) for pivot 0, (−1,1) for pivot 1, (1,−1) for pivot 2. The fourth corner lies on the plane of the given three. The rectangle entry already refuses unequal w (`NotFlat`), and with equal w, perspective-correct interpolation equals linear interpolation, so this plane is the one the host rasterises.
- **`RectStop` becomes `GeometryStop`** `{ NotFlat, NotAligned, SetupNan, SetupDenormal }`. Its slots and `outcome()` stay as they are, so the reasons count as `Hatch::ShaderStopped` as `RectStop`'s do today.
- **Float helpers in the GS.** `prelude.hlsl` binds `t0` and `t1` and declares `HELD`-sized statics, so it is not pasted into a GS. The software-float block (prelude.hlsl near lines 700-1240, which uses no state) moves to `float.hlsl`. `PRELUDE` becomes `concat!` of the two `include_str!`s. As built, the text holds the same lines as before, with the float block (and `nonzero`, the shift helpers and `is_nan`, which it uses) moved ahead of the state helpers, plus `float.hlsl`'s header comment: the same definitions, reordered. The guard test is that `PRELUDE` starts with `FLOAT`. The GS includes `float.hlsl` alone. There is one copy and no parallel path.
- **Strips and fans** with interpolation are `Unresolved` by name. As built, they never reach `geometry()`: the replay's `Topology` has only `TriangleList` and `RectangleList` (`replay.rs` `topology_refusal`), and `geometry()` carries a `shortcut:` to refuse strips by name when the replay draws them. D3D reorders odd strip triangles, and the console's order is not established. Points and lines with interpolation are refused the same way.

#### Pixel entry

`Lowered::pixel(linkage, targets, launch: &PixelLaunch)`, with `PixelLaunch { barycentrics: Option<u8> }`. `Some(0)` means I in v0 and J in v1 (the PERSP_CENTER assumption). After `begin()`:

```hlsl
st(VGPR_I + 0u, asuint(linked.bary.x));   // only when the layout holds v0
st(VGPR_J + 0u, asuint(linked.bary.y));   // only when the layout holds v1
st(ATTR_N_C_P10, linked.flatK[i]);        // for each placed slot: its place
st(ATTR_N_C_P20, linked.flatK[i]);        // in Setup::dwords is 4 * K + i
```

A pixel that reads I/J or a difference with no setup GS in its pipeline is `DrawError::NoSetupStage`. `Lowered::setup(linkage, launch)` gives a `Setup` when the pixel reads a P10 or P20, or reads the VGPR `launch` names for I or J; one that reads I/J alone gets a `Setup` with no differences, and its GS a one-entry stand-in `DIFFERENCE` table with `DIFFERENCES = 0`. The pixel stage is lowered with `HELD = 1`, or 4 where the program needs its quad (§11.7), and `Launch { pixel_quads: true }`.

#### Wiring

- `crates/api/src/shaders.rs` `geometry()` (near line 718) picks `rectangle(..)` for `TOPOLOGY_RECTANGLE`. It picks `triangle(..)` for a triangle list whose pixel reads barycentrics or differences. Today it is `None` for triangles.
- `anaconda_d3d12::gpu::draw` already binds a GS for rectangles. It takes one for triangle lists too.
- `Hatch::InterpolationAssumed` is counted by the code that counts `VertexFetchAssumed` (`crates/api/src/device/queue.rs`), and the draw line names it.

### 11.6 Exactness

**Bit-exact between host and interpreter:**

- I/J: the same dwords. The host reads them, and the interpreter is given them.
- P10/P20: `input::setup` against the GS's `float_add`. The prelude's `float_add` is already checked against `float::add`. Of half floats, `input::setup_halves` against the same `float_add` between the `widened_half` and `half_rounded` of `float.hlsl`, the conversions' own helpers.
- p1/p2: `float::fused` against the prelude's `float_fma`, through one float-unit row each.
- EXEC and VCC under helpers: the same narrowing on both sides. Every case where they could differ is refused by name.
- Exports: the pixel's own lane on both sides, which is lane 0 in the one-lane form.

**Refused by name, never approximated:**

- `HELPER_MASK`, `HELPER_FIRST`, `HELPER_STORE`.
- EXEC outside the held lane's quad (`LANE_NOT_LAUNCHED`).
- Rule 2 crossings (`CROSSES_UNLAUNCHED`), but for a move inside a held quad (§11.7).
- A quad whose other pixels the host does not hand over whole (`QUAD_NOT_READ`, §11.7).
- The VOP3 forms of the f32 interpolations and p1lv (`Refusal::Opcode`), and the modifiers of the f16 forms (§11.3).
- One parameter's differences read both as single and as half floats (`DrawError::MixedInterpolation`).
- A NaN or denormal at a p1/p2 (`float::NAN`, `float::DENORMAL`).
- A NaN or denormal difference: the primitive is dropped and counted as `GeometryStop`.
- Strips, fans, points and lines with interpolation.
- More than 32 input registers.
- `s_wqm` in a vertex wave.

**Counted hatches:**

1. `Hatch::ShaderApproximate` (existing, no switch): `v_interp_p1/p2` as one rounding, through the `v_fma_f32` row (`input::INTERPOLATED_AS`), whose basis is not `Exact`. It goes, with the other stand-ins, when a captured run establishes the console's interpolator rounding. If the capture shows two roundings, `float.rs` gains an unfused row and the alias changes. The count stays until then. The f16 forms run the same row, and count the same way for two roundings more: p1ll's single float to nearest even, though the title's programs set the half-float mode toward zero for it, and p2's second rounding, to a half float.
2. `Hatch::InterpolationAssumed` (new, in `crates/measure/src/lib.rs`, and listed in the census near line 247). It is counted once per made draw whose pixel lowering reads I/J or a P10/P20 slot, is of its whole quad, or has the mark of waves of 32 lanes in its pixel's record. It covers:
   - host-rasteriser I/J;
   - I/J in v0/v1 (PERSP_CENTER only, with `SPI_PS_INPUT_ENA/ADDR` not read);
   - the host GS vertex order;
   - P10/P20 as correctly rounded fp32 differences of vertex 0, or fp16 ones of each word for a parameter read as half floats (the record's `FP16_INTERP_MODE` is not read: the reads say it);
   - the rectangle fourth-corner plane;
   - for a whole quad, what §11.7 assumes;
   - the meaning of that mark (§12.4 step 88).

   Removal text: *"Removed when the pixel stage record's input enables and the console's attribute and provoking-vertex state are read (draw-form §8 step 7), a captured frame matches I/J and the interpolated values, a run has shown what the console launches a quad's other pixels with, and the mark's meaning is confirmed."*

### 11.7 The quad launch

Built in §12.4 step 91, for a program that needs real neighbour values: an `image_sample` or `image_sample_b` whose coordinates are computed, a derivative taken with `ds_swizzle_b32` or DPP, or a compare under `s_wqm`, which §11.2 stops at `HELPER_MASK`.

- **The wave.** `Wave64::quad(q)` is lanes `4q` to `4q + 3` of a wave as a wave of their own, as `alone` is one of them. All four are launched, so none is a helper in §11.2's sense: each has its registers, and EXEC says which were covered. What `s_wqm` widens to is then known, and so is every lane mask. A move between lanes runs if it is the same permutation of each quad (`launch::stays_in_quad`). One that could tell where in its wave the quad lies still stops, as does a mask read as a number.
- **Which programs.** `container::pixel_entry` lowers for one lane first. If that lowering can stop for want of a neighbour (`Lowered::needs_quad`), the program is lowered again with four (`lower_quad`). Every other program keeps the form and the cost of one lane. An instruction that only a helper lane stops counts where one may be active: after an `s_wqm`, and before the program puts EXEC back from a copy it made earlier (`quad::launched_masks` follows such copies through every path). So the common shape, `s_wqm`, interpolate and sample, EXEC put back, then an alpha test, keeps one lane. A program whose state would be past 2,048 dwords (half the temporary registers Direct3D gives a stage) keeps one lane too, and stops where it needs the others. Each form is given two memory regions or eight, by the entry's rows (§12.4 step 93) and by whether it stores (step 138).
- **The neighbours.** Each of a quad's four host invocations builds the same four-lane wave, runs it, and hands on its own lane's exports. What differs between the four is I, J and whether the pixel is covered. Each is moved as two 16-bit halves through `ddx_fine` and `ddy_fine`, which is exact, as integers below 2^16 subtract exactly in single floats. (Adding a float's derivative to it would not be.) It is done before anything else, in uniform flow, as FXC asks.
- **A check that it is exact.** Direct3D does not say how quads lie on the target, nor how finely a card subtracts. So a 32-bit mark made from the pixel's place goes the same way, and each invocation compares the four it gets with the four it works out. One that differs stops the pixel, counted as `launch::QUAD_NOT_READ`.
- **Writes** (§12.4 steps 124 and 138). Each of the quad's pixels runs the whole wave, so each makes the writes of its own lane alone (`own_lanes`), and no texel or dword is counted in four times. The host drops what a pixel it does not cover would write. So a write stops as `HELPER_STORE` while a lane is active that was not at launch, as in the one-lane form. What a pixel then loads of what its quad's other lanes stored to a buffer depends on which of the four ran first, which `Hatch::DrawStoreAssumed` counts with the draw.
- **EXEC at launch** is the lanes whose `SV_Coverage` is not 0. It is 0 on a pixel that runs only for its neighbours (the D3D11.3 functional specification, §16.3.2).

Assumed, and counted with the barycentrics (`Hatch::InterpolationAssumed`):

- The console's helper pixels hold the I and J the host gives its own, and 0 in a register they never wrote.
- The console starts the lanes the host calls covered. A pixel that failed an early depth test may count as covered here and not there.
- A rectangle list's quad on the diagonal is launched as the host draws it: once for each of its two triangles, each with the other's pixels not covered, where the console draws the rectangle as one and starts all four.
- A host may cut a triangle that reaches past the viewport there, and draw what is left as two. The quads on the cut are then launched twice in the same way. WARP does so (§12.4 step 124): of one triangle over a whole 8x8 target, the four quads on the diagonal were covered in part. Nothing says a real card does.

Only a program that reads a neighbour's value made outside `s_wqm` could tell the last three, and a write under `s_wqm`, which then stops as `HELPER_STORE`; a derivative makes both of its values inside it. An exact launch on a rectangle's diagonal needs the rectangle's bounds in the pixel entry.

A stop in one lane stops the whole quad's wave, also one in a pixel that is not covered: each of its pixels is then not drawn, and counted by name.

The cost is four lane runs a host pixel. On a software adapter in the cloud container, for a draw of 1,048,576 pixels, the quad form took 1.9 to 2.1 times the one-lane form's time: 160 against 83 ms for an interpolation, 270 against 126 ms with one image sample, and 503 against 238 ms with 24 adds and multiplies. FXC took 28 percent longer on the two short programs and no longer on the long one. A real card is not measured.

### 11.8 Build steps

Each step is one PR on a branch, names this section, and updates the part of this document it builds. In every step, each refusal or guard test is shown failing with its step removed, then the step is restored (Checking your work).

1. **wave: interpolation in the interpreter.** Built.
   - Work: `Param`, the `(attr, chan, Param)` key, `Read::{Mov, P1, P2}`, `v_interp_mov` p10/p20, p1 and p2 through the `v_fma_f32` row (`input::INTERPOLATED_AS`, no new OPS rows), and `input::setup`.
   - Tests (`crates/wave/src/tests.rs`, `float/tests.rs`):
     - mov of each param;
     - p1 of I = 0.5, P10 = 2.0, P0 = 1.0 gives 2.0;
     - a triple where fused ≠ multiply-then-add, pinned to the fused result;
     - p2 with `dst == src` reads D before writing;
     - NaN I gives `NAN`, and a denormal result gives `DENORMAL`;
     - M0 ≠ prim mask gives `NOT_THE_PRIM_MASK`;
     - exec 0 is a no-op;
     - the VOP3 p1 and the f16 forms give `Opcode` (the f16 forms until step 85, §12.4);
     - `setup` exact cases, cancellation to +0, a NaN vertex and a denormal difference;
     - `alone` carries all three params.

   Headless, compiled and unit tested on Linux.
2. **wave: helper lanes.**
   - Work: `launched_pixel`, `pixel_quads`, `quad_fill`, `held_exec` narrowing in `execute`, the rule-1 change, and `HELPER_MASK`, `HELPER_FIRST`, `HELPER_STORE`.
   - Tests:
     - `s_wqm` from EXEC = 1 gives `0xF`, and a following `v_mov` writes lane 0 only, with no refusal;
     - `s_mov_b64 exec, -1` + `v_mov` is still `LANE_NOT_LAUNCHED`;
     - the same `s_wqm` in a non-pixel launch is still refused;
     - `v_cmp` and `v_add_co` under helpers give `HELPER_MASK`;
     - `v_readfirstlane` with lane 0 off and a helper on gives `HELPER_FIRST`;
     - a store under helpers gives `HELPER_STORE`;
     - an export records lanes `0x1`;
     - DPP is still `CROSSES_UNLAUNCHED`;
     - the existing `LANE_NOT_LAUNCHED` tests are unchanged;
     - `packing_difference` finds no difference on the title-shaped program `s_mov s0, exec; s_wqm; s_mov m0; v_interp_p1/p2; s_and exec, exec, s0; exp`, and finds one where a scalar write sits in a branch that only a helper keeps alive.

   Headless.
3. **shader: `float.hlsl` split.** Built. Behaviour-neutral: the same definitions, reordered (§11.5), with a header comment; checked once with the sorted lines of before and after. Test: `PRELUDE` starts with `FLOAT`. Re-run the whole shader test suite, including WARP on Windows CI.
4. **shader: lowered interpolation.** Built.
   - Work: `Slot::Attribute` gains its `Param`, `Layout::store` fills it, the shared `float_gather`, the `FLOAT_ALIASES` rows, and `interpolated()` for Mov, P1 and P2.
   - Headless text tests:
     - a program with `v_fma_f32`, p1 and p2 has exactly one `float_fma(` call and one float-unit case;
     - `approximations()` lists p1 and p2;
     - the layout places only the read P10/P20 slots.
   - WARP compute-form test (Windows CI): the state buffer equals the interpreter for p1/p2 on whole and one-lane waves, including the refusal paths. The `FLOAT_ALIASES` loop in `tests/differential.rs` covers the new aliases.
5. **shader: helper lanes in the lowering.**
   - Work: `lower_lane_with`, `HELPERS_*`, `lane_exec()`, `helpers_active()`, and the guarded refusals.
   - Text tests:
     - `lower_lane` output is byte-identical to today's;
     - under `pixel_quads`, every lane body reads `lane_exec()` and `HELPERS_LOW = 14u`;
     - `HELPERS_LOW = 0u` for `lower`.
   - WARP compute-form test of the step-2 programs, lane by lane against the interpreter.
6. **shader draw: setup geometry and pixel inputs.** Built.
   - Work: `GeometryStop`, `triangle()`, `rectangle()` with setup and fourth-corner `bary`, `linked_fields` with the values read (since §12.4 step 99 the dwords read, FLATk) and BARY, `PixelLaunch`, and `DrawError::{TooManyInputs, NoSetupStage}`.
   - Headless:
     - the GS output, GS input and pixel `Linked` structs are equal field for field (as the existing rectangle test does);
     - `float_add(` appears exactly once in each GS;
     - the `bary` per corner and the fourth corner per pivot;
     - the budget at 32 is accepted and at 33 refused.
   - WARP draw test (`crates/shader/tests/warp/draw.rs`):
     - a triangle list and a rectangle list with distinct per-vertex values, including a NaN-difference and a denormal-difference primitive;
     - pixel program: `s_mov s0, exec; s_wqm_b64 exec, exec; s_mov_b32 m0, sN; v_interp_p1_f32 v2, v0, attr0.x; v_interp_p2_f32 v2, v1, attr0.x; v_interp_p1_f32 v3, v0, attr0.y; v_interp_p2_f32 v3, v1, attr0.y; s_and_b64 exec, exec, s0; exp mrt0 v0, v1, v2, v3 done vm; s_endpgm` into an R32G32B32A32 target;
     - for each covered pixel, read back I and J from r and g, then run the interpreter on `launched_pixel(1)` with those I/J and `setup` of the vertex values;
     - b and a must equal `export::meaning` bit for bit;
     - refused primitives are counted per reason, and none of their pixels are drawn.
7. **api, d3d12 and measure: wiring and the count.** Partly built: `geometry()` picks the triangle GS, d3d12 binds a GS for triangle lists, and `Hatch::InterpolationAssumed` is counted with its census entry. Strips and fans are not reached (§11.5). The game run is not done.
   - Work: `geometry()` picks the triangle GS; strips and fans are `Unresolved`; `Hatch::InterpolationAssumed` with its census entry and removal text; the draw line names it.
   - API unit test: a triangle-list pipeline with an interpolating pixel gets a GS and one count; a strip gets `Unresolved`.
   - Then the local game test (`require_game!`) under `ANACONDA_DRAW_PIPELINES=1`. Report the motivating pixel shader's draw line: whether it is made past dword 8, its stops, and its hatch counts. Report what was compiled, unit tested and run.
8. **docs.**
   - §1: rule 1 and *The quad launch* become "helper lanes built, full quad not".
   - §4: *Provoking vertex* and *Attribute to parameter* point here.
   - §8 step 7: names §11.7 and the `InterpolationAssumed` removal.

Order of value: the motivating program gets past `s_wqm` after steps 2 and 5, runs p1/p2 after steps 1 and 4, and draws after steps 6 and 7.

### 11.10 Images

Lowering an image access (built) follows `anaconda_wave::image`: a 2D
image, or for most accesses a 1D, 3D or 2D array one, point or bilinear
filters as the S# the wave holds says (the title's is anisotropic up to 4x,
its filters bilinear), wrap or clamp per axis, and for an `image_sample` the
level and the taps its footprint asks for.

- **Two passes.** The first lowering notes that the program holds image
  accesses. A second runs with what `sample::facts` finds over the first's
  cases, through the provenance pass (§10.1): each T# must be one scalar
  load's run of eight dwords, at an address the host can work out before the
  draw from the launch SGPRs, constants and title memory, by at most 32
  scalar loads and operations (the site, `ImageSite`, §12.4 step 108). Else
  the access stops by what the address rests on (`provenance::Leaf`), or, for
  a T# that is no such run, as `DESCRIPTOR_NOT_TRACED`.
  The S# may come from anywhere: the entry tests and decodes it as it runs.
  A program with no image lowers to the same text as before.
- **The images.** Accesses of one site by instructions of one shape name one
  image (`Lowered::images`). Those read are `Texture2D<float4>`, or the type of
  their shape, from t7 on (`IMAGE_REGISTER`), at most 64 (`IMAGES_READ`); those
  a compute or a pixel program stores to `RWTexture2D<float4>`, or that type,
  from u10 on (`WRITABLE_IMAGE_REGISTER`), at most 16 (`IMAGES_STORED`). An
  image past those, and one a program both reads and stores to, stops its
  accesses by name (`TOO_MANY_IMAGES`, `READ_AND_STORED`); of the second, a
  pixel program's stores alone. A texel is read with `Load` only, never
  `Sample`: a sample reads four and blends them by the interpreter's weights, in
  its order of single-float operations (`precise`, denormals flushed as D3D
  does; the interpreter flushes them too, `image::ftz`). A wrapped coordinate is
  snapped to 256ths in integers; one whose fixed point reaches 2^31 stops the
  lane (`float::NAN`, `image::SNAP_LIMIT`).
- **The launch block.** After all else it holds two lists (`give_images`),
  the vertex or compute entry's and the pixel entry's, with the place of
  each at `LAUNCH_IMAGES`: for each image its T# words and level size, all
  zero for one the host does not give. A lane whose loaded T# is not those
  words stops (`image::NOT_GIVEN`): the host bound the texture for those
  words only. So an image that cannot be given stops only the lanes that
  reach it, and the draw or dispatch is still made.
- **The footprint.** For a lane whose coordinates are p2 of one attribute
  channel on J over p1 on I (`input::Tag`), the gradient along x is
  `P10 * dI/dx + P20 * dJ/dx`, and along y the same with dy. The pixel entry
  takes the derivatives with `ddx_fine` and `ddy_fine` of the barycentrics
  before anything else, in uniform flow, and stores them
  (`Slot::Derivative`). The interpreter takes the same path when the quad's
  other lanes are not held. In a wave of whole quads (§11.7) the footprint
  is the quad's own instead: along x its right pixel's coordinates less its
  left one's, along y the lower left one's less the upper left one's,
  whatever they were made from. The one-lane lowering's rule is static and stricter
  (`sample::coordinates`): the sample is in the entry block, I is not
  written before the p1 nor J before the p2, EXEC is not written between
  them and only narrowed between the p2 and the sample, which is an
  `s_and_b64` of EXEC itself, or in a wave of 32 lanes an `s_and_b32`. The
  half-float interpolations (§12.4 step 85) are no part of the chain: a
  coordinate one of them wrote has no footprint in a wave of one lane, in the
  interpreter or the lowering. A sample that needs
  a footprint and fails that rule, or has no barycentrics, stops every lane
  with `launch::LOD_FROM_QUAD`, and a pixel program with such a one is
  lowered for its quad instead. One through a T# of one level needs none
  when its S#'s anisotropy ratio is 1x, its filters are not the anisotropic
  ones, or `ANISO_OVERRIDE` takes the ratio off for one level.
- **The level and the taps** (§12.4 step 90; `image::Reads::chosen`). Both
  follow Direct3D's reference rules from the footprint in texels of the base
  level: the level is the base-2 logarithm of its shorter side, biased and
  held to the S#'s limits, and the taps, at most the S#'s ratio, lie along
  its longer side. Each tap blends the two levels nearest, or takes one, as
  the S#'s mip filter says. All of it is done in single-float additions and
  multiplications and in integers, as a host's own division and root may be
  off by a last bit and its logarithm by more: so the interpreter and every
  host give the same. A lane whose footprint holds a NaN or is too long to
  square stops with `launch::LOD_FROM_QUAD`. That the console does the same
  is assumed: each made draw or dispatch that is given an image an
  `image_sample` or one of the next two reads counts
  `Hatch::SampleFootprintAssumed`.
- **A bias or a level of the program's own** (§12.4 step 98).
  `image_sample_b` is an `image_sample` whose first address VGPR holds a bias,
  added to the level with the S#'s own. `image_sample_l` takes its level
  from the address VGPR after its coordinates and looks at no footprint, so it
  takes one tap and runs in any program (`image::Reads::at_level`); the S#'s
  bias, limits and mip filter hold for it as well. A level is held to 64 either
  way, past which nothing changes, and a bias to 16, Direct3D's range, past
  which it defines no result: that hold is assumed. Both are rounded to 256ths
  (`image::given_level`). A NaN stops the lane (`float::NAN`), but only where
  there is a level, or for a bias a tap, to choose.
- **The other shapes** (§12.4 step 102; `image::Shape`). The instruction
  names the shape, and the T# must be of it. A 1D image is filtered along x
  alone. A 3D one is filtered along z as along x and y: two slices, each
  blended across, then blended; its S# must clamp or wrap z and filter it as
  the others. An array's layer is its last coordinate, rounded to the
  nearest, a tie to the even one, and held inside the array; no layer is
  blended with another. Its footprint is of the first two. The size of each
  level is halved along z too in a 3D image, and an array's layers count from
  the T#'s first. The filter helpers are written once for each shape a
  program reads. A gather is run for a 2D image or an array. A footprint is of
  the one coordinate of a 1D image and of the three of a 3D one (step 110),
  where an S# with anisotropic taps stops the lanes: Direct3D reads such an
  image by the isotropic rule, which the console is not known to do.
- **A depth compare** (§12.4 step 107). `image_sample_c_lz` takes the taps of
  `image_sample_lz`, and of each texel 1.0 or 0.0 in place of its channels:
  whether the compare its S# names holds of the reference, its first address
  VGPR, and the texel's red channel (`image::compared`). It gives that one
  channel, blended as any other. The reference is first made what the T#'s
  format holds of it, so the access runs for a depth buffer's formats alone,
  `16_UNORM` and `32_FLOAT`, whose T# selects red as x, and for 2D images and
  arrays; another T# stops the lanes (`image::TEXTURE_FORM`). The host's
  `SampleCmp` is no more used than its `Sample`.
- **The other addresses** (§12.4 step 110). With `a16` the coordinates are of
  16 bits, two to a VGPR, the first in its low half: texel numbers of a load
  or a store, half floats of a sample, each the single float it is. The half
  float interpolations are no part of the traced chain (step 85), so their
  footprint is always the quad's. `image_load_mip` takes its level, counted
  from the T#'s base level, after its coordinates, and gives 0 for one past
  the last. So the host counts every level of its image as read, as of a
  sample, and no footprint as assumed (`ImageUse::levels` beside
  `ImageUse::sampled`). `image_get_resinfo` reads its T#'s words alone: the
  sides of the level asked for, 0 past the last one, and the number of
  levels; of a null view's T# (step 122) all three are 0. No image is bound
  for it.
- **Offsets and results of 16 bits** (§12.4 step 120). The first address of
  `image_gather4_lz_o` moves its texels up to 32 across and down, each then
  wrapped or held to the edge (`image::offsets`). With `d16` a read gives two
  results to a VGPR, the first in its low half, and keeps the high half an odd
  last one leaves. Each is the one of 32 bits made 16 as the T#'s format says
  (`image::Texture::narrowed`): of single floats towards zero, of another
  format to the nearest half float, a whole number held to 16 bits. That is
  the typed buffer loads' rule (step 103) but for two values of a 16-bit
  normalized channel, 65455 and 65519, which give one half float more here.
  How the console rounds is assumed, which the count of every image access as
  approximate (`Hatch::ShaderApproximate`) covers.
- **The other accesses** (§12.4 step 84). `image_sample_lz`,
  `image_gather4_lz`, `image_load` and `image_store` go through the same
  passes, lists and refusals, and look at no footprint. The sample blends
  as above; the gather gives the channel its dmask names of the same four
  texels, whatever the filter, lower left, lower right, upper right, upper
  left. The load reads the texel its integers name, 0 past an edge. The
  store writes each active lane's texel, lowest lane first, each channel
  what the T#'s format holds of it (its nearest step, by `image_stored`, or
  a small float, which the host rounds towards zero)
  and 0 where the dmask names none; past an edge it writes nothing.
- **Whole numbers and atomics** (§12.4 step 114). The HLSL type of an image
  says whether its texels are floats or numbers, and the T#'s format says it
  only as the program runs. So an image a load or a store names
  (`Texels::Either`) is declared twice: as above, and of numbers, `uint4`
  from t77 on (`INTEGER_IMAGE_REGISTER`, the first 51) or `uint` from u26 on
  (`WRITABLE_INTEGER_IMAGE_REGISTER`). Both are one view in the table, named
  by two ranges of the root signature, and the T#'s `FORMAT` picks which is
  used (`INTEGER_FORMATS`). One that samples alone name is of floats alone
  (`Texels::Floats`). An atomic is the `Interlocked` function of its name on
  the second, lane by lane, lowest first, and past an edge does nothing; one
  that returns stops there by name (`store::ATOMIC_RETURN`). A sample through
  a T# of numbers, and an atomic through one of any format but 32_UINT, stop
  by name where they run (`TEXTURE_FORM`), so they take nothing from the
  other accesses of the image.
- **A pixel's writes** (§12.4 step 124). A pixel program runs the same stores
  and atomics, each pixel its own. A pixel writes what it does before it is
  discarded too, and nothing once its wave has stopped. In which order a
  draw's pixels reach one texel neither Direct3D nor the console says, so an
  atomic that returns what was there stops by name (`store::PIXEL_RETURN`).
  The host runs the depth and stencil tests after a program that writes;
  which comes first on the console is a field of the program's record that is
  not read. So a made draw whose pixels store under a test that may reject
  them (`anaconda_pipeline::may_reject`) counts
  `Hatch::PixelStoreDepthAssumed`. A vertex or mesh program writes no image
  (`store::READ_ONLY`).
- **The host** (§12.4 steps 83, 87 and 108). For each image of an entry the
  resolver works out the address the wave loads the eight dwords at, step by
  step by the interpreter's own rules (`resolve::image_address`), reads them
  there and finds the texture at the T#'s base: the one
  last bound as a target, cleared, put in unordered access, stored to or copied
  onto there, by a refused copy too, if the T# is one of it, else that of the
  newest texture view the title made there (device methods 18, 19 and 70,
  `Resolve::texture_viewed`). That view comes first for a read where it is of
  the address itself (method 70) and newer. The T# must
  be the one those methods write for it (`shader_view::sampled`, and `stored`
  for a store, whose format the host must store to) and of the shape the
  program declares, and the title's barriers must have left each level and
  slice it names in the state the entry uses it in. A failure is
  logged once an image (`Said::ImageNotGiven`), and its view is a null one of
  that shape. An entry's views lie together in one shader-visible heap of
  65,536 (shared with dispatches' tables of learned commits since step 123;
  those of draws lie past them, step 134), used anew each execute, and are
  bound as one table: at root parameter 8 for a vertex entry
  (`VERTEX_IMAGE_ROOT`), 5 for a pixel entry (`IMAGE_ROOT`), and 3 for a
  compute entry and a mesh pass's waves (`COMPUTE_IMAGE_ROOT`). A compute or pixel entry that stores takes a second
  root signature, whose table has the 16 stored images too, null views where
  it has fewer. What runs after a draw that stored waits for its writes, as
  after a dispatch. The T# the host wrote for a view of no resource (§12.4
  step 122) is given as such a null view too. That is no failure and no
  placeholder: 0 is what the title asked to read there.
- **Textures the title streams** (§12.4 step 89). Where the newest view is
  of an address and no resource object (method 70), the levels the T# names,
  of an array those of its slices alone (step 139), are loaded from the
  title's memory there into a host texture of their own (`gpu::loaded`), once
  for each view the title makes. A draw or dispatch
  that reads one counts `Hatch::TextureLoadAssumed`. It is no placeholder,
  though a made draw still counts one for its targets, and a read counts one
  where the host also drew, stored or copied at the address, or refused a copy
  onto it, as the bytes lack that (step 139).
- **Textures nothing wrote.** Only a store, or a copy onto it (§12.4 step
  128), makes the texture of a resource that was never a target; a read of one
  gets a null view, whose every channel is 0, also one the T# fixes at 1. A
  draw or dispatch that reads a mip level, or a slice of one, that no made draw
  drew to and no made draw or dispatch stored to, and that was copied from no
  such one, or none since the title put the texture or a part of it in
  unordered access or a copy onto it was refused, counts
  `Hatch::PlaceholderTexture`; an `image_sample`, `_b` or `_l` and an
  `image_load_mip` may read any level its T# names, every other access the
  first, and an atomic reads the texel it writes. One with an image not
  given counts as writing none, as its lanes may stop first.
  What a program reads there is not promised: Direct3D says a new texture is
  "almost always" zeroed, and WARP has given one the texels of a smaller
  texture released before it. The count is what says so; the host clears
  nothing.
- **Limits.** A T# of several mip levels is bound with all of them: a load,
  a level-zero sample and a gather read the base level (with an S# that does
  not move the level), and an `image_sample`, `_b` or `_l` and an
  `image_load_mip` those its footprint or its program asks for.
  One a program stores to is not given (`SampleMismatch::Levels`). An
  `image_sample` or `_b` of a program that is no pixel program still stops
  where it needs a footprint. The formats are those of §12.4 steps 83, 89, 114
  and 139. A program that reads, through a second T#, a texture while it is
  open for unordered access is not given it. A resource whose flags allow both
  a depth target and unordered access is a depth texture on the host, so a
  store to it is not given. A view counts from the title's call, not from its
  place in the lists. What is stored to a texture or drawn to it stays in the
  host's texture: a buffer the title lays over the same memory reads what was
  there before, and so does a view the title then makes of the address itself
  (method 70), whose reads count as a placeholder's. A texture the title
  streams into a resource of its own and views through that (methods 18 and 19)
  is not loaded: it reads as 0, counted as a placeholder.

### 11.9 Open questions that need a run on the PC

1. **SPI input enables.** Read `SPI_PS_INPUT_ENA` and `SPI_PS_INPUT_ADDR` from the motivating pixel's stage record. Is only PERSP_CENTER enabled, so that I is in v0 and J in v1? Are any of linear, centroid, sample, pos or face enabled, which would move I/J?
2. **Topology and vertex count** of the full-screen (3840×2160) draw: a rectangle list, one large triangle, or a strip? This decides whether step 6's rectangle path or a strip resolution comes first.
3. **What follows the interp.** After `s_wqm`, does the program compare (VOPC or `v_cmpx`), use a carry-out, sample with implicit LOD, or use DPP before it restores EXEC? Any of these has the program run as its whole quad (§11.7), at four times the lanes. A survey line (§10) over the title's pixel programs, counting these under WQM, answers it for all of them at once.
4. **M0 and the primitive mask.** Which launch SGPR feeds `s_mov_b32 m0, sN`? Does it match the value the host puts in `PRIM_MASK`? What is its LDS offset and format, and is it ever read as a number?
5. **LDS parameter layout.** Is the console's P10/P20 setup an fp32 subtraction, or something else (higher precision, or done by SPI)? A captured LDS dump or a known-input draw compared against `setup` would answer this.
6. **Interpolator rounding.** Do p1/p2 round once (fused), twice, or keep extra precision? This needs a captured frame of a known-input draw, compared against the fused and the two-rounding results.
7. **Vertex order.** For triangle lists and rectangles, is the console's vertex 0..2 for P0/P10/P20 the host's v[0..2]? Is its provoking vertex the first?
8. **The rectangle's fourth corner.** Does the console interpolate it on the plane of the three given corners, as `bary_fourth = prev + next − pivot` assumes?
9. **Parameter budget.** How many parameters does the motivating pixel read, and how many with p1/p2? Do the dwords it reads fit 30 registers (§11.5)?
10. **Integer channels.** Does any channel read by p1/p2 hold integer bits whose differences would refuse as NaN or denormal and drop primitives?
11. **Half floats (step 85).** What float mode does a launch give? Nearest even is taken for half floats: the stage records hold a dword at +0x44 (0xc0) that, read as the mode, says so, but it is not established to be the mode and is not read. Against it, 588 programs of run 82 write nearest even and only 24 toward zero, so most write what would already hold. Does p1ll's single float round by that field? Are P10/P20 of half floats fp16 differences rounded to nearest even? A captured frame of a known-input draw answers the last two, as question 6.
12. **Cost.** What do the extra GS stage and the per-pixel stores cost at 3840×2160? Measure with `anaconda-measure`. (What the GS takes to compile: §12.4 step 100.)

## 12. Mesh shaders: the primitive shader record

Status: design, with steps 1 to 4 and 6 built. [design.md](design.md) §3 and §5 step 5.

### 12.1 What the code is

A pipeline stream may hold the console's primitive shader record
(`anaconda_pipeline::Stage::Primitive`) where a vertex shader would be.
Its code, read off the title's own shaders and matching the shape the
open-source drivers for this GPU family emit for mesh shaders (a reference
for behaviour only), is a mesh shader:

- a thread group is 128 threads, two whole wave64 waves. A thread's number
  is its lane (`v_mbcnt_lo/hi`) plus 64 times the wave's place in the group,
  read from bits 24 to 27 of `s3`; the group's number comes from a launch
  VGPR, read with `v_readfirstlane`;
- thread `t` shades vertex `t` and makes primitive `t` of the group's
  meshlet, whose vertex and primitive counts (up to 128 each) the group
  reads from memory through its user SGPRs;
- the first thread sends `s_sendmsg(MSG_GS_ALLOC_REQ)` with
  `m0 = primitives << 12 | vertices`, the group meets at `s_barrier`, and
  each thread exports `prim` (three vertex numbers in bits 0, 10 and 20; bit
  31 a null primitive), `pos0`, sometimes `pos1`, and its parameters;
- the values a lane reads with `v_readfirstlane`, `v_readlane` and DPP come
  from loads and wave-wide reductions, not only from launch registers.

Such a pipeline is drawn by `DispatchMesh` (list slot 129) or by
`ExecuteIndirect` of a mesh dispatch argument (slot 61, argument type 10).

### 12.2 Why the form of one lane cannot run it

A lane alone stops at `v_mbcnt` (§1 rule 2), and nothing it could be given
would tell it what `v_readfirstlane` of a loaded value or a reduction over
its wave gives. The wave form (`lower`), which runs a whole wave exactly and
is checked against the interpreter lane by lane, already lowers every
cross-lane instruction these shaders use but the message and the barrier.
So a mesh group is run as its two waves in the wave form, on the host as
compute, and drawn from what the waves exported.

### 12.3 Data flow (planned)

1. Each group's two waves run in a compute entry made from the wave-form
   lowering: thread `x` is wave `x`, its state built from the draw's launch
   block and its wave number (`s3`, EXEC, the group VGPR), then the same
   body; its state, exports included, stays in a buffer.
2. A fixed vertex entry draws `DrawInstanced(128 * 3, groups)`: host vertex
   (group, primitive `p`, corner `c`) reads primitive `p`'s export and gives
   vertex `index[c]`'s `pos0` and parameters, with the outputs a lowered
   vertex entry has, so the geometry and pixel entries link as they do now.
   A wave that stopped, a null primitive and a vertex number past the count
   give the NaN position, counted as stops are (§5).
3. The interpreter keeps the definition: `s_barrier` runs as nothing while a
   wave can share nothing with its group (no LDS access and no store is
   run), `s_sendmsg(MSG_GS_ALLOC_REQ)` records `m0`, `exp prim` is an
   export kind of its own, and a group's meaning (its triangles and
   vertices) is a headless function the vertex entry is checked against.
   The launch facts above are read off code, not seen on the console, and
   are a counted hatch until they are.

### 12.4 Build steps

What a step says is to be read from the next run,
`tools/run-reading/read_run.py` reads from the run's log, the host's captured
stderr. A step that asks for more adds its rows to that script's table, and a
sample of each line they read to its test, which fails for a step with no row,
for a row with no sample, and for a log line worded anew.

1. **Record mesh work (built).** A stream with the primitive record is a
   mesh pipeline: it gets no draw entries (its code is not lowered as a
   vertex shader), and its slot 25 bind is recorded as
   `Command::MeshPipeline` (since step 25 with why it has no description,
   `MeshGap`), which unbinds the graphics pipeline. Slot 129
   records `Command::DispatchMesh`, with slot 14's group count rules, and
   slot 61 with one mesh dispatch argument records
   `Command::DispatchMeshIndirect`. Replay counts both with the draws,
   refused as `Unresolved::MeshDispatch`, and refuses a draw call while a
   mesh pipeline is bound as `Unresolved::MeshPipeline`. The logged forms
   no longer mark their list, so the work after them in the list is made;
   a count out of range, another slot 61 form (but for one draw, since
   step 81), or a call while not recording still marks it. The
   `[shader]` line of each primitive shader names, in a run that surveys its
   shaders (step 72), what stops its wave-form lowering. That line names
   only the first stop on each path (the walk ends there) and also names sites that stop only for some
   values, so it is a frontier, not the list of what is owed; the survey
   (§10) gives the whole list.
2. Built. The interpreter runs `s_barrier` as nothing (exact while every
   LDS access and memory write stays refused, which a test sweeping the
   decoder's opcodes pins), `s_sendmsg(MSG_GS_ALLOC_REQ)` as the wave's
   allocation request (`Wave64::alloc`) and `exp prim` as an export kind
   of its own. `anaconda_wave::mesh` gives a group's launch and meaning.
   The wave-form lowering keeps the request in two head dwords before the
   slots (`ALLOC_SENT`, `ALLOC`: one cannot tell no request from a request
   with `m0` 0); a vertex or pixel entry refuses a wave that made one. The
   launch facts `mesh::launch` assumes are counted by the host pass
   (step 4), its first caller outside tests. Proof: compiled and unit
   tested; the corpus program is compared lane by lane on WARP in CI. Not
   run in the game.
3. Built. `Lowered::mesh_waves` is the compute entry of a wave-form
   lowering, with the wave form's bindings: thread `x` runs wave `x % 2`
   of group `LAUNCH_FIRST_GROUP + x / 2` (a new launch tail dword, set by
   `Layout::mesh_launch`, `wide_launch` since step 93), its state from the
   launch block's head, then EXEC, `s3` and `v5` as `mesh::launch` sets
   them, by its constants.
   `mesh::assembly` is the fixed vertex entry, drawn
   `DrawInstanced(GROUP_VERTICES, groups)`: it reads the waves at t4
   (`WAVES_REGISTER`), follows `mesh::assemble` rule for rule and in its
   order, and hands on the `Vertex` a vertex entry does. A stopped wave
   counts in the vertex `stops` slots as a stopped lane does; each group
   refusal, and a wave the pass did not run, has a named slot after the
   program's reasons (`mesh_stop_names`). `container::mesh_entry` makes a
   primitive shader's `DrawEntry` (`PRIMITIVE_STAGE`, 8): `hlsl` the
   assembly entry, `mesh` the compute entry and its wave size; the pixel
   entry is made from what it hands on, as for a vertex entry. Each
   group's refusal check walks its primitives in every host vertex: exact,
   and its cost is the host pass's to measure (step 4). Proof: compiled
   and unit tested (text tests of both entries, seen failing with a
   rule or the thread number's fill removed; the corpus's mesh-shaped program checked against
   the interpreter and `mesh::assemble`); the WARP tests, a two-group pass
   compared wave by wave with `mesh::launch` and the interpreter and its
   draw compared with `mesh::assemble`'s triangles, type-checked for a
   Windows target and run in Windows CI only. Not run in the game.
4. Built, for direct dispatches. The api lowers a stream with the
   primitive record through `mesh_entry` (its own cache, keyed apart from
   vertex entries) and describes its pipeline with `mesh` set
   (`MeshPipeline`: the compute entry and its wave size); its bind is
   recorded as a described pipeline with `mesh: true`, while a mesh
   pipeline with no draw entries is still `Command::MeshPipeline`.
   Replay decodes `DispatchMesh` into a `MeshDraw` (the draw's bindings,
   shared through `Bindings`, and the group count) and calls `Host::mesh`,
   refusing in order: no described mesh pipeline bound
   (`MeshNotBound`), undescribed (since step 25 by why: `MeshNoPixel` for
   no pixel shader, and since step 27 no depth format either,
   `MeshUndescribed` for refused entries), `y` or `z` not 1
   (`MeshGroups`), then the draw's own state and binding reasons. An
   indirect dispatch is made as step 6 says; `MeshDispatch` is left for a
   described pipeline the host makes no mesh draw for. On the host,
   the compute entry is compiled (`cs_5_0`) through the draw pipelines'
   cache and aside workers and made over the wave form's root signature
   (`compute_root_signature`: waves u0, memory t0, launch t1, memory1
   t3, images from t7; their own since step 86), which the WARP tests now
   use too; the draw root
   signature gains `waves` at t4 (`WAVES_ROOT`), bound to `memory` for
   other draws. A dispatch runs in passes of at most
   `MESH_GROUPS_PER_PASS` (64, proposed, not measured) groups, each with
   its own launch block (`mesh_pass_launch`, `wide_draw_launch` since
   step 93, which carries the draw's
   SGPRs, regions and images; until step 87 a mesh program of images had no
   compute entry); each pass dispatches exactly two
   waves a group into one default-heap `waves` buffer a resolver keeps,
   grown to the largest pass (so it is not cleared: the assembly entry
   reads no wave the pass did not write), turns it into a non-pixel
   shader resource, draws `DrawInstanced(GROUP_VERTICES, groups)` and
   turns it back. Stop counts are named by `mesh_stop_names`. Each made
   mesh draw counts `Hatch::MeshLaunchAssumed`, the launch facts
   `mesh::launch` assumes, until a console capture shows them; the pixel
   entry's primitive-mask SGPR is also written into the waves' launch
   head, under `Hatch::ShaderApproximate`. A mesh pipeline whose entries
   are not made now counts `Hatch::PipelineMissing` as other pipelines
   do, so that count rises against a baseline taken before this step; a
   draw dump skips a described mesh pipeline, which draws no plain draw.
   Proof: compiled and unit
   tested (the decode, its refusal order, the pass split, the launch
   block, the api's description), and clippy-clean for a Windows target;
   the WARP test of a dispatch of seven groups through the resolver
   (pixels against `mesh::assemble`, the counts and the hatch) is
   type-checked for a Windows target and passes in Windows CI. It runs
   one pass; a dispatch of more than one pass is unit tested only. Not
   run in the game, and memory traffic not measured with
   `anaconda-measure` (no game here). Not built: §7's table test of the
   assembly entry from CPU-built wave states (each refusal, a stopped
   wave, the step limit, a wave not run, a high-lane triangle); the
   existing WARP test covers the count refusal only.
5. Instructions the title's mesh shaders use that the interpreter does not
   run yet, in batches ranked by the stop census; then images in compute and
   `pos1`. The typed load batch (P4: `buffer_load_format_*`,
   `tbuffer_load_format_*`) is built (§5, after the scalar batch).
   Proof: compiled and unit tested, each of its 39 formats, the channel
   selects, the range checks and each refusal against values worked out
   apart from the interpreter, and its guard steps seen failing when
   removed; the lowering's unsigned and signed quotient and half-float
   widening were checked against exact rationals for every input in a
   scratch script, not in the repository; clippy-clean for a Windows
   target. The corpus's typed programs (seven of them build their own
   descriptor and run whole on some world) are compared lane by lane on
   WARP in Windows CI only, not run here. Not run in the game.
6. Built, then rewritten by step 12 (the counts are now read in command
   order, and a GPU-written buffer is read when fresh). An indirect mesh
   dispatch (slot 61 with one mesh argument) is
   made as a direct one is, from group counts the queue reads on the CPU
   when its list is executed: the three dwords x, y, z at the argument's
   offset in the argument buffer's memory, read after the execute's CPU
   buffer copies and kept with the recording for replay, which hands
   `decode_mesh` the counts and so shares the direct path whole. The host
   needs the count on the CPU (passes, launch blocks, instances), so there
   is no host `ExecuteIndirect`. Nothing served shows that the CPU wrote a
   count: write watching is not wired, and a buffer needs no barrier to be
   written by another list. One direction is shown: a buffer barrier record
   that gives a buffer unordered access, or a list copy from such a buffer,
   marks it GPU-written for the run, and a dispatch whose argument buffer
   is marked is refused (`MeshIndirectGpuWritten`), since no compute
   dispatch is replayed to write it. The mark is set when the barrier or
   copy is recorded and checked when the dispatch's list is executed. Every
   other count is used, and each draw made from one counts
   `Hatch::MeshIndirectAssumed` (the read's time, the argument's layout,
   and that the GPU does not write it), until GPU-written memory is tracked
   and compute is replayed (design.md §5 step 6). Refused by name, in
   order: no count read (`MeshIndirect`: the bytes are outside the buffer
   or unreadable), GPU-written, a count of 0 in x, y or z
   (`MeshIndirectEmpty`: nothing is drawn either way, and it is also what
   an unwritten count reads as, so it is counted with the dropped draws), a
   count over `DISPATCH_GROUPS_MAX` (`MeshIndirectRange`), then a direct
   dispatch's reasons, `y` or `z` not 1 (`MeshGroups`) among them. The
   first 16 reads log their address, dwords and mark. `anaconda-d3d12`
   asserts the unordered access bit and the buffer record's access offsets
   against the SDK at build time; that the console uses the PC's bit is not
   shown by a run. Not handled: a count written by a slot 71 value write or
   slot 72 signal of the same submit (the queue makes those after the
   replay), a count written by a copy of a form slot 15 does not serve, a
   command signature stride other than 12. The mark misses a buffer when
   its barrier comes in a call the api refuses, when a copy from it is
   recorded before its first unordered-access barrier, and when a second
   resource object covers the same memory (the mark is per object): such a
   count is used under the hatch. Proof: compiled and unit tested
   (the count rule, the barrier mark and the copy that carries it, the
   queue's read after the copies and again at each execute, replay's lookup
   by command index and its shared decode), each guard test seen failing
   with its step removed; the WARP resolver test draws an indirect
   dispatch's groups as the direct one's, type-checked for a Windows target
   and left to Windows CI. Not run in the game; the read's cost (run 219:
   about 17,000 a second) not measured.
7. Built, as evidence only: the compute passes that write the indirect
   counts are not in any run's evidence yet, so a run first shows them.
   Each distinct compute program gets a number when a pipeline is made of
   it (`[shader] compute program N: ... bytes at ...`, a line of its own
   beside the compute shader line), and its slot 25 bind records
   `Command::ComputePipeline(N)` in place of `NoPipeline` (still
   `NoPipeline` when its code was not read). It unbinds the graphics
   pipeline as before, and any graphics bind unbinds it. `Bound` also
   folds the compute root constants (slot 39) and the bound program.
   Replay shows each dispatch it refuses as `Compute` to the host
   (`Host::refused_dispatch`), which logs each program's first eight of
   each reason (`DISPATCHES_LOGGED_EACH`, of any until step 129): program,
   root signature, direct groups or
   indirect buffer and offset, tables and constants. The replayer's
   running totals gain a dispatches line, with `Marked` split by the list
   slot of the mark (`MARKED_DISPATCHES`), as draws have. The queue logs
   the first 32 indirect compute dispatch arguments as it does the mesh
   ones. A GPU-written buffer keeps which way it was marked (a buffer
   barrier with unordered access, a copy from a marked buffer, or both);
   the first mark each way is logged (64 a run), and so is the way on
   each logged indirect argument. List slots 41, 43 and 45, read by their
   place as the compute root CBV, SRV and UAV setters (PC slots 37, 39
   and 41) and not proven by a call site, log their first 16 calls; they
   are not served, so a call marks its list and the dispatches after it
   count by its slot. Every dispatch is still refused, with the same
   counts. Proof: compiled and unit tested (the bind, the fold, the
   dispatch shown to the host and its line, the per-program cap, the
   marked-slot count seen failing with its step removed, the program
   numbering, both marks), and clippy-clean for a Windows target; the
   replayer's log lines build only for Windows and were not run. Not run
   in the game.

   Run 222 (PR 285's logging) shows 2,682 compute programs and 11.75M
   indirect mesh dispatches refused `MeshIndirectGpuWritten`, every logged
   argument at 0xd659c4000 + 0x20 * k reading `[0, 0, 0]`, marked by a
   buffer barrier; the log could not tie a mesh dispatch to the passes
   before it. A follow-up (C0b), still evidence only:
   - Slot 146 records one `Command::BufferBarrier` per buffer group, in
     order with the texture groups (a mixed call kept only its texture
     groups before), each record kept as a `BufferEntry`: the buffer's
     title address and its access before and after. Replay still applies
     it as nothing. `Command::DispatchMeshIndirect` keeps its arguments
     buffer's address.
   - An indirect mesh dispatch refused as `MeshIndirect` or
     `MeshIndirectGpuWritten` is shown to the host
     (`Host::refused_mesh_indirect`, a no-op by default) with what its
     list holds since its start or last mesh dispatch: each compute
     dispatch (program, groups, tables) and each buffer barrier
     (`MeshIndirectRefused::before`). The replayer logs the first of each
     description, 256 a run (`FirstMeshIndirects`; until step 129, 32 a run
     and 4 an arguments buffer), each with the last
     32 entries: `[graphics] replay: indirect mesh argument at A refused
     as ...; since ..., N dispatches and M buffer barriers: [...]`.
   - For the dispatches the replayer logs, the queue reads the first four
     32-byte descriptors of each compute root table at the execute, after
     the indirect mesh counts (`list::table`), and the dispatch line ends
     with `tables read at the execute {...}`: each descriptor's V# base
     and bound as a scalar load reads it, or `not a buffer`, marked
     `writes candidate (GPU-written, mesh arguments)` when its bytes
     overlap a buffer marked GPU-written or an indirect mesh arguments
     buffer read this run. The read is unordered with the title's GPU
     work.
   - `ANACONDA_DUMP_COMPUTE` (a debug switch) lists compute program
     numbers; each one's code is written once, when first seen, to the
     run's log folder as `compute-program-N.bin`, for `llvm-objdump` or
     `llvm-mc` on the PC. The title's bytes: that folder only, never git.

   Every dispatch and mesh dispatch is refused as before, with the same
   counts. Proof: compiled and unit tested (what is reported and from
   where, the caps, the descriptor decode and overlap edges, the table
   read through the queue, the list parse; the stretch's start and the
   mesh-arguments mark seen failing with their steps removed), and
   clippy-clean for a Windows target. Not run in the game.
8. Built, record and decode only (compute replay plan C3): no dispatch is
   made yet. The api lowers each compute program once
   (`container::compute_entry`: `lower_compute`, then
   `Lowered::compute_waves`) and its bind records
   `Command::ComputePipeline` with the program's form: entry made (one
   wave a group), undescribed, or group shared; one line a program says
   which and why. Threads a group are read from the container's `PSV0`
   part where its public layout keeps them, and the launch SGPR rows as a
   graphics stage's: both the plan's reading, not yet shown by a compute
   program's code, so a group other than 64 threads in x is undescribed
   (more than 64, or a wave that reaches `s_barrier` or LDS, is group
   shared), as is a record whose rows are refused. Replay decodes a
   dispatch into a `ComputeDispatch` (program, compute root tables and
   constants, groups) for `Host::dispatch`, refusing in order: no
   program bound (`ComputeNotBound`), undescribed (`ComputeUndescribed`),
   group shared (`ComputeGroupShared`), indirect (`ComputeIndirect`), a
   constants span not whole (`Payload`); the host fills the launch SGPRs
   by `resolve::dispatch_sgprs`, refusing `RootTable`, `RootConstants` or
   `LaunchSgprs` (a root view, never bound for a dispatch), in SGPR
   order. Every host refuses it as `Compute` until the host pass (C4), so
   `Compute` splits into those names and no other count changes. A group
   in y or z is handed on as the title gave it: the launch sets one group
   number, so C4 must refuse or launch it (refused in step 9, launched
   since step 82). Proof: compiled and unit tested
   (the entry and each refusal from containers built in the tests, the
   threads' read and its edges, the decode, the refusal order through a
   fake host, `Unresolved::ALL`; the group-shared stop and the indirect
   check seen failing with their steps removed), and clippy-clean for a
   Windows target. Not run in the game.
9. Built, the host compute pass (compute replay plan C4): the first real
   resolver makes a decoded dispatch. Title memory's placed buffers
   allow unordered access beside cross-adapter use, so a dispatch writes
   the title's bytes in place. A group in y or z is refused
   (`ComputeGroups`, after `ComputeIndirect`; made since step 82). The
   api keeps each made compute entry and hands it to the host once
   (`Descriptions::compute`; since step 76, what lowers it); a compute
   pipeline whose entry is not made counts `Hatch::PipelineMissing` where
   the run's GPU makes pipelines at creation.
   The host compiles the entry through the draw pipelines' cache and
   aside workers over the compute root signature
   (`DrawPipelines::compute`: `PipelineCompiling`, `PipelineNotMade`),
   fills the launch SGPRs by `resolve::dispatch_sgprs`, gives the waves
   one memory region, the title region of the first root table the launch
   map names (`dispatch_table_address`; `Memory` when there is none, it
   is not open, it is over 4 GiB, or a driver refused unordered access on
   it, so `TitleMemory::open` placed it for reading only, logged once),
   and runs the dispatch in passes of at
   most `COMPUTE_GROUPS_PER_PASS` (128, as many as a mesh pass has waves;
   proposed, not measured), each with its own launch block
   (`compute_pass_launches` since step 82: the SGPRs, the region, the
   pass's first group and the group's SGPR; `Arguments` when the ring is
   full), in the
   resolver's one `waves` buffer, grown to the largest pass. Around the
   passes the region goes from the common state to unordered access and
   back after a UAV barrier, so later reads see the writes; `waves` takes
   a UAV barrier after each pass. Stop counts are read after the fence as
   a draw's (`Hatch::ShaderStopped`, lines named `compute program N`), and
   each made dispatch counts `Hatch::ComputeLaunchAssumed`. A dispatch
   on a region a draw read earlier in the same host list closes and
   submits that list first (`Recorder::split_before_writing`): the draw's
   read promoted the buffer to read states the recorder does not know,
   and the buffer decays to the common state once that list has run, so
   the transition names its state. Not handled: a second region (a wave
   that reaches one stops `NOT_GIVEN`, counted), images in compute. Proof: compiled and unit tested (the
   pass split and its edges, the table address, the y and z refusal in
   its order, seen failing with its check removed, the hatch counts, the
   entry handed over once, the compute stop lines, the pass block), and
   clippy-clean for a Windows target. Two WARP tests, type-checked for a
   Windows target and run in Windows CI only: a compute shader writes
   title memory placed as `TitleMemory::open` places it through a root
   UAV, bytes checked; and a recorded dispatch of two passes through the
   resolver adds its count into an opened region, bytes and counts
   checked, its counting program first run in the interpreter in a
   scratch test. WARP does not show the PC's driver takes unordered
   access on an opened heap. Not run in the game; memory traffic not
   measured with `anaconda-measure` (no game here).
10. Built, evidence only (compute replay plan E): what step D needs, with
   `ANACONDA_SHADER_SURVEY` off and under the caps above. The queue reads
   eight descriptors of each logged dispatch's tables, not four, and each
   shows its eight raw dwords beside the V# decode (`raw [...]`). Each
   compute program's first lines add `compute program N: threads a group
   ..., user SGPRs ..., user SGPR table ..., launch ...`, made or not. For
   a logged dispatch the queue logs its compute root signature's
   parameters once a root signature (`compute root signature R of a
   logged dispatch: ...`), and an indirect one's values read at the
   execute with its program and mark (`indirect dispatch argument of
   program N at A: [x, y, z], gpu written ..., marked by ...`). The
   refused indirect mesh dispatch line names the mesh pipeline's
   description, graphics root signature, tables and constants, and the
   tables read at the execute. Each logged unserved view creation
   (device methods 17 to 21, 24 and 70; 17 and 70 newly logged, 256
   calls each, and since step 108 method 61, a sampler's) adds `view
   creation by method M not served: ...`: its
   resource objects' title addresses and bytes and its descriptor
   handles' heap and index. The compute root view setters (list slots
   41, 43, 45) were already logged and counted by C0. No refusal or count
   changes. Proof: compiled and unit tested (the read and its line, the
   launch line from containers built in the tests, the dispatch and mesh
   picks under the replayer's caps, the mesh line, the heap index and
   view line, the root signature line), and clippy-clean for a Windows
   target. Not run in the game.
11. Built, interpreter and lowering only (compute replay plan S): the
   store forms the logged compute programs use, for waves given
   writable memory (`anaconda_wave::store`, `lower_compute`). Every
   write takes the plain
   form, with neither `offen` nor `idxen` (each lane at the instruction's
   offset, through the loads' raw descriptor shapes), and an SGPR offset
   that every lane adds; a place that offset would move across the range
   check is refused `SOFFSET_RANGE`, as whether the check counts it is
   not established. A `glc` atomic returns in the plain form as with
   `offen`. The typed stores `buffer_store_format_x` to `xyzw` (plain,
   `offen`, `idxen`) and `tbuffer_store_format_x` to `xyzw` write one
   element a lane in the descriptor's format, or the instruction's, by
   the typed loads' table: the format's channels from the first data
   VGPRs, more VGPRs than channels ignored and fewer refused
   (`STORE_CHANNELS`), each channel the bits a typed load reads back as
   its dword, any other value refused (`STORE_VALUE`). Elements are
   placed and range-checked whole as a typed load's; out of range they
   are not written. Refused by name besides: a format not read, channel
   selects other than the format's in order (`STORE_SELECT`), and the
   typed loads' element refusals. The loads still refuse the plain form
   and an SGPR offset. The lowering merges a channel's bytes into its
   dword with two atomics, so groups writing other bytes keep them.
   Proof: compiled and unit tested (each form, format number and channel
   size, partial widths, the drop and each refusal; the offset agreement,
   the channel, select and value checks and the loads' refusal seen
   failing with their steps removed), the corpus's writing programs gain
   the forms and a pass whose groups append to one list, and
   clippy-clean for a Windows target. The WARP comparisons run on
   Windows CI only; not run there or in the game from this change.
12. Built, indirect counts read in command order (compute replay plan
   C6 and C7; step 6's early read is gone). At the execute the queue only
   finds where each indirect mesh or compute dispatch's three counts lie
   and what marked their buffer (`list::indirect::Argument`: the CPU's, a
   barrier's, a copy's); replay reads them when it reaches the dispatch
   (`Host::read_argument`). Replay follows the buffer barrier entries,
   now kept in the arena (with no room for them the group is kept with
   none, and replay loses every buffer but no texture), across lists
   and executes (`list::indirect::Written` in `Stale`): a record
   that gives unordered access opens its buffer, any other closes it, a
   dispatch refused while it is open leaves it stale until opened again,
   and a buffer first seen open is stale. A list's mark counts as such a
   refused dispatch, and so does each buffer barrier after it, since the
   call it stands for and any later unrecorded call may have dispatched
   (an unserved call let pass by `ANACONDA_LIST_UNMARKED` is recorded
   nowhere and is not counted: a `shortcut:` gap until that switch goes).
   An unmarked argument is read at once. A barrier-marked one whose buffer is fresh is read once the
   host's work so far has run: the replayer submits its open list and
   blocks on the fence's event (`Recorder::flush`, no spin), only when a
   dispatch was made since its last wait, so one wait serves every read
   until the next made dispatch. Each wait counts
   `Executed::indirect_flushes` and `Hatch::IndirectFlush`, so a run shows
   the waits a frame. A count of 0 runs nothing (`indirect_empty`; no
   longer a dropped draw, and `MeshIndirectEmpty` is gone); one read from
   a buffer nothing marked counts its kind's assumed hatch, since that
   the CPU wrote it is assumed (a fresh 0 is the replayed GPU's and is
   not counted), and the replayer logs the first 0 of each kind. Refused by
   name, a mesh dispatch: `MeshIndirect` (not found or not read),
   `MeshIndirectGpuWritten` (a copy marked it, the queue making copies on
   the CPU before replay, or no barrier replay followed opened it),
   `MeshIndirectStale` (its writer was refused), `MeshIndirectRange`; an
   indirect compute dispatch, after its program's form:
   `ComputeIndirect`, `ComputeIndirectGpuWritten` (unordered, as mesh),
   `ComputeIndirectStale` (its writer was refused),
   `ComputeIndirectRange`, then a direct dispatch's reasons. A made
   indirect mesh draw counts `Hatch::MeshIndirectAssumed` as before, a
   made indirect dispatch `Hatch::ComputeIndirectAssumed` (the argument's
   layout, and that an unmarked buffer is the CPU's). The replayer logs
   each reason an argument is refused for once a run, with its address.
   A wave's stop in a writer (plan §3.3) is read with the wait: each
   dispatch made since the last wait keeps the buffers open when it ran
   (`Written::stops_read`), and the host reads its `stops` piece after
   the flush (`ArgumentRead::stopped`, `Resolve::stopped`) or at the
   execute's end; one that stopped leaves those buffers stale, unless
   reopened since, and the count just read is refused as stale. Not
   handled: a buffer written with no barrier; aliasing
   resources (freshness is by the buffer's title address); plan §13.6's
   partial-writer draw (a writer refused leaves the count stale and the
   draw refused). Proof: compiled and unit tested (the freshness rule,
   the reads through a fake host, the wait only after a made dispatch,
   staleness across executes, the refusal names and their order, the
   queue's find and marks, the hatches; the barrier following, the stale
   mark and the wait each seen failing when removed), and clippy-clean
   for a Windows target. Two WARP resolver tests (a dispatch writes a
   count an indirect dispatch then runs; an indirect mesh draw after a
   made dispatch) are type-checked only and run in Windows CI. Not run in
   the game; the waits a frame and their cost are not measured.
13. Built, launch rows and descriptors (compute replay plan D): a
   compute program's user-SGPR rows start at s4, not s8
   (`launch::compute_stage`; draws keep `stage` and s8), as the title's
   compute programs' code reads them; the group's number is in the SGPR
   after the user SGPRs and the thread's in v0 (since step 82 also those
   in y and z, after them). Device method 19, the
   PC's `CreateUnorderedAccessView(resource, counter, description,
   handle)`, is served for a buffer the host made over title memory with
   no counter and a structured, raw or typed buffer description: the
   view's record goes into the descriptor with a writable tag, as slot
   70's does (`BufferView::unordered`), counting `GraphicsNotServed`; an
   unserved call's view line adds the description's ten dwords. The
   execute reads the tables of every dispatch of a made program, direct
   or indirect (an indirect one may be made once replay reads its counts,
   C7); the resolver takes the records in the slots the program's rows name
   (`dispatch_buffers`) and binds the region holding those buffers that
   the table's region does not as region 1, with the same transitions
   and UAV barrier. A named slot holding no record refuses the dispatch
   as `ComputeDescriptor` (logged once a program with its dwords); named
   buffers in two further regions refuse it as `Memory`. After the
   execute of a program's first made dispatch each named buffer's first
   eight dwords are logged (`after its first made dispatch, ... reads
   [...]`); indirect mesh arguments that are not [0, 0, 0] are logged up
   to 32 past the first ones. The compute launch line is short (rows by
   kind, at most eight runs, the group's SGPR); the raw rows are logged
   only for a program `ANACONDA_DUMP_COMPUTE` names, and both lines only
   for the first 64 programs, a made one or a dumped one, with a tally
   at 64 and each doubling. Not built: row kind 5 as the view heap's
   base (D5), slot 18's buffer form (since built, step 118), slot 70's
   other forms, slot 17.
   Proof: compiled and unit tested (launch rows, table slots, the three
   view forms and their refusals, slot 19's handler and line, the slot
   pick and its refusal, the launch line's length, the tally, the
   argument cap), the smallest program's shape checked against the
   decoder and the interpreter, and clippy-clean for a Windows target
   with three WARP tests (a second region, one region, a link and three
   regions refused), which run on Windows CI only. Not run there or in
   the game from this change.
14. Built, interpreter and lowering only (compute replay plan I): the
   instruction batch the logged cull program 654 needs beyond the store
   forms. `v_bcnt_u32_b32` counts source 0's set bits and adds source 1.
   `v_cndmask_b32_e64` takes neg and abs on its sources as bit edits.
   SDWA on the lane-wise integer opcodes (`anaconda_wave::sdwa`) reads
   each source's byte, word or dword field, zero- or sign-extended, and
   places the result in the destination field padded, sign-extended or
   with the other bits kept; refused: SDWA on a compare (step 101 runs it
   on an integer compare), a carry, a
   select or any non-lane-wise opcode, clamp, omod, source neg or abs,
   and `dst_unused` 3. `v_exp_f32` and `v_log_f32` run integer stand-ins
   for exp2 and log2 (`float::power`): table and series steps whose
   result is within 0.51 ulp of the true value, the same bits in the
   interpreter and the lowering, so each counts
   `Hatch::ShaderApproximate`; a result the hardware would make a
   denormal (exp2 at or below -126) is refused `DENORMAL`. The hardware's
   results are approximate too, and how is not established from an
   open source, so no stand-in is claimed to match them bit for bit. `v_fma_mix_f32` widens each source
   it reads as a half (op_sel_hi, with op_sel for the high half)
   exactly, maps a half denormal or NaN to the single forms the fused
   multiply-add refuses, and runs `v_fma_f32`'s fused step; refused:
   op_sel without op_sel_hi, a constant other than 0 in a mixed source,
   and the mixlo and mixhi forms (step 95 runs the last two, and reads a
   half denormal as the value it is). Read from the disassembly, the one
   form 654 still stops on by name is `image_gather4_l` and
   `image_gather4_l_o` (step G); at run time it can stop on a refused
   value (a denormal, a NaN, exp2 at or below -126).
   Proof: compiled and unit tested (each opcode and modifier, the exp2
   and log2 stand-ins against correctly rounded worked values and f64
   sweeps, the tables against their definitions, each refusal; the mix
   halves seen failing swapped), a C++ translation of the HLSL helpers
   matched the interpreter on 1,080,028 exp2 and log2 inputs and all
   65,536 halves, the corpus gains a pass using every new form, which
   completes on 4 whole and 94 lone worlds, and clippy-clean for a
   Windows target. The HLSL was not compiled with FXC here; the WARP
   comparisons run on Windows CI only; not run in the game.
15. Built, compile order and fewer reads at the execute (after run 226;
   step 12 and 13 follow-up). The compile workers take the shortest
   queued entry first, ties in the order queued (`compile_queue`), and
   block on a condition variable while none is queued; with no worker
   live (none started, or the last stopped) a job is dropped, so its
   entry is refused as not made rather than compiling for ever. A compute
   program compiling aside keeps the receiver its code comes on, not its
   HLSL, so a dispatch that finds it still compiling copies and hashes
   nothing; its entry is no longer shared with another program's or a
   mesh pipeline's waves entry of the same text, which then compiles
   again. An argument a refused dispatch left stale is refused as
   `ComputeIndirectStale`, apart from `ComputeIndirectGpuWritten`, as
   mesh's are. The queue finds the logged, mesh and made dispatches'
   tables in one fold of each list (`table::wanted_tables`) and reads a
   made program's dispatch tables only where replay may make it: not
   after a mark, not a direct one of groups in y or z (since step 82, of
   more groups in all than are made), not an indirect
   one whose argument was not found or that a copy marked. Indirect mesh
   arguments past the first 16 are read for the non-zero log only once a
   dispatch was made in the run, and each buffer is noted in the write
   targets once. `Written` keeps its open buffers apart, so a dispatch
   visits only those. The refusal totals are logged at each power of two
   and, past 2^18, at each multiple of it (`passed_log_mark`): the host
   ends a run without dropping the replayer, so no end line could come.
   What is made or refused and every hatch count are unchanged by the
   trims; their speed is not measured. Proof: compiled and unit tested
   (the queue order, the split names, the read decision, the one fold and
   the left-out dispatches, the power-of-two and late-step rule; the
   left-out dispatches and the open set seen failing when removed), and
   clippy-clean for a Windows target, where the workers, the receiver,
   the totals and a WARP test of a compute program compiled aside build.
   Not run on Windows CI, WARP or in the game from this change.
16. Built, interpreter and lowering only (after run 226 plan, PR 2): a
   partial wave. A compute group of 1 to 64 threads in x
   (`[n, 1, 1]`) gets its entry; y or z above 1 stays undescribed (until
   step 82), and
   more than 64 threads stays group shared, as in step 8.
   `anaconda_wave::compute::launch` takes the group's thread count and
   launches EXEC as its first `n` lanes (`launch_exec`);
   `Lowered::compute_waves` takes the same count and bakes that mask as
   `LAUNCH_EXEC_LOW` and `LAUNCH_EXEC_HIGH`, refusing 0 or more than 64
   (`DrawError::GroupThreads`). Every vector instruction, load, store and
   atomic already reads EXEC, in the interpreter and in the lowered lane
   loops (`lane_bit(exec, lane)`), so the lanes past the group's threads
   load, store and write nothing while EXEC is not widened; v0 still
   holds each lane's number in every lane, as before. Those lanes stay
   launched in the wave's sense (`Wave64::launched` whole, no
   `LANE_NOT_LAUNCHED` check in the entry): a program that widens EXEC
   runs them on v0 = lane and the head's other registers, in the
   interpreter and the HLSL alike, where the hardware leaves them
   undefined. That is chosen over refusing, because the draw rules would
   also refuse every `v_mbcnt` and cross-lane read in a partial group;
   `Hatch::ComputeLaunchAssumed` says it, and a wave test pins it. `Hatch::ComputeLaunchAssumed`'s text now says
   EXEC as the group's first lanes is assumed. The host pass is
   unchanged: it dispatches groups only. Proof: compiled and unit tested
   (the EXEC masks, a wave of 17 threads whose other lanes neither load,
   store nor add, the entry's baked masks and refusals, `[1, 1, 1]`,
   `[17, 1, 1]` and `[63, 1, 1]` described, `[8, 8, 1]` and
   `[65, 1, 1]` still not), the interpreter's one-thread passes checked
   to write one raw dword and one typed entry a group, and two WARP
   tests of one-thread passes against the interpreter, type-checked for a
   Windows target only: the HLSL was not compiled with FXC here and the
   WARP tests run on Windows CI only. Not run in the game.
17. Built, cost only (after run 228 plan, the fps PR, trims 1 to 5). The
   queue copies each root table once, by a volatile read into a stack
   array, after a readable check of its pages (`TitlePages`), asked once
   a page an execute, in place of a copy through the system and a buffer
   per table; a table on an unreadable
   page is unread, as before, never a fault. A refused dispatch's tables
   are still read: the freshness rule names its writes from them. Only a
   logged read is checked against the write targets
   (`TablesToRead::logged`); a decoded dispatch borrows the recording's
   tables read. The replayer counts its own first dispatches, refused ones
   only, so it may log a dispatch whose tables were read only for making:
   its buffers then say `writes unchecked`, never what a checked read with
   no candidate says. A description whose entries compile aside holds each
   pending entry's `JobOver`, set when its answer is sent or its job is
   dropped, and is tried again only when one of its own is over: another
   entry's finish no longer makes it copy and hash its HLSL. The compile
   workers run below normal priority. Resolve lines about a compute
   program's descriptor, memory, group SGPR and launch SGPR refusals, its
   first made dispatch, a description's second region not given and a
   stop not reached are keyed on what they are about (`said`) and made
   only the first time (the launch SGPR line now once a program, as the
   descriptor line); a pending piece is found by its stop ring offset,
   not a scan. Each run report adds a `[measure] replay:` line: dispatches
   made, indirect flushes, list splits, compile queue depth and longest
   wait, key bytes held by made pipelines and descriptions aside, and,
   until step 76, by the compiled entries, and the compute entries left
   with their HLSL bytes (and, since step 26, their program bytes),
   all running totals (`HostCounters`). The report never waits on the
   replay or pipeline lock: a count behind one held is said `busy`, so a
   stuck replay still ends at the time limit. What is made or refused and
   every hatch count are unchanged; the speed is not measured or
   profiled here: the plan's next run, against the local baseline, is the
   measurement. Proof: compiled
   and unit tested (an unmapped table unread, an unlogged read unchecked
   and seen failing when the check is put back, the borrowed tables read,
   a job over only by its own reply, refusing twice formats once with the
   same text, queue depth and longest wait on a fake clock, the entries'
   byte totals, the measure line), and clippy-clean for a Windows target,
   where the priority call, the retry and the counters build. Not run on
   Windows CI, WARP or in the game from this change.
18. Built, freshness by bytes written (after run 226; step 12 and 13
   follow-up). An indirect compute dispatch's argument in a buffer a
   barrier marked is taken as GPU-written only when a writable view
   (a host record whose dword 4 holds the writable tag,
   `view::WRITABLE_TAG`) read from some dispatch's root table this run
   overlaps its 12 bytes (`WriteTargets::compute_argument`); else it is
   `Writer::Unseen`: read as the CPU's, counted
   `Hatch::ComputeIndirectAssumed` when made, whose text now says so,
   unless work whose writes are not known (a mark, a refused dispatch of
   unknown writes, a made dispatch whose wave stopped) left its buffer
   stale since it was opened, which may have written it through a view
   the host never read; then it is refused as a barrier's mark is. A
   whole-buffer unordered-access view made at creation is not a table
   read, so it does not count. An indirect mesh dispatch's argument
   keeps its buffer's mark. The queue reads the root tables of every
   dispatch not after a mark (`WantedTables::writers`), each distinct
   table of a list once and before it locks the write targets, keeps
   each writable view read for the run, and names for each table the
   GPU-written buffers its writable views overlap (`TableRead::writes`).
   Those writes are unknown when a descriptor among the eight read is a
   buffer descriptor the host did not write (a handle number, a V# the
   title wrote itself), or when the last unordered-access view creation
   naming one of them was not served, so its bytes may be an older
   record (`WriteTargets::view_created`; a descriptor copied from such a
   one is not followed). A refused dispatch then stales only the open
   buffers those name (`Writes::Named`), when its program's writes are
   named by its tables (`compute_writes_named`, since step 21
   `compute_writes`, `ProgramWrites::Named`): its rows are tables' and root constants' only, no root view's (whose
   writes are in no table) and none of a kind whose contents are not
   known, such as kind 5, which reaches the whole view heap; and every
   write its survey reaches is a buffer store or atomic through a V#
   loaded whole off a table's SGPR at a static offset within the 256
   bytes read (`provenance::writes_within_tables`). The slots the rows
   name bound nothing: a program loads at its own offsets from the
   table's address. A flat, global or scalar write, a jump or call to a
   register, or a path behind a call with no callee leaves the writes
   unknown; an image write is taken to write no buffer. After a mark,
   refused for a slot that holds no record (`ComputeDescriptor`), with a
   bound table not read, or under any other program its writes are
   unknown and every open buffer is staled, as before (`Writes::Unknown`).
   A group-shared program's refused dispatch stales what it names, as any
   other's (see step 28 for one the owner names). Only a program the owner names in `ANACONDA_PARTIAL_WRITERS`
   (a hatch switch, deleted in build step 5 with the group form, compute
   replay plan C8), and whose writes its tables name, stales nothing
   (`ProgramWrites::Partly`, `Writes::Partly`): each later read of a
   buffer it named while open goes ahead as a fresh one
   (`Freshness::Partial`) and counts `Hatch::ComputePartialWriter`;
   reopening the buffer forgets it. A program with a kind 5 row, as the
   partial writer of the owner's plan §13.6 decision is read to have, has
   unknown writes, so it stales every open buffer until kind 5 rows are
   read, unless the owner names it in the switch and it is refused as
   group shared (step 28: skipped, counted
   `Hatch::GroupSharedPassSkipped`). Mesh arguments follow the same rule, through the same `Written`.
   The replayer logs, for each buffer, each distinct writer that stales
   it, stale before or not, up to 32 writers a buffer
   (`FirstStalings`): `buffer at A staled by program N (reason)`, with
   `none` and `Marked` for a list call replay never saw and `stopped`
   for a made dispatch whose wave stopped. The extra table reads are not
   measured with `anaconda-measure`. Proof: compiled and unit tested (a
   refused dispatch naming one buffer leaves another fresh, unknown
   writes stale both, a slot with no record stales both, an argument
   outside every writable view is the CPU's until unknown work stales
   its buffer, a group-shared writer stales unless named partial, the
   partial read counts its hatch, the writable and read-only records, an
   unrecorded descriptor and an unserved creation leave the writes
   unknown, the program check with a load past the bytes read, each
   writer of a buffer shown once and a stopped one too; the named rule
   and the whole-read check seen failing when removed), and
   clippy-clean for a Windows target. Not run on Windows CI, WARP or in
   the game. Staleness by bytes and unknown work: see step 47.
19. Built, the argument rule without unknown staleness (after run 228,
   step 18 follow-up). An indirect argument, compute or mesh, in a
   buffer a barrier marked is GPU-written only where a writable view
   read from some dispatch's root table this run overlaps its 12 bytes
   (`WriteTargets::seen_argument`, which was `compute_argument`);
   elsewhere it is `Writer::Unseen` and reads as the CPU's whatever
   staled its buffer. Step 18 still refused it as stale once work whose
   writes are not known (a mark, a `ComputeDescriptor` refusal, a kind 5
   program, a table not read, a stopped wave) had staled the buffer, and
   that cleared only on a closed-to-open barrier; a buffer no such
   barrier reopens, as a ring of counts the CPU writes each frame, was
   then stale for good. That flag no longer refuses; it is kept only to
   count. A lost barrier call still leaves every marked argument
   unordered, and an argument a writable view reaches keeps step 18's
   rule. Mesh arguments, which step 18 left on their buffer's mark,
   follow the same test. The risk is wider than step 18 named for mesh
   arguments: an argument is taken as the CPU's when its writer wrote it
   through a view the queue never reads (after a mark, where
   `wanted_tables` reads no tables; through a kind 5 program's heap
   descriptors; through a title-written V# whose writes are not known),
   and when its writer's tables are read only in a later execute. The
   views are the run's so far, so such an argument reads as the CPU's in
   early frames and as GPU-written once a view is seen, and nothing logs
   that change: the first non-zero mesh argument alone does not tell a
   CPU ring from a late writer. Each read as the CPU's from a buffer that
   work whose writes are not known left stale since it was last opened
   counts `Hatch::IndirectUnseenPastUnknown` (`Written::unseen_past_unknown`),
   on top of `Hatch::ComputeIndirectAssumed` or
   `Hatch::MeshIndirectAssumed`, which count every made indirect dispatch
   or draw and each 0 read at once; a 0 read so is skipped, not refused,
   so that count is where it shows. `Hatch::ComputePartialWriter` counts
   only an argument a writable view reaches; an unseen one in a buffer a
   partial writer named is counted by the assumed hatches alone. A
   writable view over a whole ring in any table would make every ring
   argument GPU-written again; a run's log decides it. Proof: compiled
   and unit tested (an unseen argument is the CPU's after named, unknown,
   stopped and partial writers and a seen one stays stale, seen failing
   when the old rule is put back; only unknown work counts the new
   hatch, and reopening forgets it; a replay of an unseen compute and
   mesh argument past a refused writer is read at once, made and
   counted, and a 0 counts the empty hatch; the queue finds a mesh
   argument unseen until a writable view is read), and clippy-clean for
   a Windows target. Not run on Windows CI, WARP or in the game. For an
   argument a writable view reaches, see step 47.
20. Built, cost only (after the run of step 19: start-up frames slower
   since step 17, the late frame rate slower since step 18). What is
   made or refused and every hatch count are unchanged.
   - A refusal of unknown writes (`Writes::Unknown`, a mark included)
     walked every open buffer, sorted them and showed each to the host,
     and the open set grows late in a run. `Written` now keeps the open
     buffers that unknown work has not left stale since they were last
     opened (a barrier that opens or reopens one adds it; a close or a
     stopped wave removes it), and such a refusal takes only those.
     For unknown writes `refused` returns only the buffers it newly left
     so; for named writes it returns every open buffer they name, as
     before. An unknown writer is logged once per (program, reason),
     while a buffer is open, as `program N (reason) stales every open
     buffer` (`Host::staled_every_open`, `FirstUnknownWriters`, at most
     `UNKNOWN_WRITERS_LOGGED`), not once per buffer. The
     `staled by program` lines now come from named writers and stopped
     waves only, so there are fewer of them.
   - The `[measure] replay:` line adds the buffers open now and the most
     at once, the refusals of unknown and of named writes
     (`WrittenCounts`, read with the list splits), and the writable views
     and GPU-written buffers held, each with the widest range ever held
     (`TargetCounts`, `write_target_counts`; `write targets busy` while
     held). All are running totals or set lengths, and neither lock is
     waited on.
   - `ReadDescriptor::recorded` builds its 32 bytes on the stack, not in
     a `Vec`. `WriteTargets::seen_argument` looks up the writable views
     only for a barrier's mark.
   - The compile workers run at normal priority again: step 17's
     below-normal priority is reverted as the suspect for the start-up
     regression. It is a suspect by elimination only: the run meant to
     isolate it was not made first, and its mechanism is not shown. The
     revert may also give back part of the late-run fps gain seen with
     step 17. The next run checks both start-up time and late fps, and
     decides whether the revert stays.

   Proof: compiled and unit tested (the new `Written` against the old
   walk over 64 seeded sequences of barriers that open, close and
   reopen, made dispatches, stops read, and named, partial and unknown
   refusals, with buffer states and open sets equal after every step,
   seen failing when the set's update in `stops_read` is removed; a
   second unknown refusal visits nothing; a reopened buffer, and one
   staled by named writes, is visited again; each unknown writer is
   shown once, and only while a buffer is open, seen failing without
   that check; the counts and their text, busy forms included; a
   writable view read back equal to its record), and clippy-clean for a
   Windows target. Not run on Windows CI, WARP or in the game; the speed
   is not measured here.
21. Built, row kind 5 is the view heap's base (after run 228, step 18
   follow-up). A compute program's kind 5 launch row is read as the
   bound CBV/SRV/UAV heap's start (`SourceKind::ViewHeap`, from
   `launch::compute_stage` only; a graphics stage's kind 5, until step
   104, and every kind 6 stay `SourceKind::Unknown`, 0, as before). Slot 32
   now records that
   heap's start beside the heap ids (`Command::DescriptorHeaps`,
   `Bound::view_heap`), and a dispatch carries it
   (`ComputeDispatch::view_heap`). `dispatch_sgprs` writes its low half
   into the row's SGPR, as a table's SGPR takes its handle's; with no
   view heap bound the dispatch is refused by name
   (`Unresolved::ViewHeapUnbound`) rather than launched with 0. That a
   kind 5 row holds the heap's base is read from the programs' code,
   which loads descriptors at offsets from it as from a table; it is not
   read from a source. A program whose launch names the heap
   (`ComputePipeline::view_heap`, `ComputeWrites::view_heap`) may now
   have its writes named: `compute_writes` takes the heap's SGPR as
   it takes a table's, so every write must go through a V# loaded whole
   off it at a fixed offset within the 256 bytes the queue reads. For
   such a program whose writes may be named (not `ProgramWrites::Unknown`)
   the queue reads the bound heap's first eight records as one more table
   (`table::view_heap_read`, `table::dispatch_tables`, at
   `VIEW_HEAP_INDEX`, a parameter index no root parameter has, logged as
   `view heap at A`); a heap program whose writes are not known gets no
   heap read, so the heap's first records, which it is not shown to use,
   put no writable views into `WriteTargets`,
   and a refused dispatch stales only the buffers the writable records
   among its tables and those heap records name. Its writes stay unknown
   when no view heap is bound, when the heap's records were not read, or
   when one of them is not a record the host wrote (the step 18 rules).
   A V# loaded off the heap at an offset the program computes, as from a
   root constant times 32, is not followed, so such a program's writes
   stay unknown: the programs this step was written for load so, and the
   heap's records past the first eight are not read. So no kind 5 program
   in the run 228 evidence becomes named by this step: they stay unknown
   writers, every refused dispatch of them still stales every open
   buffer, and the `staled by` lines for the cull buffer will still name
   them. What this step changes for them is the SGPR value only (the
   heap's low half in place of 0). Open, for a later step: logging the
   eight dwords at the heap's start plus a root constant times 32 for a
   logged dispatch of a heap program, and following such computed loads
   so those programs' writes can be named. The made dispatch's wave
   reads the heap through its regions, which are placed from its root
   tables and their named slots only: a heap, or a buffer a heap record
   names, outside them stops the wave, counted as any other read outside
   them, and the dispatch is still counted made. Neither the heap's low
   half nor a compute table's was checked for aliasing into the first
   region from another 4 GiB window (`table_shadowed` is checked for
   draws only) until steps 43 and 80. A dispatch refused
   with no view heap bound logs its own line, once per program
   (`Said::ViewHeapUnbound`). The extra heap reads are not measured with
   `anaconda-measure`; measure them against the local baseline in the
   next run. Proof: compiled and
   unit tested (the compute stage's kind 5 row is the view heap and, until
   step 104, a graphics stage's is not; the SGPR takes the heap start's low
   half and a dispatch with no heap bound, or, until step 104, a draw
   naming one, is refused; slot
   32 keeps the view heap's start and a sampler heap alone keeps none; a
   heap program writing through a record within those read is named,
   one past them or without the heap row is not; the queue reads the
   heap only for a heap program with one bound whose writes may be named;
   a WARP test, not run here, makes a heap dispatch whose wave counts at
   the heap's start and refuses one with no heap bound; a refused heap
   writer
   stales only what its heap records name, and both buffers when the
   heap is unbound, unread or holds a record the host did not write,
   the unbound check seen failing when removed), and clippy-clean for a
   Windows target. Not run on Windows CI, WARP or in the game.
22. Built, image slots and a third region (after run 228 plan, PR C).
   A compute program's rows can name a table slot that holds an image's
   T#: the program loads it with a scalar load and reads it in an image
   instruction only. `dispatch_buffers` refused every named slot holding
   no host buffer view, so such a dispatch was refused as
   `ComputeDescriptor` before any wave ran. The provenance pass now names
   the table slots a buffer instruction reads its descriptor from
   (`table_slots_read_as_buffers`): a descriptor loaded whole off a
   table SGPR at a static offset names the slots it covers, and one
   loaded off any other launch SGPR (a root constant, a kind 5 row) is
   taken to be in no table slot. That is a shortcut: it assumes no
   launch SGPR that is no table aliases a table's records. Once the view
   heap's base is in its own launch SGPR (the kind 5 view heap, compute
   replay plan PR B), a load off it can read a named slot's record; a
   slot there that holds no buffer is then refused by the wave, counted,
   not read wrong. Revisit it then. Where the pass cannot place a buffer descriptor (an
   offset register off a table, a base that is no launch SGPR, a
   descriptor not loaded, a path the pass does not follow) every slot
   may be a buffer's. The named slots outside that set are the entry's
   `non_buffer_slots`, carried to the resolver; `dispatch_buffers`
   passes over such a slot whatever it holds, so no region is opened for
   a buffer view there, and checks every other slot as before (a table
   not read is still refused). An image instruction the lowering does
   not run (its T# not traced) still stops the wave by
   its own name. (Until step 87 a compute program of a traced image was
   refused whole.) A dispatch is also given up to three memory regions
   (`COMPUTE_REGIONS`), not two: `dispatch_regions` gives the table's
   region, then for each named buffer no region given holds the region
   at its address, and refuses a buffer past the third
   (`RegionRefusal::PastMost`, naming its slot and the regions) or one
   that runs past the region opened at it (`Straddles`; since step 127 it
   gets a region for each commit it runs through), each as
   `Memory`. The third region's header follows the group's SGPR in the
   launch block (`LAUNCH_REGION2`), all zero for draws and mesh passes;
   a compute program binds it writable as `memory2` (u4, root parameter
   8 after `stops`), and `mem_dword`, `mem_place`, the stores, the
   merges and the atomics reach it after the first two. A draw's and a
   mesh pass's entries are given two regions (`MEMORY_REGIONS`; a mesh
   pass's waves eight since step 86, and a vertex or pixel entry whose
   launch names a later table since step 93 or the view heap since step
   104), so
   their reads never test the third. The interpreter still holds one run
   of memory; a test gives it one over the three regions' low halves.
   Proof: compiled and unit tested (a named slot holding a host-written
   T# passes when the program reads no buffer there and is refused when
   it may; the provenance pass's slots for an image-only slot, a buffer
   slot, a descriptor off another launch SGPR, one in launch SGPRs and
   one at an offset register; a third region resolves, a fourth is
   refused by its slot, a straddling buffer and a region not opened are
   refused; the launch block's third header; the lowering's third
   region in reads, stores, merges and atomics; the three-region
   program checked against the decoder and the interpreter), the slot
   rule checked offline against two title programs' code (not kept), and
   clippy-clean for a Windows target with the three-region WARP test,
   which runs on Windows CI only. Not compiled by FXC, not run on WARP
   or in the game. Still open: slot 2's contents confirmed from the full
   log, not only the offline reading; the HLSL (`mem_dword`'s nested
   select, `memory2` at u4, root parameter 8) on FXC and WARP through
   Windows CI; and an `anaconda-measure` before/after run, which needs
   the game: every launch block, draws' and mesh passes' included, grew
   by the third region's three dwords.
23. Built, cost and the GPU wait's place (after the profile of run 233).
   What is
   made or refused is unchanged; every hatch count is too, except that
   `Hatch::ShaderStopped` is counted at the settle's next reader (below).
   - The wait for each execute's host list to run is timed
     (`GpuWaits`): the `[measure] replay:` line adds `GPU waits N
     totalling T ms, longest L ms` (`GPU waits busy` while an execute
     holds the replay). A wait of `SLOW_GPU_WAIT` (50 ms) or more logs
     what its execute made (`Executed::slow_wait_line`: draws,
     dispatches, mesh draws, probed textures and list splits), for the
     first `SLOW_GPU_WAITS_LOGGED` (32) of a run and, since step 111, for
     the longest yet past them. The indirect flushes' waits and the
     capture's read-back are not in the count.
   - The end-of-execute wait moves to the next user of the replayer
     (`Replayer::settle`): the next execute, a heap's close (`idle`), the
     frame's read-back and the replayer's drop. The execute's pipelines,
     probes and the stops buffers of its dispatches wait in a pending
     record; the settle reads them as the execute's end did, frees the
     resolver's rings and keeps the stop reasons, which the next execute
     or `GpuMemory::finish_work` reports (`Hatch::ShaderStopped`; the
     stops of executes after the title's last frame-token or queue wait
     are not counted). `REPLAY_SLOTS`
     stays 1 and the flushes keep their own waits, so a split is still
     exact and no two executes' lists merge on the submit thread. The
     `GPU waits` count is now taken at the settle: the time the title
     still waits for the GPU, not the list's whole run.
   - The title's value writes, timestamps, query results (step 126) and
     signals of an execute, and every queue `Signal`, go to one thread
     (`AfterWork`, `GpuMemory::after_work`), which waits on the timeline with
     its own
     event and makes them in the order they came, each only once the GPU
     reached the value last sent when it came (`Completions`). The plan
     moved only the lists' writes; the queue `Signal` completed its fence
     at once, which was true only while execute blocked, so it moves too.
     An action is made at once when nothing is held and the GPU has run
     all it was sent. A queue `Wait` on a fence still short first waits
     for the GPU and the held writes (`GpuMemory::finish_work`), so the
     `queue waits unmet when made` count means what it did before this
     step and compares with earlier runs.
   - A free of title memory (`TitleHeaps::release`) first waits for the
     held writes, which may target its pages, so none lands in memory
     reused after the free.
   - A region whose heap open panics is closed again and its waiters
     woken (`OpenUnwind`), so no later lookup or close waits forever.
   - Every execute first waits for the GPU and for those writes
     (`GpuMemory::finish_work`), before its CPU buffer copies, its reads
     of title memory and its check of the lists' waits, which therefore
     see what they saw when execute blocked. Device method 80 op 2 (the
     frame-token wait) does too, before the frame clock, as the title may
     reuse the frame's memory after it. What overlaps the GPU is the
     title's own work between two executes.
   - After a failed wait the thread makes the writes at once, as an
     execute made them after a host failure before. A settle whose wait
     fails ends the replay as a failed submit does; the execute it
     belongs to was already counted made.
   - The buffer view call (device slot 70) copies nothing through the
     system: its two descriptions are read in place once each
     (`TitlePages::read`), and the view's bytes are checked readable
     (`title_readable`) where a copy of up to 64 KiB proved them mapped.
     Both are a point in time, as the copy was; the write check is
     unchanged. `resident_pages` takes up to 17 pages (an unaligned
     64 KiB view, checked at compile time against the view cap) in an
     array on the stack, not a `Vec`. A committed page not in the working
     set still goes to the region query (`VirtualQuery`), which the copy
     did not need; the next profile shows whether that costs.
   - A title region's heap is opened with the regions' lock let go
     (`SharedHeld::opened_at`, `OpenSlot`): the first caller marks the
     region opening and opens it unlocked; another caller for it waits on
     a condition variable for that open; a close (a commit that grows an
     open allocation, a free) waits for it too, so a region is neither
     closed nor freed while it opens. Lookups (`region`, `find`) no
     longer wait for an open (run 233: one held every record thread for
     663 ms). The lock stays a `Mutex`, not the plan's `RwLock`: the
     stall was one long hold, not many readers, and the lookups are
     short. The lock order stays replay, then held. A heap opened at
     commit (`Opening::AtCommit`) still opens under the lock, before the
     region is mapped.

   Proof: compiled and unit tested (the GPU wait's tally, cap and texts;
   the order of held work: never ahead of its value, never out of order,
   a lower value pushed later waits, seen failing without that clamp;
   the queue's writes and signals held while the GPU's work runs and
   made before the next execute's wait check, seen failing without that
   wait; a served buffer view's descriptor equals the decode's record,
   and null, unmapped and over-the-cap views are refused as before; one
   of two openers opens and the other waits, a failed open is tried
   again), and clippy-clean for a Windows target. The WARP tests changed
   or added (a write held for an execute is made only after its list
   ran; the next execute reads what an unsettled execute's dispatch
   wrote) and the Windows unit test of 17 resident pages were compiled,
   not run. Not run in the game; no speed is measured here.
24. Built, the gathers of an assumed depth pyramid (after run 228 plan,
   PR D). A cull program tests each box against a depth pyramid: it
   gathers the 2 by 2 texels at the box's screen rectangle
   (`image_gather4_l`, then `image_gather4_l_o` at offsets of two texels
   for a rectangle up to 4 by 4), keeps their minimum and counts the box
   visible when its largest corner depth is at or above it. Larger is
   nearer there, so the far plane is 0.0. The lowering stopped every wave
   at the first gather. By the owner's decision the pyramid is assumed,
   as if nothing were hidden: the interpreter runs the two gathers of a
   2D image with dmask 0x1 in a wave given an assumed value
   (`Wave64::gather_assumed`), writing it to the four data VGPRs of each
   active lane without reading the T#, the coordinates, the level or the
   offset; a compute wave is launched with +0.0 (`image::FAR_DEPTH`), and
   `lower_compute` writes the same constant. No image is bound and the
   T#'s table slot stays a non-buffer slot (step 22). An S# with a depth
   compare stops the wave (`SAMPLER_FORM`); a gather in a wave given no
   value stops it (`GATHER_NOT_GIVEN`), which is what a draw's or a mesh
   pass's wave gets, so the code behind such a gather in those shaders
   is now lowered where it was not. Each made dispatch of a program that
   holds such a gather counts `Hatch::DepthPyramidAssumed`
   (`Executed::dispatches_depth_assumed`, from
   `ComputeEntry::depth_assumed` through `MadeDispatch::depth_assumed`),
   whether or not a lane reached one, and the program's made line says
   "gathers assumed far depth". No switch. Effect: more is drawn than on
   the console, never less, except what the program culls by its own
   rules. Replaced when the pyramid's pass is replayed and its image
   bound to the compute entry: the gather then needs the texel order, the
   level, the offset and the border the assumed form does not model.
   Proof: compiled, clippy-clean for Linux and a Windows target (which
   compiles the WARP tests), unit tested (the interpreter's gather forms,
   refusals and launch value; the lowering; the container's slots and
   made line; replay's count and the queue's hatch), and differential
   (a gather pass in a partial group, every thread visible). The S#
   guard, the no-value guard, the launch's value, the replay count and
   its host-failure reset were each removed and their tests failed. The
   compare's sense and the depth direction were traced in the cull
   program's code offline (not kept). Not compiled by FXC, not run on
   WARP (the WARP gather pass runs on Windows CI only), not run in the
   game, not seen by a person. Still open: the HLSL size and FXC time of
   the cull program's entry once the code behind its gathers is lowered,
   and the value-dependent stops before its gathers, which a game run's
   stops table shows.
25. Built, evidence only: the cause of an undescribed mesh pipeline. A
   mesh pipeline has no description for one of two causes, both found at
   its creation (`shaders::of_stream`): its stream holds no pixel shader,
   so no draw entries are tried, or its draw entries were refused (no
   readable code, a target format with no export format, a blend the
   entries cannot make, or the mesh or pixel entry not made; the creation
   line names which, once a pipeline). The bind carries which
   (`Command::MeshPipeline(MeshGap)`, kept in `Bound::mesh_gap` until the
   next pipeline bind), and replay refuses a mesh dispatch under it by
   name: `MeshNoPixel` for no pixel shader, `MeshUndescribed` for refused
   entries. Their sum is what `MeshUndescribed` alone counted before. The
   pipeline checks are one function (`mesh_pipeline`), which an indirect
   mesh dispatch refused for its count (`MeshIndirect`,
   `MeshIndirectGpuWritten`, `MeshIndirectStale`, `MeshIndirectRange`)
   also asks: `Executed::mesh_indirect_pipelines` counts it again by the
   pipeline reason it would meet next (`MeshNotBound`, `MeshNoPixel`,
   `MeshUndescribed`; nothing under a described mesh pipeline). That is a
   second view of dispatches the draws line already counts, not more
   refusals; the replayer logs its run total as `count-refused indirect
   mesh dispatches by pipeline refused so far`. The refused indirect line
   says the gap (`a mesh pipeline not described: no pixel shader` or
   `...: entries refused`). No dispatch is made that was not made before,
   and every refused one is still counted `Hatch::DrawDropped`; the next
   run tells which fix draws the undescribed ones, a depth-only mesh draw
   or the pixel entry's link.

   Proof: compiled and unit tested (each gap at creation, at the bind and
   in the fold, seen failing without one bind's clear; each gap refused
   direct and indirect; each count refusal under each bind counted again
   by its pipeline, seen failing without the tally; a marked dispatch
   or one whose read the host failed adds nothing, seen failing without
   the host check; the line names the gap), and clippy-clean for a Windows
   target. Not run in the game.
26. Built, cost only: the non-buffer slot survey off the pipeline's
   creation. Step 22's survey of which named table slots a compute
   program never reads a buffer descriptor from
   (`container::non_buffer_slots`: a second surveying emitter, reach and
   provenance pass over the whole program) ran in `compute_entry`, inside
   the title's own pipeline-create call. A run measured describing the
   compute programs about 3.5 times slower with it, and loading stalled.
   The entry now carries the program's dwords instead
   (`ComputeEntry::program`, through `ComputeProgram` to `ComputeFacts`),
   and replay surveys a program once, kept in `ComputeFacts::surveyed`,
   at its first dispatch refused without the survey
   (`list::resolve::with_non_buffer_slots`): a named slot read that holds
   no buffer view, or a region refused for the dispatch's buffers. A
   table not read or the table's own region refused asks no survey, as
   the slots cannot lift them. Until a program is surveyed a buffer view
   in a slot it reads no buffer from is taken as a buffer, as before
   step 22 (a region opened for it, listed in the first made dispatch's
   line and read back), and a region the first attempt opened stays open
   when the dispatch is made again; once surveyed every dispatch passes
   over it as step 22 does. A region refused for any of the dispatch's
   buffers asks the survey, as a slot read as no buffer can hold the
   buffer refused or one given a region before it: each such program pays
   one survey, on the replay thread inside the title's execute call. Each
   survey logs one line with its time and slots, so the next run shows
   how many programs paid it and what it cost. The program's dwords are
   held for the run (moved, not copied, from the parsed container): the
   measure line counts them while the entries wait for the host (`program
   bytes`); once taken they stay in `ComputeFacts`, not counted.
   The provenance pass also finds a load site's dword by its number, not
   by a search of the site map at each descriptor read. Results are
   otherwise unchanged.

   Proof: compiled and unit tested (the survey's slots from the entry's
   program as before; the survey made only on a liftable refusal, once
   known passed at once, a survey naming no slot leaving the refusal;
   the entries' program bytes counted as they are kept, replaced and
   taken), and clippy-clean for a Windows target. Not run in the game: the next
   run tells the load time.
27. Built, not run: a pipeline with no pixel shader, served depth-only. A
   run on main made no mesh draw: nearly every mesh pipeline the title
   binds has no pixel shader (direct and count-read mesh dispatches
   refused `MeshNoPixel` 94,392 times; of the indirect ones refused for
   their count, 523,389 would meet `MeshNoPixel` next and 1,074
   `MeshUndescribed`). These are depth-only passes, and D3D12 makes a
   graphics pipeline with no pixel shader. A stream with a vertex or
   primitive shader, no pixel shader and a depth format is now described
   (`shaders::of_stream`) from its vertex or mesh entry alone
   (`Entries` with no pixel half, keyed on no target formats, so every
   state shares them). Its launch has no primitive mask
   (`launch::combined` with no pixel stage; `Launch::prim_mask_sgpr` is
   `None` and the launch block writes none). Its host pipeline has no
   pixel shader (`DrawPipeline::pixel` `None`), the stream's target
   formats, and a write mask of 0 on each target; depth, stencil and
   rasteriser state are the title's. Replay is unchanged: the bind is a
   described pipeline's, so its mesh dispatches are decoded and handed to
   the host as any described mesh pipeline's, and a draw call under a
   vertex pipeline of this kind is made as any draw. On the host, the
   pixel `stops` argument of a draw with no pixel stop slots points at
   its piece's base, a draw with no colour target leaves the frame's
   shown target as it was, and the placeholder fill keys on the draw's
   own first target. No pass is added to the pipeline's creation; a
   pipeline that was passed over there is now lowered as the others are,
   its vertex or mesh half once a code. `MeshNoPixel`
   (`MeshGap::NoPixelShader`) stays for a mesh pipeline with no pixel
   shader whose stream names no depth format: it writes nothing, so it is
   refused by name, not run. A vertex pipeline of that kind has no
   description, as before. Not lifted here: an indirect mesh dispatch
   whose count is stale (`MeshIndirectStale`, 1,097,643 in that run) is
   refused before its pipeline is looked at. Limit: a draw of such a
   pipeline with colour targets bound still marks them written by a made
   draw, though it writes none.

   Proof: compiled and unit tested (a mesh and a vertex stream with no
   pixel shader described, its host pipeline asked with no pixel entry
   and every target masked, seen failing without the mask; no depth
   format still refused by name; a launch of one stage with no primitive
   mask), and clippy-clean for a Windows target. The host pipeline with
   no pixel shader is made only by the WARP test on Windows CI, and the
   resolver's stop offsets with no pixel slots (`stage_stops`) only by a
   unit test there. No test resolves or draws a draw of such a pipeline:
   its pixel stops at the piece's base, the shown target kept and the
   placeholder fill of its first target are first met in the game. Not
   run in the game: the next run tells the mesh draws made and the load
   time.

28. Built, compile order and the skipped group-shared pass (after the
   run of step 27). Two changes so that the cull chain's indirect
   arguments can be fresh. **Compile order:** the compile workers take a
   compute program's entry before any draw pipeline's entry
   (`compile_queue::Class`), then the shortest, then the order queued. A
   dispatch refused while its program compiles leaves the buffers it may
   write stale, so every later read of them is refused; a draw refused
   while compiling costs only itself. A run showed a large compute entry
   left behind draw entries that kept arriving, its pass never made. Draw
   entries now wait while a compute entry is queued (a plain
   draw's no longer do, step 70); the measure line's
   queue depth and longest wait show the cost. A mesh pipeline's waves
   entry is a draw entry. The class is chosen where the job is queued, on
   the replay thread; nothing is added to the pipeline's creation.
   **The skip:** a dispatch refused only because its program is group
   shared (`ComputeGroupShared`), of a program the owner names in
   `ANACONDA_PARTIAL_WRITERS`, stales nothing even when its writes are
   not known (its tables not read whole, a descriptor the host did not
   write, the view heap, code writes not named):
   `ProgramWrites::PartlyUnknown`, `Writes::Skipped`. Later readers go
   ahead as if it wrote nothing. Each such dispatch counts
   `Hatch::GroupSharedPassSkipped` (`Executed::group_shared_skipped`); it
   is still counted refused and shown to the host. A `PartlyUnknown`
   program gets no view heap read, as an unknown one. Step 18's rule
   stays for a named program whose writes its tables name
   (`Writes::Partly`, counted per read). A program not named, a dispatch
   after a mark, and a named program refused for any other reason stale
   as before. By the owner's decision for the first mesh draw; the risk
   is wrong counts or lists and so missing or extra draws, not a fault.
   Off unless the switch names the pass. Deleted with the switch by the
   group form (LDS and the group barrier, compute replay plan C8, build
   step 5). Not handled: a made dispatch whose wave stopped still stales
   every buffer open when it ran, and refused work of unknown writes from
   other programs still stales every open buffer; either can leave a mesh
   argument stale.

   Proof: compiled and unit tested (the queue's class order and its ties;
   the skip, its count and each case that must still stale; the heap
   read; the hatch), each guard seen failing when removed (the class in
   the queue's rank, the refusal reason test, the count, the `Skipped`
   arm, the heap read's test), and clippy-clean for a Windows target. Not
   run on Windows CI, WARP or in the game; compile waits and draw
   refusals not measured.

29. Built, stops that leave mesh arguments stale (after the run of step
   28). The run left the mesh argument buffers stale by made compute
   dispatches whose waves stopped, and named only some of the stops.
   Four changes. **A stopped made dispatch stales only what it may
   write:** a stopped wave writes part of what its program may, so step
   18's rule for a refused dispatch holds. When a dispatch is made,
   replay computes its `Writes` with the same `writes_named` (its reason
   argument is now the one boolean it used); `Written::made` keeps only
   the open buffers `Writes::Named` names, every open buffer for
   `Writes::Unknown` as before, and `Partly` or `Skipped` (a group-shared
   program's, never made) as unknown. `stops_read` marks a kept buffer
   stale by unknown work only for a dispatch kept as unknown. Exact, no
   hatch. Limit: a program whose writes are unknown still stales every
   open buffer. **`v_bfrev_b32`:** S0 with its bits reversed, in the
   interpreter's lane-wise table and the prelude (`reversebits`).
   **A lane load's plain form:** with neither `offen` nor `idxen` every
   active lane reads at the instruction's own offset, range-checked as
   any load without `idxen`, as the stores already place it. The
   lowering needed no change. An SGPR offset on a load stays refused.
   **A scalar load's three causes, by name (evidence only):** a dword
   past the descriptor's bound is `SCALAR_PAST_BOUND`, an address not
   dword-aligned `SCALAR_UNALIGNED`, memory the wave was not given
   `NOT_GIVEN` as before, each dword in order, the bound first; the
   lowered `scalar_load` keeps the first failing dword's reason the same
   way. Lane loads and stores keep their names. The next run's stop
   lines say whether a scalar load's index is too large for its buffer
   or its buffer lies outside the dispatch's regions (a descriptor
   loaded off the view heap at a computed offset, which step 21 leaves
   open). What to build for it waits for that run: reading 0 past a
   bound is not established, and following such a descriptor is
   resolver work. Not built (until step 87): `image_load` and `image_store` in a compute
   program, which need images bound to the compute entry and the
   freshness of an image a dispatch wrote; a named writer of them stops
   staling the argument buffers by the first change.

   Proof: compiled and unit tested (a stopped named writer staling only
   what it names, none, stops not given, an unknown or group-shared kind
   staling every open buffer, through `Written` and through replay, each
   seen failing without the filter or the unknown flag; `v_bfrev_b32` in
   both encodings and from an inline constant; the plain load through a
   raw descriptor, a raw bound, a structured record and as a typed load,
   seen failing with the old check; each scalar cause and their order;
   the differential stop-name test seen failing with the old lowering,
   a corpus flow of the plain load on every world, and corpus flows of
   both scalar orders, so WARP compares them too; a check that the
   prelude defines every opcode function the lowering calls, seen failing
   without `v_bfrev_b32`), and clippy-clean for a Windows target. The HLSL is compiled only by FXC and run only on
   WARP on Windows CI; neither has run it. Not run in the game: the next
   run tells how many stopped dispatches still stale the argument
   buffers and which scalar-load cause each stop is. A stopped
   dispatch stales by bytes since step 47.

30. Built, large entries compiled with DXC (after the run of step 29).
   A compute entry of about 3 MB of HLSL (over two thousand block
   functions behind the `pc` switch) never got a pipeline: FXC did not
   finish it in 15 minutes at level 3, 1 or 0, and refuses the switch's
   assignment with optimization off, for small entries too. The same
   text, unchanged, compiles with DXC 1.9 for `cs_6_0` in 283 s at -O3
   and 34 s at -O0; an entry of 100 KB takes under a second with either.
   **The rule:** an entry whose HLSL is at least
   `ANACONDA_DXC_LEAST_BYTES` (1 MiB by default, 512 KiB since step 37;
   0 none, 1 every entry)
   is compiled by DXC at `-HV 2021 -O0 -Gis` (`-HV 2018` since step 137)
   for the 6.0 profile of its stage
   (`cs_6_0`, `vs_6_0`, `ps_6_0`, `gs_6_0`), into DXIL for the same root
   signatures; every other entry by FXC as before. The choice is made in
   `compiled`, by the text's length alone, so it is the same every run
   and both the compile workers and the in-line path follow it. In the
   compile queue an entry DXC will compile ranks as the shortest of its
   class: a replay run showed the large entry queued behind 546 FXC
   entries and still waiting after 390 s, so DXC never ran; the classes
   and the workers did not change. DXC is loaded at the first large
   entry queued, so its rank and its compile agree. `-O0` is the level
   that finishes soonest, and is exact: no hatch. **DXC is not linked and
   not shipped:** `dxcompiler.dll` is loaded at run time by full path,
   `dxil.dll` from the same folder before it, and `DxcCreateInstance` is
   called through the loaded address, so the host starts without them.
   The folder is `ANACONDA_DXC_DIR`, else the host's own folder, else the
   newest Windows SDK `bin\<version>\x64` that holds the file. After
   loading, a probe entry is compiled and its container's digest read: a
   container with no digest is unsigned, which the device refuses, so
   DXC then counts as not available, with the reason. Each compile runs
   on a thread of its own with a 64 MiB stack, with a compiler of its
   own. Without DXC a large entry is compiled by FXC as before and a line
   says so at its start; nothing is skipped, so nothing is counted. A DXC
   error is the entry's refusal. A device with no shader model 6.0 is
   logged once when the pipelines are made. A replay run showed why the
   pipeline must not be made on the replay thread: the driver did not
   finish a compute pipeline from about 2.8 MB of unoptimized DXIL in 6
   minutes, and no frame came after the call started. So a compute entry
   compiled aside gets its pipeline state made on the same compile
   worker, right after its code; the replay thread only receives it. A
   line is logged when the driver work starts for an entry DXC compiled,
   for a draw pipeline too. A compute entry with the same text as one
   still compiling shares its compile, so one stall holds one worker, and a
   line says so. Until step 76 it shared the job, the text was a key until
   its answer was first taken, so a later one compiled again, and a text
   whose answer was never taken stayed for the run (counted in the compiled
   key bytes); since then each has a job of its own and an answer is kept,
   no text. Limits: entries between
   100 KB and 1 MiB are not measured with either compiler; the GPU speed
   of unoptimized DXIL and the driver's time to make a pipeline from it
   (now on the "host pipeline made" line) are not measured; a draw
   pipeline is still made on the replay thread, but for those of step 105,
   and a mesh pipeline's compute pipeline was until step 55; with draw
   pipelines made at creation (`ANACONDA_DRAW_PIPELINES`), a draw pipeline from a large entry waits
   on the title's own thread, holding the lock the replay thread needs;
   a driver call that never returns holds one worker for
   the run; the in-line path (no compiles aside) still waits; whether the
   driver holds a lock that also blocks the replay thread's own pipelines
   is not known; DXIL leaves an unsigned divide by
   zero undefined where FXC's code gives all ones, and the prelude's
   guards rely on `||` not evaluating its right side, which HLSL 2021
   gives; the version is pinned with `-HV 2021` because a compiler whose
   default is older evaluates both sides, and a compiler that does not
   know 2021 fails the probe, so DXC then counts as not available (since
   step 137 it is pinned to 2018, and the guards no longer rely on it). Not built: a second compile at -O3 swapped in
   later; the whole corpus through DXC.

   Proof: compiled and unit tested (the threshold and its 0, the switch
   default, the profile map, the SDK version order, the folder order and
   the switch-only rule, the digest test; the threshold's 0, the numeric
   order and the switch-only rule each seen failing when removed; the
   harness's skip and require for DXC), and clippy-clean for a Windows
   target. The Windows code is type-checked only: not linked, and not
   run here. Written for Windows CI, which has not run them: the module
   not loaded before first use, a small entry through DXC signed and
   made into a WARP compute pipeline, a compiler error's message, and the
   lowered group pass leaving the same waves, memory and stops by both
   compilers and the interpreter (CI requires DXC, so these cannot pass
   by skipping; whether the hosted image has it is not checked). Not run
   in the game: the next run tells whether the large entry gets its
   pipeline, its compile and pipeline times, and the mesh draws made.
   The pipeline made on the worker and the shared job: compiled and unit
   tested here (the shared job, its answer for every asker, a stopped
   worker, and the text freed when done; the freeing seen failing when
   removed), clippy-clean for a Windows target; on WARP, in Windows CI
   only, a second program with the same entry gets its pipeline (that it
   shares the job is shown only by the unit tests); not run in the game.

31. Built, one function per instruction shape (after the planning of the
   large entry of step 30). That entry is about 3 MB of HLSL: one
   function and one `run` case per instruction, over two thousand, with
   their own lane loops, all inlined into one loop. Most of its cases
   differ from another only in their `u` literals: the registers, the
   stop numbers, where the wave goes next. **The form:** the lowering
   (`shape.rs`, pure text logic, linear in the text) keys each case by
   its text with comment lines dropped and each `u` literal a hole;
   `case` labels and numbers with no `u` (array sizes) stay in the key.
   Each key, a shape, is one function `shape_N(shape_pc, shape_first)`.
   Per hole over the shape's cases: the same value in all stays a
   literal; the dword plus the same number in all is written from
   `shape_pc`; any other is read from `static const uint shape_args[]`,
   from the case's first argument on. `static const uint2 shape_rows[]`
   gives each dword its shape (0 for none) and first argument, its
   disassembly as a comment, and a row 0 past the program; `run`
   switches on `shape_rows[min(pc, SHAPE_ROWS - 1u)].x`, not `pc`, so
   a dword with no instruction or past the program has no case and stops
   with `NO_CASE` as before. Shapes are numbered by their first dword, so
   the text is the same every run. Every entry has this form, small or
   large: a shape of one case is its old text. Each case runs the same
   statements with the same values, so steps, stops and their order are
   unchanged; nothing is skipped: no switch, no hatch. The float unit's
   second run calls the same shape at the same dword. **The route:** each
   entry's first line gives the entries of its shape tables and of its
   instructions' own tables, lane patterns and fetch tables
   (`shape_table_entries`). FXC puts a table indexed at run time in its
   immediate constant buffer, at most 4096 entries of one element each,
   so an entry with more than `FXC_SHAPE_ENTRIES` (3072, a quarter left
   for the prelude's fixed tables) goes to DXC, as one of at least
   `ANACONDA_DXC_LEAST_BYTES` does; 0 there still sends none. A
   synthetic program of 1,201 instructions (300 each of `v_add_f32`,
   `v_mul_f32`, `v_mov_b32`, `s_add_u32`) went from 1,554,202 to 194,477
   bytes in 5 shapes, about 95 KB of it the prelude; its tables hold
   6,302 entries, so it goes to DXC. Limits: the FXC table limit is the
   Direct3D limit, not measured on FXC; the large entry's compile and
   pipeline times with this form, and the GPU cost of reading the
   arguments from a table, are not measured; run time is otherwise as
   before (two dispatches per float instruction). **Only large programs
   share:** a shared function reads its registers at indices from the
   table, which FXC compiles to indexed temporaries, slower on the GPU,
   and on one pixel entry of a replay run FXC failed with an internal
   error ("source register relative index temp register ... uninitialized").
   So cases share a function only once their text is
   `SHARE_LEAST_BYTES` (1 MiB) or more (whole waves from 128 KiB, steps
   73 and 77; a vertex or pixel entry from 256 KiB, step 137; an entry given eight regions to read from the first byte,
   steps 86 and 93); below it each case keeps a
   function of its own with its literals, through the same rows table.
   In that run the large entry came to 436,555 chars, compiled by DXC in
   about 1 s, and its pipeline was made in about 2 s, where before the
   driver did not finish it. Not built: tables in a
   buffer in place of the immediate constant buffer (built for compute
   entries past 32 KiB of tables in step 36), merging the cases of
   a block, fusing `write_lanes` into the lane loop.

   Proof: compiled and unit tested (a round trip over every corpus
   program in the wave, lane and compute forms that puts each row's
   arguments back into its shape's text and compares with the case's
   text, the corpus included in the unit tests; two cases that differ in
   registers giving one shape, two rows and an argument per differing
   literal; a branch back as the dword less its distance; a label, an
   array size and a literal the same in all staying in the shape, the
   label rule seen failing when removed; comments out of the key and on
   the rows; a dword with no case reading row 0, the row past the end
   seen failing when removed; the numbering by first dword; a program of
   467 additions under 400 KB; the first line's count, a DPP lane table included; the route by the
   tables and its 0), and clippy-clean for a Windows target. Written for
   Windows CI, which has not run them: the program of many float and
   lane cases, its stop numbers read from the argument table, with the
   largest tables FXC is given, ending and stopped by
   a refusal, by FXC and by DXC, and one past those tables by DXC, each
   leaving the waves, memory, steps and stops by reason the interpreter
   leaves; the existing compares run the shaped form. Not run in the
   game: the next run tells the large entry's compile and pipeline times
   and the mesh draws made.

32. Built, a scalar load past its bound reads 0 (after the run of step
   31). A compute program stopped at an
   `s_buffer_load_dwordx2` with an SGPR offset, as `SCALAR_PAST_BOUND`,
   in every group of its dispatch. **The sources**, each read for
   behaviour only and restated here in this project's words (CREDITS.md
   lists them): the RDNA 2 ISA guide (30 November 2020), §7.2.1, has a
   scalar buffer read use only the descriptor's base address, stride and
   `num_records`, the stride only to form the bound and never the
   address; its §7.5 says the read is "not performed" for each dword out
   of range, checked per dword, and does not say what the SGPR then
   holds. The RDNA3 guide (15 August 2023) and the RDNA4 guide, §8.4.1,
   put the bound at `num_records` times the stride (`num_records` bytes
   when the stride is 0), a byte offset at or past it being out of
   range, and say that the out-of-range dwords of a load "return zero"
   while a partly out-of-range load's in-range dwords read as usual.
   The GCN3 guide (revision 1.1, August 2016), §7.2.3, clamps a strided
   load only when the offset is greater than the stride times
   `num_records`, one byte off RDNA3's at-or-past; Mesa states only the
   vector rule. **The rule:** for each dword of a scalar load through a
   descriptor, at byte `at = offset + 4 * i` with the bound `num_records`
   bytes (stride 0) or `num_records * stride`: at or past the bound, the
   dword reads 0 and no address is formed, so its alignment and memory
   are not checked; inside it, as before. That the check is per dword
   and that only base, stride and `num_records` count is the RDNA 2
   guide's own; the zero is the RDNA3 and RDNA4 guides' wording, which
   the RDNA 2 guide neither states nor contradicts ("not performed").
   Every dword is still read before any is written, and the one-dword
   form's lowering now commits the dword its loop read (`loaded[0]`), so
   the zero is what is written. The interpreter's
   `Buffer::scalar_dword_at` and the prelude's `buffer_past` hold it.
   **Still refused:** a dword that straddles a bound not a multiple of 4
   (`SCALAR_PAST_BOUND`, whose text now says so; the guides disagree
   there); an offset sum at or past 4 GiB (whether the console wraps it
   is not stated; the same refusal); a swizzled descriptor, a non-buffer
   type, or a bound over 32 bits (`DESCRIPTOR`); an in-range dword at an
   unaligned address (`SCALAR_UNALIGNED`) or in memory not given
   (`NOT_GIVEN`); a negative immediate offset. A pointer load has no
   bound and is unchanged. **The counter:** `Hatch::ScalarLoadPastBoundZero`,
   once per made compute dispatch of a program with a scalar load
   through a descriptor (`Lowered::past_bound_zero`, carried as
   `DepthPyramidAssumed` is), whether or not a dword was past: the
   lowered entry does not report the dwords it zero-filled, and counting
   them in the stops buffer is left as a shortcut. The interpreter counts
   each zero-filled dword (`Wave64::past_bound_zeroed`). Draw and mesh
   entries lower the same load and read the same zero, but nothing
   counts which draws did: every made draw already counts
   `ShaderApproximate` (a blanket count, not tied to this zero) and a
   mesh draw `MeshLaunchAssumed`, as before, and a draw that used to
   stop and count `ShaderStopped` now reads 0 with no count of its own.
   A draw-side flag is left for later. No switch.

   Proof: compiled and unit tested (all dwords past, two of four and one
   of two past, a stride's bound, an SGPR offset far past, a 4 GiB sum
   (also after a dword past, counting nothing) and a straddle refused,
   an unaligned base past the bound reading zeros, a dword not given
   before one past still stopping, the one-dword form writing 0, the
   count; the 4 GiB refusal and the replay count each seen failing when
   removed; the emitted text and the flag), corpus flows of a
   partly-past, an SGPR-past, a one-dword-past, a straddling and a
   4 GiB load (its first dword past the bound) checked on the
   interpreter everywhere,
   and clippy-clean for a Windows target. The HLSL is compiled only by
   FXC and run only on WARP on Windows CI, against the interpreter, for
   those flows; neither has run it here. Not run in the game, and not
   checked against the console: the next run's count and the mesh draws
   made say whether a zero is enough there.

33. Built, writes named by the slots a program stores through (after the
   run of step 32). A stopped made dispatch, or a refused one, staled
   every open buffer whenever any of the first eight descriptors of any
   table it binds failed step 18's test, even a slot the program only
   reads: a title-written typed descriptor, or an image view the host
   did not serve. **Write slots:** each buffer store of a compute
   program goes through a descriptor loaded whole off a table, or off
   the view heap's base, at a fixed offset. The slots those offsets fall
   in are the program's write slots: `writes_within_tables` returns
   them as one mask over every table and the heap (`Some(0)` for a
   program that writes no buffer), and `None` where it returned `false`,
   or for a store whose offset starts no slot (a host record starts its
   slot). The pipeline carries the mask (`write_slots`, 0 when its
   writes are not known). **Tested and named by slot:** a table read
   keeps the slots whose writes are not known (a buffer descriptor the
   host did not write, an unserved view creation naming the slot, a slot
   not read) and each slot's writable record's GPU-written buffers.
   `writes_through(mask)` is not known when the table was not read or a
   write slot is unknown, else the buffers the writable records in the
   write slots overlap. A dispatch's writes are known when every write
   slot it reads is known, and it may write only what those slots name;
   other slots are neither tested nor named. Every writable record still
   feeds the write targets. Exact under the two shortcuts already named
   (an image write writes no buffer; a descriptor copied from an
   unserved one is not followed); no switch, no hatch. **Evidence:** a
   stop kept as unknown logs `(stopped, writes unknown)` in place of
   `(stopped)`, through both stop paths, so a run tells a too-wide named
   write set from an unknown one with one grep. Limit: a write slot that
   holds no host record (a typed store through a title-written
   descriptor, an unserved view) still stales every open buffer; one
   mask serves every table, so a slot one table is stored through is
   tested in every table the program binds.

   Proof: compiled and unit tested (write slots of one store, of two
   stores and through the heap; no store giving an empty mask; an offset
   that starts no slot giving none, seen failing without the test; each
   former not-named case giving none; per-slot naming, mask 0, a
   title-written descriptor outside and inside the mask, an unserved
   creation in and out of a write slot, seen failing with the old
   whole-table test, a slot past those read, seen failing without it,
   an unread table for every mask; through replay, a stopped dispatch
   with write slot 4 and a title-written descriptor in slot 1 staling
   only what slot 4 names, seen failing without the mask, and with that
   descriptor in slot 4 every open buffer; the log's three texts and the
   unknown flag through both stop paths, seen failing with the flag
   forced to named), and clippy-clean for a Windows target. Not run in
   the game: the next run gives the counts of mesh draws made and of
   `MeshIndirectStale`, and the `(stopped, writes unknown)` lines for
   the mesh argument buffers.

34. Built, write slots kept per table (after the run of step 33). Step
    33's one mask was tested in every table a program binds, so a slot
    one table is stored through failed the dispatch when another table
    held a free-list link or a title-written descriptor there: a program
    whose store slots 0 and 1 are in table 1 stayed unknown for table
    0's slot 1, which it never stores through. **Per table:**
    `writes_within_tables` returns a mask for each table SGPR (0 for one
    no store goes through) or why not; `ComputeWrites::slots` puts each
    at its row's root parameter (`WriteSlots`, index 0 to 6, the view
    heap's at 7; two rows of one parameter share a mask; a store through
    a table of a later parameter keeps the writes unknown). The pipeline
    carries the array, and replay tests and names each table, and the
    heap's first records, by its own mask (`write_slots_of`). Every case
    that was unknown stays unknown; no switch, no hatch. A program that
    stores through a table of a parameter the list does not bind has
    writes that are not known, even when its other tables are read whole.
    A table bound past parameter 6 is tested with no slot when the
    program's writes are named, since a store through one would have kept
    them unknown, and with every slot otherwise. **Zero slots:**
    a store through a slot of eight zero dwords is named as writing
    nothing, which is exact: word 3 of 0 is `OOB_SELECT` 0 with a stride
    of 0 and `num_records` 0, so every index is out of range and every
    dword of the store is dropped, by the hardware and by the wave
    (tested). It is a miss only under step 33's named shortcut, zeros
    copied from a descriptor whose creation was not served, which is
    still checked first. **Evidence:** each logged compute program's
    launch line (the first programs, made ones and dumped ones, so a count
    of its reasons covers those only) ends with `write slots {table 1:
    0x3, heap: 0x1}` or `write slots not known: <why>` (rows not read, a
    root view row, a row kind not known, a store through a table past
    parameter 6, an instruction not decoded, a jump or call not
    followed, a flat or global or scalar write, a store through a
    descriptor not loaded whole off a table, a store at an offset, said,
    that starts no slot or lies past the bytes read), read off the work
    already done once a program. A program's `first made dispatch` line
    ends with the tables read at the execute, each descriptor's decode
    and raw dwords. Each followed buffer keeps the work that first left
    it stale since it was last opened (a refusal, named or of unknown
    writes, a stop, or work before its first record), cleared on a
    reopening; each `MeshIndirectStale` refusal is counted by that
    staler's kind, printed on the draws' refused-totals line as
    `MeshIndirectStale by first staler: ...`, and each mesh arguments
    buffer's first 32 distinct first stalers are logged once. First means
    first recorded: a stop is recorded when the host reads the stops,
    after any refusal recorded since the dispatch, so such a refusal can
    take the place of an earlier dispatch that stopped. Limit: a
    store through a slot past those read, or through a descriptor loaded
    at a computed offset, still stales every open buffer.

    Proof: compiled and unit tested (a mask for each of two tables, 0 for
    a table not stored through, a shared parameter, the last parameter
    kept and the one past it, each reason and its text; the pipeline's
    mask by index, the heap's and past those kept; through replay, a
    stopped dispatch storing through table 1 slot 1 with a title-written
    descriptor or a writable record in table 0 slot 1 staling only what
    table 1 slot 1 names, seen failing with the one mask, and with the
    title's descriptor in table 1 slot 1 every open buffer, and with
    table 1 not bound every open buffer, seen failing without the check;
    a table past those kept tested with no slot for named writes, seen
    failing with every slot; a store
    through an all-zero descriptor writing nothing; the first staler kept
    against later ones, seen failing when replaced, cleared on a
    reopening, and checked against the old walk over random sequences; a
    stale mesh argument shown and counted by its first staler; the
    tally's and the tables' texts), and clippy-clean for a Windows
    target. Not run in the game: the next run gives the counts of mesh
    draws made, of `MeshIndirectStale` and of refusals of unknown and
    named writes, the whole `MeshIndirectStale by first staler` tally,
    and the write slots and first made dispatch lines of each program
    still logged `(stopped, writes unknown)`.

35. Built, the group-shared form (after the run of step 34). A compute
    program whose waves share LDS or wait at `s_barrier`, or whose group
    is more than one wave, was refused `ComputeGroupShared` and its
    dispatches never made. **Form:** one host thread still runs one
    guest group (`[numthreads(1, 1, 1)]`), and now runs each of its waves
    in turn, from barrier to barrier, as the interpreter's
    `anaconda_wave::group::Group` runs them: each wave still running, in
    ascending order, runs until it ends, stops or has run a barrier; then
    the waves at a barrier go on, until none is left running. A wave that
    ended or stopped is not waited for, and the step limit is each
    wave's own. The group's LDS is a `groupshared` array, private to the
    guest group with one thread a host group, so no host sync intrinsic
    is used. One fixed schedule on both sides: the lowered form matches
    the interpreter bit for bit even for a program that races between
    barriers. A group of up to four waves (`COMPUTE_GROUP_WAVES`; sixteen
    since step 133) is made; a larger one is refused `GroupShared`.
    **Launch:** wave `w` of a group gets EXEC from the threads left for
    it and `v0 = 64 * w + lane` (`compute::launch_wave`), under the
    assumed launch `ComputeLaunchAssumed` already counts; its state is
    `x * waves + w` in the `waves` buffer, which the host sizes by
    `waves_a_group`. **LDS instructions:** the seven a group-shared
    program was seen to use, `ds_write_b32`, `ds_write2_b32`,
    `ds_write2st64_b32`, `ds_read_b32`, `ds_read2_b32`,
    `ds_read2st64_b32` and `ds_or_b32` (no return), each lane in
    ascending order, every lane's places checked first; a read reads
    every lane before it writes a destination. **Refused by name:** an
    address not a multiple of 4 (`lds::UNALIGNED`), at or past the LDS
    size, the sum taken wide (`PAST_SIZE`), a read of a dword no wave of
    the group wrote (`UNWRITTEN`, from a written bit a dword kept on both
    sides, so the lowered form refuses it too, where the plan let it read
    what the host left), a `ds_write2*` with equal offsets
    (`SAME_OFFSETS`, whatever the wave holds), `gds`, and every other
    `ds_*` opcode. Outside a group every LDS access and a writable wave's
    barrier stay refused as before. Two lanes of one write meeting at a
    dword write in lane order, counted as stores are. **LDS size:** no
    container field is known, so 32 KiB, the most a D3D compute shader
    declares, is assumed; each made dispatch of a program that uses its
    LDS counts `Hatch::LdsSizeAssumed`. **Evidence (L0):** the launch
    line logs the `PSV0` runtime info past the threads; the stage record
    and the whole part are in the survey's evidence line. A program with
    neither LDS nor a barrier in a group of one wave lowers to the same
    text as before (pinned by digest), so its entries and compiled caches
    do not change. A group-shared program's `Lowered::hlsl`, one wave a
    thread with no barrier resumed, is not used: its dispatches run
    through `compute_waves`. The corpus runs it, and a wave it leaves at a
    barrier reads as the interpreter's refusal of a barrier in a wave
    alone that may write (`Lowered::outcome`). `ANACONDA_PARTIAL_WRITERS` and
    `GroupSharedPassSkipped` stay for groups past those waves, deleted in
    the step after a run shows the hatch at 0.

    Proof: compiled and unit tested (each of the seven forms with its
    encoding from the disassembly, the read into its own address
    register, the `st64` scale, each refusal changing nothing, the lane
    order count, refusals outside a group; group runs of one, two and two
    and a partial wave, an exchange that fails without its barrier, the
    flag pattern that reads short without the second barrier, a wave
    that ends or stops while another waits, the step limit per wave, and
    memory a wave stores seen by the other after the barrier; the
    lowering's text, refusals in the interpreter's order, the group entry
    and the pinned entries; container entries of one to four waves and
    the refusal past them; replay's and the queue's count), corpus group
    programs checked on the interpreter (the exchange, the flags, the
    two-offset forms ending at a read whose address carries past 32 bits,
    and one wave waiting while the others stop at an unaligned or
    unwritten read, also at a step limit met as it goes on from the
    barrier), and clippy-clean for a Windows
    target. The WARP passes of the group programs in both lowerings by
    FXC and DXC, against `Group::run`, and a two-wave dispatch through
    the resolver, run only in Windows CI: neither compiled nor run here.
    Not run in the game: the next run's hatch counts, and whether the
    desktop driver makes the group entries, say whether the form holds.
36. Built, large shape tables read from buffers (after the run of
    step 34). Its gate has since passed on hardware: the driver refuses a
    compute pipeline whose `static const` arrays sum past 65,536 bytes
    (one array of 16,384 dwords is made, of 16,385 refused, two of
    48,000 bytes refused), and makes the entry with its tables in a
    buffer; in the game every entry it had refused was then made. Some compute programs got no host pipeline: the driver refused
    `CreateComputePipelineState` with `E_OUTOFMEMORY` for their
    DXC-compiled `cs_6_0` entries, with video and system memory far from
    full, and `-O3` (about a quarter less DXIL) changed nothing. Over the DXC
    compute entries of one run, the bytes of `static const` arrays split
    the made from the refused exactly: every made entry held under
    64 KiB of them, every refused one more, each refused one with one
    array over 64 KiB; HLSL length, DXIL size and entry count did not
    split them. **Hypothesis, not verified:** the driver keeps a shader's
    constant arrays in a bank of about 64 KiB and reports a larger one as
    out of memory; whether the cap is per array or in total is not known.
    **The rule:** a compute entry whose shape tables hold more than
    `STATIC_SHAPE_BYTES` (32 KiB, 8 bytes a row and 4 an argument, half
    the suspected cap so the prelude's 1,328 bytes and moderate
    instruction tables keep a static entry far from it) declares them as
    `StructuredBuffer<uint2> shape_rows` at t5 and
    `StructuredBuffer<uint> shape_args` at t6 (none with no arguments)
    in place of the arrays; the reads, the shape functions and `run` are
    the same text. `shape::shaped` decides the form in one place.
    `Lowered::shape_image` gives the values, rows then arguments, handed
    through `ComputeEntry` and `ComputeProgram` (until step 76 counted on
    the replay measure line as shape table bytes until the host took them); the
    host uploads them once per program to one upload-heap buffer
    (`ShapeTableBuffer`, a `shortcut:` until a default heap is shown to
    be needed), kept per program, not per text, as two programs of one
    text share a state, and binds it at compute root parameters 9 and 10,
    appended to the compute root signature (21 of 64 dwords). A root SRV
    has no size: the row read is clamped to `SHAPE_ROWS - 1u` and each
    case's arguments were appended for it, so every read is in range
    (tested). **Three forms:** FXC immediate constants (at most
    `FXC_SHAPE_ENTRIES`), DXC `static const` (over that, at most 32 KiB
    of shape tables) and DXC with buffers. Only compute entries buffer;
    lane, wave, mesh and draw entries keep static tables and would fail
    the same way past the cap (none seen; step 77 keeps sharing from
    taking a mesh pass's past it below 1 MiB of case text). The first
    line's count is the same in both forms, so the route to DXC does not
    move. **Not split
    arrays:** several arrays each under the cap help only if the cap is
    per array, and turn the hottest read into a chain of range tests.
    **Refused before FXC:** an entry whose tables are in buffers
    (`tables_in_buffers`, by its `shape_rows` declaration) is refused
    before FXC, without DXC or with `ANACONDA_DXC_LEAST_BYTES=0`: FXC
    would accept it and might never finish. Such an entry got no pipeline
    before either (its static tables were past FXC's; step 73's lower
    bound changes that, see its limits), so the result is the same,
    counted as any refused dispatch is; no switch, no hatch.
    Every static entry, of any stage, goes to FXC without DXC as before,
    however large its tables. **Evidence:** a refused
    compute pipeline's line ends with `(code of N bytes; tables: R rows
    and A args in buffers, S static entries)`. Limits: the cap is
    bracketed, not measured; a remade device cannot upload the tables
    again, as the api hands what lowers each entry over once, a
    limit older than this step; the instructions' own tables stay static
    and unbounded; the GPU cost of reading the tables from an upload
    heap is not measured.

    Proof: compiled and unit tested (both forms give the same functions
    and the image holds the static tables' values; the boundary at
    exactly `STATIC_SHAPE_BYTES`, seen failing with `>=`; no arguments,
    no `shape_args`; every row's arguments inside the image; only compute
    entries buffer, seen failing with the emitter's flag off; the entry
    carries the image through `compute_entry` and the api counts and
    releases its bytes; `fxc_takes` at FXC's limit, seen failing with
    `<`; `tables_in_buffers` true for a buffered entry only and false
    for a static one past FXC's tables, seen failing both with the
    declaration misspelt and with `fxc_takes` added), and clippy-clean for a Windows target. Written for Windows CI,
    which has not run them: on WARP, a many-instances program past the
    static bound running from buffers as the interpreter does, and a
    program with tables in buffers handed through the descriptions and
    dispatched by the recorder counting in the title region, skipped
    without DXC (the binds not yet seen failing when removed). Written for the PC, ignored and
    not run: the gate (`crates/d3d12/tests/dxc_tables.rs`, a work-folder
    entry with its tables edited into buffers by hand must get a
    pipeline on the hardware adapter) and the probe (synthetic entries
    with constant arrays of 32 KiB to 128 KiB, one line each, and a
    buffer case that must be made). Not run in the game: the next run
    tells whether the refused programs log `host pipeline made`, and the
    measure of the dispatch cost of programs made in both forms.
37. Built, SDWA on the integer-to-float conversions, the 24-bit multiply
    and a lower DXC threshold (after a run in which compute programs that
    use LDS got pipelines and dispatches). **SDWA conversions:** every
    wave of those programs stopped at `v_cvt_f32_u32_sdwa` with a
    `src0_sel:WORD_1` select, refused `Modifier("sdwa")`, because SDWA
    was taken only on lane-wise integer opcodes. `v_cvt_f32_u32` and
    `v_cvt_f32_i32` read an integer source (LLVM gives their SDWA form
    `sext`, not abs and neg), so `sdwa::SubDword::of` now takes them too
    (`sdwa::INTEGER_SOURCE_FLOATS`): the source's byte, word or dword is
    read zero- or sign-extended, as for an integer opcode, before the
    conversion, and the float result is placed in the destination's
    field with its unused bits padded, sign-extended or kept. The
    lowering reads the field before the float unit's input and places
    the float unit's value the same way. Every other float opcode with
    SDWA, a compare, an SDWA clamp or output modifier and a source abs
    or neg stay refused (the decoder dropped abs and neg bits on opcodes
    that take neither, these conversions among them; step 101 refuses
    them by name, and runs SDWA on an integer compare; step 112 runs
    it on two more conversions). Two
    parts rest on the ISA guide's field definitions, the same for every
    opcode, and not on hardware: a sign-extended field read by the
    unsigned conversion, and a float result written to part of a dword
    (as the integer opcodes' placement does). The stop seen uses
    neither: a word select, zero-extended, into a whole dword. **24-bit multiply:** `v_mul_u32_u24` (the low 32
    bits of the product of the sources' low 24 bits), the next opcode
    those programs reach that was refused, runs in the interpreter and
    the lowering. **DXC threshold:** those programs' HLSL is 0.88 to
    0.92 MB, under the 1 MiB default of `ANACONDA_DXC_LEAST_BYTES`, so
    FXC got them and did not finish in 600 s; with the threshold at
    500,000 bytes DXC compiled each in about 5.5 s. The default is now
    512 KiB (`DXC_LEAST_BYTES`). No switch is added and no hatch: the
    conversions that round are counted as before.

    Proof: compiled and unit tested (the conversions with a word select,
    a sign-extended byte select read as unsigned, a signed word, and a
    word destination over a kept word, worked out by hand, seen failing
    with the conversions refused SDWA, and an SDWA byte conversion still
    refused, seen failing with every float opcode taken; a conversion's
    SDWA clamp and omod refused, each seen failing without its check;
    the lowered conversion's select and placement in the draw, lane and
    both compute forms, seen failing without the placement; the 24-bit multiply in both encodings and at
    its edges, seen failing without its table entry; the threshold and
    its switch default), and clippy-clean for a Windows target. The new
    interpreter lines join the differential corpus, whose floor is now
    the 684 lines it reads, so Windows CI runs them on WARP; not run
    here. Every distinct instruction form of the
    three programs, assembled apart from the title and checked one by
    one against the interpreter and the compute lowering, is run or
    lowered but for the LDS instructions and `s_barrier` in a compute
    wave (step 35's). Not run in the game: the next run says whether
    those programs' waves get past the conversion, and which value or
    instruction stops them next.

38. Built, a table slot of zeros read as a buffer of no bytes (after a
    run in which a compute program's dispatches were refused
    `ComputeDescriptor` for root table 0 slot 0 holding eight zero
    dwords, a slot its survey does not list as read as no buffer, and
    that refusal, as the first staler of the mesh argument buffers, kept
    them stale about 700,000 times). **The rule:** a slot of eight zero
    dwords is a V# of base 0 and `num_records` 0 whose word 3 of 0 is
    `OOB_SELECT` 0 with a stride of 0, so every index is out of range:
    every dword a lane load reads through it is 0 (each channel select
    is 0) and every dword a store writes is dropped (the RDNA 1.0 ISA
    guide's §8.1.5.1 "Range Checking" and Mesa's gfx10 rules, as the
    wave already reads them; step 34 named such a store as writing
    nothing). So `dispatch_buffers` passes such a slot over: it names no
    buffer and needs no region, and the lowered program reads the zeros
    off the table as the interpreter does. No host view is made for it:
    a compute program reads its buffers' descriptors from title memory,
    not from host views. Only all eight dwords zero qualify (step 40
    widens this to any V# of no records); any other descriptor the host
    did not write is still refused, and so are zeros
    in a slot that a view creation of any kind the host did not serve
    last named (`TableRead::unserved_slots`), as the title's GPU uses a
    view there that the zeros do not name. Buffer and shader-resource
    view creations are now noted for this by their descriptor
    (`WriteTargets::read_view_created`), apart from the unordered-access
    ones step 18 notes, so what is known to be written through a table
    does not change. Writes through the slot are named as nothing, as in
    step 34, so a made dispatch stales nothing through it. Exact by the
    ISA once the zeros are known to be the title's own, so no hatch and
    no switch; it is a miss only under step 18's named shortcut (zeros
    copied from an unserved descriptor are not followed). Two forms
    through such a slot still stop the wave, counted, as before this
    step for any slot: a typed load from the descriptor's format, as
    format 0 is no format the interpreter reads (`FORMAT`), and an
    atomic with `glc`, whose out-of-range return is not given
    (`ATOMIC_RETURN`). **Evidence:** a draw or dispatch refused
    `Arguments` now logs, once for each subject and cause, which check
    refused it: `compute program N: arguments refused: <cause>` (or
    `description N: ...` for a draw), the cause one of a pass's wave
    count or its wave states' bytes past 64 bits, a waves buffer that
    cannot be made (whose device error is still its own line), or no
    room in the launch or stops ring (`said::ArgumentsRefusal`).

    Proof: compiled and unit tested (a slot of zeros taken as no buffer
    beside a host record, seen failing without the check; zeros an
    unserved unordered-access, buffer or shader-resource view creation
    named still refused, seen failing without that test; a failed buffer
    view creation noted unserved and a served one clearing it, seen
    failing without the note; one nonzero dword still refused; lane
    loads through an all-zero descriptor reading 0 in the interpreter,
    and a typed load or returning atomic through one refused; the
    arguments lines once for each subject and cause, and their texts),
    and
    clippy-clean for a Windows target. A corpus flow of lane loads
    through an all-zero descriptor lowers here; it is run against the
    interpreter only on WARP on Windows CI, not here. Not run in the
    game: the next run says whether that program's dispatches are made,
    whether the mesh argument buffers stop being staled by it, and what
    refuses or stops them next.
39. Built, compile throughput: where the compile workers' time goes, and
    what a mesh draw waits on first. **Worker time (measure only):** the
    compile workers report each stage they enter to a headless tally
    under the queue's lock (`compile_queue::WorkerTimes`): lowering (since
    step 76), FXC, DXC, the driver's pipeline state (a compute one, and
    since step 105 a graphics one), and idle, each with its count, total and
    longest, and the stage each worker is in now and since when, so a compile or driver call that never ends shows while it
    lasts. The queue says its depth by class and compiler
    (`CompileQueue::counts`; whether DXC compiles an entry is kept beside
    its length, and the rank reads it as before). The measure line's
    `CompileCounts` carries these, with the draw pipelines' counts: "no
    host pipeline" lines, compute entries compiled again after their
    first answer was taken (until step 76, which keeps each answer), the
    graphics pipeline states made (`draw driver`, on the replay thread
    alone until step 105),
    and the compute programs refused for stale indirect arguments that
    replay never asked a pipeline for. An FXC entry of 64 KiB or more
    (`FXC_START_LOGGED_BYTES`) gets a line when it starts, as a DXC one
    does, and every compute pipeline state's line names its code's
    bytes. No switch and no hatch: nothing is skipped or changes order.
    Not built: a count of queued entries not asked for lately, which
    needs a frame number the draw pipelines do not have; nothing reads
    it until a rank by recent demand is planned.

    **Urgent rank:** a mesh draw refused for stale arguments waits on
    every program that left them stale, but a buffer keeps only its
    first staler, so each next one showed only after the one before it
    was made, one compile after another. The replay now watches every
    mesh arguments buffer a draw was refused stale on, and marks urgent
    (`urgent::UrgentMarks`, once each) every program refused while
    staling a watched buffer (`Host::staled`), every program refused
    with unknown writes once any buffer is watched
    (`Host::staled_every_open`), a refused first staler, and the draw's
    mesh pipeline: `Host::mesh_indirect_stale` now carries its
    description. A mark goes to the resolver (`Resolve::urgent_compute`,
    `Resolve::urgent_pipeline`), which starts the compile if it is new
    (a program whose dispatches are refused for stale arguments, or a
    mesh pipeline whose draws are, was never queued before) and sets
    its entries' `compile_queue::Urgent` flag; only when compiling
    aside, as otherwise it would compile on the replay thread. The
    queue ranks urgent entries first, then as before, read each time a
    job is taken, so it is a list walked at each take, not a heap. With
    nothing urgent the order is the same every run, as before; when an
    entry turns urgent depends on the frame that refused it. No switch
    and no hatch: every entry is still compiled, some sooner. The
    measure line counts urgent marks, the marks that flagged an entry
    still compiling, the urgent entries queued, the compiles a mark
    started, and the mesh pipelines drawn from stale
    arguments that were never asked for. Not built: marking the
    programs whose own indirect arguments a non-urgent program staled
    (the link one step further back), until a run's counts show it is
    needed. Mesh draws still also wait on the `ComputeDescriptor` and
    `ComputeUndescribed` refusals, which no compile order fixes.

    **Worker count:** `ANACONDA_COMPILE_WORKERS` (performance, default
    0) sets how many compile workers start: 0 keeps the rule, half the
    cores from 1 to 4 (`COMPILE_WORKERS_MAX`), any other count is taken
    up to the number of cores (`compile_queue::workers`). A line says
    the count at the first entry compiled aside. The default and the cap
    are unchanged until runs at several counts compare pipelines made,
    "no host pipeline" lines and resident memory; a failed pipeline
    state is kept for the run, so a count that loses one to memory is
    not a candidate. Not built: compile lanes and a two-stage driver
    job, each waiting on the worker time this step measures.

    Proof: compiled and unit tested (the stage tally on a fake clock,
    with the time in a stage now seen failing without it; the queue's
    split by class and compiler; a DXC entry ranked as the shortest; the
    same text compiled again, seen failing without the count; the
    measure fragment; an urgent entry taken first, one marked once
    queued taken next, the old rank among urgent ones and with none
    urgent, the first three seen failing without the urgent term; a
    staler of a watched buffer marked once, one of an unwatched buffer
    not, seen failing without the watch check, an every-open staler and
    the first staler of a buffer watched late marked; a mesh dispatch
    refused stale shows its pipeline's description, none when no
    described mesh pipeline is bound; the worker count at 0, 1, past the
    cap and past the cores, seen failing without the clamp to the
    cores), and clippy-clean for a Windows target. Written for WARP in
    Windows CI, not run here: a resolver shared behind an `Arc` is
    handed its urgent marks, and a mark before any dispatch starts a
    compute entry and flags it, while a mark of a program with no entry
    or a made one flags nothing. Not run in the game.

40. Built, a table slot of no records read as a buffer of no bytes,
    whatever its base (after a run in which a compute program's
    dispatches were refused `ComputeDescriptor`, "holds no view the host
    made", for a named slot whose first dword was a small nonzero value
    and whose other seven were zero: step 38 passed over only eight
    zeros). **The rule:** a buffer access reads only the slot's first
    four dwords, the V#, and word 2 is `num_records`. With
    `num_records` 0 every access is out of range, whatever the base, the
    stride and `OOB_SELECT` (the RDNA 1.0 ISA guide's §8.1.5.1 "Range
    Checking" and Mesa's gfx10 rules in `src/amd/common/ac_descriptors.c`,
    as `anaconda_wave::memory` reads them): `OOB_SELECT` 0 is out when
    the index is at or past `num_records` or the offset at or past the
    stride, 1 when the index is at or past `num_records`, 3 (raw) when
    the offset is at or past `num_records` bytes, and 2 when
    `num_records` is 0. Every index and offset is at or past 0, with a
    stride or without, and a lane access without `idxen` is record 0. So
    every load through it reads 0 where its channel selects are 0, and
    every store and atomic without `glc` is dropped. `dispatch_buffers` now
    passes over a named slot whose first four dwords are a buffer
    descriptor of `num_records` 0 (`ReadDescriptor::names_no_bytes`:
    word 3's type 0, not swizzled), whatever dwords 4 to 7 hold; eight
    zeros are one such slot. Still refused: a slot whose dwords give
    records and that the host did not write, dwords that are not a
    buffer descriptor (swizzled, or an image's type) though their word
    2 is 0, and such a slot that a view creation the host did not serve
    last named (`TableRead::unserved_slots`), as step 38 refuses zeros
    there. The write-slot check of steps 33 and 34 takes the same
    predicate (`ReadDescriptor::writes_known`), so a made dispatch that
    stores only through such a slot stales nothing through it. The
    interpreter already gave this: it range-checks before it forms an
    address, so a base outside its memory is never read; the lowered
    program's `indexed_at` and `typed_at` do the same and drop or zero
    the dword before `mem_dword` or `mem_place` is used. What the wave
    refuses by name still stops it, counted, through such a slot:
    `OOB_SELECT` 2, 3 with a stride (`OOB_MODE`), `FORMAT` for a typed
    load of format 0, `ATOMIC_RETURN`, a channel select of 1
    (`SELECTS_ONE`), word 3's add-thread-id bit (`ADD_TID`), and a lane
    access without `idxen` through the exact raw shape (word 3
    `RAW_BOUNDED`, stride 0), a raw buffer of bound 0 refused
    `NOT_GIVEN` rather than read as 0. Passing the slot over only lets
    the dispatch reach them. **Why no hatch:** the slot may be a
    free-list link the title never meant as a buffer, but the console
    GPU reads exactly those four dwords as a V# when the program reads
    them, and with `num_records` 0 that V# reads 0 and writes nothing,
    so passing it over is what the hardware does, not an assumption.
    That holds only while the host's bytes are the console's, so the
    calls that fill a descriptor on the console and are not served here
    are noted too: device method 17 (a constant buffer view) by its
    handle as a read view, and each destination of method 24 (a simple
    descriptor copy) as an unordered-access view, since what it copies
    may be one (`view::note_unserved_fills`; a copy into no heap made
    here notes its first destination only, a named shortcut). A slot
    any of them last named is refused as step 38 refuses zeros there,
    and its stores are not known. Before this only methods 18, 19 and
    70 were noted, so a slot such a call filled on the console kept its
    old bytes here, a link among them, and would have been passed over
    silently.

    Proof: compiled and unit tested (a slot of no records with a nonzero
    base, with a stride, with `OOB_SELECT` 2 or 3, or with nonzero dwords
    past the V# passed over beside a host record, seen failing without
    the predicate; one record still refused; swizzled or image-typed
    dwords of no records still refused; such a slot an unserved
    unordered-access or buffer view creation named still refused; a
    write slot of no records known and naming nothing, with one record
    not known, seen failing without the predicate; interpreter lane
    loads, stores, an atomic without `glc` and a scalar load through
    a descriptor of no records with a base outside its memory reading 0
    and writing nothing, under `OOB_SELECT` 0 and 1 and with a stride;
    a corpus flow of the same stores and loads runs whole on every
    writable world leaving memory as it was; under `OOB_SELECT` 3 with
    a stride of 0 too, the load destinations seeded so a 0 shows they
    were written, and the raw shape refused without `idxen`; an
    unserved method 17 call and method 24 copy marking the slots they
    fill unserved, up to the heap's end, seen failing without the
    note), and clippy-clean for a
    Windows target. That flow lowers here as a compute program; it is
    compared with the interpreter only on WARP on Windows CI, not here.
    Not run in the game: the next run says whether that program's
    dispatches are made and what refuses or stops them next.

41. Built, every table slot a compute program's launch rows name is read
    and checked (after a run in which programs whose rows name slots far
    past the first eight of a table were made and stopped at a load
    through a slot never read, or through a buffer no region was opened
    for). **The read:** the queue read the first eight
    descriptors of each table. It now reads each compute table as far as
    the most any dispatch of the list wants of that handle: every slot
    the program's rows name (`ProgramSlots::slots_named`, the highest
    slot plus one, from the rows `compute_writes` already parses, for
    every root parameter a table can be bound at, not only the seven
    whose write slots are kept), at
    least eight and at most `SLOTS_READ_MOST`, 256 (8 KiB a table; 512
    since step 135); a program naming a slot past that is logged once and
    the slot stays unread. The view heap's first records, graphics tables
    and a program
    with no entry keep eight. The read takes the longest readable prefix
    of whole descriptors (`TitlePages::read_prefix`), so a table near the
    end of its commit is read up to the end instead of being lost whole;
    a slot past the prefix is not read. The program's slots ride on the
    recording by program number (`Recording::program_slots`), not in the
    bind, so a `Command` does not grow; `ComputePipeline` no longer holds
    its write slots. **The masks:** a table's slot masks are one 64-bit
    `SlotMask` (`anaconda_pipeline::launch`), so a store through slot 33
    is named; a store past slot 63 stays not known. Every mask bit at or
    past the descriptors read is unknown, so a store through heap record
    9 with eight read, or past a prefix, leaves the writes not known. The
    unserved slots are a sorted list, as any slot read may be named.
    **The check:** `dispatch_buffers` checks every named slot the same
    way, and a slot past the bytes read is refused by its slot; a slot
    the program reads no buffer from is passed over once its table was
    read, read that far or not. A slot
    that holds a V# the title wrote itself, with a bound, is now the
    buffer of the bytes it bounds (`BufferView::bounded`), unless an
    unserved view creation last named the slot; a bound of 0, as a handle
    number decodes, is a buffer of no bytes (step 40). That is what the
    console's wave reads, so no hatch; a made dispatch may store through
    it in place, within its regions, and replay takes its writes as not
    known. A slot past the first eight that holds an image's T# (or a
    swizzled buffer) is passed over with no region, as every slot past
    eight was before: a run showed programs whose survey of non-buffer
    slots cannot tell (it then names none) refused for an image in a
    slot past eight millions of times, where they were made before. Under
    eight such a slot was still refused until the survey named it; since
    step 83 it is passed over too.
    **Evidence:** the first dispatch of each program
    `ANACONDA_DUMP_COMPUTE` names that the host takes, made or refused,
    logs once each named buffer slot's dwords and the held commit of its
    buffer, the regions its tables, view heap and named buffers want
    folded with no cap (`regions_wanted`: a `PastMost` count stops at the
    first buffer past the most, so it does not size them), each span
    marked when its last byte lies in another commit (and, until step 80
    gave every table a region, how many of those regions hold a buffer or
    the first table), and each table's
    and the heap's commit with whether it is all committed and whether,
    open, it takes unordered access. Nothing is opened for these lines.
    No switch and no hatch. Not measured: the queue now reads and copies
    up to 256 descriptors a table (512 since step 135) at each execute; the
    `anaconda-measure` numbers before and after are owed from the next
    run. Expected: programs that were made and stopped
    may now be refused `Memory` `PastMost`, as more named buffers want
    regions than the three given; the counts move between
    `ShaderStopped` and the refusals. That is the evidence that sizes the
    regions, not a regression.

    Proof: compiled and unit tested (a slot mask's bounds; the slots
    named by parameter; a store through slot 8 and 33 named and through
    64 refused; a table of 40 read whole and a prefix leaving later slots
    unknown; an unserved slot found past the first eight; a heap store
    past the eight read not known, seen failing without the past-read
    bit; the most wanted of a handle kept, seen failing without it; a
    prefix read stopping at an unreadable page; named slots 8, 21 and 185
    giving their buffers, and a no-buffer slot past the bytes read
    passed over; a table read as far as its program's rows name at the
    execute, seen failing with the read held at eight; a title-written
    V# taken, and a bound of 0, an
    image's descriptor and an unserved one refused, the last seen failing
    without its check; a made dispatch storing through a title-written V#
    writing what is not known; the regions wanted fold, a straddling
    buffer marked; `Command` no
    larger than before), and clippy-clean for a Windows target. Not run
    in the game: the next run's evidence lines say how many regions each
    program wants, what its named slots hold, and whether its tables'
    commits can be given as regions.

42. Built, DXC compiles every entry by default (`ANACONDA_DXC_LEAST_BYTES`
    1, was 512 KiB, step 37). **Why:** with FXC on the entries under the
    threshold, a title run's compile workers spent most of their time on
    a few dozen FXC compiles, one of them minutes long, while the urgent
    entries the mesh arguments wait on sat in the queue behind them. A
    run with the switch at 1 compiled every entry with DXC with no
    compile error and no pipeline the driver refused, made more
    pipelines and more frames a second in the same time, and had no
    minutes-long compile. FXC stays the compiler where DXC is not found
    (the entry is then compiled by FXC, as before), and the switch at 0
    or at 524288 gives the old choices back to compare. A device with no
    shader model 6.0 gets no pipeline for a DXC entry, as before; its
    start line says so.

    Proof: compiled and unit tested (the threshold rule, the switch's
    default equal to the constant). Run in the game with the switch set
    to 1 before this change; the default itself is not yet run there.

43. Built, a compute dispatch whose launch names the view heap is given
    the heap's commit as a region (after a run in which programs stopped
    at their first scalar load, a heap record at an index a root
    constant gives, because the heap lay in no region given: below the
    table's, outside it). **The span:** slot 32 now records the
    CBV/SRV/UAV heap's start and its bytes, its descriptor count times
    their size at its creation (`ViewHeap`), in place of the start
    alone; a launch row still takes the start's low half. **The
    region:** after the first table's region, when the launch names the
    heap and the heap does not start in that region, the region opened
    at the heap's start is given second, before any named buffer's
    (`heap_region`, then `dispatch_regions` given both), through the
    same opener as the others (held, wholly committed, unordered access,
    under 4 GiB). `COMPUTE_REGIONS` stays 3: a buffer past them is
    refused `Memory` `PastMost` as before. **The check:** the wave widens
    the heap's 32-bit address against each region in order, so only the
    first region can serve a heap address before the heap's own. Before
    anything is opened: a heap starting at or above 4 GiB whose low half
    plus its bytes crosses 4 GiB is refused `HeapCarries`, held by the
    first region or not, since the wave's 64-bit sum carries into a high
    half that is not the heap's and is read as a true address (below
    4 GiB the carried sum is the true address, and the heap is given); a
    heap any of whose bytes, taken by their low half, land in the first
    region at an address not their own (`low_span_misreads`: the region
    moved by a whole nonzero number of 4 GiB meets the heap's span) is
    refused `Shadowed`, and one whose region cannot be opened is refused
    with the opener's reason, its line naming the view heap. A heap's
    span may run on past the region at its start: a title run showed a
    heap of more descriptors than its own commit holds, its span running
    through the commits after it that hold the table rings, the first
    table's among them. A heap byte in the first region there is that
    region's own byte, so it is not shadowed, and a record past the
    heap's commit is read from whichever given region holds it, or stops
    the wave, counted, as any load outside its regions does. (A first
    build refused both cases, as `Shadowed` and `HeapStraddles`; the run
    showed every program naming the heap refused so.) **Buffers:** a named buffer whose
    base has a high half of 0, read by its low half, that lands in a
    region given before the one that holds it, the heap's now among
    them, is refused `BufferShadowed`: `mem_place` takes the first
    region that gives an address, so a store there would land in the
    wrong bytes. Every refusal is `Memory`, counted and logged once a
    program and reason; the slot survey does not lift it.
    A later region whose low window holds the heap's low half is not a
    refusal: the heap's own region comes first. A draw's table check
    (`table_shadowed`) is the one-byte case of the same test, one
    helper. **Writes:** unchanged. A store through a descriptor loaded
    off the heap with its offset in a register is not named, so the
    program's writes are not known, as before; one test pins it.
    **Evidence:** the first made dispatch's line names the heap's
    region, or says the heap lies in region 0; step 41's regions-wanted
    line spans the heap's true bytes. No switch and no hatch: nothing is
    skipped or approximated. Not built: giving a region to the buffer a
    heap record names, which the host cannot know before the wave runs (a
    load through it in no region stops as any such load does); a later
    table's low half is not checked for aliasing (step 80 does); a
    read-only binding for the heap's region. The heap's region is bound as the
    others are, as written: the replay moves its commit to unordered
    access and back and may split the execute before it, though the wave
    only reads it, and the commit is opened during the execute even when
    the dispatch is then refused. Not measured: one more region opened
    for such dispatches, and the execute's `splits` count; the
    `anaconda-measure` numbers and `splits` before and after are owed
    from the next run. Expected: a program that names the heap
    and already filled three regions with its table and buffers, or
    whose heap cannot be given, moves from made to refused `Memory`; the
    next run's refusal counts by reason show how many.

    Proof: compiled and unit tested (a heap the first region holds opens
    nothing; a heap in its own commit given that region, or refused when
    it straddles or is not opened; a heap starting in the first region
    and running past it; a low half landing in the first region, one
    ending exactly at its base, one byte more, and a heap of no bytes; a
    heap above 4 GiB whose low half crosses it refused, held by the
    first region or not, and one below 4 GiB that crosses it given; a
    heap over 4 GiB; only a heap the launch names given a region; a
    later region whose low window holds the heap; a buffer below 4 GiB
    landing in an earlier region refused, and one clear of it, one held
    by the first region and one with a high half given; one buffer
    region fitting after the table's and the heap's and a second past
    the most; the regions wanted counting the heap's commit; slot 32's
    span; the refusal lines; a store through a heap record at a
    run-time index not known; the corpus program that loads such a
    record read by the interpreter, with the heap in its one memory, the
    case of a heap the first region holds; the guards of the heap and
    buffer checks each seen failing without them), and clippy-clean for
    a Windows target. Written for WARP in Windows CI, not run here: the
    heap in an allocation of its own, a record past the eight read on
    the CPU loaded at a root constant's index, the dword it names
    stored through table slot 0, counted made (a spare heap allocation
    is taken when the first falls where it would be refused); the same
    heap never committed refused `Memory`. A heap in a region of its own
    is loaded from only in those WARP tests. Not run in the game.
47. Built, indirect arguments stale by bytes, not by buffer (after a
    run in which every indirect dispatch of a GPU cull chain was refused
    `ComputeIndirectStale` and mesh draws stayed at 0). The title keeps a
    large per-frame ring buffer under one barrier address that holds
    descriptor tables, small GPU-written views each dispatch writes, and
    the chain's indirect arguments. `Written` kept staleness per barrier
    buffer, so any refused writer of any view in the ring (a pipeline
    still compiling, a memory refusal, an undescribed program, a marked
    list call, a program whose waves stopped with writes unknown) left
    every argument in it stale until the ring was opened again; most
    refused dispatches the log sampled named a writable view inside it.
    The arguments read nonzero and their producers' writes were there.
    The cull dispatch's own argument lies outside both views its table
    shows, where an earlier dispatch's view lies, so byte ranges do
    separate a producer from a bystander. **Named writes, exact:**
    `TableRead::slot_writes` keeps each writable view's first byte and
    length with each marked buffer it overlaps (`ViewWrite`, one per
    buffer for a view across two), from the same walk as before, and
    `writes_through` returns them. A refused dispatch, or a made one whose
    wave stopped, of `Writes::Named` leaves stale only those bytes in
    each open buffer, kept per buffer as disjoint ranges, each with the
    work that first left it stale (`StaleBytes`: an insert fills only the
    bytes not stale already and joins touching ranges of one staler). An
    argument is stale when one of its twelve bytes is; its first staler,
    which the mesh stale tally and the host line name, is that of its
    lowest stale byte, so it names the work that reached the argument's
    own bytes. A stale compute argument is shown and tallied as a mesh
    one is: `Host::mesh_indirect_stale` became `Host::indirect_stale`,
    which takes the kind, and `COMPUTE_STALE_BY` gives the dispatches'
    totals line a `ComputeIndirectStale by first staler` part; the host
    logs each compute arguments buffer's distinct first stalers once
    (`FirstStalings`). Only that first staler is marked urgent (step 39,
    `UrgentMarks::argument_stale`), for both kinds: `Host::staled` no
    longer marks every refused writer of a watched buffer, as most of
    them stale bytes no argument reads. The log says a stop of unknown
    writes left a buffer "written unknown", and a writer of unknown
    writes "ran with writes unknown over every open buffer", as under
    the default rule neither stales an argument. A reopening drops the
    ranges. A buffer holds at most 4096
    ranges; past it the buffer is stale whole until reopened, which
    refuses more, never less, so it is a counter, not a hatch. Its ranges
    are dropped then, so every argument in it names the staler that
    overflowed it as its first staler. The
    measure line adds `stale ranges N (most M), range caps hit K,
    reopenings R`: a ring that is not reopened each frame keeps an
    earlier frame's ranges over the bytes this frame's arguments reuse,
    so the next run should show the cap never hit and `most` well under
    4096; `reopenings` tells a ring never reopened from one opening of
    too many views. If the cap is hit, the next change is to join
    touching ranges of different stalers before falling back to whole.
    **Unknown writes, approximated:** work whose writes are not known
    (`Writes::Unknown`: a mark, a refused dispatch of unknown writes, a
    made one of unknown writes whose wave stopped, work before a buffer's
    first record) is taken to write only through the writable views its
    own tables showed the queue (`Writes::Unknown` carries them, from
    `TableRead::writes_seen`: every slot read, whatever the store mask).
    Those bytes become stale ranges as named ones do; every open buffer
    keeps only a mark that such work ran. An argument a writable view
    reaches, none of whose bytes is stale, is read past that mark and
    counts the new `Hatch::IndirectSeenPastUnknown`
    (`Written::seen_past_unknown`), as step 19's
    `Hatch::IndirectUnseenPastUnknown` counts an argument no view
    reaches. An undescribed program refused in command order has its
    tables read, so if it produces the argument its view over it stales
    the argument and it is the first staler the log names. Known wrong
    case: the argument's producer is refused after a mark, where no
    tables are read; the read then takes what an earlier frame left
    there, counted. `ANACONDA_UNKNOWN_STALES_ARGUMENTS=1` (a compare
    switch, deleted in design step 6 with the other indirect hatches)
    selects the old rule, under which such an argument is stale while
    the mark is set, to compare frames. It reaches the replayer through
    `Options`, `TitleHeaps::with_unknown_stales_arguments` and
    `Replayer::new`. **Limits:** `Writes::Partly` stays a mark on the
    whole buffer, so in a ring every argument reads `Partial` and counts
    `Hatch::ComputePartialWriter` more often, never refused; a writable
    view over the whole ring in any refused dispatch's table stales
    every ring argument again, and the first-staler line names it.
    Cost: a refusal of unknown writes, O(1) since step 20, now also
    inserts the views its tables showed; a repeat of the same views is
    lookups only. Not measured with `anaconda-measure`: the replay line
    and frame time before and after are owed from the next run. Nothing
    new runs on the title thread or where a compute entry is described.

    Proof: compiled and unit tested (the ranges against a per-byte model
    over seeded inserts, gap filling, joining, the top of the address
    space, no bytes, the cap; a refused writer staling only its views'
    bytes, each edge of a range against an argument's twelve bytes, a
    view in two buffers, the cap's whole-buffer fallback and its count, a
    reopening forgetting ranges and the whole mark, the first staler by
    the argument's own bytes, a stop staling its views only in their
    opening; unknown work staling only the views its tables showed, a
    seen argument read and counted past a mark, a stop and work before
    the first record, the old rule refusing it, and, over seeded mixed
    sequences, the old rule refusing exactly what the default refuses or
    reads past unknown work; through replay, a refused writer naming
    other bytes of the argument's buffer leaving a compute and a mesh
    argument fresh, one naming its bytes refusing both, an undescribed
    writer whose table shows the argument's view staling it, and a
    marked call read past and counted for both kinds, or refused under
    the switch; the range overlap, the gap fill, the cap, the reopen
    clear, the old-rule branch, the seen views and the opening check of
    the stops each seen failing when removed), and clippy-clean for a
    Windows target. Not run on Windows CI, WARP or in the game. The next
    run should show the mesh draws made, the `ComputeIndirectStale` and
    `MeshIndirectStale` counts, the stale tally by first staler, both
    past-unknown hatches, the new measure fields, and, for any cull
    argument still stale, the work whose view covers its bytes: the
    producer to serve. A run with the switch set compares frames if the
    cull output looks wrong.

48. Built, a named table slot whose buffer lies in no held commit is
    passed over with no region, not refused (after a run in which
    programs were refused `Memory`, "no region holds", for slots whose
    V# names a few records at an odd base above 4 GiB in no commit the
    host holds, while neighbouring slots held bare small integers: more
    likely a packed index than a buffer the program reads on the path it
    takes; that is an inference, the run does not say). **The rule:**
    after `dispatch_buffers`, `without_unheld` splits the named buffers,
    host records and title-written V#s alike: one is passed over when
    `Held::region_of` finds its **first byte** in no held commit (no
    host allocation tracked as GPU-visible; nothing is said of the
    bytes after) and its base has a high half other than 0. Otherwise
    nothing changes. An unheld base with a high half of 0 keeps the
    `Memory` refusal: the wave widens its low half against the given
    regions and could be served another region's bytes. One held lock
    serves every lookup and is let go before any region is opened; no
    pass over the program, nothing on `compute_entry` or a description
    path. **Why it is safe:** with no region for the slot, a program
    that never reads it gives what the console gives; one that does
    reads or writes outside its regions, `PLACE_NOT_GIVEN`, so the wave
    stops, counted `ShaderStopped`, and the dispatch's writes go stale:
    the fallback step 41 uses for `NotBuffer` slots past eight. Such a
    program was refused before, so the host wrote nothing; now it is
    made, may write other given regions of title memory in place before
    it stops, and those writes go stale too: partial writes new for
    these programs. An
    offset from an unheld base that lands truly inside a given region
    reads that region's own bytes at their true address, as the console
    does. Replay's write tracking (`writes_named`) does not use the
    resolver's buffer list, so no staling rule changes. **Not used to
    decide:** whether the title can read the pages (readable but unheld
    is CPU-only memory, or a commit the host failed to track, already
    counted `GpuMemoryNotTracked`; either way the access stops), and
    the descriptor's shape or the base's alignment (no guess). The view
    heap and the tables are not named buffers and keep their refusals.
    A commit freed between the lookup and the open is still refused
    `NotHeld`; one made in between is passed over for that dispatch
    only. **Counted:** `Hatch::SlotInNoCommitPassedOver`, once per
    passed-over slot of a made dispatch (`ComputeArguments::
    slots_passed_over`, the recorder, `Executed::slots_in_no_commit`,
    zeroed on a host failure, `count_hatches`); removed when a run shows
    what those slots hold and they are either given memory or shown
    never to be read. A hatch although step 41's pass-over has none:
    here the slot decodes as a buffer with bytes, and the host gives it
    no memory. **Switch:** `ANACONDA_UNHELD_SLOT_REFUSED`, a compare
    flag off by default, deleted in step 5: 1 refuses as before.
    **Evidence:** each program's first dispatch given arguments with a
    slot passed over logs the slots once (said after the resolver's last
    refusal, with its lock let go; the replayer may still refuse the
    dispatch), each with its span, whether the title wrote its V# or the
    host recorded it, and whether the title can read its pages; passed-
    over buffers get no readback. The pass-over covers host records too,
    which the evidence (A) did not separate from title-written V#s: an
    unheld host record more likely names a commit the host failed to
    track, which the program reads, so it costs a made-and-stopped
    dispatch where a refusal stood; the line tells the two apart.

    **A buffer that runs past the commit at its start stays refused**
    (`Straddles`; a run showed a buffer of many megabytes whose first
    byte lay in a 64 KiB commit), until step 127, which gives it a region
    for each commit, as far as eight hold it. A held region is one host
    allocation, and a heap is opened over one whole allocation; a wave
    region is one buffer at one root UAV, so two allocations cannot be one
    region.
    `XMemMapPhysicalPages` maps each run of consecutive page numbers as
    one view, so one allocation, however long; `XMemMapPhysicalPagesScatter`
    maps one 64 KiB page per view, so each page is its own allocation
    and its own held region, even when its neighbours are adjacent and
    consecutive in one section. The 64 KiB commit is therefore likely a
    scattered page, with other one-page views after it (an inference).
    Options looked at: (1) coalesce in `map_scatter`, mapping adjacent
    addresses backed by consecutive pages of one section as one view, so
    the run is one allocation and one region with no resolve change:
    the real fix, a later step, as it needs per-run bookkeeping, unmapping
    or renumbering one page out of a run (closing its GPU heap and
    mapping the rest again) on the title's thread with heaps open over
    it, and it helps only if the pages really are consecutive; (2) a
    region for each page: hundreds for one buffer, no; (3) a host copy
    of the span: against §2.1, megabytes copied both ways a dispatch,
    no; (4) give the first commit only and let reads past it stop: safe,
    but a program handed so large a buffer reads past its first page, so
    it buys made-and-stopped for refused at a GPU cost; not built.
    **Evidence for (1):** a dumped program's step 41 lines gain one:
    `straddling spans [...]`, each span that starts in a held commit and
    runs past it, walked by `covering` from commit end to commit end (at
    most `COVERING_COMMITS_MOST`), with how many commits, their
    shortest and longest, and contiguous to its end or the first byte
    in none. Owed: the api-side count of scatter slots that are adjacent
    with consecutive pages of one section, outside this step.

    Not measured: dispatches that were refused are now made, so more
    GPU work, more regions opened (opening makes a commit resident),
    perhaps more execute splits, and no survey for them (the refusal
    that asked for it is gone). `anaconda-measure` before and after is
    owed from the next run, with `SlotInNoCommitPassedOver`, `Memory`
    refusals, `ShaderStopped`, dispatches made and splits. Expected:
    such programs move from `Memory` to made, to their next refusal
    (`PastMost`, a straddle), or to made and stopped if they read the
    slot, which their stop names then say. **The trigger to turn on
    `ANACONDA_UNHELD_SLOT_REFUSED` or revert:** stops naming a load or
    store through a passed-over slot.

    Proof: compiled and unit tested (a buffer in a held commit kept, one
    in none above 4 GiB passed over, one in none below it kept, order
    kept, the high-half guard seen failing without it; three buffers
    filling the most regions plus an unheld one given their regions once
    split, refused `Open` without the split; the hatch's count and its
    zeroing on a host failure; the said-once key; the switch's default
    and registry kind; `covering` through two adjacent commits, to a
    gap, and stopped at its cap; the straddling line naming only spans
    past their first commit), and clippy-clean for a Windows target.
    A WARP test,
    `a_slot_in_no_held_commit_above_4_gib_is_passed_over_or_refused_by_the_switch`,
    runs the d3d12 wiring: a slot never stored
    through passed over, made, counted once, no stop; the slot stored
    through passed over, made, counted, stopped; with the switch,
    refused `Memory`, counted 0. Written and compiled for Windows, not
    yet run on WARP (CI on Windows runs it); not run in the game.

46. Built, a compute program's dispatches are given up to eight memory
    regions, by an eight-region entry made only for a program that asks
    for one. **Why:** a run refused dispatches `Memory` `PastMost`
    because their programs wanted five or six regions (tables' commits,
    the view heap's commit and buffer commits, past the three given); a
    refused dispatch stales what it writes. The first form of this step
    gave every compute entry eight regions. That about tripled FXC and
    DXC compile time, in a game run and in Windows CI (the WARP
    differential test of every writing program went past the job's
    limit), changed the text of every entry, draw and mesh entries
    included, and so left every driver cache cold, while most programs
    need three regions or fewer. **The count:** `COMPUTE_REGIONS_FIRST`
    is 3 and `COMPUTE_REGIONS` is 8; the count is a parameter of the
    compute lowering (`lower_compute` and `lower_compute_shared` give
    three, `lower_compute_wide` eight; `Lowered::memory_regions`).
    **The default entry:** the text from before this step, byte for
    byte: the compute entries' pinned digest is back to its old value,
    and a pin of a whole draw entry and mesh entry was computed with the
    old sources; prelude.hlsl is split into prelude.hlsl, regions.hlsl
    and prelude_rest.hlsl, whose concatenation is the old file, and
    `READ_MEMORY` is a constant again. Its compute root signature is the
    old one (eleven parameters, 21 dwords), which mesh passes' waves
    pipelines also used until step 86, and its launch block, like a draw's
    and, until then, a mesh pass's, ends after the third header as before. **The wide entry:**
    one `RWByteAddressBuffer` a region, `memory` and `memory1` at u1 and
    u2, then `memory2` to `memory7` at u4 to u9, after `stops`
    (`WRITABLE_MEMORY_REGISTERS`); their `memoryN_load` readers;
    `region_header`, `region_place` and `region_load`, one expression of
    a region's number each; `mem_dword` and `mem_place`
    (regions_wide.hlsl, the only prelude text kept twice until
    regions_read.hlsl, step 86; one text again since step 137) loop over
    `MEMORY_REGIONS` with `[unroll]`, the last region first, so the
    first region that gives an address wins; `region_load` reads each
    region but `n` at index 0, so a compiler that does not fold `n`
    reads no root view past its region; places `PLACE_REGION3` to
    `PLACE_REGION7`, and store, merge and atomic branches to every
    region. Its launch block holds the headers of the regions after the
    third after `LAUNCH_REGION2`; its root signature appends their UAVs
    after the shape tables' (`COMPUTE_WRITABLE_MEMORY_ROOTS`, pinned at
    compile time), 32 of 64 dwords with the table of learned commits
    (step 123). **On demand:** a dispatch is given
    at most its entry's regions. Refused `PastMost` at three after the
    slot survey (`wants_wider`), its line logged once as before, it
    starts the program's wide entry (`DrawPipelines::widen`): a compile
    worker lowers it from the dwords the host keeps for the survey and
    the threads the entry was made for (`compute_entry_wide`), never on
    the title's thread, compiles it and makes its pipeline, ranked by
    the default entry's text and urgent when a mesh draw marked the program.
    Meanwhile its dispatches that want more are refused
    `PipelineCompiling`; if it is not made they are refused `Memory`.
    The wide compile starts only once the default entry is made: a
    dispatch is refused `PipelineCompiling` for the default entry before
    its regions are attempted, so a widened program's two compiles run
    one after the other. Once made, a dispatch is given up to eight
    regions and runs on the wide entry only when given more than three
    (`entry_regions`) or a table of learned commits (step 123): a
    dispatch that fits in three keeps the default
    entry. Without compiles aside (tests) the
    wide entry is made in line and the dispatch attempted again. The
    wide state is kept per program, not per text. **No switch and no
    hatch:** nothing is skipped, forced or approximated that was not
    before; a refused dispatch is counted as it was. **Cost:** the
    default entry costs what it did before this step: same text, same
    bytecode, warm driver caches. The wide entry, over the shader
    crate's test corpus (821 programs, `compute_waves(64)`), is 76.7 MB
    of HLSL as default entries and 79.7 MB as wide ones, about 3.6 KB an
    entry more for any program size, and compiles about three times as long as its default entry; a widened
    program pays for both compiles, once, on a worker. A wide entry is
    ranked by its default entry's length and compiler, so at the DXC
    threshold it may be queued as an FXC job that DXC compiles; one
    below the threshold goes to FXC, where compile time is worst
    (sending every wide entry to DXC is decided after the next run's
    wide compile times). The measure line counts the programs widened
    (`widened`). Owed from the next run: that count, their wide compile
    times, and `anaconda-measure` before and after. **Not taken:** a loop over
    the headers that is not unrolled, with one switch for the load
    (fewer tests to compile, more run time; a candidate for the wide
    entry only if its compiles hurt: taken in step 137); a UAV array indexed with
    `NonUniformResourceIndex` (needs shader model 5.1, and the FXC
    profile is 5.0); sizing the wide entry by the slots a program names
    (the rows give only an upper bound, and each size is one more shape
    to prove on WARP).

    Proof: compiled and unit tested (the launch block of three and of
    eight regions; the default compute text with no region past the
    third and the wide one declaring and reaching the eighth in reads,
    places, stores and atomics; the two lowerings agreeing on stops,
    layout, shape tables and assumptions; `compute_entry_wide` equal to
    the wide lowering's entry and refusing what it refuses;
    `wants_wider`; `entry_regions`; `dispatch_regions` giving four to
    eight regions and refusing a ninth; a corpus program that reads the
    eighth region and writes it and the first, run by the interpreter;
    the table-stores program through three slots, its text, its
    lowering, its slot survey and its stores through each by the
    interpreter; the measure line's `widened`), every corpus
    program's draw, mesh and compute text compared with the text before
    this step and found identical, and clippy-clean for a Windows
    target. Written for WARP in Windows CI, not run here: the
    three-region writes on the default and the wide entry and the
    last-region program on the wide one, each region bound to its own
    view, compared with the interpreter; a dispatch through the resolver
    and the replay storing through buffers in three slots, each in its
    own commit, four regions after the survey, compiled in line: it is
    refused past three, the program is widened once, and the dispatch is
    made on the wide entry over the wide root signature; the same
    compiled aside: refused as compiling at the first dispatch past
    three after the default entry is made, made once the wide entry is,
    while a dispatch of the program within three is made on the default
    entry before and after; and the table with a buffer in each of
    eight slots, its unread slots passed over by the survey, widening
    nothing. The first form of these resolver tests stored through one
    slot, which the survey cut to two regions, so they never widened.
    Not run in the game.
49. Built, say what each mesh dispatch did (after a run with no mesh
    draw made and no log line that showed why). Logging and counters
    only: nothing replay makes or refuses changes, no switch is added,
    and nothing new runs on the title thread or where a compute entry is
    described (a first cut made the queue's argument log take only an x
    not 0; a run that never reads one then kept reading each indirect
    mesh argument on the title thread, so it was reverted). A count of 0 was counted nowhere apart:
    `Executed::mesh_indirect_empty` counts the indirect mesh dispatches
    of `indirect_empty`, assumed or not, and the draws' totals line ends
    `; indirect empty: mesh N, compute M`. The draw tallies merged draws
    and mesh dispatches: `Executed::mesh_direct_refused` and
    `mesh_indirect_refused` count mesh dispatches by reason, direct and
    indirect apart (also in `draws_refused`; a host failure refuses the
    made ones for `Host` by kind), each with its own totals line,
    `[graphics] replay: direct mesh dispatches refused so far N: ...` and
    `[graphics] replay: indirect mesh dispatches refused so far N: ...`.
    Replay shows the host each indirect mesh read whose x is not 0, with
    where, the counts, the bound mesh description and what became of it
    (`Host::mesh_read`, `MeshRead`: made, nothing to draw, or refused by
    reason); the host logs the first 32, `[graphics] replay: K of 32:
    indirect mesh read at 0x..: counts [x, y, z], description D, made`,
    and apart from them the first 32 whose counts were read after the GPU
    work that wrote them, `indirect mesh read at 0x.. after GPU work: ...`
    (step 123).
    The queue's own log of arguments read after a made dispatch still
    spends its 32 slots on cleared records, `[0, 1, 1]`; replay's mesh
    read line above is the one that shows an x. Under
    `ANACONDA_DUMP_COMPUTE`, after a dumped compute program's first made
    dispatch, each distinct buffer its tables name is summarized whole,
    up to 64 MiB from its start, after the first-eight line: `... buffer
    at 0x..: its 0x.. bytes: N of M dwords not 0, the first at dword I; R
    of T 32-byte records with x not 0, first [index:x ...] (read in U us)`
    (`list::evidence::BufferSummary`, at most eight listed; a record is
    the view's stride when it is structured in whole dwords of at least
    an argument's twelve bytes, else 32 bytes; since step 118 also the
    element of a typed read-only view, when it is 12 or 16 bytes). It is
    read one dword at a time in `Resolve::ran`, after the execute's fence
    wait, with the replay lock held, and keeps no copy; the time it took
    is on the line, as it has not been measured in a run.
    The resolver does not know which buffers are indirect arguments, so
    every buffer gets the record part. Under the same switch, when that
    dispatch's launch names the view heap, each root constant below the
    heap's record count is taken as a record index (once each, at most
    16, as which constants index the heap is not known), read in
    `Resolve::ran` too: `[graphics] resolve: compute program P: first
    made dispatch: view heap 0x..+0x.. records by root constant: [record
    I (root constant R[W]) [8 raw dwords] S; ...], K more not read
    (evidence)` (since step 104 `first made:`, and with no switch for a
    description's first made draw too), where S is `host record` (the host's
    view record
    exactly, `BufferView::from_descriptor`), `tag, not exact` (a record
    tag in its place but a field the host would not write), `null view`
    (since step 122) or `no tag` (such as a free-list link), and K counts the
    indexes that fit past
    the 16. Whether an unserved list call last
    named the record is not said: the resolver keeps no such record.
    The `host pipeline N: compiled ... made in T ms` line ends `, for
    description D`, or `, made at creation`. The measure line read the
    replayer's counts only when no execute held its lock, and said `busy`
    for list splits, GPU waits, buffers and pipelines otherwise; the
    replayer's counts are now copied after each execute
    (`TitleHeaps::replay_seen`, its sets copied only when they grew) and
    read from there, so those parts never say `busy`; `pipelines busy`
    and `key bytes busy` still mean a pipeline was being made. The copy is
    as of the last execute that returned: GPU waits are counted when the
    next execute settles, so they lag one execute, and in a stuck run the
    numbers are those of the last execute that finished, with nothing on
    the line to say so. The stale
    arguments line is spelled `Mesh arguments at` and `Compute arguments
    at` (the kind's name), capital first; no tool in the repository greps
    either spelling, so it is kept.

    Proof: compiled, unit tested (the mesh empty count by kind and after
    a host failure; mesh refusals apart from a draw's and by kind, marked
    ones included, and a host failure's by kind; only reads with an x
    shown, each outcome; the read's line; the summary all zero, one record
    past the old eight-dword window, x-only counting and the list's cap, a
    part record and a stride; the heap indexes that fit, once each, capped,
    and the count past the cap; a heap record's line in its three states;
    a host failure's direct mesh count saturating), and clippy-clean for a
    Windows target. Not run on Windows
    CI, WARP or in the game. The next run should show how many indirect
    mesh dispatches read 0, how many read an x and what refused them,
    whether the cull programs write anywhere in their buffers, and
    whether the heap records their constants index are the host's.
50. Built, a buffer view at an address is served over bytes it could not
    check readable, and an unserved one names the check that refused it
    (after a run in which a GPU cull chain read a view heap record, and
    records it points to, as buffer V#s at computed indexes: the record
    still held a free-list link, so every load read 0, every lane
    exited, no visible list or mesh count was written and mesh draws
    stayed 0; the only creation naming that record was a slot 70 call of
    frame 0, unserved). **What the code says:** the GPU is set before
    the title's first instruction and `replays_lists` is fixed when the
    title's heaps are built, so the replay gate did not refuse frame 0,
    and the run's log shows calls of the same slot at the same frames
    served. What is left
    is one of `made`'s checks: the form (`BufferView::checked`; a third
    call site, at load, was never read), the 64 KiB cap, or the bytes
    not readable when the view is made (reserved, committed later). The
    old line held only the descriptor, so neither the log nor the code
    tells them apart. **First change (log):** `made` is split into
    `described_view` (device, both descriptions, form) and
    `bytes_unchecked` (cap, readable), each naming its failure as a
    `Refused` value; `buffer_view_refusal` runs them again only when an
    unserved call is logged, so a served call costs what it did. The
    line gains the dwords of slot 70's resource and view descriptions
    (and of slot 18's description) and ends `, refused: <reason>`, one
    of `lists not replayed`, `not the device`, `resource description not
    readable`, `view description not readable`, `form not taken`, `past
    the cap`, `bytes not readable`, `descriptor not writable (all other
    checks pass now)` (since step 118 the checks run again for each
    unserved call, the view's form follows the reason, and the lines of
    methods 18 and 19 end so too, with reasons of their own). The reason
    is the checks run again after the call failed, not carried from it:
    the last one is what is left when all the others pass now, not an
    observed write failure, and memory that changed in between can make
    it name the wrong check.
    **The rule:** a slot 70 view whose descriptions pass
    `BufferView::checked` is served whether or not its bytes are past
    the cap or readable now. **Why it is safe:** no host code reads a
    view's bytes on the strength of the creation-time check. The replay
    maps the record's address to held commits when a dispatch uses it,
    and passes over, counts or refuses a buffer in none (step 48); the
    one CPU read checks held and readable itself, when it reads. The cap
    only bounded the cost of that check. On the console a view is an
    address and a size, and creation touches no memory. **Not chosen:**
    deferring a refused creation until its memory is committed (kept
    state, a hook on the hot commit path, and a late write into a
    descriptor the title may have copied or reused since; the record
    written at once travels with the title's copies), and checking the
    range is reserved (a region walk that adds nothing the use-time
    commit lookup does not check). Not a deferral, so no count of views
    served late. **Still refused:** not the device, a description not
    readable, any field `BufferView::checked` refuses (address 0 or past
    48 bits, bytes not whole dwords, elements not filling the buffer),
    and a descriptor that cannot be written. The write targets are as
    before: a served call clears its descriptor's unserved mark, an
    unserved one sets it. **Counted:** `Hatch::ViewOverUncheckedBytes`,
    once per view so served; the first 16 are logged as `frame N:
    buffer view <descriptor> made over bytes not checked readable:
    <address>+<bytes>, <why>`. Removed when a run shows each such view's
    buffer in a held commit at its first use. **Switch:**
    `ANACONDA_EARLY_VIEWS_REFUSED`, a compare flag off by default,
    deleted in step 5: 1 refuses as before; read only when a view fails
    the readable check. **The trigger to turn it on or revert:** stops
    naming a load through a slot whose record counted
    `ViewOverUncheckedBytes`, with no held commit ever appearing for
    it; or a dispatch refused at a buffer whose address is under 4 GiB
    and in no held commit, where that address is one a `made over bytes
    not checked readable` line printed (see Open).

    **Open:** if the next run's line says `form not taken` for the
    record, the change above does nothing for it; the description
    dwords in the same line give the load call site's form, and
    `BufferView::checked` is widened for exactly that form then, not
    guessed now. Slots 18 and 19 were refused at frame 0 for forms not
    taken (null resources, texture descriptions), not timing: not this
    step. A record reached only through a computed heap index has no
    named slot to give its buffer a region; if its commit is not among
    the dispatch's regions or in its table of learned commits (step 123)
    the wave stops, counted, and its stop names say so. A view over bytes
    under 4 GiB that are unreadable and in no
    held commit now leaves a record where before it left none; the
    replay keeps a buffer whose base has a high half of 0 when it drops
    unheld ones (`without_unheld`) and refuses the dispatch when no
    region opens at it, so such a record can refuse a whole dispatch.
    Not confirmed by a run, nor whether that dispatch was made before
    this step; the `made over bytes not checked readable` line prints the
    address, so the next run shows it. Not measured: more dispatches may
    be made; `anaconda-measure` before and after is owed from the next
    run, with
    `ViewOverUncheckedBytes`, the refusal reasons, mesh indirect counts
    and mesh draws.

    **Widened after the first run:** every unserved slot 70 line said
    `form not taken`, the record's call among them. Its view description
    is the raw form (R32 typeless, no stride, the raw flag, the first
    element 0, elements filling the width) with a console format code of
    0, which the raw form refused because the two call sites read first
    both set it. The code is kept in the record as given and nothing
    reads it: the stride alone tells raw from structured. So the raw form
    now takes any code; the structured form still takes only 0. Such a
    view is usually far past the cap, so it is served and counted as
    above.

    Proof: compiled and unit tested headless (each refusing input names
    its `Refused` value, the unchecked ones only with the switch; the
    line with both descriptions' dwords and the reason; a view past the
    cap and one over unreadable bytes refused with the switch, served,
    decoded and counted without it, the descriptor's unserved mark
    cleared; the count seen failing with the counting or the refusal
    removed; the logged line; the switch's default and registry kind),
    and clippy-clean for a Windows target. The Windows test
    `a_view_of_unmapped_bytes_is_served_and_counted` (now also: a view
    over unchecked bytes whose descriptor cannot be written is not
    served and not counted) compiles here and runs only in CI. The
    16-line cap on the logged line is not tested. Not run in the game.
51. Built, a mesh pipeline a dispatch is refused for compiles first
    (after a run in which no mesh draw was made: its pipelines' entries
    were queued as draw entries, and inside the urgent tier compute
    entries went first, so they waited behind an urgent compute queue
    that never emptied). The urgent mark is now a level,
    `compile_queue::Tier`, taken first to last: `MeshRefused`,
    `MeshStaler`, `Urgent` (step 39), `Rest`; `Queued::rank()` is
    `(tier, class, length, sequence)`, and a tier only rises
    (`Urgent::raise`). Nothing else in the order changes.
    `Recorder::mesh` serves direct and indirect mesh dispatches: one
    refused `PipelineCompiling` raises its description's entries still
    compiling to `MeshRefused`, once a description
    (`UrgentMarks::mesh_refused`, `refused_compiling` since step 70,
    which takes the refusal's reason), so
    the pipelines' lock is not taken at every refusal. A dispatch refused before its pipeline is asked for
    (`Barrier`, `Marked`) raises nothing. An indirect mesh dispatch
    refused stale raises its refused first staler's entry, and its wide
    entry, to `MeshStaler`; a compute dispatch's staler stays `Urgent`
    (`UrgentMarks::argument_stale` takes the `IndirectKind`). A program
    first marked `Urgent` and later seen as a mesh staler is raised once
    more, so `flagged` may count it twice; so may a description marked
    `Urgent` by a stale refusal and later raised to `MeshRefused`, so
    `flagged` can pass `marked`. Nothing is added on the title
    thread or where a compute entry or description is described. The
    two new tiers are opt-in: only `ANACONDA_MESH_TIERS=1` (performance
    switch, default off) keeps them above `Urgent`. Off, both are stored
    as `Urgent`: the old order as the compare switch
    `ANACONDA_MESH_TIERS_AS_URGENT=1` gave it, which is not quite the
    order before this step. A mesh dispatch refused while its pipeline
    compiles still raises the pipeline's entries to `Urgent` (they stayed
    at `Rest` before), and a program marked `Urgent` and later raised as
    a `MeshStaler` is flagged twice. The off state is the default in
    `DrawPipelines::new`, so any host that builds one gets it; the title
    host turns the tiers on only under the switch. Why off: with it on, the title's own hang watchdog ended the
    run in every run so far, likely because the waves' compute pipeline
    of a mesh pipeline is made on the replay thread (in
    `DrawPipelines::finish`) and more mesh pipelines are made in a run.
    Step 55 moved that create to a compile worker, and step 105 the
    graphics state's when it has a pixel entry; the tiers are still off.
    With it off, the wanted mesh pipeline counters and lines below stay on, so the old
    order's waits are measured the same way, and the queue's `wanted`
    reads 0, as no job is stored in a mesh tier. No hatch: nothing is skipped or approximated,
    the same jobs run in another order.
    Log lines: `[graphics] description D: a mesh dispatch is refused
    while it compiles: N entries still compiling go first (K wanted so
    far)`, then `[graphics] description D: wanted mesh pipeline made W ms
    after its first refusal` or `... not made after W ms: why`. The
    measure line's queue part ends `urgent U, wanted Q)`, `wanted`
    counting the jobs queued now in a mesh tier (`urgent` still counts
    every raised job, so it compares across runs, but not across step 70,
    which adds refused plain draws' entries), and after `started by
    a mark)` it says `wanted mesh pipelines P (made M, longest wait L ms,
    waiting W, longest so far X ms)`. "Made" is stamped when a dispatch
    next asks for the pipeline (`note_made`, inside `described`), not
    when its entries finish: `longest wait` holds the time to the next
    asking dispatch, and a description no dispatch asks for again stays
    in `waiting`, its `longest so far` growing.
    Left out: a running job is not pre-empted and no worker is kept for
    the new tiers, so a wanted entry waits for the next free worker; the
    graphics state and the waves' compute state were still made on the
    replay thread in `finish`, until steps 105 and 55. If the next run
    shows a long `longest wait` with `wanted` above 0, one worker that takes only the two new
    tiers is the follow-up.

    **A refused pipeline says why (after the first run):** a few wanted
    mesh pipelines, among them one an indirect dispatch with a nonzero
    count waited on, were refused by the driver with
    `E_INVALIDARG` and nothing else. With `ANACONDA_D3D12_DEBUG=1` the
    device has an info queue, so a refused graphics, depth-bounds or
    compute pipeline's line now ends `; debug layer: <messages>`, the
    error messages among the queue's last 8 (another thread's can be
    among them). Without the switch the line is as before.

    Proof: compiled, unit tested (a `MeshRefused` draw entry taken before
    urgent compute entries queued earlier, `MeshStaler` between them,
    seen failing with the tier taken out of the rank; a tier never falls;
    the switch's mapping and its registration; a description
    raised once; a mesh staler raised to `MeshStaler`, a compute one
    `Urgent`, an urgent program raised once and never lowered, seen
    failing with the mesh tier taken out; the tier reaching the resolver
    through the shared box; a refusal raised only while compiling, seen
    failing with the reason check taken out; the measure line), and
    clippy-clean for a Windows target. A WARP test (a pipeline raised to
    `MeshRefused` counted wanted and waiting once, then made with its
    wait, the same with the tiers off, `Urgent` alone not wanted)
    is compiled for Windows but not run here. Not checked by any test:
    a wide entry started after its program's mark gets the mark's tier,
    and the switch's mapping inside `DrawPipelines`. The
    per-refusal cost (one set insert on the replay thread, beside the
    refusal's log line) is not measured; read `GPU waits` and frame time
    in the next run. Not run on Windows CI, WARP or in the game. The
    turn to opt-in (`ANACONDA_MESH_TIERS`, which replaced the compare
    switch `ANACONDA_MESH_TIERS_AS_URGENT`) is compiled and unit tested
    (default off, on with 1, a performance switch, its banner line); the
    WARP test above now takes its tiers-off pass from `DrawPipelines::new`
    unchanged, so it also covers that default, but it is not run here.
    Not run on WARP or in the game.

52. Built, a compute dispatch is given the held commits the buffer of a
    view heap record at a root constant's index runs through (after a
    run in which step 49's evidence showed such a record to be a host
    record whose base is the first byte of the ring commit that already
    holds the tables, its bytes several times that commit, with loads
    through it at a register offset stopping some waves). **The rule:**
    on the replay thread, for a program whose launch names the view heap
    (`named_view_heap`), each root constant the launch rows give it
    (`SourceKind::Constants`: the first `count` values), below the heap's
    record count, is taken as a record index (`heap_indexes`, through
    step 49's `heap_records`: once each, at most 16). Each record is read
    once a dispatch, before any attempt (`title_dwords`, 32 bytes), and
    taken only when it is a host record exactly
    (`BufferView::from_descriptor`). A V# the title wrote there is not
    taken: for a table slot the host knows whether a view creation it
    did not serve last named it (step 41); for a heap record it keeps no
    such record. In each attempt, after the table's, the heap's and the
    named buffers' regions, `heap_record_regions` walks the record's
    span from its base: a byte a given region holds moves on to that
    region's end; otherwise the held commit there is opened
    (`writable_region`) and given (`OpenedFor::HeapRecord`). Each walk's
    end is kept (`WalkEnd`): the span's end, a base in no held commit, a
    later byte in none, a commit that cannot be opened or opened for
    unordered access, or the entry's regions full. A base with a high
    half of 0 that an earlier region would serve at another address gets
    no region. A commit the walk could not open is skipped for its next
    1024 tries (`RefusedOpens`), as an open that fails is not kept and
    each try checks every page of the allocation; why is said once a
    commit. **Never a refusal:** whatever is not given leaves the
    dispatch made as before; a load outside the regions stops the wave,
    counted `ShaderStopped`. **Wide entry:** a walk full at the default
    entry's three regions with a held commit still wanted starts the
    program's wide entry (`DrawPipelines::widen`); until it is made the
    dispatch runs on the default entry with what fits, never refused
    `PipelineCompiling` or `Memory` for it. Once it is made, the dispatch
    is attempted again with eight regions; if that attempt fails (title
    memory changed between them) the first attempt's result is kept. No shader text changes and no
    pass runs over the program; nothing runs on `compute_entry` or a
    description path.

    **What this step likely cannot reach:** the commit holding the
    record's base is region 0 already, so only loads past that commit
    gain. The load that stops every wave of one program goes through a
    descriptor an earlier load of eight dwords read out of memory at an
    offset computed from data; no root constant names its buffer, so no
    rule that reads records by root constant on the CPU can give it a
    region (an inference from the stop names and earlier disassembly
    notes, not read again). The likely next step: the wide prelude
    (`regions_wide.hlsl` then) reports the first address not given, and the
    resolver learns that commit per program for later dispatches; not
    designed here.

    **Cost per dispatch:** only for a program whose launch names the heap
    and gives it root constants: at most 16 record reads (each one held
    lock, one lookup, one page-state query, eight dword reads) and, for
    each attempt's walk, at most one held lookup per record plus one held
    lookup, one `inner` lock and one open per region given (each open of
    a commit already open is a lookup; one that failed is not tried
    again for 1024 tries). A record not taken is kept as its dwords and
    formatted only for the once-a-program line. No buffer is read. Not
    per dispatch: each program widened for this compiles its wide entry
    once, and each extra region is one more commit moved to unordered
    access and back around the dispatch, and may split the execute.
    `anaconda-measure` before and after is owed from the next run.

    **Counted:** `Hatch::HeapRecordPartlyGiven`, once per record of a
    made dispatch whose base is in held memory and whose span is not
    wholly given, a shadowed low-half base included
    (`ComputeArguments::heap_records`, the recorder,
    `Executed::heap_records_partly`, zeroed on a host failure,
    `count_hatches`); removed when adjacent pages of one section are one
    allocation (step 48, option 1) or a run shows no stop through such a
    buffer. Plain counts beside it: `Executed::heap_record_regions` and
    `Executed::heap_records_not_given` (no host record, not read, past
    the 16 read, or a base in no held commit: a constant that is no
    index may name such a record, so it is no hatch; a wave that loads
    there stops, counted). The run totals are summed only for executes
    whose list was submitted, as `Executed` counts them. **Switch:** `ANACONDA_HEAP_RECORDS_NOT_GIVEN`,
    a compare flag off by default, deleted in step 5: 1 gives no such
    region, as before. Turn it on, or revert, when frame time or execute
    splits rise against the run before with no stop removed, or when the
    spans run through hundreds of small commits.

    **Lines:** the first made line names `region N 0x..+0x.. from the heap
    record I (root constant R[W])`. Once a program, at its first made
    dispatch that found a host record: `[graphics] resolve: compute
    program P: heap record I (root constant R[W]) names 0x..+0x..:
    regions opened for it [...], given to its end | none given: an
    earlier region reads its low-half base | none given: its base is in
    no held commit | walk ended at 0x.., in no held commit | walk ended
    at 0x.., its commit not opened | walk ended at 0x.., the entry's
    regions full; its span runs through C held commits, shortest S,
    longest L, contiguous to its end | first byte in none at G | walk
    capped; records not taken [...]; M more indexes past the 16 read`:
    whether the commits after the base are large allocations or 64 KiB
    scattered pages. Once a commit: `[graphics] resolve: heap record
    commit 0x..+0x.. not given: <why>; skipped for its next 1024 tries`.
    Totals at each log mark: `[graphics] replay: heap records so far:
    regions given N, partly given P, not taken Q`. Once, after the first
    1024 made dispatches that read records: `[graphics] resolve: heap
    records: 1024 made dispatches read N records in U us and walked
    their spans in W us`.

    **Risks:** if the commits after the base are scattered 64 KiB pages,
    the extra regions serve little and each such program pays a wide
    compile and more barriers (the fix is then step 48's option 1);
    programs that work today may be widened; a constant that is no index
    but equals a host record's index uses a region slot; a wave that runs
    further may write more of title memory in place before a later stop
    (writes of such programs stay unknown, as in step 43).

    Proof: compiled, unit tested (the walk: a base in a given region, a
    base in its own commit, three contiguous commits, a gap, full at the
    most with and without a held commit next, an opener's refusal, two
    records over one commit, a shadowed low-half base, a low base held
    by a later region and read by an earlier one, a base in no held
    commit; each walk's end; each guard seen failing without it; the
    launch-named indexes; the record line; the skips after a failed open;
    the hatch's count and its zeroing on a host failure), and
    clippy-clean for a Windows target, its WARP tests (the record's
    buffer in an allocation of its own with and without the switch, a
    record per dispatch, a link not taken, a span through two adjacent
    allocations given both and not the third after them, widened in
    line, and compiled aside made on the default entry until the wide
    one is made) compiled only. Not
    run on Windows CI, WARP or in the game. The next run should show the
    new span lines, the totals and `HeapRecordPartlyGiven`, programs
    widened and their wide compile times, and which stops remain.
53. Built, a refused pipeline says what it was, and the calling thread's
    driver creates are timed (after runs in which the title's own hang
    watchdog ended the run with the mesh tiers on, and ten mesh
    pipelines were refused `E_INVALIDARG` with nothing else said). The
    title's device now asks for the debug layer with
    `ANACONDA_D3D12_DEBUG=1` (`crates/host/src/title.rs`): before, its
    flag was off whatever the switch said, so step 51's `; debug layer:`
    text could never be printed in a title run. Known cost, said in the
    switch's doc line: with the switch on and no Graphics Tools the
    title's GPU is not made (`no GPU for the title's memory`).
    A graphics pipeline the driver refuses now says, built only on the
    refused path: `refused in T ms; code bytes vertex V geometry G pixel
    P; parameters: vertex Vertex [..]` (with a geometry entry also
    `geometry Vertex [..] Linked [..]`) `, pixel Linked [..]; Targets
    {..}; Carried {..}`. The parameter lists are the `PARAMn` numbers
    each entry declares in its structure, in order
    (`anaconda_shader::declared_parameters`, read from the entries'
    text): the host matches the stages register for register, so two
    different orders put one parameter in two registers.
    `DrawPipelines::finish` times the graphics create on its own
    (`made in G ms`; the waves' state is step 55's) and counts each
    driver create on the calling thread in `CallingCreates`: every one,
    those longer than `SLOW_CALLING_CREATE` (1 s), and the longest. The
    measure line says `calling-thread creates N (S slow, longest L ms)`
    after `draw driver`. This is the guard for host work on a title
    thread: about 30 s of it with no title frame ends the run. No hatch:
    nothing is skipped.
    Proof: compiled, unit tested (the parameter order read from entry
    text, setup fields and other structures left out; a create at the
    limit not slow, one just over it slow, seen failing with the bound
    moved; the measure line), clippy-clean for a Windows target. Not run
    on WARP or in the game.

54. Built, every stage declares the handed-on parameters by number (the
    likely cause of step 53's refusals, the code decides).
    `Lowered::handed_on()` gave the exported parameters in layout order,
    the order their slots were first visited, which a branch can put
    out of parameter order; the vertex and mesh assembly entries
    declared `Vertex` in that order, the pixel `Linked` in ascending
    order. It now sorts. Callers: `vertex` and `assembly` declare
    `Vertex` from it and set fields by name; the rectangle and triangle
    geometry heads declare `Vertex` from it and copy by name;
    `container.rs` hands it to the pixel (`Linkage::handed_on`, taken as
    a set) and keeps it in `DrawEntry::handed_on` for the geometry
    entries; the api keys pixel entries by it. Only declarations move,
    and only for programs that export out of order. No switch, no hatch.
    Proof: unit tested: a vertex, its rectangle head and its pixel, and
    a mesh assembly entry and its pixel, over slots placed `[PARAM 7,
    PARAM 2]`, all declare `[2, 7]`; both tests failed before the sort.
    That this is why the ten were refused is inferred until a run shows
    none of them refused (step 53's line names both orders if any are).

55. Built, a mesh pipeline's waves' compute state is made on a compile
    worker. `finish` made it on the calling thread, the replay thread in
    a run, under the draws lock, and the driver can take many seconds
    over unoptimized DXIL; with the mesh tiers on, many more mesh
    pipelines are made in a run, and the title's watchdog ended it. The
    waves entry now has its own job (`DrawPipelines::waves`, kept by
    text), queued as its compile was (`Class::Draw`, same rank), whose
    closure also makes the compute state, as a compute program's jobs do
    (`Stage::Driver` on the worker). The draw stays refused
    `PipelineCompiling` until the job is over; `urgent_described` still
    finds the job's mark, so the mesh tiers raise it. With `wait`
    (pipelines made at creation, or without `compile_aside`) it is made
    in line and counted in `CallingCreates`, timed without its compile;
    a compile refusal counts no create. Known cost: the waves' job now
    starts with the other entries, before the graphics create, so a
    description whose graphics state the driver refuses still costs a
    worker the waves' create (before, the refusal came first), and the
    state stays kept by its text. It is kept, not dropped: another
    description may share the text, and dropping it would make that one
    pay the create again. The refused line prints the refusal's facts
    once; the wanted line after it no longer repeats them. `Compile` is generic over
    its answer, and `Compile::answer` serves both entries and waves.
    Log line: `[graphics] mesh waves: compute state made in C ms from B
    bytes, on a compile worker` (or `in line`). This step left the graphics
    state on the calling thread (old-order runs: at most tens of ms, from
    the driver's cache); step 105 makes it on a worker too when it has a
    pixel entry, and any after a slow create. No switch: the old path is
    the fault, nothing to compare. No hatch.
    Proof: compiled and clippy-clean for a Windows target. A WARP test
    (with its vertex and pixel entries compiled, a mesh description
    refused `PipelineCompiling` while its waves' job runs, then made
    with waves, its graphics state the only calling-thread create, and
    since step 105 none; the old path would count two; a raise to
    `MeshRefused` flags the description through the waves' job's mark alone, with the tiers on)
    is compiled for Windows but not run here.
    Not run in the game. What a run must show: no watchdog exception
    with `ANACONDA_MESH_TIERS=1`, `calling-thread creates` with 0 slow,
    and the final measure line with pipeline counts, not `pipelines
    busy`.
56. Built, a widened program's wide entry compiles first, and a wide
    entry's stop names the commit it was not given. Two kinds of stop
    were left on programs step 52 widened: loads through a root
    constant's record past the default entry's three regions (served by
    step 52's walk once the wide entry is made, which it was not in the
    run: its jobs ranked with the rest), and a load through a record
    whose index is data the wave reads, whose buffer the host cannot
    know before the wave runs.
    (a) `Tier::Wide`, before the two mesh tiers: `widen` raises its job
    there directly, so `ANACONDA_MESH_TIERS` off does not fold it into
    urgent; within the tier the rank is as before. The worker says once
    a job `compute program P: 8-region entry made: waited W ms, lowered
    L ms, compiled C ms (DXC|FXC, B bytes), driver D ms` (or `not
    made`), and the measure line `widened N (made M, longest wait T
    ms, queued Q)`. `ANACONDA_WIDE_ENTRY_NOT_FIRST` (Compare, deleted in
    step 5) leaves the job in its program's tier. No hatch: the same
    jobs run in another order. Cost: no compile added; every other job
    waits longer by the wide jobs' total time.
    (b) The wide `mem_dword` keeps the last address that no region and no
    learned commit (step 123) gave in a static (the last: a load wholly
    past its bound still asks for its dword; since step 134 the first of a
    step that is in its bound). A stopped wave of a wide entry calls
    `report_miss()`: in the one-wave form after `count_stop()`; in the
    grouped form, whose waves share one thread and so the static,
    `missed_set` is cleared before each wave's `run()` (since step 134
    inside it, at each step) and the report made right after the run that
    stopped, so a later wave's miss cannot overwrite it. The first with a
    miss takes a flag after the stop slots (`InterlockedCompareExchange`)
    and writes the address's halves after it (`MISS_DWORDS`, 3). Every
    other entry's text is unchanged, its pinned digests too; the wide
    entry's driver cache goes cold once. The host takes a report only when
    a stop slot of a load not given counted (`not_given_stop_slots`), looks
    up the held commit there with its lock let go, and keeps up to 256
    commits a program, four before step 123 and still where FXC compiled
    its entry (`LearnedCommits`, oldest out). Not learned: not
    dword-aligned, a high half of 0, inside a region or learned commit
    given, in no held commit. Later dispatches are given the program's
    learned commits, never as a refusal: through the wide entry's table
    since step 123, before it, and still on an FXC entry, each as a region.
    One the table cannot give still takes a region after the named buffers
    and before the walk (a learned commit is known needed, the walk a
    guess); one past the entry's regions sets `wants_more`, one no longer
    held is forgotten.
    The walk's one-commit step is shared (`give_commit`). Counted:
    `Hatch::RegionLearnedFromStop` once per dispatch whose report was
    learned or replaced one; plain totals, checked at every execute
    whether or not a report came in, at each log mark (`[graphics]
    replay: learned regions so far: given N, learned L, replaced R, not
    learnable U; default-entry dispatches stopped for memory not given
    D`, and the tables since step 123), D being what "widen a program
    to learn" would serve (not built: the run's programs are widened by the walk already).
    Line once a program and outcome: `compute program P: a wave was not
    given 0x..: in held commit 0x..+0x.., learned (N of 256)`, of 4 on an
    FXC entry (or `known`, `replaced the oldest`, `in no held commit`, `high
    half 0`, `not dword-aligned`, `inside region R given`, `inside learned
    commit 0x..+0x.. given`); made line `region N 0x..+0x.. learned from a
    stop`. `ANACONDA_LEARNED_REGIONS_NOT_GIVEN`
    (Compare, deleted in step 5) gives none and counts no hatch; the
    reports and lines stay. Stores not given are not reported: no run
    asked for it. Cost before step 123, which says its own: on the
    replay thread, one copy of at most four
    addresses a dispatch; per learned commit and attempt, two held
    lookups (`give_commit`, then `heap_record_region`), one `inner`
    lock and one `writable_region`, the attempt running up to three
    times (the non-buffer-slot lift, the wide retry): at most 4 times
    3; timed with the walk in the heap records line (dispatches that
    read heap records only); three dwords more read a wide dispatch
    and one `Vec` of its given spans (at most eight); at each execute,
    one `inner` lock for the totals; on the GPU, one more commit in
    unordered access per learned region and 12 bytes of stop ring a
    wide dispatch (`ArgumentsRefusal::StopsRing` may come that much
    sooner). A learned commit never needed is kept until one past the
    most replaces it or the title frees it; it takes no region from the
    walk since step 123, unless the table cannot give it. Not tested to fail
    without it, by reasoning only: the `Tier::Wide` raise in `widen`
    and the `ANACONDA_WIDE_ENTRY_NOT_FIRST` branch. A fetch whose sum
    wraps the address space stops without calling `mem_dword`, so
    reports no miss (draw text, pinned, left as it was).
    Not built: coalescing adjacent commits into one region (step 48,
    option 1): title-thread work under open heaps, no help for the
    data-indexed record, and the walk gives the commits once the wide
    entry is made.
    Proof: unit tested headless (the tier order, `as_urgent` and
    `wanted` guards, the report's text in wide entries only, every
    `Miss` outcome, the bound, forget and the give order, each guard
    seen failing without it; the measure and totals lines). The d3d12
    GPU code is compiled for a Windows target only. A WARP test (a wide
    dispatch through a record whose index is data stops and reports;
    the next is given the commit and stores; with the switch it stops
    both times) is compiled for Windows but not run here; no WARP test
    covers the grouped form's report (its text is unit tested: cleared
    before each run, since step 134 at each step of it, and reported before
    the next). No unaligned-load
    test: a misaligned scalar load stops as `SCALAR_UNALIGNED`, whose
    report the host does not take. The HLSL was compiled by no FXC or
    DXC here.
    Not run in the game. What a run must show: the cull programs'
    `8-region entry made` lines and `widened N (made M, ...)`; their
    `a wave was not given` lines; the stops left and their lanes; the
    learned totals, `RegionLearnedFromStop`, `HeapRecordPartlyGiven`,
    any output dword not 0 and the mesh draws made; and the wanted mesh
    pipeline waits against the run before. Risks: mesh draws may stay 0
    as waves run on to the next stop; wide jobs first delay the rest;
    a learned commit never needed holds a slot until replaced (until
    step 123, one of the eight regions).
57. Built, three list refusals removed: a pipeline bind that cannot be
    described, a barrier record on an out-of-step resource, and a
    sample mask that is not all ones no longer refuse the mesh draws
    after them as `Marked` or `Barrier`. A mark also staled every
    buffer open across it, which refused mesh dispatches as
    `MeshIndirectStale`.
    (a) A slot 25 call whose pipeline has no description (or is no
    pipeline object) already recorded `Command::NoPipeline`; it no
    longer marks its list (`list::records_its_unset`: slot 25 and the
    last recorded command is that unbind). A bind does no work and
    writes no buffer. The answer stays `E_NOTIMPL`, the call stays
    `GraphicsNotServed` and its late "not served" line is unchanged;
    draws after it are refused `State` ("no pipeline") and dispatches
    as undescribed, as before the mark. Recording off records no
    unbind, so that call still marks. The other slot whose handler
    pushes an unset (20) is unchanged: no evidence asks for it.
    (b) A whole barrier record on an out-of-step resource whose after
    layout has a host state is handed to the host as
    `HostBarrier::Discard { after }`, which the d3d12 replayer serves
    from the state it tracks for the texture; applied, the resource is
    back in step, counted `Hatch::BarrierFromHostState`
    (`Executed::barriers_from_host_state`); refused by the host, it
    stays out of step. The hatch counts records, not the draws after
    them: those sample host contents that may lack the title's writes
    made while the resource was out of step, such as compute writes in
    unordered access. A partial record, or one to a layout with no
    host state, is refused `Barrier` unasked as before; a record back
    to the layout the host holds is still taken unasked (since step 125
    a partial record and one back to that layout are handed to the host
    too). A refused
    record from undefined no longer replaces the layout first left.
    Read for it: a made host texture always has a noted state, so the
    `Discard` arm cannot fail after `resource` noted the new one.
    (c) Slot 142 records every value as `Command::SampleMask(u64)`, a
    state that marks nothing; a list starts all ones. A draw, indexed
    draw or mesh dispatch under a mask that is not all ones is refused
    `State`, kind "sample mask" (`Refusal::SampleMask`); clears and
    dispatches are not. The draws' line by state kind names the first
    four distinct masks that are not all ones the replayed lists set,
    kept once per replayed mask command, so no draw takes a lock. On
    the title's record thread the call pushes one command, as every
    served state method does, in place of the unserved path.
    No switch for any of the three: the old paths only refused more.
    Proof: unit tested headless (each refusal gone, the draws after it
    refused for their own reason or made, no buffer staled, the
    host-state record applied, refused and left alone, the first layout
    kept; each guard seen failing without it). The d3d12 code is
    compiled for a Windows target only. Not run in the game. What a run
    must show: in "draws refused so far", Marked by list slot without
    slots 25 and 142; "no pipeline" and "sample mask" in State by kind
    (the work moved, not lost); `Barrier` lower in the mesh lines and
    in "barrier records refused so far", below the partial records
    alone, as a whole record into unordered access on an out-of-step
    resource now reaches the host and is refused there, so `Resource`
    rises in that line; `BarrierNotApplied` lower,
    `BarrierFromHostState` above 0, `BufferBarrierSkipped` unchanged;
    no D3D12 error at list close; MeshIndirectStale lower by an amount
    the tallies cannot predict. Mesh draws made may still be 0: the
    draws move on to `Memory`.
58. Built, the evidence the next run must print. (a) A draw refused
    `Memory` because no held commit holds its memory address logs once
    a description (`Said::NoRegion`): the root parameter whose view gave
    the address, or the fetched vertex buffer, the address, and null,
    committed title memory in no graphics commit, or not committed
    (`said::no_region_line`). The "table shadowed" line is keyed
    `Said::TableShadowed`, not a string built at every refusal.
    (b) `MARKED_MESH` counts marked direct and indirect mesh dispatches
    by the mark's slot (since step 129 at each slot that marked before one);
    the two mesh totals lines print their split.
    (c) An out-of-step resource keeps its first refused record's reason
    and after layout, and the "out of step" line names them
    (`Stale::left_lines`). No switch, no hatch: nothing new is skipped.
    Proof: the line texts and the counts unit tested headless; the
    resolver branch compiled for a Windows target only. Not run in the
    game. What a run must show: one `memory: no held commit holds`
    line a refused description; the mesh lines' `Marked by list slot`;
    each "out of step" line with `a record to layout ... refused`.
59. Built, wanted mesh pipelines finished at the execute. A wanted
    pipeline (§12.4 step 51) was made only when a dispatch reached
    `Resolve::pipeline`; one refused `Marked`, `MeshIndirectStale` or
    `Barrier` never asks. `DrawPipelines::finish_wanted`, called once
    an execute where step 56 logs the learned totals, finishes at most
    one wanted description whose jobs are over through `described` (no
    second make path): at most one graphics create an execute, at most
    eight descriptions looked at, rotating (`compile_queue::next_ready`).
    Nothing on the title thread, nothing per dispatch. Since step 105 one
    with a pixel entry takes two executes and no create here: the first
    queues its graphics state for a worker, a later one takes it. No
    switch, no hatch: the same pipeline is made sooner. Proof: `next_ready` unit
    tested headless (the take, the drop, the cap and the rotation, seen
    failing without the move to the back); a WARP test (made with no
    draw asking, then found without waiting) compiled for Windows but
    not run here. Not run in the game. What a run must show: `wanted
    mesh pipeline made` lines with no dispatch of the description, and
    `waiting` in the wanted counts near the real compile backlog.
60. Built, the queue's page mappings (queue slot 31) are read, checked,
    logged and refused by reason; the device's range registration (device
    slot 74) is kept. What is certain: the call's layout and
    the 24-byte batch (§9 table, queue 31); a range record is 12 bytes
    (consecutive one-range batches point 12 bytes apart), so a batch's
    count is a number of records, not of pages; queue 32 is the frame
    end, not a partner. Not known, and no logged byte decides it: U1,
    the roles of a record's three dwords and the kind values; U2, whether
    a page value is a number `XMemAllocatePhysicalPages` gave or an index
    into the registered range; U3, what the host has at a batch address
    and its protection; U4, whether the registered range is made of
    section views or is a plain commit (aliasing it by a second view
    needs sections); U5, remaps and unmaps, and how many calls a run
    makes. A guessed record layout would map wrong pages that no range
    check could catch, so nothing is mapped yet: mapping is step 60b.
    (a) `physical` keeps each view by address with its length and first
    page (in place of the scatter's one-page list; only one-page views
    unmap, as before) and each registered range once, after checking the
    title's values: not null, 64 KiB aligned, at least one page, inside
    the address space. Pure lookups say what lies at an address (hole of
    a physical-page range with its protection, view of a page, no range),
    whether a value is an allocated page's number, and what a value names
    as a page of the registered range.
    (b) `device/pages.rs` reads a call through `list::counted`, at most
    256 batches and 256 ranges a batch, and refuses by the first check it
    fails: no batches, too many, not readable, a batch address not
    64 KiB aligned, no ranges, too many, not readable, the pool not
    registered, the fifth word not 0; a call that passes them all ends in
    `the range layout is not known`. A batch refused for its address or
    ranges is kept with its reason and the rest are still read, so its
    line shows what the title passed (a count of 0 may be the unmap form,
    U5); the call's reason is the first batch's. At most 64 ranges are
    registered; a further one is `not kept`. The queue's slot 31 handler then
    calls `unserved`, so the answer (`E_NOTIMPL`), `GraphicsNotServed`
    and the trace line are as before. No switch: nothing the title sees
    changes.
    Lines (stderr): at registration, `physical page range at 0x.., N
    pages, registered: I of N pages in physical-page ranges, M mapped,
    first page CPU-readable: B` (or `not kept: <why>`), which decides U4;
    for the first 16 calls, `frame F: queue page mappings, call C: B
    batches at 0x.., pool 0x..+0x.. pages (registered|not registered),
    fifth word 0x..: refused: <reason>`, then for each of the first 8
    batches `batch I: 0x..: <hole of physical-page range 0x..+0x..,
    protection 0x.. | view of page 0x.. | no physical-page range>, R
    ranges at 0x..[: refused: <reason>]` (U3; a view there is a remap,
    U5) and for each of its
    first 16 records `range J: [w0 w1 w2]; as a page number: [y/n x3];
    as a pool page: [view of page 0x.. | not mapped | past the pool x3]`
    (U1, U2: the word that names a page is the one that resolves, the
    kind the one that repeats, the count what is left, and a batch's
    ranges must fit the gap to its neighbour); `N more ranges` and `N
    more batches` past the caps; and at calls 1, 2, 4, 8, ... `queue
    page mappings so far: calls N, batches B, ranges R, refused
    {reason: count, ..}` (U5's volume). A call's lines print at once, so
    calls on other threads do not interleave with them.
    Counted: `Hatch::PageMappingNotServed` once per call, whatever the
    reason: a title GPU range the GPU side never gets. Removed when step
    60b serves every call a run makes.
    Cost: none on frames; per call of the first 16, at most 8 times 16
    lines with a few lookups under the `physical` lock each, on the
    calling title thread; per call after, one copy of its batches and
    records and one lock for the totals; one map entry per mapped view.
    Proof: unit tested headless with synthetic values (every refusal,
    both bounds at and past their limit, the padding ignored, the log
    caps, the totals, the hatch once a call, slot 31 still answers
    `E_NOTIMPL` and slot 32 is unchanged, the registration's checks and
    keep-once and cap, a refused batch kept with its reason, each
    lookup); each bound, the alignment and fifth-word checks, both caps,
    the pool-end check, the registration cap and the kept refused batch
    seen failing without them.
    The Windows map code is compiled for a Windows target only.
    Not run in the game. What a run must show: the registration line
    (U4); the first calls' batch and range lines (U1, U2, U3); whether
    any batch address is already a view (U5); the totals; and whether
    the cull programs' missed addresses fall inside logged batches.
    Step 60b (built once the run answers): pages mapped as views of the
    same sections at the title GPU address, through `physical::map`'s
    body shared, held commits as `map` makes them; a pure `plan` checks
    every batch before the first system call, so a refused call maps
    nothing; unmap and remap through `xmem::free`; a range the CPU may
    not touch still gets a read-write host view, counted
    `Hatch::PageMappingCpuVisible`; `ANACONDA_QUEUE_PAGE_MAPPINGS_REFUSED`
    (Compare, deleted in step 5; to be registered in 60b) keeps this
    step's refusal. If U4 shows a plain commit, a second view is
    impossible and the resolver needs an address translation instead.
60b. Built, the queue's page mappings (queue slot 31) map and unmap
    title GPU ranges. The record layout, decided from a run's lines and
    the title's one call site (read, not executed): `[kind, first pool
    page, page count]`. Kind 1 maps `count` pages of the registered range
    (the pool) from page index `first` at the batch's cursor; kind 2
    unmaps `count` pages there, its pool word 0 and unused. The cursor
    starts at the batch's address and moves on `count` 64 KiB pages after
    each record, whatever its kind. `first` indexes the registered range
    (64 KiB a page), not a number `XMemAllocatePhysicalPages` gave. What
    proves it: two full batches lie exactly their page count apart with
    their pool pages running on without a gap (one record, one page);
    every kind 2 record's middle word is 0, and reading the first word as
    a count would map the pool's first pages at overlapping addresses;
    one address is mapped, unmapped and mapped again in three calls in a
    row. At the call site a map command writes one record `{1, pool page,
    1}` a page and an unmap command one record `{2, 0, n}`, so the third
    word is a page count and unmaps of more than one page will come; the
    fifth argument is the constant 0 and the answer is not read.
    Inferred, not proven: kind 1 with a count above 1 (this title writes
    none) is served as that many consecutive pool pages.
    What the title does around it: each virtual page has a CPU twin
    address at the same offset in a second reserve, mapped through
    `XMemMapPhysicalPagesScatter` (already served); the title writes a
    GPU range's bytes through its twin and never touches the GPU address.
    The GPU reserve is a host placeholder reserve (a physical-page range
    with no CPU access), so views can be placed in its holes. The pool is
    one allocation mapped in order, so pool page `i` is the pool's
    section at `i * 64 KiB`. The title's free list of pool pages is
    first in, first out: until it wraps, each command's pages are
    consecutive pool pages, so one command is one view; after the wrap
    one GPU range may need several views.
    (a) `physical`: the body of `XMemMapPhysicalPages`'s loop is one
    shared function (`view_run`) that takes the host protection; a whole
    view unmaps through `xmem::free` and its placeholder joins the holes
    beside it (`MEM_COALESCE_PLACEHOLDERS`), so a run fits where slots
    were freed one by one; `Table` holds the lock across a call and
    gives the pool run of pool pages (refused past the pool, over a page
    no view maps, or not one section's run), the protection of the one
    range a span is inside, a read-write view of pool pages, and the
    unmap of a span (a view partly inside is unmapped whole and the rest
    mapped again; holes are done; what was done is counted also when a
    view stops it). A view not made puts its hole back, so later maps
    there are still tried.
    (b) `device/pages.rs`: a call is refused whole as in step 60 (no
    batches, more than 65,536, not readable, the pool not registered,
    the fifth word not 0); each batch is then checked whole before
    anything is mapped: its address, its records (at most 4,096, as
    each has a page), each kind (printed by value) and count, at most
    4,096 pages, the span inside one GPU-visible physical-page range and
    off the pool (so a misread batch cannot unmap memory the title uses
    through the CPU, nor pool views other runs were read from), each
    map's pool pages one run. A
    refused batch is skipped, logged and counted and the others are
    served: a change from step 60, which said a refused call maps
    nothing, because each batch is one independent command and the title
    does not read the answer. The served batches' runs merge across the
    call (a map that follows on in address and pages, an unmap that
    follows on in address) and apply in order: a map first unmaps any
    view over its span (counted `remapped`), as the console's mapping
    overwrites. A system call that fails stops the call's remaining
    runs; the views before it stay and each run not done is counted. The handler answers `S_OK` when
    every batch was served, otherwise as any unserved method.
    Each view is its own host allocation and a held commit
    (`xmem::track` hands it to `GpuMemory::commit`), so the resolver,
    the root views and the learned commits see it as any held commit;
    nothing in `d3d12` or `memory` changes. Its heap opens on the GPU's
    first use. Order against GPU work: a map is made at the call, before
    any list that may use it is executed; an unmap waits in
    `GpuMemory::release` until the GPU is settled over a region it
    holds. Locks: `physical`, then the replay lock, then `held`. Known
    gap: a lookup made while a list is recorded sees the mappings as of
    the recording.
    Lines (stderr): for the first 16 calls, and the first 16 with a
    refusal, `frame F: queue page mappings, call C: B batches at 0x..,
    pool 0x..+0x.. pages (registered), fifth word 0x..: <views mapped
    M, unmapped U, remade D, splits S, batches refused R[; stopped, N
    runs not done: <why>] |
    refused: <reason>>`, then for each of the first 8 batches `batch I:
    0x..: <what lies there now>, R records at 0x.., first [w0 w1 w2], P
    pages[: refused: <reason>]`; at calls 1, 2, 4, 8, ... `queue page
    mappings so far: calls N, batches B, records R, views mapped M,
    views unmapped U, remade D, remapped X, pages mapped now P, splits
    S, mapped
    0x.. to 0x.. (or nowhere), refused {reason: count, ..}`.
    Counted: `Hatch::PageMappingNotServed` once per call refused whole,
    per batch refused and per run not done after a view failed; removed
    when a run shows it at 0. `Hatch::PageMappingRemade` once per view
    made again for the pages of a view outside a span unmapped: between
    the unmap and the new view the replay lock is free, so a list
    executed on another thread may find those pages not committed;
    removed in step 60c. `Hatch::PageMappingCpuVisible` once per view made read-write
    over a range the CPU may not touch (the title could read memory the
    console faults on; it never does); removed in step 60c or step 2.
    `Hatch::PageMappingSplit` once per map that follows on in address
    but not in pool pages; removed in step 60c.
    `ANACONDA_QUEUE_PAGE_MAPPINGS_REFUSED` (`Kind::Compare`, deleted in
    step 5): 1 maps nothing and refuses every call as step 60 did, to
    compare against.
    Cost on the calling title thread: calls are rare and come in bursts
    of batches. Per call, one copy of the batches and
    of each batch's records, one `physical` lock for the checks and the
    views, and short ones before it (whether the pool is registered) and
    after it (what lies at each logged batch's address); per page a map
    covers, one view lookup; per view mapped, up to two placeholder
    splits, one `MapViewOfFile3` and one held commit (estimated 10 to
    30 microseconds, not measured; no memory added: views alias the
    pool); per view unmapped, a release that may wait for the GPU once a
    call, one unmap and at most one join. The `physical` lock is held
    through that wait. GPU side: one heap and one placed buffer per view
    the GPU uses. `XMemMapPhysicalPagesScatter` (the title's CPU twin
    path) changes too: each slot unmapped adds one join of placeholders,
    and the next one-page map there up to two splits; not measured.
    Proof: unit tested headless with synthetic values (the record's
    kinds and count, the cursor over mixed kinds, merging within and
    across batches, a pool gap split and counted, unmaps merged, map,
    unmap, map of one address kept in order, every batch refusal by
    name, the page cap at and past it, pool runs at the last page, past
    it, overflowing, unmapped, across sections and out of order, a span
    across two ranges, a span refused outside a GPU-visible range or over
    the pool, an unmap over holes only, the view an unmap starts in or
    covers, a view not made leaving its hole, a view that stays stopping
    the call with each run not done counted, the hatch counts, the parts
    of a view outside a span, holes joined on each side, a run carved
    over slots freed one by one, the totals and line forms, the switch,
    batches served or refused one by one); each guard seen failing
    without it. Not tested: the `S_OK` answer and one commit and one
    release per view through a run's GPU memory (no test can make a run
    current outside `anaconda-native`), and a map over a view counting
    `remapped` (it needs a view that unmaps, Windows only).
    The Windows mapping tests (bytes of the pool read at the second
    address, a partial unmap keeping the rest, a longer run over joined
    holes, a run over two scattered slots unmapped in turn) are compiled
    for a Windows target only, not run here. Not run on WARP or in the
    game.
    What a run must show (once as built, once with the switch): the
    totals' views mapped and unmapped and `refused {}` empty or small,
    `PageMappingNotServed` near 0; `PageMappingCpuVisible` equal to the
    views mapped and `PageMappingSplit` 0 (above 0: the free list
    wrapped, plan 60c); no `not tracked` line for a view and no heap
    refused over one (the first proof on the PC's own driver that a heap
    opens over a second view of section pages the pool's heap also
    covers; only WARP has shown it); fewer `not committed` lines and
    fewer `Memory` refusals of draws and mesh dispatches; the cull loads'
    addresses against the totals' lowest and highest mapped address
    (one below the lowest was not mapped by this method when it was
    used); `buffers open`, GPU waits, late fps and the longest frame
    against the run before; and the title's exception line in both runs.
    Step 60c, the named follow-up, planned only when a run shows
    `PageMappingSplit` above 0 or the count of open heaps hurts: one
    reserved buffer over the GPU reserve with tile mappings onto the
    pool's heap (a tile is 64 KiB, as a pool page), so a GPU range is one
    resource whatever pool pages back it, and no host view is needed.
61. Built, a real GPU step limit and lines that name a hang. Before it
    every GPU entry was lowered with a step limit of `u32::MAX`, so a
    runaway loop in a lowered program ran until the driver lost the
    device, and a lost device's log named no work.
    (a) The limit. `StepLimits` in `anaconda-shader` gives each kind of
    entry a named limit, proposed and not measured: a pixel or vertex
    lane 16,384 steps (one step is one instruction of one lane; taken as
    a 128-turn loop of a 100-instruction body plus setup), a mesh or
    compute wave 65,536 (a wave step does the work of up to 64 lanes,
    and a wave's loop runs to its longest lane's count). The compute
    limit is kept with the program's entry (`ComputeEntry`,
    `anaconda_memory::ComputeProgram`, the host's `ComputeFacts`), so
    its wide entry is lowered with the same. `report` keeps no limit. On
    the title thread this is the constant change only. The limit is in
    each entry's text, so every pipeline compiles again once; no on-disk
    shader cache is keyed by anything but the text.
    (b) A stopped piece stops launching. A limit alone does not bound a
    full-screen draw: every covered pixel runs to the limit. The shared
    `run_unless_limited` reads the piece's step-limit slot before the
    run: once a lane of the draw or dispatch stopped there, a new
    invocation is left stopped at the step limit unrun and counted in the
    same slot. The read races on purpose (a lane that misses it runs to
    the limit itself). The slot is read once an invocation. Both draw
    entries call it. A compute wave runs to its own limit only: in a
    group pass a launch test left a later group unrun where the group
    interpreter runs it, and the WARP group-pass tests disagreed, so the
    compute entries' text is as before. A mesh shader's waves pass has
    no `stops` buffer, so its waves all run (the pixels it draws have
    the test). The draw entries' pinned digest moved by this text alone.
    (c) Counted on the host from the stops it already reads after the
    fence wait, no new readback or wait: `Hatch::GpuStepLimitHit` once
    per stage of a made draw or dispatch whose step-limit slot is
    nonzero. Slot 0 is the step limit in a draw's vertex (or mesh) and
    pixel buffers and a dispatch's buffer, not in the geometry buffer,
    which counts its own reasons from slot 0. `Hatch::ShaderStopped`
    still counts the same stop. `ANACONDA_GPU_STEP_LIMIT`
    (`Kind::Compare`, deleted in step 5): 1, the default, the built-in
    limits; 0 no limit and no launch test, as before; any other number
    that many steps for every kind. A frame is exact only with the hatch
    at 0.
    (d) Lines. When a submit or a wait for a list fails, the replayer
    logs what the list held (the slow-wait line's words, that line
    unchanged), how long a failed wait ran, and the last 16 draws and
    dispatches of the list in order, each with its description or
    compute program and what it runs (a draw's vertices and instances, a
    mesh draw's or dispatch's groups and passes). The hang watch logs its
    dump of the last 32 submissions once per timeline whichever path
    recorded the removal; before, a removal a fence wait saw first got
    no dump. The watch looks once more before it leaves, so a removal
    recorded between its look and its exit is dumped too. The dump is
    taken before the removed fence closes the ring, so the hung
    submission's line says how long it ran unfinished, not a finish at
    the watch's look time.
    Proof: compiled for Linux and for a Windows target; unit tested
    headless with synthetic values (a branch-to-self program through
    every entry path holding its kind's limit, `u32::MAX` with the switch
    at 0 and the asked value otherwise, the interpreter stopping it at
    exactly the limit; the switch's values; each draw entry holding the
    launch test once and the compute entries and mesh waves pass none; the
    stages counted, the geometry buffer's slot 0 not; the hatch counted
    and zeroed on a host failure; the held line and the slow-wait line
    byte for byte; the last pieces' lines; the dump due once; the hung
    submission dumped unfinished); each guard seen failing without it. Not run on WARP or in the game: the WARP
    test of a branch-to-self draw ending with every covered pixel
    counted is not written, and the replayer's and the watch's new lines
    are compiled only. The new HLSL (the launch test) is checked by text
    tests only: no FXC or DXC compile of it ran, so it needs a Windows CI
    run before it is trusted.
    Open: a device lost under a second after its submit would be a
    fault the driver found, not a timeout, which a step limit does not
    fix; the dump now says how long the hung submission ran. A mesh
    shader's waves pass has the limit but no launch test: a runaway mesh
    program costs every wave of every group the full 65,536 steps, the
    lanes-times-limit case that can still pass the timeout. The owner
    picks the fix: a `stops` buffer bound to the waves pass, or a lower
    mesh limit. If a run
    still loses the device with `GpuStepLimitHit` at 0, an honest
    full-resolution draw (covered pixels times overdraw times honest
    steps) may pass the timeout by itself; the follow-up then bounds a
    submission's work (a submit before and after a full-resolution mesh
    draw, then the draw in scissor bands, each its own submission,
    counted as list splits). What a run must show: the new lines or no
    removal; `GpuStepLimitHit` and the step-limit stop lines by
    description and program, then the same run with a larger
    `ANACONDA_GPU_STEP_LIMIT` (a count that stays is a runaway, one that
    falls an honest long program); GPU waits, the longest and the mean,
    and `anaconda-measure` against the local baseline (the launch test
    adds one buffer read per invocation). The switch is read once, on
    first use, which can be the title thread's first compute entry; it
    is the same one-time read as the shader survey switch.
62. Built, no wait for the GPU on the title thread at a free of memory
    the GPU does not hold. Every GPU-visible view of the page mappings
    (step 60b) is a tracked region, opened or not, so every unmap took
    `TitleHeaps::idle`, on the title thread with the physical table
    locked. And before that `release` called `AfterWork::finish`, which
    blocks until every action held for the GPU's work is made;
    `hand_over` holds one after every execute, so while a list was in
    flight every free, even of memory the GPU never held, waited for the
    GPU, and no counter measured it. At most one list is in flight a
    call, and the next execute waits for it anyway, so the wait was
    mostly moved, not added: what the title lost is the CPU work it
    could have done meanwhile.
    (a) Measure. `GpuWaits` keeps each wait's caller (`WaitCaller`:
    finish work, execute, commit, release, read-back, drop); the old
    "GPU waits N totalling T ms, longest L ms" text stays first, the
    split follows in brackets. `ReleaseCounts` on the measure line: frees
    of no held region, of regions all closed, of one open or opening; the
    frees' waits for held writes, and for the replay lock.
    (b) `GpuMemory::after_work` takes the title bytes its action writes
    (`hand_over`: 4 bytes a value, 8 a timestamp or signal;
    `queue_signal`: none, a host fence). `Completions::last_over` names
    the newest held action writing into the pages a free touches (the
    freed bytes rounded out to 4 KiB host pages, as a decommit frees
    whole pages), and `AfterWork::finish_over` waits only for it and
    those before it. A length of 0 or a span that wraps waits for
    everything.
    (c) `release_wait` in `open_slot.rs`: a free of regions all closed
    takes the replay lock without a settle (`LockOnly`), checks again
    under `held` that none opened (`opened_meanwhile`; else it idles and
    looks again), and frees; one open or opening idles as before. A free
    is counted once, by what it touched at the last look, and its
    replay-lock waits as one. A host list names a region only through its open heap,
    and a heap closes only after `idle`, so no list in flight names a
    closed region. The settled list's `resolve.ran()` may now run after
    the unmap: its title reads are logs behind a `readable` check, and
    `learn` learns nothing for an unmapped view. No draw or dispatch
    changes; nothing is skipped, so no hatch.
    `ANACONDA_RELEASE_WAITS_FOR_GPU` (`Kind::Compare`, deleted in step
    5): 1 is the old rule of (b) and (c).
    Proof: compiled for Linux and for a Windows target; unit tested
    headless with synthetic values (the measure fragment's text, a wait
    to its caller's total, a release by what it touched, the page search
    at the freed bytes, the page's first and last byte, one byte out of
    the page and a span over a page bound, the newest named, length 0
    and a wrapping span, the title writes' spans, the rule for closed,
    open, opening, none and the old rule, the look again for a region
    opened meanwhile, the switch reaching its option); each guard seen
    failing without it. The WARP tests (a region never opened freed with
    a list in flight counts no release wait, and one with the switch; a
    finish over other pages returns while a gated fence holds a write,
    which a finish over its page then waits for) are compiled only. Not run on WARP or in the
    game.
    What a run must show (once as built, once with the switch): GPU
    waits by caller, release write waits near 0, release waits only for
    open regions, and the count of frees of open regions, which says
    whether the follow-up is worth building: a free of an open region
    while a list is in flight, deferred to the after-work thread once the
    list's fence passes. Also compute pipelines made, the driver totals
    on the workers and on the calling thread, the compile queue's depth
    and `PipelineCompiling` refusals: waits slow the title but cannot
    refuse a dispatch, so dispatches made that stay low with release
    waits near 0 point at the compile side, and one run with
    `ANACONDA_GPU_STEP_LIMIT=0` says whether step 61's limit in the
    entries' text is why. No device removal and no title exception,
    with and without the switch.
63. Built, name the hang: DRED without the debug layer, and the list
    that failed named where it fails. Found from the logs of runs that
    lost the device, before any code: the loss came milliseconds after
    the first submission of one mesh pipeline, while every earlier
    submission finished, the longest in well under a second. Windows
    reports a GPU fault (a page fault or an engine exception) with the
    same code as a timeout, and its timeout is 2 s by default, so the
    loss reads as a fault, not a long command; our text for the code
    said only "a command ran too long". Step 61's lines did print, at
    the execute's end and under the words "the list that failed": the
    loss was seen in a wait inside the execute (an indirect flush),
    which only marked the replay failed, so the rest of the execute was
    refused for `Host` first. And they named pieces of lists that had
    already run.
    (a) `ANACONDA_D3D12_DRED` (`Kind::Debug`, off): DRED's breadcrumbs
    and page fault reporting without the debug layer, which needs
    Graphics Tools (that is why `ANACONDA_D3D12_DEBUG=1` gave no GPU).
    `enable_dred` is split out of the debug layer's setup and called
    before the title's device is made, and before the D3D12 presenter's
    (`enable_dred_if_asked`): D3D12 gives one device per adapter in a
    process, so a device made first would leave the switch doing
    nothing. When Windows gives no DRED settings that is logged and the
    run goes on without. Microsoft names no need for Graphics Tools but
    does not say so outright. DRED is read at every removal: off, its
    getters fail and nothing is said; a device with no DRED interface
    says so in one line. Microsoft states a cost of 2 to 5 percent.
    (b) DRED's lines, from pure functions in `removal.rs`: the count of
    command lists finished and not; for each unfinished one (at most 16)
    the operations done of its count, the last finished and the next,
    and eight operations each side, runs folded; the history is read
    modulo its ring of 65,536. Then the page fault address with each
    live and recently freed allocation that held it, "no allocation,
    live or freed, held that address", or "no page fault reported".
    Operation and allocation names come from the `windows` crate's
    constants, any other by its number. The removed reason reads "device
    hung (a command ran too long, or the GPU faulted)". Each DRED list
    is copied out up to 4,096 nodes, under the removal's lock; a walk
    cut there says "only the first ... read". The submit thread logs an
    `ExecuteCommandLists` and `Signal` that took 250 ms or more, since
    the hang watch times a submission only from after them: a blocked
    submit would put a timeout back in play.
    (c) The recorder's failure sites share `Recorder::fail`, which logs
    the failure where it is seen, once, with the list's pieces. After
    each flush wait that returned it notes `Resolve::pending_count`;
    each piece line says "ran" or "not shown to have run", every piece
    not shown to have run first in the budget of 16. A draw's line says
    its render targets and whether it is its description's first made
    draw. Both lines keep the words "the list that failed" for a grep.
    No bound was built: the draw at the loss is small next to draws that
    ran before it, and a loss in milliseconds is no long command. A
    stops buffer and launch test in the mesh waves pass, a
    groups-per-submission bound and a split after a number of mesh
    passes wait for evidence that a command runs long. Nothing is
    skipped or approximated, so no hatch.
    Proof: compiled for Linux and for a Windows target; unit tested
    headless with synthetic values (a finished list, a list stopped in
    the middle, at its first and at its last operation, runs folded, an
    unknown operation, a history longer than the ring and the window
    starting at its oldest kept operation, lists past the budget, a
    fault with live and freed allocations named and not, a fault with
    none, no fault; the piece lines with none run, all run, a split in
    the middle and more not run than the budget; the piece names; the
    switch reaching its option; a walk cut at its bound; a failure seen
    inside an execute logging its pieces once, against a fake resolver,
    built for a Windows target only, so it runs on Windows CI); each
    bound of the history, the walk and the pieces' window seen failing
    without it. The WARP removal test now turns DRED on and reads its
    lines without checking them, and the recorder's and DRED's Windows
    code are compiled only. Not run on WARP or in the game.
    What a run must show (as built, with `ANACONDA_D3D12_DRED=1`): the
    line that DRED is on, or that Windows gave no settings; at the
    removal the "DRED: command list" lines, whose next operation tells
    the pixel side (`DrawInstanced`) from the waves pass (`Dispatch`);
    "DRED: page fault at" with its allocations, or "no page fault
    reported" (a freed allocation is a stale address on our side, none
    an address never made, no fault the pipeline or the driver); "the
    list that failed" lines right after the removal, with the pieces not
    shown to have run and whether the mesh draw is among them as a first
    made draw; no "submitting fence value" line near the removal. A
    control run with that description outside `ANACONDA_DRAW_RESOLVE`
    says whether the loss is its alone. Late fps with and without the
    switch states its cost here. If DRED does not name the draw, the
    follow-up submits each description's first made draw in a list of
    its own.
64. Built, a default-on guard for the mesh draw every device loss
    followed. Found from the logs before any code: every loss followed
    the first submission of one mesh pipeline, whose targets are three
    colour formats (`R8G8B8A8_UNORM_SRGB`, `R8G8B8A8_UNORM`,
    `R16G16_FLOAT`, in that slot order) and a depth format
    (`D32_FLOAT_S8X24_UINT`) that no mesh draw that finished shares. Its
    waves code is the largest seen. In one lost run the list that failed
    held only draws of that pipeline and one dispatch of a program that
    ran in lists that finished, and the same textures had been drawn to
    by draws that finished, so the targets, their views and formats are
    not the cause: the pipeline's own code or the memory it reads is.
    That the mesh draws and not the dispatch lost the device is
    inference from those lists, not a reading of the device's fault.
    (a) No defect was proven, so nothing is fixed on a guess. Checked by
    reading and holding by construction: target and depth formats
    (`target_refusal`, `host_format` on both sides), the `waves`
    buffer's size and the group and instance counts (one
    `wave_dwords()` everywhere), an outgrown `waves` buffer freed early
    (kept until `ran`), the waves pass's root views (all bound), the
    `stops` slots, corner indices, memory reads (`region_index`) and the
    image table. Open suspect, not proven: a mesh waves entry keeps its
    shape tables as constant arrays of any size, where compute entries
    moved to buffers past `STATIC_SHAPE_BYTES` because a driver
    mishandled arrays past about 64 KiB; a miscompiled table would give
    wrong indices into `waves`, an unbounded root UAV. Also open: the
    pixel side of the first mesh pipeline whose waves end (step 63's
    cause 2).
    (b) The guard: `memory::list::resolve::mesh_fault_guard`, pure,
    refuses as `Unresolved::MeshFaultGuard` a mesh draw whose colour
    targets are exactly those three formats in that order with a depth
    target of that format. The formats are pipeline state, so every
    draw of that pipeline carries them. The resolver checks it in
    `argued` right after `target_refusal`, mesh draws only, on the
    replay thread: after the pipeline is made, so its compile lines stay
    in the log, and before any ring space or `waves` buffer is taken.
    One line a description says "mesh draw refused by the fault guard".
    The guarded pipeline, its waves compute state included, is still
    compiled and created, and its targets' textures and views are made
    or found as for any draw (CPU objects only); nothing is recorded in
    a list. No lost run created that pipeline without drawing it, so
    creation alone is not proven safe.
    Nothing is added to `compute_entry` or the description paths. Each
    such refusal counts `Hatch::MeshDrawFaultGuarded` (and
    `DrawDropped`). `ANACONDA_MESH_FAULT_GUARD` (`Kind::Compare`, on by
    default, deleted in step 5) at 0 makes the draw, to compare and to
    read DRED's lines: expect the device to be lost. The guard marks the
    pipeline, not the defect: another pipeline with the same hidden
    fault and other targets is not caught.
    (c) Evidence for the suspect at no risk: the "mesh waves: compute
    state made" line also gives the waves text's chars and static shape
    table entries.
    Proof: compiled for Linux and for a Windows target; unit tested
    headless with synthetic bindings (the signature refused; six targets
    holding all three, another order, no depth, another depth, two of
    the three, four targets starting with the three, one other target
    with that depth, depth only and no targets kept), the depth and the
    count conditions each seen failing without them; the switch reaching
    its option and its registry kind; the queue counting the hatch from
    the refusals. The resolver's check and the log line are compiled
    only: the WARP resolver suite binds no depth target, so no WARP test
    was built. Not run on WARP or in the game.
    What a run must show (as built, the guard on): no device removed
    line; the "refused by the fault guard" line once, and
    `MeshDrawFaultGuarded` above 0; mesh draws made and late fps as in
    the runs before the loss; the "mesh waves" lines with table entries
    and chars, saying whether the guarded pipeline holds the most. One
    run with `ANACONDA_D3D12_DRED=1 ANACONDA_MESH_FAULT_GUARD=0`, only
    when another loss is accepted: DRED's next operation `Dispatch`
    points at the waves pass, `DrawInstanced` at the assembly, geometry
    or pixel entry; a page fault with no allocation is an index past a
    buffer, with a freed allocation a stale address. If the device is
    lost with the guard on, either another pipeline shares the defect
    (its first made draw line names the new signature) or the cause is
    not the guarded draws: with no new signature, suspect the guarded
    pipeline's creation or the dispatch in its list. If the lost
    pipelines hold the most table entries the fix is the buffered
    tables for mesh waves entries (step 65).
66. Built, the largest host memory holders bounded or counted (design
    §2.1, §2.5; coding rule 19). A long replay's host memory grew for the
    whole run. The second pass of the diagnosis ranks the holders: draw
    entry texts the api lowered at pipeline creation, drawn or not, held
    at twice their length (the largest, several GiB); a 4 KiB object page
    leaked for every create call, growing with run length; the title's
    shader code copied as cache keys; the host's copies of draw texts;
    and made compute entries the host never took. Committed resources
    were few in the diagnosed run (14, 64 MiB): freeing them, (b), is a
    correctness fix, not the cause of the growth.
    (a) A `[measure] memory` line every `ANACONDA_MEMORY_LINE_FRAMES`
    presented frames (`Kind::Debug`, 600; 0 for the end line only):
    resident, Rust heap, and each large holder: committed resources live,
    made and waiting to free; draw text held, texts dropped for the bound,
    lowered again and lost; until step 76, compute entries left; the objects
    kept for the run by kind, with their count and bytes (resources over title
    memory among them); with a host GPU its compute text compiling (until
    step 76), keys aside and text queued. (66c) On Windows the line also splits resident
    memory (`PROCESS_MEMORY_COUNTERS_EX2`, Windows 10 22H2 with the
    September 2023 update or later; left out on an older system): private
    and shared resident, private commit (the commit charge) and shared
    commit, so the title's memory in page-file sections (shared) is told
    from the host's own (Rust heap, driver, compiler); and counts the
    title memory the host holds views or heaps of: `title page views`
    (the views of physical-page sections mapped into the title's ranges)
    and `title heaps opened` (heaps the host GPU opened over title
    commits), each its count and bytes (the views' bytes as the distinct
    pages they cover and the bytes mapped since step 67.8). `title heaps
    opened` is a running total kept where the holder adds or removes;
    since step 67.8 `title page views` is worked out from the views table
    when the line is written, so mapping pays nothing for it. A holder
    another thread has locked reads `busy` rather than waiting.
    (b) A resource counts its references (`AddRef`, `Release`). After a
    committed resource's last release its record leaves the registry at
    once, its buffer ranges leave the write targets (a buffer made later
    at its address starts unmarked), and its memory, record and host
    textures go when the host GPU lets go of it: once the execute after
    the release has settled, so a list recorded before the release and
    executed after it still finds them; the memory is freed behind every
    held write. No wait is added on the title thread. A resource over
    title memory keeps its record, as descriptors made from it may name
    its object: `Hatch::ResourceKeptPastRelease`, once per resource, and
    counted among the objects kept. `Map`, `GetDesc` and
    `GetGPUVirtualAddress` look the object up in the registry and refuse
    one that is not there.
    (c) A draw entry's text is held once (`anaconda_memory::ShaderText`,
    an `Arc<str>` of its length, not twice it); the host's compiled
    entries and made pipelines are keyed by its SHA-256, hashed when the
    host first asks, and the text is dropped once its entries are
    compiled. The texts not yet compiled are kept under
    `ANACONDA_DRAW_TEXT_MIB` (`Kind::Performance`, 192 since step 67.13,
    512 before; 0 reads as the default):
    past it the oldest are dropped, and one the host then asks for is
    lowered again on the thread that asked: `Hatch::DrawTextRebuilt`.
    (66c) It is lowered from a copy of the title's code kept when the half
    was first lowered (`anaconda_memory::KeptCode`), one copy for every
    half of the same code (by its SHA-256), not from the title's memory:
    a long replay read it again at its address and lost thousands of texts, as
    the title had freed or reused that code. So `Hatch::DrawTextLost`, its
    pipeline refused, now means only that the lowering itself failed, a
    bug. The kept code is not part of the `ANACONDA_DRAW_TEXT_MIB` bound,
    as a bound on it would bring the loss back: it went with the text's
    rebuild once the text was released, so only halves with a text not yet
    compiled kept code, until step 75, which keeps the code of every
    pipeline for the run; the memory line counts it (`draw code N kept
    in X`, since step 76 `shader code N kept in X`). The newest text is never
    dropped.
    (d) The report, vertex, pixel, mesh, draw entries and compute program
    caches are keyed by the SHA-256 of the title's code, taken once
    where the code is read for the pipeline and passed down, not by a
    copy of the code.
    (e) Made compute entries the host has not taken are kept up to
    `ANACONDA_COMPUTE_ENTRIES_MIB` (`Kind::Performance`, 96 since step
    67.13, 256 before; 0 reads as the default), their text shrunk to its length. Past it the oldest are dropped
    and only their code kept; one the host then takes is lowered again on
    the thread that asked, `Hatch::ComputeEntryRebuilt`. The newest is
    never dropped. Step 76 lowers an entry only when the host takes it, so
    nothing untaken is kept but the code, and the switch and the hatch are
    gone.
    Not bounded, only counted: the objects other than committed resources
    (one page each, for the run), the code of untaken compute programs,
    and the host textures of resources over title memory. Where title
    memory and committed resources live on the GPU is step 67.
    Risks: a lowering again runs under the host's pipeline lock, on the
    thread that first draws the description; a title that releases a
    resource one time too many, a bug, may release a new resource made
    at a reused record address; a list executed two executes after a
    release of what it names still reads freed memory, as D3D12 forbids.
    Proof: compiled for Linux and for a Windows target; unit tested
    headless (the line and its cadence, the objects counted by kind,
    reference counts and the last release, an unknown object refused
    unread, a released buffer forgotten by the write targets and by the
    replay's written and stale sets, a release let go only after the
    next execute, shader text held once and counted once, the text bound
    dropping the oldest and making it again, (66c) a dropped text made
    again the same after the title's code was overwritten, a text lost
    only when its lowering fails, one kept copy for two halves of one
    code, a release dropping the kept code, the live block counts, the
    compute entry bound and its rebuild counted, the program numbers by
    hash); the guards of (b), (c), (e), the text bound and the write
    targets' forgetting each seen failing without them, and (66c) the
    kept copy and its drop at release each seen failing without them.
    The resident split's test runs on Windows only; it is compiled for a
    Windows target here, not run. No test lowers a real container a
    second time: the tests hold no title code. The WARP test of a
    released resource's texture going once the execute after its
    release has settled is compiled only. Not run on WARP or in the
    game; nothing measured.
    What a run must show: the memory line flat after load; `draw text`
    at or under its bound; `committed waiting to free` near 0; `lost` 0
    and `draw code` well under `draw text` (until step 75, which keeps it
    for the run); how much of resident memory
    is shared (mostly title, also mapped images) and how much private
    (host);
    `DrawTextRebuilt`, `DrawTextLost` and `ComputeEntryRebuilt` and their
    cost; the objects kept by kind, to choose what to free next; pipeline
    create time no worse than before.
67. Stages 67.0, 67.0a, 67.1, 67.8, 67.9, 67.10, 67.11, 67.13, 67.13b, 67.14, 67.15 and 67.16 built, 67.3 begun,
    the first slices of 67.5 and 67.6 built: what the device and the run
    say about GPU-first memory (design §2.1, §2.5), measured before any
    home moves, the gate and pure half of the queue's tile mappings,
    card-memory twins of memory only draws read, upload homes of
    write-combined memory the host places, a hard cap on the host's
    system RAM, the host's own caches bounded and the pool keyed by chunk. The default-on stage the
    older text below called 67.6 is 67.7.
    (67.0) At device creation one `[graphics] device memory` line: GPU
    upload heaps (`D3D12_FEATURE_D3D12_OPTIONS16`, `GPUUploadHeapSupported`;
    "not reported" when the runtime predates the query, the Agility SDK
    question), whether resizable BAR appears on (inferred: a discrete card
    reports upload heaps only with all of its memory CPU-visible; an
    integrated GPU needs none; else unknown), the dedicated memory, and
    the local and non-local budget and usage
    (`IDXGIAdapter3::QueryVideoMemoryInfo`). The memory line of step 66
    gains `VRAM budget` and `VRAM usage` (local). A WARP test, where the
    device has upload heaps, maps a placed buffer in one, writes it on the
    CPU and checks what the GPU copies out. Without support it says so and
    passes. (A reserved buffer's tiles on such a heap moved to the 67.3
    probe.)
    (67.0a) The host runs D3D12 on Microsoft's D3D12 Agility SDK, pinned
    to 1.620.2 (`D3D12SDKVersion` 620; GPU upload heaps need 1.613.0 or
    later and Windows 11 build 26080 or later (24H2 is build 26100), plus a driver that reports
    them and, on a discrete card, resizable BAR on). `anaconda_d3d12::runtime`
    applies it once per process, before anything else touches D3D12:
    `ID3D12SDKConfiguration1::CreateDeviceFactory(620, path)` then
    `ID3D12DeviceFactory::ApplyToGlobalState`, so the exe exports nothing,
    Developer Mode is not needed, and every device is still made by
    `D3D12CreateDevice` (one device per adapter, as the presenter, `remake`
    and the tile probe need). It looks for `D3D12Core.dll` in
    `ANACONDA_AGILITY_SDK_DIR` alone when set (absolute), else `D3D12` next
    to the exe, then `agility-sdk` in `ANACONDA_WORK`.
    `python3 -I tools/agility-sdk/fetch.py [--out <folder>]` downloads the
    NuGet package `Microsoft.Direct3D.D3D12` 1.620.2, checks its SHA-256
    and each DLL's, and writes `D3D12Core.dll`, `d3d12SDKLayers.dll` and
    the licence notices (never in git). Without Python: download the
    package from nuget.org, compare `Get-FileHash` with the script's
    `PACKAGE_SHA256`, unzip it and copy `build/native/bin/x64/D3D12Core.dll`
    and `d3d12SDKLayers.dll` to the folder. One line per process,
    `[graphics] D3D12 runtime: Agility SDK 1.620.2 (version 620) from
    <folder>`, or the OS's own with the reason; the device memory line
    starts with the version the device reports. An OS runtime newer than
    620 is not handled apart: if D3D12 then refuses the pinned SDK, the run
    says the OS's own with the reason and counts the hatch, though the OS's
    runtime may be fine (unverified; raise the pin then). `ANACONDA_AGILITY_SDK=0` keeps
    the OS's runtime to compare against (deleted in design step 9); the
    SDK wanted and not used is counted `Hatch::InboxRuntime`.
    `ANACONDA_REQUIRE_AGILITY_SDK=1` makes the WARP test `tests/agility.rs`
    fail instead of skipping when the SDK was not used. Device factories
    need an OS D3D12 that has `ID3D12SDKConfiguration1`; without it the
    line says so and the hatch counts. The SDK path is passed as an ANSI
    string, so a folder that is not all ASCII is refused, said and
    counted: keep the exe, `ANACONDA_WORK` and `ANACONDA_AGILITY_SDK_DIR`
    on ASCII paths.
    Unproven on hardware: `ApplyToGlobalState` with an absolute path on
    retail Windows without Developer Mode, and the debug layer and DRED
    on the SDK.
    (67.1) `anaconda_memory::sections`: per 2 MiB section, the kinds of
    access the host sees, and the sections counted by class as they
    change. GPU reads where the resolver opens a draw's memory, second
    region or index buffer; GPU writes at a dispatch's writable region and
    the title's value writes; CPU writes at an `Unmap` naming written
    bytes; CPU reads at a `Map` naming read bytes, each section of them
    the GPU wrote; GPU-visible commits host-placed or title-placed;
    committed resources ever mapped, by dimension. A `[measure] sections
    (CPU access seen at Map/Unmap only)` line follows each memory line.
    Each count is a relaxed atomic at an existing site; no home changes.
    A `Map` or `Unmap` range is cut to the resource, and an access longer
    than the table walks only the table and counts the rest untracked, so
    a title's range costs the title thread a bounded walk.
    Limits of the table: "GPU-read only" and "GPU-written only" mean no
    `Map` or `Unmap` was seen, not no CPU access: fences or values the
    title polls with plain loads show as GPU-written only, so no home is
    chosen from this table alone. A null `Map` or `Unmap` range counts as
    the whole resource read or written, though it proves no access.
    Sections are never forgotten: a freed and reused address keeps its
    bits, and committed resources are keyed by their host heap address,
    so small unrelated ones can share a section. "Host-placed" is a lower
    bound: a commit at an address inside a range the host reserved at no
    address counts as title-placed, and `MEM_PHYSICAL` reserves are not
    counted. The VRAM figures leave the memory line without a word when
    the adapter goes stale after a removal.
    Not built: the title's plain loads and stores are not seen (the
    plan's sampled page protection would add title-thread work), nor the
    bytes in physical views and queue mappings, nor plan §5's measure
    summary table and per-kind view bytes.
    Proof: compiled for Linux and for a Windows target; unit tested
    headless (the device line and the BAR inference, the VRAM figures on
    the memory line, the section classes, a full table, ranges across
    sections, a range longer than the table, a read range over a later
    GPU-written section, a `Map` or `Unmap` range cut to the resource, the
    first map by dimension, the line). The two bounds were each removed
    and their tests seen to fail or not end. The WARP test is compiled
    only; its tiled path reports a refusal or removal instead of
    panicking. Not run on WARP,
    on hardware or in the game; nothing measured.
    What a run must show: the device line on real hardware; the
    class table after load, to choose stage 67.2 onwards.
    (67.3, begun) The queue's page mappings (queue slot 31) as tile
    mappings: each title GPU range a reserved buffer, the pool a heap
    whose tile n is pool page n, a batch one `UpdateTileMappings` call, an
    unmap null tiles. Where the pool's CPU side lives, from the title's
    set-up (step 60b, §1.2 and §1.3 of its plan): the title reserves the
    pool range itself (a physical-page reserve at no address), maps the
    pool's pages into it in order, and maps the same pages again at CPU
    twin addresses of its own, where it writes the GPU ranges' bytes. So
    the CPU sees pool pages through page-file section views at several
    title-held addresses, which a D3D12 `Map` pointer cannot be: whatever
    heap the GPU reads, the CPU side stays the section, a RAM twin, and a
    GPU upload heap buys the pool nothing a default heap does not. Homes,
    in order: the pool's own section opened in place (system RAM, no
    copy, no twin to keep: ends step 60b's views, splits and remade views,
    but GPU reads stay in RAM); a default heap with the section as its
    twin, exact only once CPU writes are copied in by write watching of
    section views and GPU writes read back before CPU reads (stage 67.5,
    design §2.2, §2.3); a GPU upload heap, the same twin rule.
    Built: `anaconda_memory::tiles` (pure): `tile_runs` turns a call's
    checked page operations into tile runs in the title's order, joining
    neighbours that follow on (a pool gap is a new run, not a split; the
    call applies runs first to last, a later one winning, as the console's
    mapping does); `check` refuses no runs, an empty run, a run past the
    resource or the heap or `u32`, a run onto no heap. `gpu::tiles`:
    `update_tiles` checks the runs, then makes the call on the queue's
    submitter thread as a job in channel order (`Queue::in_order`), after
    every list sent before it and before every list sent after, so no
    caller touches the raw queue; `probe` tries each home on a device of
    its own, made on the adapter and released before the next home's and
    before the title's (D3D12 makes one device per adapter in a process,
    so a device made while the title's lives is the title's), on two
    synthetic tiles and each reserved-buffer flag set, unordered access
    then none, never cross-adapter (the shared-heaps page says
    cross-adapter sharing does not work with `CreateReservedResource`; on
    WARP a cross-adapter reserved buffer mapped onto the opened heap
    removed the device): a tile onto heap tile 1 (offset not 0) and
    a second tile onto the same heap tile, both read by the GPU; a CPU
    write after mapping read through the tile; a GPU write through a tile
    read by the CPU; a null unmap that reads 0 and leaves the other tile;
    a GPU write to a null tile dropped (reads 0, the heap untouched); one
    list writing through the heap's placed buffer and reading through the
    tile, and one the other way, with aliasing barriers between (D3D12
    asks for one between two resources over one memory; the pool's placed
    buffer and the reserved buffers will be used in one list); an unmap
    that leaves the heap alone; and, when the debug layer runs, no error
    it stored meanwhile. The device's removed reason is asked after each
    step; a list that failed keeps what it uses alive only while the
    device is not removed, so a removal leaves no device held. Each home is
    `works` (with the flags), `not supported`, `removes the device` (with
    the flags and the reason: not usable, the step 60b path kept there,
    the gate goes on), or `WRONG` (taken but a property failed: the gate
    fails). A removal on a device of the probe's own is still a driver
    reset on hardware, so the switch is turned on only in runs
    agreed to in advance. `ANACONDA_QUEUE_TILE_MAPPINGS` (compare, default off and kept
    off, deleted in design step 9): on, the probe runs at start,
    before the title's device is made, and prints one
    `[graphics] queue tile mappings:` line,
    and each call is still served as step 60b's views, counted
    `Hatch::PageMappingNotTiled`; off, nothing changes and no probe runs.
    Not built: the reserved buffer per title GPU range and its answer at
    `use_at`, the pool heap's tile-mapped path in `pages.rs`, and the
    aliasing barrier on the replay's lists; the twin homes wait for 67.5.
    Proof: compiled for Linux and for a Windows target; the pure logic
    unit tested headless (one map and one unmap, coalescing, pool and tile
    gaps, map-unmap-map order, each refusal at and one past its bound),
    each guard removed on purpose and its test seen failing; the switch's
    registration, its default and the hatch's count once a call served
    under it unit tested. The WARP tests (the probe; the probe with the
    debug layer and on hardware, ignored by default; an unmap's place
    between two submitted lists with no wait; refusals before anything is
    sent) are compiled only. Not run on WARP, on hardware or in the game;
    nothing measured.
    What a run must show: `cargo test -p anaconda-d3d12 --test tiles --
    --include-ignored` on real hardware, the hardware line per home,
    with `ANACONDA_D3D12_DEBUG=1` too; one run with the switch on, its
    `[graphics] queue tile mappings:` line, and `PageMappingNotTiled`
    equal to the calls served.
    (67.5, first slice) Card-memory twins of title memory that only draws
    read (and, since step 123, dispatches' tables of learned commits, since
    134 draws' too),
    behind `ANACONDA_VRAM_TWINS` (`Kind::Compare`, off; default on
    and deleted at 67.7, in design step 9; design §2.2, §2.5). A held
    region that is a plain commit, write-watched, read by a draw (memory,
    second region or index buffer) and never given to a dispatch or named
    by a value write gets a default-heap buffer of its length. Draws, and
    those dispatches' tables, bind it in place of the buffer over the title's
    pages: `opened_at` answers
    it, so the resolver's four callers change by one argument, read or
    write. The title's pages stay the truth and stay opened in place, as
    the source of the copies.
    Dirty tracking is the OS's write watch: with the switch on the title's
    reserves are made with `MEM_WRITE_WATCH`, and before each execute a
    job on the queue's submitter thread, in queue order before the
    execute's lists (`Queue::in_order`), reads and resets each twin's
    written pages with the `anaconda-watch` crate (`WriteWatch::take`:
    `GetWriteWatch` with the reset flag, 64 MiB a query with room for
    every page, into the 2 MiB / 64 KiB / 4 KiB `DirtyPages`), joins the
    ranges it gives into runs (gaps up to 64 KiB, then 64 KiB and 2 MiB
    grain past 64 runs) and copies each run from the in-place buffer to
    the twin on the GPU. A new twin's watch starts all dirty, so it is
    copied whole. The reset precedes the copy, so a write during the copy
    is copied again next time. The execute's settle also waits for the
    job's fence value, so no heap closes or frees under a copy; a failed
    submit waits for it too. An execute with no list sends no job, and the
    snapshot of the twins it takes is built again only when the twins
    change. The copies run on the direct queue, not a copy queue (a
    `shortcut:` in the code).
    Not twinned, kept on the in-place path and counted: a region draws
    read that a dispatch is given or a value write names
    (`Hatch::TwinGpuWritten`; a twin made before is retired at that use; a
    dispatch refused for its region changes nothing), since a twin the GPU
    writes
    needs the tracked readback of §2.3, which is not built (67.5c); a
    section view or other memory `GetWriteWatch` does not take
    (`Hatch::TwinNotWatched`): `MapViewOfFile3` has no write-watch flag,
    so the physical-page views and the queue's page pool wait for page
    protection over every alias or for tile homes (67.5d); a region that
    does not fit the local budget less a 1 GiB reserve
    (`QueryVideoMemoryInfo`, asked when a twin is first wanted), or that
    would take all twins past `ANACONDA_VRAM_MIB` (10,240 MiB by default,
    so a run can test a smaller card; 0 for no cap), or whose
    buffer is refused (`Hatch::TwinSpilled`, tried again when its heap
    opens again). A watch read that fails copies the region whole and
    retires its twin; a job that cannot be sent retires every twin
    (`Hatch::TwinCopyFailed`); a copy list that cannot be recorded ends
    the replay rather than leave a twin stale. A reserve the OS refuses
    with the flag is made again without it (`Hatch::TwinReserveUnwatched`).
    The title calls the OS's `ReadFile` itself, and an overlapped or
    unbuffered read may be written from a locked page list after the
    watch's reset, which the watch does not list: the write-watch test of
    such a read (W7) shows it on Windows, a copy after the reset reading
    other bytes and the next watch read listing none of the read's pages.
    So at first, once the title opened a file with `FILE_FLAG_OVERLAPPED`
    or `FILE_FLAG_NO_BUFFERING`, every twin left for the run; a run showed
    that at start, so the twins did nothing. Stage 67.5b below routes the
    title's reads instead. A failed replay leaves the
    twins as they are. A start-up probe on host
    memory decides whether the device opens a heap over write-watched
    memory and the watch and copy behave; without it no twin is made and
    no reserve is changed. An integrated adapter makes none.
    Limits: system RAM is not reduced; a region is one buffer, so one GPU
    write keeps all of it in RAM; a twin stays until its region closes or
    is freed, and nothing moves when the budget shrinks (design step 9);
    a reserve committed in parts closes its region at each commit, so its
    twin is made again and copied whole; after each reset the first write
    of a page takes one soft fault on the writing thread; a tool that uses
    write watch on the same memory would hide writes; twin creation and
    the budget query run on the executing title thread, once per twin,
    timed. Left: 67.5c (GPU-written regions with tracked readback), 67.5d
    (views and the pool), homes per 2 MiB section inside one region, a
    copy queue, pages never written left out of the first copy, eviction
    (design step 9), committed resources (67.2).
    The memory line gains `VRAM twins`; the sections line gains the twins,
    bytes and copies in, dirty pages by level, whole copies and the
    regions kept in RAM by reason, with their bytes.
    Proof: compiled for Linux and for a Windows target; the pure logic
    (the bind table, coalescing, the budget rule, the counts) unit tested
    headless, each guard removed on purpose and its test seen failing; the
    reserve flag, the switch's registration and the hatch counts unit
    tested. The Windows write-watch tests (`crates/api/tests/write_watch.rs`:
    a write listed, the reset flag, a buffered and an unbuffered file read
    into a watched page, W7's overlapped unbuffered read pending at a
    reset and missed by the watch, a section view refused, an unwatched
    reserve refused),
    `anaconda-watch`'s own and the WARP tests
    (`crates/d3d12/tests/twins.rs`) are compiled only. Not run on Windows,
    on hardware or in the game; nothing measured.
    What a run must show: the write-watch tests passing, the file reads
    above all, as the title's `ReadFile` writes title memory from the
    kernel (W7 failed as first written on the Windows CI runner, the OS
    listing none of a pending read's pages, and now pins that miss); the WARP tests, which print a `skipped:` line when the
    device refuses a heap over write-watched memory; on real hardware the `[graphics] VRAM twins:`
    line; the three kept-in-RAM counts and their bytes, to see how much of
    the draw-read memory the slice reaches; bytes copied in per frame
    against the twins' bytes; `TwinCopyFailed` at 0; frame time and GPU
    waits against the run with the switch off; frames equal to that run.
    (67.5b) The twins see the title's file reads. The host learns that an
    overlapped read ended by polling `OVERLAPPED.Internal` itself, so it
    needs no completion call (`GetOverlappedResult`, a completion port)
    to be served, whatever way a title waits; `ReadFileEx` and other read
    calls are not served (Limits). `ReadFile` is
    served (`crates/api/src/files.rs`, moved off the forwarded list): a
    thin wrapper round the host's, every argument unchanged, that tells
    the run's GPU memory the destination span before the OS call
    (`GpuMemory::read_issued`) and whether the call returned
    `ERROR_IO_PENDING` after (`read_returned`), then sets the call's last
    error again. A headless tracker (`anaconda_memory::reads::PendingReads`)
    keeps each span, grown to whole 4 KiB pages, from before the issue
    until a copy job has seen the read end. Each job sweeps it once,
    before any watch reset, and marks in every twin it touches the pages
    of each read in flight or ended since the last job
    (`WriteWatch::mark`, `DirtyPages::mark_range`). A pending read's end
    is found by the job: `anaconda_watch::overlapped_done` reads the
    title's `Internal` with `ReadProcessMemory` on the own process; not
    `STATUS_PENDING`, or unreadable, is ended (the OS writes it after the
    bytes, and the title lets go of an `OVERLAPPED` only after its read);
    an unreadable one is counted, `Hatch::TwinOverlappedUnreadable`. A
    read issued on an `OVERLAPPED` ends the returned reads before it on
    that `OVERLAPPED`, as a title reuses one only once its read is over,
    so a title that reads back to back on one `OVERLAPPED` keeps one read
    in flight. Before the first twin's watch, each issue polls the
    returned reads, so with no twin the list stays small. Once tracking
    has stopped, every sweep copies the twins whole until they leave, so
    a job sent between the stop and their leaving copies no stale page.
    A read whose call has not returned is never polled. A span leaves
    only at a job whose sweep saw its read end, before that job's reset,
    so the copy that follows holds the whole read; a read pending at a
    reset is listed again at every job until then. Ended reads before the
    first twin's watch are dropped, as a new twin is copied whole. Opening
    a file overlapped or unbuffered no longer lets the twins go. Bounds: at
    most 1,024 reads in flight; past that with none ended, tracking stops
    and every twin leaves for the run (`Hatch::TwinUnseenReads`, the one
    fallback left); at most 4,096 ended spans between two jobs, joined;
    past that every twin is copied whole once (`Hatch::TwinReadsCollapsed`).
    The host's own storage-queue reads are synchronous and buffered, which
    the watch lists, so they are not told. No new switch: it is part of
    `ANACONDA_VRAM_TWINS`. The sections line gains the reads tracked, the
    most in flight and the twin bytes marked for them.
    Limits: `GetProcAddress("ReadFile")` now answers not found, as for
    `CreateFileW` (it answers forwarded functions only); an overlapped
    socket receive into twinned memory is not looked at; nor is
    `ReadFileEx`; a long read in
    flight is copied at every execute until it ends.
    Proof: the tracker unit tested headless (whole pages, swept once
    ended, kept while in flight, no poll before return, dropped before a
    watch, joined, the collapse, the cap, a chain on one `OVERLAPPED`
    never filling the list, settling at each issue before a watch,
    everything swept once full, an unreadable `OVERLAPPED` counted), each
    guard removed on purpose
    and its test seen failing; `mark_range` unit tested; the hatch count
    unit tested. Compiled only for a Windows target: `overlapped_done`
    and `WriteWatch::mark` tests, the served `ReadFile` tests (told before
    the bytes land, last error kept, pending exactly as the call
    returned), and the WARP tests (a stand-in pending `OVERLAPPED` copied
    at each execute until it reads ended, then once more; an overlapped
    unbuffered read pending at an execute reaching the twin on every try;
    reads past the cap letting every twin go once). Not run on Windows,
    on hardware or in the game; nothing measured.
    What a run must show: no `every twin leaves` line and the twins made;
    `TwinUnseenReads`, `TwinReadsCollapsed` and
    `TwinOverlappedUnreadable` at 0; reads tracked above
    0 with the most in flight small, and bytes marked for reads against
    bytes copied in; frames equal to the run with the switch off, above
    all during loading; on the Windows runner the WARP test of a pending
    read passing with at least one try pending, and W7 still pinning the
    OS's miss.
    (67.6, first slice) Upload homes: title GPU memory whose only home is
    card memory the CPU writes through a GPU upload heap's mapped pointer
    (`D3D12_HEAP_TYPE_GPU_UPLOAD`, resizable BAR; Agility SDK 1.613 or
    later, a Windows 11 24H2 build and a driver that reports it), behind
    `ANACONDA_UPLOAD_HOMES` (`Kind::Compare`, off, deleted in design step
    9). A `Map` pointer cannot be placed at an address the title chose, so
    a home is made only where the host picks the address and the title
    sees the memory at that one address: an `XMemVirtualAlloc` at no
    address that reserves and commits in one call, GPU-visible, not
    `MEM_PHYSICAL` and not a placeholder (`anaconda_memory::homes::wanted`).
    Of those only memory the title declared `PAGE_WRITECOMBINE` is homed:
    that is the contract an upload heap keeps (reads are slow), and a home
    cannot move back to system RAM at the same address once the title
    holds it. The call makes a zeroed heap of the length rounded to 64
    KiB, one buffer across it with unordered access, and one `Map` for its
    life (`TitleMemory::upload`), and returns the pointer; no system RAM,
    no heap opened over RAM and no twin exist for it. The title may assume
    its allocation is 64 KiB-aligned, but a device may map an upload heap
    at any page (WARP, a UMA device, maps 0x2000 past a 64 KiB boundary,
    and placed buffers sit at 64 KiB heap offsets, so no placement fixes
    that): where the map is off the grain the heap is made again 64 KiB
    longer (`homes::padded`) and the title gets the first aligned address
    in the mapping (`homes::home_in`); the heaps remember that the device
    skews, so each later home is made padded at once. The held region then starts at the
    mapped pointer, the buffer's byte 0, so every GPU offset stays an
    address less the region's base; the title-facing home (the address
    and length returned, `homed`, `region`, the frees and their zeroing,
    the host CPU reads counted) is the aligned address and the rounded
    length, ending where the region does, and the heap's whole size is
    what the home counts on the card, judged again against the budget and
    the cap once padded. The region is born
    open in the held map, so `opened_at` answers its buffer with no caller
    changed; `close` skips a home, `bind_twin` answers it before any twin
    state changes, and the title RAM opened gauge and `opened()` leave it
    out. A request inside a home is answered there (a commit that lies
    wholly in the home gives its address, anything else null). Twins and
    homes share `ANACONDA_VRAM_MIB` and the card budget less 1 GiB; a home
    is not judged while an execute's twins are. A free goes through the
    same waits as any open region and never calls the host's free, and
    `VirtualFree`'s type reaches it: a `MEM_RELEASE` of length 0 at the
    base drops the heap, one inside or one with a length is refused; a
    `MEM_DECOMMIT`, of part or all of the home (length 0 at the base is
    all of it), zeroes its pages and keeps them, the heap with them; one
    of length 0 inside is refused. Homes still held when the
    heaps drop are leaked (`shortcut:`), as title threads may still write
    them. A start-up probe on the title's device, before the title runs
    (P1 made, aligned, zeroed; P2 and P3 CPU writes the GPU reads and GPU
    writes the CPU reads, twice across executes; P4 the OS says the mapped
    pages are committed and readable, as the host's guards ask; P5 an
    unbuffered overlapped `ReadFile` straight into the pointer), prints
    one `[graphics] upload homes:` line; a failure makes every wanted
    home `Hatch::UploadHomeNotAvailable`. An integrated adapter homes
    nothing. Kept in system RAM and counted: no upload heaps or the probe
    failed (`UploadHomeNotAvailable`); past the budget or the cap, or the
    heap, buffer or map refused, or a padded heap past the budget or the
    cap (`UploadHomeSpilled`); the home's shape not declared write-combined
    (`UploadHomeNotDeclared`, a design-rule RAM home, counted as
    `TwinGpuWritten` is); a decommit of a home is
    `UploadHomeDecommitKept`. The sections line splits host-placed commits
    by write-combined and counts GPU-visible reserves at no address that
    commit nothing (this part needs no switch, to size the slice), and,
    while homes are on, ends with the homes, their bytes, the time to make
    them, the bytes kept in RAM by reason, the host CPU bytes the
    host read through homes (the resolver's reads, the root tables of
    `TitlePages`, the mesh arguments and the logged vertex bytes; a home
    is never asked of the OS for readable pages, as it is committed for
    its life) and the decommits kept; the probe says whether the
    working-set query answers for a home's pages;
    the memory line gains `VRAM homes`.
    Limits: the queue's page pool, every physical-page view and every
    title-placed commit (title-chosen or several aliases; likely the bulk
    of title GPU memory) are not reached; nor reserves committed in parts,
    host-placed commits not declared write-combined, committed resources
    (67.2) or textures. A home never moves or is evicted. The readable
    checks of buffer views and physical ranges read no bytes and are not
    counted. A title that queries
    or commits a home through the kernel's own `VirtualQueryEx` or
    `VirtualAlloc` sees the driver's mapping, not served or counted. On a
    device removal no home is unmapped or released, and a removal while
    homes are held is taken as fatal (title threads may fault through
    the pointers) until R1 has run on hardware; a dispatch writing a home
    through unordered access is not probed, so P6 (one such dispatch) is
    needed before any default-on. A
    capture tool may miss CPU writes to a home (`TrackWrite` is not
    called).
    Proof: compiled for Linux and for a Windows target; the pure logic
    (the request rule at each bound, rounding, alignment, the aligned home
    inside a padded mapping, the free table,
    the counts and their line), `XMemVirtualAlloc` and `VirtualFree` over
    a fake GPU, the lines, the switch's registration and the options unit
    tested headless, each guard removed on purpose and its test seen
    failing. The probe and the WARP tests (`crates/d3d12/tests/homes.rs`
    H1 to H7, each checking the fallback and printing `skipped:` where
    WARP makes no upload heaps; `tests/homes_removal.rs` R1, a write and a
    read through a home after `RemoveDevice`) are compiled only. Not run
    on Windows, on hardware or in the game; nothing measured.
    What a run must show: first, with every switch off, the sections
    line's write-combined host-placed bytes, to decide whether the slice
    is worth turning on; then, on hardware with the Agility SDK and the
    switch on, the `[graphics] upload homes:` line (P2 and P5 above all),
    the homes and their bytes, the four hatch counts and the bytes kept by
    reason, resident system memory down by the homes' bytes against the
    switch-off run, the host CPU bytes read through homes, frame time
    against that run, frames equal, a free of a home, and no failure of a
    kernel memory call on a home.
    (67.8) A hard cap on the host's system RAM, `ANACONDA_RAM_MIB`
    (`Kind::Hatch`, default 0: no cap; deleted in design step 9, when
    residency gives system RAM a budget; a hatch, as a shed text whose
    rebuild fails is lost and can change what is drawn), so a run never
    takes the machine's memory: system RAM is only a spill (design §2.1,
    §2.5). What
    is capped is the host process's resident memory
    (`ResidentSplit::resident`): its private working set, plus its shared
    working set held to its shared commit, since the page pool's aliased
    views count a page once per view in the working set but its section
    is committed once. It was first the commit, private and shared; a run
    showed the title commits its whole memory at start (the page pool's
    `SEC_COMMIT` section and its own reserves), so a cap on commit ended
    the run before any frame while a fraction of it was in RAM. The shed
    line and the stop text still give private and shared commit apart. No fixed default fits
    every machine, so the run script sets it. While it is set, a thread
    of its own (`ram cap`, never a title thread) reads the resident and commit
    split every 250 ms, one system call a check (`anaconda_measure::memory::
    cap_step`). Over the cap, it drops what can be made again: every kept
    rebuildable draw text (`anaconda_memory::shed_text`, as the step 66
    bound evicts) and, until step 76, every made compute entry the host had
    not taken, its code kept, counted `Hatch::RamCapShed`, with one `[measure] ANACONDA_RAM_MIB:` line of
    resident memory, the commit (private and shared), the cap and the bytes dropped. Still
    over it at the next check, the run is ended through the time limit's
    path, its full report then `process::exit(1)`, counted
    `Hatch::RamCapStopped`; its outcome names the commit and the cap in
    bytes, the private and shared commit, the Rust heap and the four
    biggest holders of RAM on the memory line (`biggest`; the commit
    split, committed resources and card memory are not ranked; the Rust
    heap and `title page views`, by the pages they cover, are). The page
    views are the title's own memory, which the host cannot shed, so
    their rank only says where the commit is; they are at most their
    sections' commit, charged when a section is made, not when viewed.
    `title page views` reads `N over X MiB of pages (Y MiB mapped)`: the
    views, the distinct pages they cover and the bytes they map. Step
    60b maps one pool page at many GPU addresses, so the views alias and
    the mapped bytes overstate the RAM by many times, far past the shared
    commit. When the line is written, `anaconda_api::page_views` takes
    the physical-page table's lock without waiting (`busy` while another
    thread holds it) and joins the views' page runs, sorted, into one
    union (`page_views_in` in `crates/api/src/physical.rs`,
    `Holder::Views`): a page counts once while any view maps it, and
    mapping and unmapping on the title thread pay nothing for it. After
    a shed the cap re-arms only once the commit is an eighth under it
    (`CapStep::Near` until then), so a commit hovering at the cap stops
    the run rather than shedding, and lowering every text again, without
    end; under that, a later overrun sheds again. A check the system
    gives no split for is skipped, counted `Hatch::RamCapUnread`. The
    time limit, the cap and the title's own exit cannot both report
    (`ENDING`): a title that exits while another is reporting waits for
    the process to end. A set cap on a system that gives no commit split
    (before Windows 10 22H2 with the September 2023 update; any other
    OS) refuses the run. The memory line gains `game memory in VRAM`, the
    twins' and the homes' bytes together, while either is on; a twin's
    region keeps its system RAM copy too, a home's does not.
    Limits: what is committed between two checks can pass the cap, so it
    is hard at 250 ms grain, not per allocation (a job object's limit
    would be exact, but fails allocations inside the title or a driver
    and ends the run with no report). The shed reaches only the Rust
    heap's rebuildable cache of draw texts, bounded already by
    `ANACONDA_DRAW_TEXT_MIB` (and until step 76 untaken compute entries), a
    small part of the commit when the page pool, title commits and the driver hold the rest, so a stop
    is the usual outcome of an overrun; the allocator may also keep freed
    blocks committed. Title memory is never dropped or moved (that is
    design step 9). `game memory in RAM` is not shown: no live count of
    the title's commits exists (`sections` counts commit events), so the
    RAM side stays `title page views` and the commit split; a live count
    needs per-region decommit tracking in `crates/api/src/xmem.rs`.
    Proof: compiled for Linux and for a Windows target; `cap_step` at
    each bound and its re-arm, the saturating commit, `biggest`, the stop
    text, the text shed and its rebuild, the entries' trim to nothing,
    the memory line's new figure, the holders ranked, the views' cover
    over aliases, overlaps and unmaps in the views table, and the refusal
    off Windows unit tested headless. The cap thread, the system call and
    the stop are compiled only. Not run on Windows, on hardware or in
    the game; nothing measured.
    What a run must show: at a cap set under the run's known commit, the
    shed line and then the stop line, with its report; no shed or stop at
    0; at a cap above the run's peak, frames equal to the run without it.
    (67.9) The pool touch census, `ANACONDA_POOL_TOUCH_CENSUS`
    (`Kind::Debug`, default off; deleted in step 67.13 of the pool plan,
    or with the plan): the first slice of moving the queue's page pool's
    GPU copy to card memory, which measures before anything moves (design
    §2.1, §2.5). It asks no new thing of the driver: no D3D12 call, no
    protection change, no handler, and `ANACONDA_QUEUE_TILE_MAPPINGS`
    stays off. On, a `[measure] pool touch:` line follows the sections
    line at each frame's memory line (none at the end of a run or a stop),
    sampled after the memory line is read. The physical-page table is
    copied without waiting (`busy` while held) and let go; then each view
    is asked which of its 4 KiB pages are in the working set
    (`anaconda_watch::query_working_set`, the one working-set query,
    shared now with the shader and title-memory readers), trimmed with
    `VirtualUnlock` (on memory not locked it takes the pages out of the
    working set, contents kept, answering `ERROR_NOT_LOCKED`), and asked
    again. A `VirtualUnlock` that succeeds found the view's pages locked
    (no host code locks any, so a driver did) and unlocked them instead:
    it is counted `unlocked` on the line and `Hatch::PoolCensusUnlocked`
    in the run. A busy line and each view whose query or trim the OS
    refused are counted `Hatch::PoolCensusSkipped`. `anaconda_memory::touch`
    rolls the answers up per 64 KiB pool page, a page touched when any
    4 KiB part of it is present through any view, and names each view by
    its range: the registered pool, a GPU-visible range, or neither (the
    title's CPU slots). A frame that stayed through the last trim is no
    touch; a newly mapped page is not cold; a page with a frame the trim
    left, or seen through a refused view, is never cold, as a trim could
    not hand it back. The line reads `in T ms, sample N of V views (R
    refused, U unlocked), pages live X, touched Y (pool range a, CPU
    slots b, GPU ranges c), host wrote W, left by the trim L, cold for
    1/2/4/8 lines g/h/i/j; frames present after trim, per view: pool
    range d, CPU slots e, GPU ranges f; available RAM A before the
    sample, B after; title private commit at least P in K allocations,
    the rest of private commit Q`. `T` is the whole line's time on the
    title thread that writes it, the private-commit walk included. `live`,
    `touched`, `left` and `cold` are distinct 64 KiB pool pages; the
    frames present after trim are 4 KiB frames summed per view, so a
    frame present through two aliases counts twice and the two sets of
    figures are not fractions of each other. `host wrote` is the pool
    pages `physical::write_pages` wrote with no view since the last line,
    counted only when written. `available RAM` is the system's (free,
    zeroed and standby pages), read before and after the sample: the
    check that a trim returns real RAM and not only working-set entries.
    The last part splits the process's private commit:
    `crates/api/src/xmem.rs` keeps the addresses `XMemVirtualAlloc` and
    `XMemAlloc` gave the title (one branch when the census is off),
    forgets one the title releases, and at the line sums the committed
    private regions of each live allocation (`VirtualQuery`). `P` is a
    lower bound on the title's share: the title's own calls to the
    kernel's `VirtualAlloc` are not hooked, and allocations served by a
    home are not kept, so both are in `Q`. The title's C runtime heap is
    the host's process heap and is in `Q` too, with the Rust heap, the
    driver, the compiler and the title's image; the page pool is shared
    commit, not private.
    How to read it, over two runs of one scene and length, off then on:
    off, the frames, memory line and hatch counts are unchanged; on, the
    run ends, no device is removed and frames are the same, and the
    line time and frame-time cost of the soft faults are stated. Go for
    67.10 needs all of: a cold set at 8 lines that is a large part of
    `live`; `unlocked` 0 and `left by the trim` near 0; and available RAM
    that rises across lines by about the bytes the trim took out (a rise
    can lag a line, as dirty pages wait on the modified list to be
    written to the page file). A small cold set means the CPU keeps
    touching the pool (stop). `unlocked` above 0, pages left by the trim
    under GPU ranges, or pages that leave the working set with no rise
    in available RAM mean the driver pins pages under opened heaps (67.11
    is needed before any saving). Touches mostly through GPU ranges mean
    host readers are the cost (move them to the pool view in 67.10).
    Limits: a page out of the working set is not proof its RAM is free
    (a driver can lock the physical frames without holding the page in
    the working set), hence the available-RAM check, which is
    system-wide and so moves with other processes too; a read and a
    write look the same; Windows may map neighbouring pages on a soft
    fault, so touches can be overstated (the 64 KiB roll-up hides most
    of it); the trim changes timing and lowers the next memory line's
    resident figures; a driver that copies through the user address
    shows as a CPU touch; the first line has no trim before it, so its
    touches are every present page.
    Proof: compiled for Linux and for a Windows target; the roll-up
    (aliases, a 4 KiB touch, cold runs, new and vanished views, frames
    kept through a trim and kept out of cold, a refused view kept out of
    cold, no input), the views' kinds, the line's text, the busy table
    and the title-commit fold that puts back no released address unit
    tested headless. The Windows test of two views of one section (a
    write named by its view's kind only, the bytes the same after the
    trim, nothing unlocked) and the working-set test are compiled only.
    The plan's WARP test of a draw surviving a trim under an opened heap
    is not written. Not run on Windows, on hardware or in the game;
    nothing measured.
    (67.13) The host's own heap under a bound. Step 76 keeps no compute
    text and no untaken entry, so these went with it: `compute compiles
    deferred` in (a), the bound on compute texts compiling, its deferred
    dispatches and the sweep of compute answers in (d),
    `ANACONDA_COMPUTE_ENTRIES_MIB` in (e) and one of (f)'s six hatches. The pool
    moves to card memory in 67.10 to 67.12; this stage cuts the host's own
    RAM, by bounding the caches it can rebuild, default on. Read of the last
    memory line: the named holders overlap (a queued compile job held the same
    text `draw text` and `host compute text compiling` count, and a draw text
    dropped for its bound stayed alive in the queue, uncounted), `committed
    resources` are Rust heap, and `pipeline state N kept` is the title's
    pipeline records (one page each, never freed), not host pipeline states,
    whose count was on no line.
    (a) Named: the counters line's key bytes add `host pipelines` (kept,
    dropped, made again with the creates' time, executes over the cap),
    `host compute states` (compute, mesh waves and wide states made),
    `host compiled code` (blobs and bytes in memory, bytes spilled, read
    back, spill refused) and `compute compiles deferred`; the memory line
    names host pipelines, host compute states and host compiled code. The
    RAM cap's biggest holders now rank committed resources (only the
    running `committed made` total is left out).
    (b) Compiled draw entry code is shared (`Arc<[u8]>`), not copied for
    each pipeline made from it, and kept in memory up to
    `ANACONDA_COMPILED_CODE_MIB` (`Kind::Performance`, 128); past it the
    least recently used goes to a spill file of the run in the system's
    temporary folder, only appended to and without a name once open
    (unlinked on Unix, delete-on-close on Windows, so an `exit` or `abort`
    leaves nothing behind), and is read back when a pipeline is made from
    it, counted `Hatch::CompiledCodeReread`. Spilled, not dropped: an
    entry's text is released for good once compiled, so a dropped blob
    could not be compiled again. Once the file is refused (not made, or a
    write fails) spilling stops for the run and code stays in memory,
    counted once, `Hatch::CompiledCodeSpillFailed`. A draw entry compiled
    aside whose pipeline is never asked for again has its code moved to
    the store and its text released by a bounded sweep each execute.
    (c) Host graphics pipeline states are capped by
    `ANACONDA_PIPELINES_KEPT` (`Kind::Performance`, 8192). Once an execute
    the least recently asked-for past the cap are let go, at the settle,
    never one asked for in the execute that just ended (an execute that
    drew more than the cap counts `Hatch::PipelinesOverKept`); one asked
    for again is made again on the asking thread from its kept key and
    code, counted `Hatch::PipelineRemade`, and its draw counts as one that
    waited. A remake whose code cannot be read back refuses that draw
    only, counted `Hatch::PipelineNotRemade`, and is tried again at the
    next draw. Every draw, mesh draw and dispatch keeps a clone of its state
    in the execute's `kept` until the settle after its fence, so letting
    go of the cache's handle frees a state only after its last use.
    Compute, waves and wide states are counted, not capped: their code is
    not kept, so making one again means a full compile.
    (d) Compile texts under bounds: a draw compile job holds the
    `ShaderText` and reads its text when a worker takes it, so queued
    draw text is under `ANACONDA_DRAW_TEXT_MIB` and one dropped meanwhile
    is lowered again on the worker, counted `DrawTextRebuilt` or
    `DrawTextLost` in the run the text was made in. A text not held when
    its job is queued is not lowered on the replay thread only to rank
    it: it ranks by its length, as an FXC entry. A queued draw job holds
    no text, so `host text queued` counts only jobs that hold theirs. A
    new compute program is not taken from the api side while the compute
    text compiling is over `ANACONDA_COMPILE_TEXT_MIB`
    (`Kind::Performance`, 256, above the last run's peak): its dispatch
    is refused as compiling, as one compiling is, until texts go, counted
    `Hatch::ComputeCompileDeferred`; a program marked urgent for a mesh
    draw is always taken. Each execute a bounded sweep takes the answers
    of a few compute jobs that are over, so a program compiled and never
    dispatched again lets go of its text.
    (e) Defaults lowered: `ANACONDA_DRAW_TEXT_MIB` 512 to 192,
    `ANACONDA_COMPUTE_ENTRIES_MIB` 256 to 96. Every setting draws the
    same frames; lower bounds cost more lowering, made-again pipelines
    and read-backs, which the lines count.
    Not in this stage: the stop names a description's facts copy are
    still copied (sharing them changes the facts type the resolver reads;
    since 67.13b the halves hold none), the title's pipeline records are not freed or their
    releases counted (a bind dereferences the title's pointer with no
    registry check), and the 67.8 shed does not drop compiled code.
    (f) Hatches: the six hatches above are kept as running totals on the
    replay side, which reaches no tally, and the host adds their growth
    to the run's tally each time it reads the host's counts (each memory
    line, the RAM cap's stop, the time limit and the run's end).
    Proof: compiled for Linux and for a Windows target; the pipeline cap's
    choice, the code store with its spill file, the compute text sweep,
    the counters line, the memory line's holders and the hatch totals
    unit tested headless.
    Not run on Windows, on hardware or in the game: the real pipeline
    count, remake rate and time at 8192, spilled bytes and the heap's fall
    are not measured.
    (67.13b) A draw entry's stop names written when asked for, not kept
    (design §2.5). Runs 329 and 330 ended with 2,817 and 3,290 MiB of
    Rust heap, about 70% of it on no counter; the largest holder found
    by reading the code is the stop table every vertex, pixel and mesh
    half keeps for the run, held twice: as its `stops` and as one written
    name a slot. The names follow from the stops alone, and only the
    facts of a description a draw asked for hold them (`DrawFacts`), to
    word a log line. So `DrawEntry` has `stop_names()` in place of the
    field, `Described::make` writes them for the pipeline it hands over,
    and the title's create of a pipeline, which never read them, is given
    none. The log's words are unchanged, nothing is skipped, so there is
    no switch and no hatch. A compute entry's names stay a field: the
    resolver sizes its `stops` buffer by them, and the entry is taken
    once. Not in this stage: the names each description's facts copy, the
    stops themselves (an instruction's text is cloned for each of its
    stops), the stops and names of compute entries not yet taken, which
    their bound does not count (none since step 76), and a counter for what the halves hold.
    Proof: the names of a vertex, a pixel and a mesh entry equal to those
    written from the lowered program and one a slot, and those a made
    description hands over, unit tested headless.
    Run 333 (this change, run 330's settings; headless on the owner's PC):
    1,975 MiB of Rust heap once the loading is done, against 2,769 in
    runs 331 and 332 without it, so about 790 MiB less. The run still
    stopped at the 12,000 MiB cap, at 304 s: in its last 28 s private
    memory beside the Rust heap grew by about 1.8 GiB while the driver
    made the pipelines of four compute programs of 1.3 to 1.6 MB at
    once, which this stage does not touch.
    (67.10) The pool keyed by chunk, `ANACONDA_POOL_VRAM`
    (`Kind::Performance`, default off; default on in step 67.13 once a PC
    run passes the gate of 67.12; the per-view path for pool views is
    deleted in design step 9): the plumbing for keeping the queue's page
    pool in card memory by chunk, with no change to what the GPU sees
    (design §2.1). The owner skipped the 67.9 measuring run, so this
    stage counts what that run would have sized. `GpuMemory` gains
    `pool_section`, `pool_view` and `pool_written`, each with a default
    that is the path before it, so `crates/api` reads no switch:
    `physical::allocate` tells each section, `view_run` every view (CPU
    slots too, with its first pool page and whether its host protection
    is read-write) through `xmem::track_view`, and `write_pages` each
    piece it wrote, by page. `anaconda_memory::pool` is the pure half: a
    page names a page of one section, a section's pages group into 2 MiB
    chunks (`CHUNK_PAGES` 32, a guess the counts check; a section's last
    chunk may be short), and a view is keyed by the chunks it covers and
    its offset in the first. With the switch on, `TitleHeaps` keeps the
    sections, keys each GPU-visible view's region, and at the first
    GPU use of each region (and its first write) adds its chunks to the
    used (and written) set; every view still opens its own heap over
    system RAM. `Opened` became a struct with the buffer byte that holds
    the region's base (`at`, 0 for every buffer made today), so a buffer
    that holds a whole chunk can answer for each alias in 67.11; a
    dispatch refuses a region that starts inside its buffer. The
    `[measure] sections` line ends, while on, with `pool views keyed K
    (across a chunk C, of no section N), pool chunks GPU-used U of B
    bytes, GPU-written W of X bytes by V views`: `B` is the card memory
    chunk twins of every used chunk would take, `C` and `W` what 67.11
    must keep in RAM. One `[graphics]` line at start says whether the
    device makes the GPU upload heaps the later stages need (the homes'
    probe, run once for both). Nothing is skipped, so no hatch; tile
    mappings are not touched.
    Proof: compiled for Linux and for a Windows target; the chunk
    arithmetic (a page's section and chunk, a short last chunk, a view
    inside one chunk and across two, a view of no one section, `u64`
    bounds), the counts (three aliases of one page give one chunk, a
    view counted once and its write once), the view's fields, the
    no-GPU count and the line unit tested headless. The Windows test of
    the calls from `allocate`, `map`, `map_pages`, `unmap_span` and
    `write_pages` and the WARP test (two aliases of one page open two
    heaps and count one chunk) are compiled only. Not run on Windows, on
    hardware or in the game; nothing measured.
    (67.11) The pool's chunk twin in card memory, under the same switch
    (design §2.2, §2.5). Where the device makes GPU upload heaps, heaps
    open at first use and the fault handler installs, a chunk the GPU
    reads gets a twin in a GPU upload heap, judged against the card's
    budget and `ANACONDA_VRAM_MIB` with the VRAM twins and the upload
    homes under one making lock. Every alias of the chunk binds the twin
    at its offset (`Opened::at`), so no heap opens over any of them and
    the driver makes none of their pages resident. A page is fed at the
    GPU's first use of it, copied from a read-only host view of the
    section (address space only: the section's own pages, never a
    second RAM copy) after it is made read-only in every writable
    alias. `anaconda_watch::guard` registers one vectored handler, first,
    at the first twin; a CPU write to a fed page faults once, the pool's
    pure watch (`anaconda_memory::pool::Watch`) marks it dirty and the
    handler makes that alias's page writable again. A copy job on the
    submitter thread, before each execute's lists, copies the dirty
    pages in and protects them again. A kernel file read pins its span
    writable from before the OS call until the reads in flight no longer
    hold it (`PendingReads::in_flight`); the host's own writes fault and
    are caught; a view unmapped leaves the watch first. A chunk keeps the
    per-view path for the run, every alias writable before any heap
    opens, counted: GPU-written (`TwinGpuWritten`), a GPU-used view
    across two chunks (`PoolChunkCrossed`), over the budget or the cap,
    or refused (`TwinSpilled`), a protection refused
    (`PoolProtectRefused`), dirty in 16 of the last 64 jobs
    (`PoolTwinHot`), or
    the copy job not sent (`TwinCopyFailed`). A GPU-visible view of no
    known section is counted `PoolChunkNoSection`. The whole path is off
    for the run, counted, with no upload heaps, heaps opened at commit or
    no handler (`PoolVramUnavailable`), more reads in flight than tracked
    (`TwinUnseenReads`), or a served `ReadFile` refused with
    `ERROR_NOACCESS` (`PoolReadRefused`). The memory line gains `pool in
    VRAM` (chunk twins and their card bytes, also in `game memory in
    VRAM`), and the sections line the twins, the bytes fed and copied,
    the jobs, the write faults and the chunks kept by reason. RAM falls
    only where an alias's heap is no longer opened; the trim that gives
    fed pages back is stage 67.12. Tile mappings are not touched.
    Proof: compiled for Linux and for a Windows target; the watch (feeds,
    faults in writable, read-only and no aliases, an unfed page, the
    clean, a new and a removed alias, pins and their replacement, hot,
    leave, host writes), the reads in flight, the page bits and runs,
    the kept counts and the hatch table unit tested headless, and each
    guard of the watch removed once and its test seen failing. The
    Windows tests of the protection and the handler (a section view
    read-only and back, a write faulting once and landing while the
    other view stays writable, a buffered `ReadFile` into a protected
    page refused with `ERROR_NOACCESS` and no handler call), of a read
    refused told to the GPU, and the WARP test (two aliases share one
    twin, a CPU write through either lands, a GPU write keeps the chunk
    in RAM; `skipped:` with no upload heaps) are compiled only. Not run
    on Windows, on hardware or in the game; nothing measured.
    (67.12) The RAM under quiet twinned pages given back, under the same
    switch (design §2.5). `anaconda_watch::guard` now holds the
    working-set trim (`VirtualUnlock`, contents kept) and query, moved
    from the 67.9 census, which calls them. The pool's watch keeps, per
    fed page of a twinned chunk, whether the trim took it out, how many
    samples in a row found it clean (a dirty mark, a clean or a pin
    starts again) and how many times it came back. A `pool-trim` thread
    owned by `TitleHeaps`, woken every 64 copy jobs and joined on drop,
    samples the watch: a page clean for 8 samples is trimmed in every
    alias, read-only ones too, and in the chunk's host view; a page out
    that is present again counts as come back, and at its second return
    it is kept in the working set for the run (all three numbers are
    `shortcut:` guesses). Each chunk is trimmed under the watch's lock,
    so it cannot leave, and no heap can open over its aliases, while its
    pages are trimmed; a write meanwhile waits in the handler. Nothing
    is discarded: a trimmed page comes back by a fault with its bytes. A
    refused trim or query leaves its pages counted as not trimmed
    (`PoolTrimRefused`, also when the thread does not start); a trim
    that unlocked locked pages stops trimming for the run with one loud
    line (`PoolTrimUnlocked`). The census samples nothing while the
    switch is on, counted `PoolCensusSkipped`, and its deletion moves to
    step 67.13 (an open decision of the owner's). The memory line gains
    `pool trimmed from RAM` (the pool pages out of the working set at the
    last sample, each once however many views alias it; not ranked as
    RAM held, and stale by at most one sample after a chunk leaves), and
    the sections line ends with the same bytes, the pages that came back
    and those kept, and the trims refused and stopped. Together with
    67.10 and 67.11 the memory line reads, while the switch is on: `game
    memory in VRAM` (twins, homes and chunk twins), `pool in VRAM` (chunk
    twins and their card bytes) and `pool trimmed from RAM`; the sections
    line the keys, the used and written chunks, the twins, feeds, copies,
    jobs, faults, chunks kept by reason, and the trim's counts.
    Proof: compiled for Linux and for a Windows target; the trim policy
    (listed after its quiet samples and not before, a dirty mark, a
    clean or a pin starting the count again, out pages listed to check
    and not to trim, a page that came back its most never listed again,
    a chunk that left dropped, a page dirtied after the sample not
    trimmed, runs over every alias and the host view), the counts, the
    hatch table, the census's refusal and both lines unit tested
    headless, and each guard of the policy removed once and its test
    seen failing. The Windows tests of the trim and the query (two views
    of one page trimmed together keep their bytes, a read brings a page
    back, a locked page answers unlocked) and the WARP test (a quiet
    twinned page trimmed through both aliases keeps its bytes and its
    twin, is counted back after a read, and a write after the trim
    faults once and lands; `skipped:` with no upload heaps) are compiled
    only. Not run on Windows, on hardware or in the game; nothing
    measured.
    (67.11 and 67.12, after review) A twin's copy lock is held from the
    take of its pages to the end of their copy, by the feed and the job,
    so an older copy never lands over a newer one. A fault the watch
    does not answer whose page is writable now (its alias freed, or the
    watch given back, while it waited) is made again
    (`guard::writable_now`). A GPU-visible pool view is keyed under the
    same hold as its commit, and a commit refused drops its key. A twin
    the watch does not know turns the path off (`PoolVramUnavailable`)
    rather than bind unfed. A use of pages the route knows fed takes no
    watch lock. The job runs at every execute with lists, twins or not,
    so pins never outgrow one execute's reads; once read tracking stops
    it copies every twin whole. A value write leaves every chunk it
    lands in. A new alias of a fed clean page is protected at its map
    rather than marked dirty. A read also pins its `OVERLAPPED`. Hot is
    16 dirty jobs of the last 64, not 8 in a row. A trim sample lists
    about 64 MiB at most, and a refused trim waits its quiet samples
    again. Known risk, not fixed: a title thread suspended inside the
    handler holds the watch's lock (no spin, rule 22).
    (67.14) Card memory the CPU writes without GPU upload heaps, a
    follow-up to 67.6 and 67.11, `ANACONDA_NVAPI_CPU_VIDMEM`
    (`Kind::Compare`, default on; only the switch, the comparison path, is
    deleted in design step 9, the vendor path stays). Where the
    title's device makes no GPU upload heaps, the vendor's driver library
    (`nvapi64.dll` from the system folder, loaded at run time, release 465
    on; ids and layouts from its MIT headers) makes upload-type heaps
    asked to lie in CPU-visible video memory (`NvAPI_D3D12_CreateHeap2`
    with the CPU-visible flag) and reports its free and total bytes
    (`NvAPI_D3D12_QueryCpuVisibleVidmem`). The choice is made once by the
    host (`CardMemory`: GPU upload heaps, the vendor's memory, or none and
    why) and said in one `[graphics] card memory the CPU writes` line; one
    function makes every such heap (`TitleMemory::upload`), so homes and
    pool chunk twins both follow it. A buffer in an upload-type heap is
    placed in `GENERIC_READ` without unordered access: the GPU reads it
    and never writes it. Pool twins lose nothing (a GPU write already
    takes a chunk off its twin); a dispatch into a home is refused through
    the existing unordered-access refusal, said once per program, and the
    run counts `Hatch::CardMemoryReadOnly` once, only once the homes' probe
    passed. Each heap must also fit
    the vendor's free bytes less the twins' 1 GiB reserve, asked under the
    making lock before the heap is made, else it is spilled as before. The
    homes' probe on this path skips the GPU's write of P2 and P3 and adds
    P6: a 16 MiB heap must take at least half its size of the driver's
    free bytes, the OS's local and non-local usage change printed beside.
    As P6 proves one heap only (the flag is a hint), the run's end adds a
    `[measure] vendor video memory` line: free bytes at start and at the
    end beside the bytes homes and chunk twins hold, flagged when free
    fell by under half of them. The library is asked only for an adapter
    of that vendor's PCI id (`DXGI_ADAPTER_DESC1::VendorId`); no library,
    an older driver, an adapter of another vendor, or free bytes under
    the reserve and one 64 KiB home (a small BAR) leaves no card memory
    the CPU writes, counted as before
    (`UploadHomeNotAvailable`, `PoolVramUnavailable`). The tile probe of
    67.3 keeps true GPU upload heaps only. Compiled and unit tested (the
    Windows code compile-checked only); not run on a PC, not seen by a
    person. Risks for the PC run: frames differ if the title's dispatches
    write homes; the driver may not zero, align or commit the heap as P1,
    P5 and P6 expect.
    (67.15) Pool chunk twins in plain VRAM, filled by GPU copies, a
    follow-up to 67.10 to 67.12 and 67.14, `ANACONDA_POOL_TWIN_COPY`
    (`Kind::Compare`, default on; only the switch, the comparison path,
    is deleted in design step 9). Where the pool is on and the device
    has no card memory the CPU writes, a chunk twin is an ordinary
    default-heap buffer, as the region twins' are, judged against the
    card's budget and `ANACONDA_VRAM_MIB` as before. Its pages are filled
    from a 32 MiB upload buffer used as a ring (`UploadRing`): on the
    direct queue's submitter thread, in queue work, the CPU copies the
    pages a feed or a job took from the chunk's read-only host view into
    a piece of the ring and records a `CopyBufferRegion` into the twin
    (one copy-list path, `twins::CopyList`, shared with the region
    twins). The source is not a heap opened over the pool's pages,
    although the OS takes such a heap over a section view (the per-view
    heaps of `title_memory.rs` are made so): that an opened heap keeps
    all of its memory resident and locked by the driver, which would stop
    the trim of 67.12 from giving any RAM back, is an unverified
    assumption, not measured; the trim's `PoolTrimUnlocked` count of a
    run with opened heaps is what would show it. The CPU reads
    only the pages taken, resident since they were just written. A feed
    sends its copy ahead of every list that binds the twin; the job
    copies every twin's dirty pages and sends one list. The copier
    signals a fence of its own after each list, and reuses a piece of
    the ring, a list, a twin or a host view only once the GPU passed it;
    a list still in flight is never waited on, a new one is made, and
    the ring bounds how many are in flight. A full ring waits on that
    fence, never a spin, counted on the sections line as staging waits
    with their time (a correct wait, not a hatch); so the submitter
    thread can now block on a GPU fence, which the queue module's doc
    shows ends. The staging ring is in no budget: neither
    `ANACONDA_VRAM_MIB` nor the adapter's budget counts its 32 MiB. A
    page taken waits in the watch for its copy to read it
    and is never trimmed meanwhile (`Watch::copy_queued`,
    `Watch::copied`). A copy that cannot be sent makes the chunk leave
    (`TwinCopyFailed`); one that fails on the queue ends the replay, as
    for region twins. With no replayer, or the staging ring refused, the
    path is off for the run (`PoolVramUnavailable`); with the switch 0,
    as before. The start line says which path runs. The watch, faults,
    jobs, hot rule, pins and trim are unchanged, and the path with card
    memory the CPU writes stays as it is. Proof: compiled for Linux and
    for a Windows target; the watch's copy guard (a page waiting for its
    copy never listed to trim, then its quiet samples again; a copy of a
    chunk that left changes nothing; the guard removed once and its test
    seen failing), the counts, the switch and the start line unit tested
    headless. The WARP tests (forced onto this path whatever the device
    offers: a twin holds every page and
    each CPU write after an execute, read back as the GPU reads it; a
    feed larger than a one-page staging ring waits and lands; a job
    copying more than the ring holds across two twins lands; a twin
    over the cap keeps the per-view heap; the path needs the replayer;
    and the 67.11 and 67.12 tests, no longer skipped; one more runs the
    mapped path where the device has card memory the CPU writes) are
    compiled only.
    Not run on Windows, on hardware or in the game; nothing measured. To
    measure on a PC with no card memory the CPU writes:
    `ANACONDA_POOL_VRAM=1` with `ANACONDA_POOL_TWIN_COPY=0` against `1`,
    comparing the memory line, available RAM and the sections line;
    frames must match.
    (67.16) Pool pages with no twin trimmed by age, a follow-up to 67.12
    and 67.15, `ANACONDA_POOL_AGE_TRIM` (`Kind::Compare`, default on;
    only the switch, the comparison path, is deleted in design step 9;
    it acts only while `ANACONDA_POOL_VRAM` runs the pool's watch). The
    67.12 trim sampled twinned chunks only, so pool pages the CPU touched
    and the GPU never uses, most of a run's shared resident memory on a
    PC with no card memory the CPU writes, stayed in RAM. Such a page
    cannot move to card memory there (the CPU writes it); it can leave
    the working set for the page file, contents kept. The watch now
    keeps every chunk with an alias, no twin and no heap opened over any
    alias (`Watch::trim_by_age`). Its pages are not protected, so they
    are judged by age, not use: a page present for `COLD_SAMPLES` samples
    is trimmed with `VirtualUnlock` in every alias, and one that comes
    back starts again; at `RETURNS_MOST` returns it is kept, and a kept
    page (twinned ones too) has one return fewer after
    `RETURNS_DECAY_SAMPLES` quiet samples, so a page the title stopped
    using is tried again. A host write makes a page young again, also
    between a sample's listing and the page's trim (a page with no twin is
    trimmed only while still cold); pinned pages (reads in flight) are
    never listed. A heap about to open over a
    pool view tells the watch first, under its lock with `held` let go
    (`Watch::heap_opening` in `SharedHeld::opened_at`), so no trim runs on
    pages a heap keeps resident, and forgets their out pages; a close, a
    failed open or a panicked one (`HeapOpening`'s drop) gives the chunk
    back to the trim, an alias freed with a heap still counted takes it
    along, and an alias mapped again at an address with a heap counted
    keeps it. A heap opened over a pool view the watch was never told of
    cannot be kept out of the trim; it is counted on the sections line
    (finding its chunks by its pages is left until a run counts one). A chunk that gets a twin keeps its out pages and returns, so
    the feed's read of them counts as a return; one that leaves the twin
    path is trimmed by age again. The trim thread now also wakes after
    `TRIM_PERIOD` (1 s) with no copy job (a timed condition-variable
    wait, not a spin): before, the copy job returned before waking it
    while no chunk had a twin, so a run with no twins sampled only once
    twins appeared. A sample lists at most `TRIM_MOST_PAGES` (2048 pages,
    128 MiB) to trim, about three times the fastest measured pool growth,
    and at most `CHECK_MOST_PAGES` (as many) out pages to check, the next
    sample checking on from where one stopped; it walks the watch in
    batches of `SAMPLE_BATCH_CHUNKS` chunks, and trims or checks a
    chunk's pages at most `HOLD_MOST_SPANS` (32) OS calls per hold, or one
    page's views, letting the lock go between batches and pieces; the
    sections line names the longest hold and the longest total of one
    sample's holds. With the switch at 0 the trim is as before: the
    thread wakes on jobs only, at most `TRIM_MOST_PAGES_TWINS_ONLY` (1024
    pages) a sample, every out page checked, kept pages kept for the run;
    only the lock's holds are cut finer (the same pages trimmed) and the
    new counts printed, so 0 against 1 compares the age trim alone. No
    work is skipped, so no hatch; the 67.12 hatches count a refused or
    unlocking trim. New on the measure lines, also in the report of a
    RAM-cap stop: the sections line's age trim (chunks, pages out,
    trimmed, came back, kept, chunks under opened heaps, trim samples,
    longest hold, longest sample's holds, views told to the watch, heaps
    opened over views never told), the title's page views mapped (the
    memory line's own count, not a second walk of the physical table) and
    those the watch was never told of (their pages stay resident through
    them whatever the trim does), the process's hard faults (read by the
    trim thread at each sample, never on a title thread, as the read walks
    the system's process list) and the system's available RAM; the
    counters line's dispatch writes in all buffers, pool and twinned ones
    included (named bytes in views by made dispatches, unnamed writers
    and the buffers their tables showed, partial writers and their
    buffers, and dispatches taken to write nothing, each apart; split by
    host region not yet done, left to step 67.17 if it needs it); and one
    `[graphics] title heap opened` line per heap opened over a region
    that is no pool view, with private resident memory before and after
    (whether the host or the title placed it, and whether it is
    write-combined, are not on it yet: deferred to step 67.17). Success is judged by shared
    resident and available RAM, not by pages out. Proof: compiled for
    Linux and for a Windows target; the watch's age trim unit tested
    headless (a page trimmed with no twin anywhere; its returns, keep and
    decay; a host write; an opened heap, its close, a freed alias with a
    heap counted; pins; a twin made and left; the last alias gone; the
    shared bound; a batch's bound; a hold's span bound; the check bound
    and its rotation; a host write after the listing; the switch at 0
    keeping kept pages and the old bound; a heap kept over a re-added
    alias; a heap over an untold view counted), each guard (heap
    exclusion, pin exclusion, batch bound, decay, hold bound, check bound
    and rotation, the cold recheck, the re-added heap, the untold count)
    removed once and its test seen failing; the counts, lines,
    hard-fault reader and switch unit tested. The WARP tests (a page with
    no twin trimmed and read back; the switch at 0; a view under an
    opened heap never trimmed; a failed open gives the view back) and the
    Windows unit tests (the timed and untimed wakes; a panicked or failed
    heap open gives the view back to the age trim) are compiled only. A
    WARP test of the views never told is not written: that count needs
    the physical table of the API crate, which the GPU crate's tests do
    not reach. Not run
    on Windows, on hardware or in the game; nothing measured. To measure
    on a PC with no card memory the CPU writes: `ANACONDA_POOL_VRAM=1`
    with `ANACONDA_POOL_AGE_TRIM=0` against `1`, same scene and length,
    comparing shared resident, available RAM, hard faults and frame
    times; frames must match.
68. The loading screens' refused fill: a rectangle list drawn when its
    pipeline culls back faces. Runs 327, 329 and 330 captured mostly black
    frames (90 of 100 in run 327). In those frames the title is loading and
    records three draws: a clear of its scene target to opaque black
    (description 3), a fill of that target with one constant colour
    (description 50450, a full-screen rectangle list) and the copy of it to
    the swap target (description 50451). The fill was refused in every
    frame (4014 times by the first tally after frame 4000); past the first
    frames, while pipelines compile, and the movie's own draws near frame
    2240, no other draw of a black frame is known to be refused. Its
    pipeline asks to cull back faces, which the host did not carry for a
    rectangle list. Now `anaconda_pipeline::carried` carries such a
    pipeline with cull mode none (six of run 327's 406 rectangle pipelines
    change; the rest ask for none), and `rectangle_cull_ignored` gives the
    record it left out. The rule is inferred (CREDITS.md, "AMD rectangle
    facing sources"; behaviour references only, no code taken):
    - Mesa's r600 driver says of cull mode front that it "should have no
      effect" on points, lines and rectangles, and in the same sentence
      that one old GPU generation (R6xx) culls them all with it, which the
      driver works around. It says nothing of cull mode back, which is what
      these six pipelines ask for.
    - AMD's LLPC turns its software triangle culling off for rectangles, as
      they are not made of triangles.
    - AMD's register reference for an older generation (Sea Islands) gives
      the non-triangle primitives one polygon offset enable
      (`POLY_OFFSET_PARA_ENABLE`), called the front offset, and no back one.

    So under cull mode back a rectangle is taken never to be a back face:
    it is not culled, and both host faces do its front stencil operations
    (three of the six pipelines, 50450 among them, name a depth format with
    stencil, and a pipeline that culls back faces may leave their
    operations at the default). Other public implementations pass the cull
    mode on, and the two host triangles would be culled together, so
    carrying it was the alternative: it was not taken because with the
    default clockwise front faces this fill, wound the other way, would
    vanish with nothing counted. Each made draw under such a pipeline
    counts `Hatch::RectangleCullAssumed` (removed when a console picture or
    a hardware reference settles it), counted headless in the replay
    (`Executed::draws_rectangle_cull_assumed`), and the draw line (since step
    75 a line of the create call) ends with the cull mode and facing the
    title asked for. What the sources leave
    open is refused by name: a rectangle pipeline that culls front faces
    ("rectangle with cull mode 2"; none is logged), and one that culls none
    and whose stencil operations differ by face ("rectangle with stencil
    operations that differ by face"). The second refusal is new: before,
    the host triangles' winding picked the face with nothing counted, so it
    may refuse a pipeline that was drawn. No switch. Proof: compiled for
    Linux; the carried state, the two refusals, the pipelines told apart,
    the count (made, refused, indexed, a failed host) and the line unit
    tested, each guard removed in turn and its test seen failing. Run 334
    (built from cc2d1e0, marked dirty, `ANACONDA_PLACEHOLDER_FILL` off): the
    fill is made (4,205 draws counted as assumed over 4,880 frames), and no
    line says "rectangle with cull mode 3" or "differ by face". Its probe reads
    the layer as opaque black before it (after description 3's draw) and as 0
    in all four channels after it, at each of five points, so it draws and its
    colour is transparent black: it empties the UI layer, which 50451 then lays
    over the swap target with ONE and INV_SRC_ALPHA. So the loading frames stay
    black (85 of 119 captures by file size, two opened, both 0 in all four
    channels where run 327's had alpha 255) because the title draws nothing
    else in them. Two movies are open from 50 s to 81 s, over 21 of the 85, and
    the host serves a one-frame stand-in for each, so a console may show a
    picture there. What changed is what the layer hides: the captured menu
    frames held alpha 255 everywhere in run 329, and of the eight read in run
    334 six hold 21 to 52 between the menu's bars and two hold 244 (a fade, by
    the look of it). So the scene can show through once its passes draw. Not
    seen by a person.
69. Measured: the host's work inside the calls the title makes while it loads.
    The black frames of step 68 are loading screens, and the title stays on
    them far longer than it did: its application state 1 came 55 s into run 327
    and 14.6 s into run 84, its state 3 at 87 s and 19 s. A title thread that
    creates a pipeline state waits while the host lowers its shaders: each
    shader once for its log line (until step 72), each vertex and pixel pair
    once for its entries, each compute program for its entry and again for the
    survey of what it may write. How the time splits was not known, and it is
    measured before any of it is moved (coding rule 10).
    `crates/api/src/title_time.rs` counts seven kinds of work, each with its
    number, total and longest: the whole graphics and compute create calls with
    their log lines, the four lowerings inside them, and the storage requests
    served. The parts are also in their whole, and the totals add up every
    thread's time, so they can pass the clock's. A `[measure] title calls` line
    follows the memory and sections lines through the run
    (`ANACONDA_MEMORY_LINE_FRAMES`) and at its end, so the lines before and
    after the title's state lines give what the loading took. Nothing is
    skipped, moved or cached; each piece of work costs two clock reads and one
    short lock. Proof: compiled for Linux; each call unit tested to count under
    its own name and in its order, each timer removed in turn, and names
    swapped between timers, and the test seen failing. Run 334 (built from
    cc2d1e0, marked dirty), totals over every thread at its end:

    | Work | Number | Total | Longest |
    |---|---|---|---|
    | graphics creates | 81,506 | 494.9 s | 0.2 s |
    | compute creates | 2,689 | 336.7 s | 3.0 s |
    | of both, shader reports | 25,501 | 302.8 s | 0.9 s |
    | of graphics, draw entries | 24,059 | 260.2 s | 0.1 s |
    | of compute, entries | 2,683 | 102.1 s | 0.7 s |
    | of compute, write surveys | 2,683 | 135.6 s | 3.0 s |
    | storage requests | 143,609 | 36.0 s | 0.1 s |

    These calls run through the whole of the loading. Divided by the clock they
    keep 8 to 15 threads busy with compute creates from 21 s to 49 s, and then
    close to five with graphics creates from 49 s to 78 s and from 94 s to 156
    s; 64.2 s of the graphics creates came before the first line at 21 s. 82 of
    the 85 black captures of step 68 fall in those stretches, which end as the
    menus come. That the title waits for the calls, and not for something that
    runs beside them, is likely and not shown. Storage takes under a tenth as
    much.
70. A refused plain draw's entries compile before compute entries. Within
    a tier the queue takes compute entries first (step 28), and only mesh
    draws had a tier of their own (step 51), so a plain draw's entries
    waited for as long as any compute entry was queued. In run 330 that
    was the rest of the run once the 3D scene started: 270 compute entries
    compiled and one draw entry did, and 322 compute and 799 draw entries
    were left at the end, 915 of the 1121 urgent, so at least 593 of the
    draw entries were a mesh pipeline's. Draw entries took about 0.1 s
    each, compute entries about 2 s (the longest 50 s). Two UI
    descriptions, 79683 and 79688, were refused only while they compiled.
    Now a plain draw refused while its pipeline compiles raises that
    pipeline's entries to `compile_queue::Tier::DrawRefused`, after
    `Wide` and before the mesh tiers. `Recorder::draw` and
    `Recorder::mesh` raise through one helper (`note_refused`) and one
    set of descriptions already raised (`UrgentMarks::refused_compiling`),
    so each description is raised once and the pipelines' lock is not
    taken at every refusal. `ANACONDA_MESH_TIERS` off folds the two mesh
    tiers into `Urgent`, not this one. Inside the tier the rank is as
    before. A draw refused before its pipeline is asked for raises
    nothing. A plain draw's entries are queued only by a draw that is then
    refused for them, so all of them now go before compute; only a mesh
    pipeline's keep step 28's order, inside their tier. No hatch and no
    switch: the same jobs run in another order, and no compile is added.
    Cost: every other job but the wide entries waits longer, by the
    plain draws' compile time shared among the workers, so a dispatch
    refused meanwhile leaves its buffers stale for longer. What step 28
    was built for, a large compute entry left behind draw entries that
    keep arriving, can happen again while new plain pipelines arrive; each
    is raised once, so it ends when they stop. A long draw entry holds its
    worker, as no running job is pre-empted. More
    pipelines are made in a short time, and with this step a plain draw's
    graphics state was still made on the replay thread
    (`DrawPipelines::finish`), which the title's own hang watchdog may wait
    on (steps 51 and 55). The 15 made in run 327 and the 13 in run 330 took at
    most 2 ms each, but they are the loading screens' and menus' small shaders, from the driver's
    cache; the scene's are not measured. Step 105 moves those of the scene's
    wide pixel entries to the compile workers, in this tier, and every new
    one after a slow create.
    Counted: the measure line's `urgent` now includes these entries, and
    `flagged` these raises, which `marked urgent` does not, so compare
    those two only between runs after this step; `wanted` still counts the
    mesh tiers alone.
    Expected: the first UI pixels over the scene's frames, not the scene,
    whose passes wait on images the host cannot bind yet and on vertex
    entries that end early. To read from the next run: the draw entries
    queued at the end against 799 and the compute entries against 322, the
    longest compile wait against 180 s, the draws and the dispatches
    refused as `PipelineCompiling`, a made draw of 79683 and 79688, and
    `calling-thread creates` with its slow ones and longest.
    Proof: compiled for Linux and for a Windows target. Unit tested
    headless: the refused draw's entry, queued last and the longest, taken
    after the wide entry and before all others; the tier never falling and
    not folded into urgent; a description raised once and only for a
    compile; the helper handing the resolver its tier. A replay test sends
    a plain draw and a mesh dispatch through the replayer to a resolver
    whose pipelines never finish, and reads back which descriptions were
    raised to which tier; it ran here under Wine on a software Vulkan
    device (a copy of the test that takes that adapter, as Wine has no
    WARP) and runs on WARP in Windows CI. Each of these was seen failing
    with its rule removed or its two tiers swapped. Not run in the game.
71. Built, the title's barrier on every resource is served. List slot 26
    (`ResourceBarrier`, §9.2) went unserved, so it marked its list: replay
    refused every draw, clear and dispatch after it until the list's
    reset. The dispatch totals line gave slot 26 as the mark of 10,047
    refused dispatches in run 327 and of 310,130 in run 330. Both are
    upper bounds on the dispatches this gives back: a list kept its first
    mark only until step 129, and a dispatch may be refused for its own
    reason next.
    The one form every call site read passes is served: one unordered access
    barrier on a null resource, which orders the unordered access of every
    resource (`barrier::unordered_on_all`). It records no command, as
    nothing would read one: every dispatch the host makes already ends in
    an unordered access barrier and a transition on each region it wrote
    (`Recorder::dispatch_on_host`), before the next one starts. Each call
    counts `Hatch::BufferBarrierSkipped`, like slot 146's buffer groups.
    A buffer copy (slot 15) is still made on the CPU before the replay,
    not in order with the barrier, and counted `BufferCopyOnCpu`.
    Any other form stays unserved and marks the list. Unlike a refused
    slot 146 call, it does not put the resources out of step, because no
    call of another form is known; make it do so if a run logs one.
    What this does not do: build ray tracing structures. The title makes
    these calls around its structure builder's build, copy and load
    imports, which are still stubs (`Hatch::StubReturned`; only the
    prebuild sizes are served). The mark used to refuse the work after
    them. That work now runs over structures that were never built. What it
    reads there is whatever the title's memory holds, so a wrong shadow,
    reflection or probe is that gap first. The mark also noted unknown
    work over every buffer open for unordered access, so an indirect
    argument read from one later was counted `IndirectSeenPastUnknown` or
    `IndirectUnseenPastUnknown` (refused only with
    `ANACONDA_UNKNOWN_STALES_ARGUMENTS` on). A barrier writes nothing, so
    that note is gone, also where the stubs' missing writes are a real
    gap. The translator lowers no ray instruction yet, so a wave that
    reaches one still stops there by name.
    No switch: the new path is the more exact one (step 81 says which work
    a mark let through may now be refused), and `ANACONDA_LIST_UNMARKED` no
    longer needs 26.
    Proof: the record check and the handler unit tested headless (the
    served call counted once, recording nothing, the draw after it not
    refused for the mark; a count of 0 or 2, a record not readable, another
    type, a flag, a resource, a later byte set, and recording off each
    unserved), each check removed once and its test seen failing. The
    record's size, its type's place and value are asserted against the
    Windows SDK's, compiled for a Windows target. Not run on WARP or in the
    game.
    What a run must show: `Marked by list slot` without slot 26, and which
    slot marks next (the console's list slots 28, 29 and 30 were unserved
    too, and are not the PC's slots 28 to 30: step 126 serves them);
    dispatches refused `Marked` lower, with the reasons they move to; no
    device removed.
72. Built: a shader is lowered for its log line only in a run that surveys its
    shaders. Run 334 gave the shader reports of step 69 302.8 s of the 831.6 s
    its threads spent in create calls, the most of any part: each distinct
    shader was lowered whole, as a wave, to write how many instructions were
    lowered and what stops it on its `[shader]` line, and nothing else read
    that lowering. `container::report` now makes it, like the survey it is the
    start of (§10), only with `ANACONDA_SHADER_SURVEY`. Without it the line
    ends after the stage and size. The lines of the draw and compute entries
    still say what stops those that are made; what stops a program whose entry
    is not made (865 compute programs in run 334 have no entry line) takes a
    survey run to see. No hatch: what is lowered for the title is the same.
    Expected from the numbers above, at most, as the shader is still read and
    its evidence written: the compute creates lose 29% of their time and the
    graphics creates 41% or a little more. What is left is work the title's
    pipelines need only once they are used. Run 334's replay and resolve lines
    name 376 of 79,682 descriptions and 987 of 2,682 compute programs; draws
    refused before the host looks at their description are not in the 376, so
    how many are used is still to be counted. So the next cut is to make a
    pipeline's entries, and a program's entry and write survey, at their first
    use; it changes when descriptions get their numbers and is a step of its
    own. Proof: compiled for Linux; the line unit tested with and without the
    survey, and the test seen failing before the change. Run 337 (built from
    09218c3, with step 70): the reports took 2.6 s, not 302.8 s, the graphics
    creates 298.7 s, not 494.9 s, and the compute creates 270.4 s, not
    336.7 s. The title's states 1, 3 and 11 came at 43.4, 57.6 and 146.4 s,
    not 50.2, 78.3 and 164.4 s. Another game was open on the PC during run
    337, so its frame times say nothing. Most of what is left of the creates
    is draw entries (267.4 s), write surveys (157.2 s) and compute entries
    (110.7 s).
73. Built, a compute program shares its functions from 128 KiB of case
    text, not 1 MiB. Runs 330, 331, 333 and 334 were stopped at the
    12,000 MiB cap 304 to 391 s in, with the driver at compute programs
    of one function per instruction. Run 333 was making 738 to 741, 1.3
    to 1.6 MB of DXIL each: 738 had taken 80 s and 1,029 MiB of
    committed memory, about 0.66 MiB per KB, and was not finished. Run
    330 was making four others of 0.8 to 1.3 MB (837, 1491, 1515 and
    1566). In runs 331 and 334 no compile was left on a worker, only the
    second one the driver makes of a pipeline on a D3D background
    thread, here of 737's wide entry (1.8 MB; seen in run 334, inferred
    for 331). In run 337 that one took over 85 s and, by what the
    driver's memory rose, 1.2 to 1.6 GB. Neither compile is kept when
    the run ends first, so the next run begins it again. Programs 653 to
    655, past 1 MiB of text and so in the shared form of step 31, came
    to 224 to 314 KB and 2.1 to 3.3 s.

    **The rule.** A compute program's entry, default or wide, shares one
    function per shape once its cases' text is
    `COMPUTE_SHARE_LEAST_BYTES` (128 KiB). Step 31's reasons for 1 MiB
    do not hold there: a compute entry's registers are in a buffer, so
    an index read from a table makes no indexed temporary. Draw and lane
    entries keep 1 MiB for those reasons (256 KiB since step 137), but for those step 93 gives eight
    regions, which share in spite of them; mesh waves entries, which have
    no table buffers (step 36), kept it until step 77. Both of a
    program's entries
    have the same cases (the region count reaches only the helpers), so
    both choose the same form and a wide dispatch may bind the default
    entry's tables. Why 128 KiB: programs just under it still come to
    about 400 KB and 5 s, and a bound of 256 KiB would leave fifteen of
    about 620 KB, 12 to 18 s each. Cold driver time for a KiB of DXIL,
    278 pipelines made outside the game: 9 ms at 200 to 300 KiB, 12 at
    350 to 450, 22 at 600 to 800 and 45 past 800.

    **Typed stores.** Text does not tell a typed store's size: its case
    is about 3 KB but calls `typed_store` twice, which DXC writes out in
    full. In a program of typed stores alone each added 41 KB of DXIL (1
    store 44,880 bytes, 7 stores 294,092). So program 640, 1,612 bytes
    of title code with 35 of them, stayed under the bound, came to
    1,660,000 bytes and took the driver 101.9 s in run 335. A typed
    store's case now counts as `TYPED_STORE_CASE_BYTES` (16 KiB, the 13
    KB of other cases that compile to as much, rounded up): eight of
    them share, and 35 come to 46,880 bytes. Typed loads are not
    weighed: the programs that hold most of them came to 384 KB or less.
    Since steps 119 and 137 a compute program calls the function once and a
    store or a load adds 6 to 9 KB. The constant is `TYPED_CASE_BYTES`. A store in the
    descriptor's format counts twice, so that four share, and a load in the
    descriptor's format counts once. They count so for whole waves alone: in a
    vertex's or pixel's lane, which pays for sharing in indexed temporaries,
    each counts as its text.

    No switch and no hatch: each case runs the same statements with the
    same values.

    **Measured** (RTX 5070; main 8201bc0 with step 67.13b and this step,
    before the typed stores' rule; the settings of run 333, which was
    main c9f9048 with step 67.13b). Of the programs also met in runs 333
    and 334, 64 changed form, from 42.8 to 9.4 MB of DXIL with both
    entries: 735 to 741 from 1.1 to 1.8 MB to 132 to 226 KB, each made
    in 1.4 to 2.8 s. Runs 335 and 336 went the whole 600 s and ended at
    11,083 and 10,571 MiB resident; run 333 was stopped at the cap at
    304 s. Programs dispatched: 47 and 48, against 12 in run 333 and 34
    in run 334. Run 338 (main 919507f with step 67.13b and the whole
    step) did the same, ending at 11,173 MiB with 50 programs
    dispatched: program 640 came to 97,028 bytes in 738 ms, and no
    compute program over 409,508 bytes was made. The most resident at
    any time in the three runs was 11,376 MiB (run 335), so the cap is
    still near.

    **Not measured: the speed.** Another program was drawing on the same
    graphics card from before run 335 to after run 338, and GPU work
    took longer for it: lists of 11 or 12 draws and no dispatch, which
    this step does not touch, were waited for 92 and 99 ms (median) in
    runs 333 and 334, 180 to 184 ms in 335 to 337 and 243 ms in 338. In
    the loading phase, where only programs 928 and 930 are dispatched
    (both changed form here), a frame took 128 and 115 ms in runs 333
    and 334, 215, 221 and 200 ms in 335, 336 and 338, and 189 ms in run
    337, which has none of this step (it is main 919507f with step 72,
    without step 67.13b). That phase cannot show what the form costs:
    928 and 930 are first dispatched with 32 groups each, and its
    fastest frames take as long as the waits for lists with no dispatch.
    The system also ran short of memory (916 MiB free at the least in
    run 338, 6,158 in run 333). So whether the form costs anything is
    not known. A shared case reads each register number, offset and stop
    number that differs from a table: a constant array up to 32 KiB of
    tables, an upload heap past it (the `shortcut:` of step 36). To
    measure it, with nothing else on the card and memory to spare, run
    this build and one with the bound at 1 MiB, and compare the GPU
    waits of executes that made the same numbers of draws and
    dispatches, once program 657 is in use (hundreds of groups, and it
    changed form). Executes with no dispatch are the control.

    **Limits.** The step makes each compile short; it does not bound how
    many run at once. Such a bound was worked out from runs 335, 336 and
    338 and not built: with their jobs replayed on paper, at most 2 MB
    of DXIL in the driver at once raised the peaks of runs 336 and 338,
    because a compile held back lands later, and three workers
    (`ANACONDA_COMPILE_WORKERS=3`) did better than any such bound. Every
    program that changes form misses the DXC folder and the driver's
    cache once. Without DXC, or with `ANACONDA_DXC_LEAST_BYTES=0`, a
    program between the two bounds whose arguments take its tables past
    32 KiB is refused, where FXC was given it before. Mesh waves entries
    were then the largest compiles left: run 338 made 209, of which 20
    were not cached and took the driver 322 s, one of 972,460 bytes 65 s
    (step 77).

    Proof: unit tested: the bound and one addition under it, the lane
    form, and until step 77 the wave form, not shared past it; the same
    tables for a default and a wide entry; eight typed stores shared and
    seven not. On WARP (on
    the PC, compiled by FXC), against the interpreter: a wide entry of
    200 additions past the bound that reaches the last region, every
    register compared, and eight typed stores of four registers at eight
    offsets. Seen failing: the bound at 1 MiB, the bound for every form,
    default and wide choosing apart, and the typed stores not weighed.
    Shared atomics and gathers are not run on WARP. Run in the game as
    above; no picture compared.
74. Built: lowering and surveying a shader are cheaper, whoever asks for them.
    The pass that follows register origins (`provenance::flow`) took its work
    last in, first out, so the second arm of every if-else ran all the code
    behind it again, and a long program of such blocks cost many times its
    length. It now takes the lowest dword first, which runs a program whose
    jumps all go forward once, and joins two states in place instead of
    copying one to see whether it changed. A program with jumps back can take
    more steps than before, or fewer. The order does not decide what is found:
    one rule broke that, a select between two return addresses, which gave
    unknown where a join of the same two gives either; it now gives what the
    join does. With that the old and the new order gave the same states in
    600,000 random programs.
    `Lowered::hlsl`, the whole-wave text only the tests compile, is made when
    asked for and no longer with every lowering. Measured in a release build
    on Linux with generated programs: the write survey of 2,234 instructions
    fell from 79.5 to 17.0 ms, that of 375 from 5.7 to 2.8 ms; a pixel
    lowering of 54 instructions from 1.45 to 0.88 ms and a compute entry of 54
    from 1.90 to 1.37 ms. The title's shaders may be shaped otherwise, so the
    gain in the game is not known. Proof: compiled for Linux and Windows; unit
    tests that a program of twenty if-elses takes each case up once, that a
    join says what it changed and that a select of two return addresses is
    either, each seen failing without its rule. Not run in
    the game. To read from the next run: the write surveys' and the entries'
    totals on the `[measure] title calls` line, and that the launch lines end
    as before.
75. Built: a pipeline's draw entries are lowered at its first draw. The title
    makes some 80,000 graphics pipelines while it loads, and the host lowered
    the shaders of each new pair inside the create call, which the title waits
    for: 267.4 s of run 337's 298.7 s of graphics creates. Run 334 made 24,059
    pairs, and the host was asked for 376 descriptions. A create call now keeps
    a copy of both codes (the title may free or reuse its own), reads the
    vertex inputs, plans the fetch and gives the description its number. The
    first draw that asks for the description lowers the entries, on the thread
    that replays, holding neither `DRAWS` nor the map of a shared half while it
    lowers; every other description of the pair takes the same entries, or the
    same refusal. A run that surveys its shaders, or whose GPU makes draw
    pipelines, still does it in the create call.
    What changes with it:
    - A pipeline whose entries cannot be lowered now has a number (1,122 create
      calls in run 334), so numbers above it shift against older runs. Binding
      it is a served call, so `Hatch::GraphicsNotServed` and the `not served`
      lines of list method 25 fall. Its draws are refused `PipelineNotMade`,
      logged once with why, and no longer for having no pipeline bound; a mesh
      pipeline's dispatches are refused the same way. Only a refusal the stream
      itself shows (no readable code, a target format with no export format, a
      dual-source blend over other than one target) still leaves a pipeline
      with no description.
    - The draw line comes once a description, when its entries are first asked
      for. It names both codes by length and address as the `[shader]` lines
      do, and so does the line on why entries are not made. The create call
      keeps a line with the description's number for a state not carried, for a
      culling not applied and for a fetch plan that is not the entries'. Draws
      of a changed plan are dropped and said there, as before.
    - An indirect mesh dispatch refused for its count under a pipeline whose
      entries cannot be lowered is no longer counted again on the line of what
      would refuse it next: replay sees only that it has a description.
    - Two counts that no longer guard anything are gone with their lines: code
      seen with a second input layout (0 in run 334; a changed plan is still
      found and its draws dropped) and how many pairs share a lowered half.
    The copies are kept for the run. They come to at most about 131 MiB by run
    334's counts, where 127 MiB were already kept to lower dropped texts again,
    so `draw code` on the memory line no longer falls as texts are compiled.
    The bound on texts (`ANACONDA_DRAW_TEXT_MIB`) and its two hatches stay until
    a run shows whether any text is still dropped and lowered again.
    The first draw now waits for the lowering. Run 334 already did this, for a
    worse reason: texts made at creation were dropped to keep the text bound and
    lowered again at their draws, 1,093 of them by 249 s, a mesh shader twice,
    once for each of its two texts. Proof: compiled for Linux and Windows; unit
    tests that a create call lowers nothing and two draws lower once, that the
    copy outlives the title's code, that a pair is lowered with its own codes,
    formats, kind and the first layout created, that a state not carried and a
    plan not the entries' are said at creation, that the draw line comes once,
    and that a survey and a run which makes draw pipelines make the entries
    there, each seen failing without its rule. Not run in the game. To read from
    the next run: `draw entries` on the `[measure] title calls` line (how many,
    in all, and the longest single pair; one execute may lower several in a
    row), the graphics creates' total, the texts dropped and made again (near
    0), the Rust heap, and when the title's states 1, 3 and 11 come.
76. Built: a compute program's entry is lowered when a dispatch first asks for
    its pipeline, by the worker that compiles it. Its create call lowered it:
    110.7 s of run 337's 270.4 s of compute creates. Run 334 made 1,760 such
    entries, dropped 1,717 of them for `ANACONDA_COMPUTE_ENTRIES_MIB` before a
    dispatch took them, and lowered 545 again on the title's thread. A create
    call now only checks that the program has an entry to make
    (`container::compute_refusal`, the reasons and their order as before),
    surveys its writes and keeps a copy of its code. The host takes the code
    once, with what lowers it (`anaconda_memory::ComputeLowering`), and queues
    one job that lowers, uploads the shape tables, compiles and makes the
    pipeline state. The dispatch is refused as compiling meanwhile, as before,
    and what it may write is known from the create call, so what it leaves stale
    is as before. A program's work is never split between two jobs, so no HLSL
    is held from one to the next.
    What changes with it:
    - Programs whose entries have the same text share one compile and one state
      (`compile_queue::OncePerText`; 27 of run 334's did), for the run and not
      only while the first compiles. Each still has its own launch map, table
      slots and shape tables, so only its state is shared. A job that finds
      another making its text does not wait for it: it ends, and its program's
      dispatches stay refused as compiling until the other is done, or are
      refused for good if that one's worker stopped. So a compile that stalls
      holds one worker, and one that stops a worker stops one.
    - The queue ranks such a job by the length of its code, as the text's is not
      known. Under the default `ANACONDA_DXC_LEAST_BYTES` of 1, entries DXC
      compiles rank alike, in the order asked for, as before. Under a larger one,
      set to compare the compilers, an entry DXC takes only for the length of its
      text or for its shape tables (step 73 gives more entries large ones) is
      ranked and counted as FXC's.
    - What an entry assumes (a far depth, a read of 0 past a bound, the LDS size)
      is known once it is lowered, so it is told per made dispatch
      (`MadeDispatch`) and no longer carried by the bind. The same three hatches
      count the same dispatches.
    - A program that only the lowering refuses, one that samples an image, which
      has no compute entry, is now refused `PipelineNotMade` at its dispatches and
      not `ComputeUndescribed`, logged once with why. None of the 57 refusals run
      334 logged was one, and since step 87 no program is: one of images has an
      entry. A survey run still lowers every program in its create call, and says
      there what stops each entry.
    - Gone: the store of untaken entries and the bound on texts compiling, with
      `ANACONDA_COMPUTE_ENTRIES_MIB`, `ANACONDA_COMPILE_TEXT_MIB`,
      `Hatch::ComputeEntryRebuilt` and `Hatch::ComputeCompileDeferred`. The RAM
      cap's shed drops draw text only.
    - In the log, `compute entry made` comes from the job, so only for programs a
      dispatch used (in a survey run the create call says it too). The tally says
      how many programs have an entry (`with an entry`). `compute entries` is gone
      from the title calls line. From the measure lines went `compute entries
      left`, `compute entries compiled again`, the key bytes `compiled`, `compute
      compiles deferred` and `host compute text compiling`. The workers' stages
      start with `lowering`; `draw code` is now `shader code` and counts compute
      code too.
    Proof: compiled for Linux and Windows; unit tests that a program's lowering
    is handed out once and outlives the title's code, that its create call lowers
    nothing but in a survey run, that a refused program leaves none,
    that the create call's check gives the lowering's reason, that the host is
    told all an entry holds, that a text is made once, that no job is held while
    another makes its text or a different one, that a text whose maker stopped is
    over, and that a made dispatch counts what its entry assumes, each seen
    failing without its rule. The WARP tests of a compute pipeline made aside now
    also ask that two programs of one text share a state, and the one of a made
    dispatch that it counts its entry's assumptions. By hand, under Wine with a
    stand-in text: a program whose text a slowed job is making stays refused as
    compiling with its own job over, then gets the state, or is refused by name
    when that job's worker stops. Not run in the game. To
    read from the next run: the compute creates' total, the workers' `lowering`
    time and the longest wait in the queue, how many programs were asked for, and
    the Rust heap.
77. Built, a mesh pass's waves entry shares its functions from 128 KiB of case
    text too, while its constant arrays fit the driver. In run 338 these
    entries were the largest compiles left: 209 states of 87.9 MB of DXIL, 107
    of them of 400 to 700 KB and 13 larger. 20 were not in the driver's cache
    and took it 321.8 s, one of 972,460 bytes 65 s, and DXC compiled all 209
    in 563 s of the workers' time.

    **The rule.** They run as a compute program's do: whole waves in a compute
    entry, their registers in a buffer, so step 73's reason for 128 KiB
    (`COMPUTE_SHARE_LEAST_BYTES`) holds for them. They have no table buffers
    (step 36), and a driver refuses a compute pipeline with more than 64 KiB
    of constant arrays. So below 1 MiB of case text such an entry shares only
    while its shape tables and its instructions' own tables come to
    `STATIC_ARRAY_BYTES` (62 KiB) or less; the prelude's arrays, 1,328 bytes,
    take less than the rest. Past that it keeps a function per instruction, as
    before, and from 1 MiB it shares whatever its tables, as before (step 31).
    By the sizes run 338 logged, about 162 of its 209 entries pass the 128 KiB
    and about 160 of those fit: an estimate, as the log does not hold the case
    text. Table buffers, the step 65 that step 64 names, would serve the other
    two: the pass's root signature had both parameters until step 86, and it
    would take an upload for each pipeline and a bind at each pass. Not built
    (a `shortcut:` in the code). Since step 86 these entries share whatever
    their case text, within the same 62 KiB. Compute programs' entries and the
    one-lane entries of the draw forms are byte for byte as before.

    No switch and no hatch: each case runs the same statements with the same
    values.

    **Measured** on a software adapter in a container, not on a graphics card:
    the mesh tests' program after 200 additions and with two more exports (513
    dwords) went from 731,362 to 153,582 bytes of text and from 1,035,804 to
    94,128 bytes of SPIR-V, and each wave, allocation request and export was
    the interpreter's in both forms. That adapter took longer to make the
    shared pipeline (20 and 25 s against 3 and 4 s) and about as long for
    making and running it together (65 and 96 s against 68 and 81 s), which
    says nothing of a graphics card's driver; step 73 has that one's times for
    compute programs.

    **Limits.** The speed of a shared case on the graphics card is not
    measured, as for step 73. Every entry that changes form misses the DXC
    folder and the driver's cache once, so judge the driver's time on the
    second run. Without DXC, or with `ANACONDA_DXC_LEAST_BYTES=0`, more
    entries' tables are over the limit FXC takes (step 31), and FXC may refuse
    them. Step 64 suspects these entries' constant arrays of a device loss.
    The step gives more entries large ones, each under the 64 KiB the
    suspicion is about, so its "most table entries" evidence reads differently
    from here on.

    Proof: unit tested: the bound and one addition under it for both kinds of
    whole waves, a lane not shared past it; the entry that fills the 62 KiB
    shared and one row more not, an instruction's own table counted, a compute
    program's tables in buffers there, and an entry past 1 MiB of case text
    shared past it; for every corpus program, the arrays the bound does not
    count fitting beside it; the mesh tests' program giving the same triangles
    after the additions. Seen failing: whole waves at 1 MiB, a lane at 128
    KiB, no bound on the tables, an instruction's own not counted, the bound
    kept past 1 MiB, and the bound put on a compute program. On WARP, compiled
    by FXC: the shared program's waves against the interpreter, every register
    compared. Not run in the game. To read from the next runs: the `mesh waves:
    compute state made` lines' bytes and times, and the workers' DXC time.
78. Built, the title's file is freed once its image is laid out. `run`
    held the file's bytes, its parse, its scan and its patch plan in
    locals until the title ended, though `Loaded` owns all that it needs
    of them. They are now made in a block that gives only `Loaded`. The
    file is 114.6 MiB of Rust heap; 114.6, 73.7 and 1.7 MiB of it were
    still resident at the end of runs 335, 336 and 338, as Windows had
    written the rest out. No switch, no hatch: nothing read them. Proof:
    the borrow checker, as nothing that outlives the block borrows from
    it. No test: there is no new logic. Not run in the game. To read from
    the next run: the Rust heap on the memory line of frame 40, 1,120 to
    1,188 MiB in runs 335, 336 and 338, lower by about 115.
80. Built, a compute dispatch is given a region for each table its launch
    names, not only the first. In run 334, 1,451 of 1,817 compute programs
    launch from two or three root tables. 14 of the 34 whose dispatches
    were made stopped at their first load through root table 1, in a
    commit they were not given; three more had that commit only because
    a named buffer lies in it. In the run's last 262,529 refused
    dispatches, 94,501 were refused for arguments a stopped dispatch left
    stale.

    **The rule.** After the first table's region and the view heap's
    (step 43), each other table the launch names gets the region at its
    handle when no region given so far holds it (`table_regions`), then
    the named buffers get theirs (`dispatch_regions`), then the learned
    commits no table gives (step 123) and the heap records, as before.
    A table is taken as far as the program's rows name its slots; where those run into the next
    commit, that one is given too, for the first table as for the others.
    A dispatch whose tables all lie in the regions it has keeps them. One
    that had its table's commit from a buffer keeps the same regions, the
    table's now before the buffers'.

    **Why before the buffers.** A table's SGPR holds the low half of its
    handle, and a wave widens it against each region in order. The
    title's main buffer commit is 2.15 GiB, so it serves 54 % of all low
    halves, and the commit that holds the second tables was at another
    address in run 330 than in run 334. With the buffers first, a
    run where the two overlap would read the buffer's bytes as
    descriptors.

    **What is refused**, each as `Memory` and logged once a program, root
    parameter and kind, as a table in a ring has another handle at nearly
    every dispatch (`Said::Table`): a table whose named slots, by their
    low halves, land in a region before the one that holds them, at an
    address not their own (the check step 43 left open); a table at or
    above 4 GiB whose low half plus its named bytes crosses 4 GiB, as step
    43 refuses such a heap, since the wave's sum is then a true address
    another region may hold; a table whose region would so serve bytes of
    the view heap that no region before it holds; and a table whose region
    cannot be opened. These hold for the first table too: one whose named
    slots run past its commit into none was made before, and is refused
    now. Each of the 14,064 tables of the dispatches run 334 logged starts
    4,096 slots or more before its commit's end and over 2 GiB before a
    4 GiB line. All 6,419 of those dispatches with a second table had it
    in a held commit, and so had run 330's 6,482. A table past the default
    entry's three regions starts the program's wide entry (step 46) and is
    refused as compiling until that is made; the slot survey is not run
    for it, as it cannot lift it. No switch and no hatch: nothing is
    skipped or approximated.

    **Limits.** 1,258 of those 1,451 programs also name the view heap.
    In both runs the heap, the first table and the second lie in three
    commits, so a named buffer in a fourth asks for the wide entry: one
    survey and one more compile for many of these programs. Of the 14,
    five want four regions. The commit that holds the second tables is
    now bound for writing at more dispatches, and a list whose draw read
    it before is split there. Neither cost is measured. A load past the
    slots the rows name is not checked. A heap record past the heap's own
    region can still be served by a buffer's region by its low half, as
    since step 43. Draws got the first table's region only: the waves of
    mesh passes until step 86, vertex and pixel entries until step 93.

    Proof: unit tested, and each seen failing with its rule out: each
    table given its region once, in launch order, after those given; a
    dispatch whose tables are held keeping its regions; a table past the
    most refused by its parameter and asking for the wide entry; the
    shadow check, on every named slot and against the regions before the
    table's only; a table through two commits, the first one too; a table
    whose low half crosses 4 GiB, and not one below 4 GiB or up to the
    line; the heap's bytes no region before holds, and only those; the
    tables a launch names and how far; a refused table said once whatever
    its handle. Also unit tested: that a table after a buffer commit which
    would serve it is refused, and before it is given; the refusals'
    lines. That the resolver asks for the tables first is Windows code,
    proved only by the WARP test. On WARP, in Windows CI: a dispatch that
    reads its second table from a commit of its own, its buffer 4 GiB above
    it; and one whose fourth table asks for the wide entry. Not run in the
    game. To read from the next run: `for root table` on the `first made
    dispatch` lines, the `root table` lines among the `memory:` ones, where
    the 14 programs stop now, how many programs were widened, `list splits`,
    and `stopped` among the first stalers of the refused dispatches.
81. Built, the title's indirect draws no longer mark their list. List slot
    61 (`ExecuteIndirect`) was served for one dispatch or one mesh dispatch
    only. Run 334 made five command signatures; two of them hold a draw
    (argument type 0) or an indexed draw (type 1), and a call with either
    marked its list. At the end of that run slot 61 was the mark of 220,403
    refused draws, 124,910 direct and 5,796 indirect mesh dispatches among
    them, and of 8,703 refused dispatches. Those are upper bounds on the
    work this gives back: a list kept its first mark only until step 129
    (slots 75, 85, 86 and 30 marked too then), and the work may be refused
    for its own reason next.
    The rule: one command, no count buffer, an argument buffer this module
    made, and a signature whose only argument is type 0 or 1 is recorded as
    `Command::DrawIndirect`, with the buffer, the offset and which of the
    two it is. Replay refuses each one as `Unresolved::DrawIndirect`,
    whatever is bound; only a mark before it comes first. Its argument is
    not read, and its pipeline is not asked for, so its entries are not
    lowered for it (step 75).
    Why the work after it may go on: a signature of one draw binds nothing,
    so the state after the call is the state before it, and a refused
    indirect draw leaves just what a refused direct draw leaves. No target
    changes its state, no buffer becomes stale, and the draw is counted. The
    gap both share: replay follows the buffer writes of dispatches only, and
    since steps 130 and 138 those a made draw may make. 474
    of the 56,025 draw entry lines of run 334 that are not a mesh pipeline's
    name a `buffer_store_dword` among what stops the vertex program, and
    there may be more, as a line names only the first stops. If a refused
    draw was to write an indirect argument that way, the argument is read as
    if nothing was missing. The mark used to note unknown work over every
    buffer open for unordered access, which counted such a read as
    `IndirectSeenPastUnknown` or `IndirectUnseenPastUnknown` (refused only
    with `ANACONDA_UNKNOWN_STALES_ARGUMENTS` on). Those counts fall for that
    reason too. Whether any draw of the title writes an argument was not
    looked into.
    What still marks the list: more than one command or none, a count
    buffer, an argument buffer that is not ours, a signature of several
    arguments or of one that is no draw or dispatch, and a call while not
    recording.
    No switch: the new path is the more exact one. But it does not only make
    more: some work the mark let through may now be refused. After the mark
    a dispatch was refused as `Marked`, its tables not read (but for the
    first few, for the log), and its writes counted as unknown. So an
    indirect argument that a later list read from the same open buffer was
    still read, and its dispatch or mesh draw made. Now the queue reads the
    tables of that dispatch. When it is refused for its own reason, or is
    made and one of its waves stops, the bytes its writable views name may
    be left stale, and the later call is then refused as
    `ComputeIndirectStale` or `MeshIndirectStale`. The views read can also
    show that the title's GPU writes an argument that before was read as the
    CPU's (`Writer::Unseen`); it then falls under the same rule.
    The hatch moves: the call was `GraphicsNotServed`, and is now
    `DrawDropped`, once, at the execute or at the reset of a list no execute
    took. Before, no count held these draws as dropped. One whose instance
    count the GPU leaves at 0 would draw nothing and is counted too, since
    nobody reads the count. The calls leave the "not served" lines, and the
    log says `a draw refused: DrawIndirect` once a run.
    Proof: unit tested headless. The two forms are recorded and mark
    nothing, and every other form above marks; an indirect draw is refused
    by its name with nothing bound, with a draw's whole state and under a
    mesh pipeline, and as `Marked`, by the mark's slot, after a mark; a list
    with an indirect draw in it leaves the counts, the host's calls, the
    buffers left stale and the resources out of step that the same list
    with a refused direct draw leaves, and the draw, clear, dispatch and
    indirect dispatch after it are made; the execute counts `DrawDropped`
    and not `GraphicsNotServed`. Each check was removed once and its test
    seen failing. No code for the graphics card changed. Not run in the
    game.
    To read from the next run: `Marked by list slot` without 61 in the
    draws', mesh dispatches' and dispatches' lines (if 61 stays, the "not
    served" lines of method 61 show the form); `DrawIndirect` in "draws
    refused so far", which is how many such draws come before any mark; and
    the reasons the freed work moves to. `ComputeIndirectStale` and
    `MeshIndirectStale` may rise and fewer indirect dispatches and mesh
    draws may be made, for the reason above; that alone is no regression.
    Run 334 counted 1,127,176 `IndirectSeenPastUnknown` reads by its end,
    from unknown work of every kind. In run 334 the four logged calls
    followed a bind of a pipeline whose pixel entry was not made
    (`attribute 8 is not linked`), so making these draws needs that solved
    too, besides reading their 16 or 20 bytes in command order.
82. Built, compute thread groups and dispatches in y and z. A compute
    program got an entry only when its thread group was one dimension in x,
    and a dispatch ran only when its groups were. Of the 982 compute
    programs of the 3D scene that run 334 refused, 348 were refused for
    their thread group (8x8x1, 8x4x1, 16x16x1, 4x4x4 and others) and 17 for
    groups in y. The whole run counted 274,572 `ComputeUndescribed` and
    13,880 `ComputeGroups` refusals. By their records, 643 more of the run's
    2,682 compute programs pass these checks now.

    **What the record says.** A compute record's dword at +0x78 is the
    hardware's `COMPUTE_PGM_RSRC2`, laid out as the public LLVM AMDGPU usage
    document gives it. Two of its fields repeat what the record holds
    elsewhere, and agree in all 2,682 records of run 334: the user SGPR
    count (bits 1 to 5) is the one at +0x14, and the group memory (bits 15
    to 23) is the bytes at +0x4c in units of 512. Bits 7 to 9 ask for the
    group's numbers in x, y and z, each in the SGPR after the one before,
    after the user SGPRs; bits 11 and 12 say how many of its thread's
    numbers a lane is given, x in v0, then y in v1, then z in v2. The
    document gives both orders. `GroupForm` (`anaconda_wave::compute`) holds
    this with the threads of a group, and the interpreter, the lowered
    entry, its wide entry and the host take it where they took a count.

    **Which lane is which thread.** A group's threads fill its waves' lanes
    along x, then y, then z, as `SV_GroupIndex` counts them. The document
    does not say so: it is assumed, and `Hatch::ComputeLaunchAssumed`, which
    every made dispatch counts, now says it. Lanes past the threads of a
    group of more than one dimension hold wrapped numbers; a group in x
    alone keeps its lane numbers there, as before.

    **The passes.** A pass still runs up to 128 groups from a first one, now
    counted along x, then y, then z over the whole dispatch
    (`groups_in_all`). The launch block ends with two new dwords, the
    dispatch's groups in x and in y, from which the entry makes each group's
    numbers. They come after the regions' headers, so nothing else in the
    block moved and the draws' and mesh passes' blocks are as before. A
    dispatch of 320 by 180 groups is 450 passes. The queue reads the tables
    of a dispatch in y or z for making (`may_be_made`).

    **Room for them, and a bound.** Run 334 logs up to 11,394 passes of the
    dispatches this step allows in one frame, and it logs only the first
    refused dispatches of each program. Draws and dispatches took their
    launch blocks from one ring of 1 MiB, 1 KiB a pass, so 1,024 passes
    would have left the rest of the execute, draws too, refused as
    `Arguments`. Three rules keep what ran before running:
    - The dispatches have a launch ring of their own, 8 MiB (proposed, not
      measured), and the draws keep theirs. When the dispatches' is full,
      later dispatches of that execute are refused `Arguments`, those that
      ran before this step too, and no draw is. The ring of the stop counts
      stays shared, as a dispatch takes one place in it for all its passes,
      some 3.5 pieces of 512 bytes as a draw does. At 1 MiB it held about
      590 draws and dispatches together, and run 334's scene frames refuse
      some 780 an execute which the steps after 79 begin to make, so it is
      8 MiB too (proposed): past it a draw is refused as a dispatch is.
    - A dispatch's blocks are one piece of the ring, 560 bytes a pass or 640
      on a wide entry (624 until step 134; `compute_pass_launches`; with
      step 87, and 40 more an image once for all its passes; since step 123
      a wide one takes 12 more a pass for each commit of its table after
      the first), so one refused for room in it takes none and a smaller
      one after it may still fit. 33 dispatches of 450 passes fit in an
      execute, 29 on a wide entry without a learned commit, and 5 with 256
      of them.
    - One dispatch runs at most 1,024 passes, 131,072 groups
      (`COMPUTE_GROUPS_MAX`, proposed), and a host list holds at most as
      many: a dispatch that would pass it starts a new list
      (`Recorder::split_before_passes`; a mesh draw's passes count too
      since step 86, and every draw as at least 64 since step 111), one more
      submission and wait, in the count of split lists and, with the waits
      before an indirect count, in the GPU waits `inside an execute`, which
      no wait counted before. Before, no execute could hold more. Without
      the bound an indirect count of garbage could ask for any number of
      passes, and a list that the GPU works on past the driver's time limit
      can lose the device, which ends replay for the run. The largest dispatch
      run 334 logged, 320 by 360 groups, takes 900.

    **What ran before launches as before.** The entry of a program of one
    dimension has the same statements but for the group's numbers, made from
    the two new dwords; with the old lines put back its text is the old one
    byte for byte. A program of one dimension that asks for its numbers in y
    is now given them, and they are the 0 it read before. Every compute
    entry's text changed, so each misses the DXC folder and the driver's
    cache once.

    **Refused by name:** a launch word not read, one whose user SGPR count
    is not the record's, one that asks for scratch memory's offset or the
    group's size in an SGPR, one of the undefined count of thread numbers
    (all `ComputeUndescribed`; none of the 2,682 has one); until step 88, a
    group of more than one dimension whose record is marked as of waves of
    32 lanes (`ComputeUndescribed`, 225 programs, 108 of them among the
    scene's 348); a group of more than 256 threads (`ComputeGroupShared`, 54
    programs, as before, until step 133); a dispatch of more than 131,072
    groups in all (`ComputeGroups`). No switch and no new hatch.

    **The mark of 32 lanes** is the low half of the dword at +0x14: 0x20 in
    1,531 of the 2,682 records and 0 in the rest. Each of the 551 programs
    seen to stop at a 32-bit EXEC operation has it and none without it does;
    no document names it. Such a program read as waves of 64 lanes can be
    wrong with no stop: a compare writes two SGPRs where it means one. So
    this step refused the 225 by this name, and left the 1,300 of one
    dimension that have the mark, which got an entry before it, running as
    waves of 64 lanes. Step 88 runs them all as waves of 32 lanes.

    **Limits.** By the scene notes' count this step alone was enough for only
    10 of the 982: the others went on to stop or be refused for images (built
    in steps 84 and 87), waves of 32 lanes (step 88) or a second root table
    (step 80). The cost of 450 passes on a graphics card is not measured. An
    execute may now hold 14 times the passes it could, in lists of at most as
    many as before, so a frame may take much longer, and one list past the
    driver's limit is not ruled out.

    Proof: unit tested: each lane's numbers over partial, whole and several
    waves; the numbers given only as the record asks; each refusal above;
    the entry's lines and the block's place for the counts; and five
    dispatches of two to sixteen groups in up to three dimensions in the
    interpreter, whose every thread stores its numbers at its own place.
    Seen failing, one rule at a time: z before y, a group of one dimension
    wrapped, every thread number or group number given, a later number past
    the SGPRs not caught, the entry's x, y and z lines, both of its filters,
    its counts read one dword early, the counts left out of the block or
    shifted, each of the word's four refusals, its two fields not read, the
    mark of 32 lanes not refused, refused in one dimension too or looked for
    in y alone, the 32-bit count and the y and z refusal at replay and at
    the queue, the most groups at replay, the group's numbers past the
    SGPRs, a list taking any number of passes or one fewer, a pass's block
    without its first group or not aligned, a refused piece of a ring taking
    room, and the log line without the numbers. Run on a software adapter in
    a container, not on a graphics card: the five dispatches in both
    lowerings, and the corpus's programs of one dimension, in passes of
    three groups, with each register, the memory and the stops as the
    interpreter's. On WARP, in Windows CI: the same five dispatches, and one
    of 780 groups in x, y and z through the resolver. The split of a list
    for its passes and the dispatches' own ring are compiled for Windows
    only, with no test there of a full ring or of that split.
    Not run in the game. To read from the next run: how far the
    `ComputeUndescribed` and `ComputeGroups` counts fall, the `first made
    dispatch: groups [x, y, z] in n passes` lines, any `the launch ring has
    no room` line, the count of split lists, and the group and thread
    numbers the launch line of each compute program now names.
83. Built, the texture views, barrier layouts and depth flags of a scene
    frame (plan step 5 of the scene plan). Run 334 refused 1,310,771 barrier
    records, steadily 1,947 a frame: 791 for the resource, nearly all into
    unordered access in its log; 790 for being out of step, nearly all the
    record back from there; 223 for the layout, nearly all to undefined; and
    143 for naming a part of a resource. Draws and clears on a resource out
    of step are refused too. Of the title's 2D texture views it served only
    the RGBA8 one-level form of run 132. The counts of views below are from
    the first 251 calls of each method that run logged.

    **Views** (`anaconda_memory::list::shader_view`). Device method 18 takes
    a 2D texture view of any run of mip levels, in 20 formats, each over its
    own format or its typeless family: 104 of the 251 logged calls are 2D.
    The T# holds the format's GFX10 number, its channel selects (a channel
    the format lacks reads 0, or 1 for alpha) and the levels, with level 0's
    size. The stencil of R32G8X24 is the one view of plane 1. Device method
    19 takes the same view of one level (87 of 139 unserved calls are 2D)
    and writes the same T#. Such a T# does not say that it is written, so
    the descriptor method 19 wrote stays one of unknown writes, as before,
    for a buffer store through it. An image store is still taken to write no
    buffer, and the title's own copy of the T# is not followed: the
    shortcuts step 33 names. A view's log line now ends with its levels.

    Where a table slot held what the title left there, read as a buffer of
    no bytes, it now holds a T#. `dispatch_buffers` refused one in a table's
    first eight slots when the program's survey could not tell what the
    program reads there. So that no dispatch made before is refused for it,
    a T# is passed over in any slot, as step 41 did past the first eight: a
    buffer access through one stops the wave, counted.

    **A sample** checks the T# word for word against what the host writes for
    the texture, as before, and now binds the view of its format and its one
    mip level. A T# of several levels is refused by name
    (`SampleMismatch::Levels`; since step 89 only for a store), as the wave
    would choose among them, and so is an integer format, which a texture of
    floats cannot give. What a made draw drew is kept per mip level, so a
    sample of another one counts `Hatch::PlaceholderTexture`. Of targets laid
    over one address in turn, a T# there now names the one last bound, where
    it named the one made last for the rest of the run. `ANACONDA_DRAW_PROBE`
    reads and names the level a draw samples or draws to, not always level 0.

    **Barriers.** A colour texture is made with unordered access where the
    title's description allows it (the value 4 in its flags, set on all 58
    resources whose refused barrier could be traced to one), and a barrier
    into it is then applied; where the host cannot make such a texture (an
    sRGB format), it is made without, as before, and the log says so. The
    title's dispatches that would write it are not made yet (until step 87),
    so from any record into unordered access on, applied or refused, whole
    or part, a sample of it counts `Hatch::PlaceholderTexture` until a draw,
    or a copy since step 128, writes it again. A depth texture never allows it in D3D12, so 315 of the
    run's resources, which have both flags, stay refused there by name.
    Layout 0x13, the direct queue's generic read, is every read state of a
    texture, the depth read only for a depth texture. A record to undefined
    asks the host nothing: the title keeps no contents, and its next record
    is from undefined. If that one is refused, the subresources it names count
    as left in the layout they had before undefined, where the host still has
    them.

    **Depth views** (method 21) take the read-only flags, 1 to 3, the
    stencil's only in a format with one, and keep them in the descriptor's
    record, so the host view has them.

    No switch: each form was refused before. No new hatch.

    **Not built, and still refused by name:** 3D, 1D and array views (but
    see step 102), multisampled and cube texture views (a cube's is made
    since step 131); null ones, and a buffer's view through method 18 (125
    of its 251 calls), which are served since steps 122 and 118;
    block-compressed formats, as no streamed texel reaches a host texture
    yet (ten since step 89); a state per mip level (a barrier on a part of a
    resource, `Unresolved::Range`), built in step 125; layout 0x1f. A
    sampled depth texture always counts as a placeholder, as what a draw
    writes to depth is not kept.

    Proof: unit tested: each format's number, selects and families against
    numbers written out a second time, the plane, the levels at each end,
    the unordered view equal to the shader view of its level, the exact
    words, the depth flags through the record and back, each layout's state,
    the record to undefined in and out of step, the layout left when the
    next one is refused, every record into unordered access told to the host,
    the flag bit, a T# passed over in any slot, and the writes left unknown.
    On a D3D12 device: a cleared target into unordered access, through a
    write's barrier and out to generic read with its texels kept, and the
    same refused without the flag; the states each kind of texture holds; a
    view of each mip level, and which count as drawn to; and the target a T#
    names at a shared address. Each of 45 guards was seen failing without
    its rule. Not proven by a test: that the host's depth view has the
    flags, and that a host sample and the probe read the right level
    (each is one field passed on). Not run in the game. To read from the
    next run: the barrier records refused by reason against the four
    numbers above; the samples refused by name; the `for unordered
    access too` ends of the `texture made` lines, and any `not for
    unordered access`; and the placeholder count, which may rise, as
    draws refused before are now made.
84. Built, `image_load`, `image_store`, `image_sample_lz` and
    `image_gather4_lz` of a 2D image of one level, in the interpreter
    (`anaconda_wave::image`) and the lowering (§11.10). In run 82's survey
    they are most of the title's image instructions, and most name each
    address VGPR apart, so that form is run too, for `image_sample` as well.

    What each does is the RDNA 2 guide's; where the guide is silent the rule
    is D3D's, assumed to be the console's and not checked on hardware: a load
    past an edge reads 0 (then the T#'s selects), a store there writes
    nothing, a channel stored to a normalized format is its nearest step
    and one to a float format is rounded towards zero, and the order of
    a gather's texels (CREDITS.md). Lanes that store to one texel write lowest
    first, which is the interpreter's choice, as for a buffer's stores. So
    each of them counts `Hatch::ShaderApproximate`. Nothing new is skipped or
    forced. A gather looks at no filter; a level-zero sample whose two
    filters differ in kind is refused, as which of them level 0 takes is not
    established. A compute group's waves share the image as they share their
    memory (`anaconda_wave::group`).

    Refused by name: a load or store without `unorm` (none was logged), of a
    T# of several levels (`image::LEVELS`; only a store since step 89), a
    load of a format step 83 left out, a store to one Direct3D cannot write
    (the sRGB one too) or in a wave without writable memory
    (`store::READ_ONLY`), and one whose T# does not select each channel its
    format holds as that channel (`store::STORE_SELECT`: 8_UNORM as alpha, or
    blue first). A vertex program's accesses behind its fetch call are
    lowered as any other's: they, and an `image_sample` there before this
    step, were passed over without a stop until the review found it.

    A program had one image access, the first by dword, and a vertex or
    compute entry none, until step 87.

    **Left out:** 3D and array images (but see step 102), multisampled ones,
    several levels (but see step 89), `image_load_mip` and 16-bit addresses
    (built in step 110), the `_l` and `_b` forms (built for samples in step
    98), the `_c` forms (but see step 107), the `_o` ones and 16-bit data
    (but see step 120), and point filters in the lowering (built in step 87).

    Proof: unit tested in the interpreter (each access inside and past each
    edge, selects, dmask, NSA addresses, data ending at v255, the steps a
    store rounds to, lane order, each refusal writing nothing) and the
    lowering (the image declared read or written, what is counted, no
    footprint looked at). Eleven programs of the corpus on ten waves each,
    every register and the whole texture compared with the interpreter's,
    and in each of the 12 formats a store is run to, 1,024 values stored and
    loaded back: run in a container by the real FXC on a software adapter,
    and by CI on WARP. The two keep different NaNs in a small float, which
    D3D leaves open, so there any NaN stands for a stored one. Seen failing
    in the container: a gather's point filter
    refused, a footprint asked of a level-zero sample, a gather's order, a
    store without the half step or with another format's steps, a load's and a
    store's channels taken by position, the T# not compared, the second
    address taken from the next VGPR, and stores highest lane first. Not run
    in the game.
85. Built, half-float interpolation and conversions, and a select between
    two lane masks (the scene plan's 9b and 9c). By run 334's log, 90 scene
    descriptions hold a pixel program with a half-float interpolation, and
    the select is the only stop seen in 638 of the 1,094 pipelines whose
    programs were not linked.

    **Half floats** (§11.3 to §11.6). `v_interp_p1ll_f16` and
    `v_interp_p2_f16` run, with the setup of a parameter's half floats in the
    geometry entry; so do `v_cvt_f16_f32` and `v_cvt_f32_f16`, whose SDWA
    form packs and unpacks the two words of a dword. A half result leaves the
    other word of its register as it was. The round mode of half floats is now
    part of the wave, set by the title's own writes of it (§5). `half_rounded`
    and `widened` in `vector.rs`, and `half_rounded` and `widened_half` in
    `float.hlsl`, are one helper each for the pack, the conversions, the
    interpolation and the setup, and the typed stores and loads use them too.

    Refused by name: clamp and the output modifier on a conversion, abs and
    neg with SDWA, a dword destination of a half float, another half-float
    round mode, and what §11.6 lists.

    **The select** (§1 rule 3). `s_cselect_b64` and `_b32` with a lane mask
    give each lane's bit from the same lane's bit of one of two masks, as a
    move or a combination does, so a wave of one lane runs them.

    No switch, and no new hatch: both conversions, the pack (which was said
    to count and did not) and both interpolations count as
    `Hatch::ShaderApproximate`, and a draw that interpolates as
    `Hatch::InterpolationAssumed`. Every program's state has one dword more,
    so a folder of compiled shaders and the driver's cache miss once.

    Proof: unit tested: the conversions of all 65,536 half floats, ties,
    denormals, infinities and NaNs in both modes, each interpolation against
    worked values, the words read, written and kept, the setup by word, and
    every refusal; each rule seen failing without it. The differential corpus
    gains two programs written for it, one of the conversions and one of the
    interpolations, each under both round modes. In a container, on a
    software Vulkan adapter through a compiler other than the host's, every
    corpus program in both forms, the conversions on 471,040 values in both
    modes, and the geometry and pixel entries on 20,000 random primitives
    gave the interpreter's bits. On WARP, in Windows CI: a triangle and a
    rectangle with a half-float attribute, each pixel against the
    interpreter. Not run in the game. To read from the next run: how many
    scene descriptions still stop at `v_interp_p1ll_f16` and pipelines at
    `s_cselect_b64`, and what each stops at behind them.
86. Built, a mesh draw's waves are given a region for each table their launch
    names and for the buffers those tables name, as a compute dispatch is
    (steps 43, 46 and 80). Before, they had two: the root view's commit and
    the first table's. In run 334 all 25,405 draw entry lines of mesh
    pipelines name tables 0 and 1, and 22,209 name table 2 too. In every mesh
    draw made in the four runs read for this step, table 0 lies in one commit
    and the later tables in another, so a wave stops at its first load
    through one of those, or through a buffer in a third commit. The one draw
    whose slots were followed by hand needs six or seven regions.

    **The rule.** After the root view's region and the first table's come
    those of every table the mesh stage's rows name (`table_regions`), then
    those of the buffers in the slots the rows name. The resolver reads the
    slots from title memory as it makes the draw (`table_buffers`). A buffer
    that runs on into the next held commit is given that one too, by the walk
    step 52 has for heap records. Only the named slots are read (each by
    itself, until step 93 reads adjacent ones together): a table may name a
    far one, and the bytes between two named ones
    need not be readable. The regions are bound for reading only: a
    mesh shader's waves write no title memory, and their stores stop by name
    as before.

    **One entry of eight regions, and no smaller one first.** In the draws
    read, the root view and the tables already take three regions and the
    buffers more, so an entry of three, as a compute program starts with,
    would be compiled, found short and compiled again. The waves
    have a lowering (`lower_mesh`), a prelude text (`regions_read.hlsl`,
    every entry's `regions.hlsl` since step 137) and a
    root signature (`mesh_root_signature`, 21 of 64 dwords, 26 since step
    134) of their own.
    The texts of plain draws, of the assembly and pixel entries and of every
    compute entry are the old ones, byte for byte (step 93 gives some vertex
    and pixel entries this form). The waves' images (step
    87) keep their registers, t7 to t70, so the third region and each after
    it are read at t71 to t76.

    **Smaller code for eight regions.** A case that loads tests every region,
    so eight regions more than double the code of an entry that keeps a
    function for each instruction, and the 128 KiB from which step 77 shares
    functions was set by sizes at two and three. So these entries share
    whatever their case text, while their constant arrays fit the 62 KiB of
    step 77. And `mem_dword` has its eight tests written out
    (`mesh::try_regions`), not in the unrolled loop of a wide compute entry,
    over which DXC takes far longer (one loop, not unrolled, for every entry
    since step 137). Measured with DXC (`cs_6_0`, `-O0`) under
    Wine in a container: the mesh tests' program after 30, 60 and 100 buffer
    loads, its DXIL and the time to compile it.

    | regions and form | 30 loads | 60 loads | 100 loads |
    |---|---|---|---|
    | two, as before | 166 KB, 0.8 s | 307 KB, 2.1 s | 506 KB, 2.7 s |
    | eight, looped | 400 KB, 9.0 s | 781 KB, 33.6 s | not run |
    | eight, written out | 336 KB, 1.7 s | 645 KB, 3.5 s | 1,066 KB, 6.6 s |
    | the same, shared: built | 39 KB, 0.1 s | 41 KB, 0.2 s | 42 KB, 0.2 s |

    The loads differ in two numbers only, so a title's entry, of more shapes,
    gains less: step 73 has the sizes of real compute programs in both forms.
    FXC, for a machine without DXC, took 41 s over the looped text of that
    program with no load added, 8 s with the tests written out and 5.5 s as
    built, against 3.3 s with two regions.

    **Which regions answer a 32-bit address.** A table's SGPR holds the low
    half of its handle, and a wave widens it against each region in order.
    Launch rows of kind 5, until step 104, and of kind 6 are 0 in a graphics
    stage, and the title's
    main commit, 2.15 GiB in run 334, covers the low half 0 there. Given as a
    region like the others, it would answer a load through such an SGPR with
    bytes of its own where the wave stops today. So the regions of the root
    view, of the tables (the view heap's among them since step 104) and of
    the buffers based below 4 GiB come first, and
    only they answer an address whose high half is 0. Their count is the last
    dword of the pass's launch block. A buffer based higher is reached by
    its whole address, in any region. The host looks for the T# of each
    image the waves name by the same rule, in every region they are given
    (`image_address`).

    **What is refused and was drawn before**, each as `Memory` and logged once
    a description, root parameter, slot of a buffer, and kind (a buffer's
    commit that cannot be opened: once a description and reason): a table of
    the mesh stage in no held commit, in one that cannot be opened or is over
    4 GiB, or that cannot be read; one not aligned to a dword; one whose named
    slots run from its commit into none; one at or above 4 GiB whose low half
    plus its named bytes crosses 4 GiB; one whose named slots, by their low
    halves, land in a region before its own; tables that need more than eight
    regions; a named slot whose 32 bytes cannot be read; and a named buffer
    based below 4 GiB in a held commit that cannot be opened, or that runs on
    into none or into one that cannot be (until step 127, any that ran past
    its first commit), or that is past the eight, or one, held or not, that a
    region given for another address would serve. A mesh stage whose rows name
    a slot past 64 Ki is refused as `LaunchSgprs`. None of the 11 mesh
    descriptions first made in those four runs is one of these, by their log
    lines. Whether
    a table lands in an earlier region depends on where the title's commits
    lie in a run, so some runs may refuse draws others make; such a draw read
    wrong bytes before.

    **What is not refused.** Any other named buffer not given to its end: in
    no held commit (below 4 GiB too, where leftover bytes in a slot can read
    as a buffer at 0), with a gap, in a commit not opened, or past the eight.
    The rows do not say which slots a wave reads, so refusing would drop draws
    made today. A wave that reads the missing part stops, counted
    `ShaderStopped`, and its group is not drawn. Each such slot of a made draw
    counts `Hatch::SlotInNoCommitPassedOver`, as a dispatch's does. No switch
    and no new hatch.

    **Limits.** Until step 93 the pixel entry of a mesh pipeline read the
    root view's region and the first table's only, and a read elsewhere
    stopped its lane, counted. A slot whose view creation the host did not
    serve is not known to the resolver, so a wave is given the buffer the
    slot's bytes name. Until step 134 mesh waves reported no address at a
    stop, so they learned no commit as compute programs do (step 56). A heap
    record is given no region of its own. A load through a launch SGPR left
    at 0 can still be answered by the commit of a later table, or of a
    buffer below 4 GiB, when that commit's low half covers the offset: wrong
    bytes with no stop, where before only the first two regions could give
    them. Only `Hatch::MeshLaunchAssumed` covers it; the table commits of
    the logs read do not reach a low half of 0. An entry whose shared
    functions' tables are past the 62 KiB, two of 209 by step 77's estimate,
    keeps a function per instruction and so takes about twice the code it
    had. Seven of those 11 descriptions stop earlier, at a load form with no
    model, and will still stop there.

    **Cost.** Every waves text and its launch block changed, so each misses
    the DXC folder and the driver's cache once. A region is a whole commit, so
    a dispatch that writes anywhere in one a mesh draw read starts a new list
    and waits for the first. The named slots of up to three tables are read
    for each mesh draw on the replay thread. The first read of each commit
    opens a heap and a buffer over it there too, kept from then on. For
    queue-mapped pages that is one for each page view, where the pool has no
    twin of them (step 67.11): run 334 had 110,840 page views and 101 heaps
    open at its end. What a shared case costs the GPU is not known (step 73).
    None of this was measured in the game.

    **The list's bound.** Mesh waves that stopped at their first load cost
    next to nothing; now they run whole programs, as many waves a pass as a
    compute pass of groups of one wave. So a mesh draw's passes count towards
    the 1,024 a host list holds (step 82), and a mesh draw that would pass it
    starts a new list. Since step 111 it counts as at least 64.

    The refusal lines of dispatches say "regions its waves are given" where
    they said "regions a dispatch is given", as both use them.

    Proof: unit tested, and each seen failing with its rule out: the eight
    registers; the waves kept read-only; the count of regions that answer a
    32-bit address, in the text, in the block and from the resolver's rules;
    the last region tried first, so that the first that gives an address wins;
    functions shared however small the program; no ninth region; the first
    group and each header of the block; the table slots kept from the
    container to the resolver, and a slot past 64 Ki refused; the buffers of a
    table's named slots, no other slot read and no other table's, and one
    whose V# the title wrote taken; the buffers below 4 GiB first and
    only they refused; one of those in no held commit refused only when a
    region answers it; a named buffer's refusal said once a slot and kind; a
    buffer through adjacent commits given each; a region
    of no bytes taking nothing from a later one; the line on what was given;
    a description and a program of one number each said; and no more regions
    said to answer than are given.

    The tests written for WARP pass on it, in Windows CI. They were also run
    under Wine, over vkd3d-proton on a software Vulkan adapter, with the
    entries compiled by FXC; not on a graphics card. Passed there: both mesh
    test programs with their memory cut into eight regions, each register and
    export as the interpreter's; a load by a low half only the sixth region
    holds, which gives its dword when six regions answer and stops when five
    do, and the third's when that has the same low half (seen failing with
    the regions tried in the other order); and a list that holds 1,024 passes
    of dispatches and a mesh draw in either order, and is split at one more
    (seen failing with the draw's passes not counted, and with no split
    before the draw; since step 111 a list with that draw holds 960 of
    dispatches). On that stack the assembly entry of a mesh test whose
    pixel entry reads no image did not read its waves, before this step as
    after it, so the two resolver tests that compare drawn triangles failed
    there. With that comparison and the stop count left out they passed: a mesh
    draw given a later table and its buffer, each in a commit of its own; a
    buffer given two adjacent commits; a named slot in no held commit passed
    over, counted; a later table in none refused; and a dispatch that writes a
    later region starting a new list
    (seen failing with only the first two regions noted as read). Joined with
    step 85, which gives every program's state one dword more, the entry reads
    its waves there, and the same tests pass whole, triangles and stop count
    too; why that dword matters to that stack is not known. With the images
    of step 87, also under Wine: a mesh draw whose T# lies in its third
    region draws the triangles only once a dispatch has stored to that image
    (seen failing with the T# looked for in the first two regions, with two
    regions taken to answer its 32-bit address, and with the waves' images
    not bound); and each wave of a pass reads the image of a T# in its sixth
    region, or stops when only five answer (seen failing with the later
    regions at the images' registers). No test sees the host look for a T# by
    a 32-bit address in more regions than answer one: it would then give an
    image that no wave can name. Not run in the game,
    and no title entry was compiled by DXC. To read from the next run: the
    `description N: mesh waves given` lines (`waves given` since step 93,
    which has them for plain draws too), one a description, with each
    region, what it is for and each buffer not given whole (one that ends
    `the entry's regions full` says eight are too few); the `memory:` lines
    that start with a description, which are the new refusals; whether the
    mesh stops named `a load from memory the wave was not given` are gone;
    the `SlotInNoCommitPassedOver` and `list splits` counts; `title heaps
    opened` on the memory lines and the time of the first mesh draws made;
    the GPU waits of executes that made mesh draws; and the bytes and times
    of the `mesh waves: compute state made` lines, the times from the second
    run on.
87. Built, several images a program, in vertex, pixel, mesh and compute
    entries (§11.10): up to 64 read and 16 stored to, where a program had one
    image read by a pixel entry. About half of the scene's pixel programs
    name more than one (up to 10), 41 vertex or mesh programs load from one,
    and its compute programs read up to 41 and store to up to 11. The
    interpreter's wave is given any number of images too and finds each by
    its T#.

    - The S# is read as the program runs, from wherever it was loaded, and
      point filters are lowered: most of the scene's S#s come from memory.
      Coordinates are flushed and refused alike with either filter.
    - A compute entry reads and stores to textures, which step 83 left out.
      A dispatch notes each mip level it stored to as written, so what reads
      it later is no placeholder, and ends with a barrier on each of them.
      Its passes (step 82) share one list of images, past their blocks.
    - A texture that was never a target is found by the views the title makes
      of it, and made on the host when something first stores to it. Of two
      laid over each other, which have equal T#s, the one last drawn to or
      put in unordered access is meant.
    - An image that cannot be given stops only the lanes that reach it.
      Before, it dropped the whole draw (`Unresolved::Image`, gone). So draws
      refused before are made, many of them from textures the title loads,
      which read as 0. `Hatch::PlaceholderTexture` counts every made draw
      already, as none is shown to cover its targets, and now each made
      dispatch that reads such a texture. It may rise by much.
    - `DrawError::VertexImage` and `ComputeImage` are gone: no compute
      program is refused by the lowering.
    - Each `s_load`'s local array starts at zero. Without that FXC refused a
      vertex entry whose path hangs on a loaded value (X4580, `SV_Position`
      not written on every path), images or none.

    Measured on the development machine's own compilers, an entry of 41 loads
    each from its own image takes DXC 1.3 s (every entry's compiler by
    default), and one of 10 about 0.2 s. FXC takes over 25 s for the 10 and
    had not finished the 41 in 50 s; it compiles entries only without DXC.

    **Left out:** uploading the textures the title loads from its files (step
    89), an image a program both reads and stores to, a read of a texture
    that is open for unordered access, several levels (but see step 89),
    arrays and integer formats, and what a store leaves for a buffer over the
    same memory (§11.10).

    Proof: unit tested in the interpreter, the lowering and the host's
    resolver. Nine image accesses, each that samples with eleven S#s loaded
    from memory, and a program of four images, two of them stored to, with
    all given and with each in turn not, compared with the interpreter wave by
    wave and lane by lane, with what the stores left. End to end
    through the title's own lists, a dispatch stores to two textures, one at
    its second mip level, and a later dispatch of two passes, a vertex and
    pixel draw and a mesh draw each draw or count only what it left there;
    before the title makes its views, each is made and its lanes stop. A draw
    finds its T# in a region of its own, and a dispatch on the wide entry
    declares an image it stores to. These ran in a
    container with the real FXC on a software adapter, and in CI on WARP.
    Joined with step 86, that execute has a second host list: the dispatch is
    made again after the mesh draw, whose region it writes, and finds its
    images there (seen failing in the container with the heap set on an
    execute's first list only; it passes on WARP too).
    Seen failing without its rule, each: the tables swapped or not
    bound, the heap not set, the lists swapped, the level of a view, the
    levels written, the placeholder count, the texture last stored to, a
    store's format, a read that makes a texture, the state, the heap's end
    and its reuse, the array's zeros, the list two passes share, the texture
    put in unordered access last, a draw and a dispatch made with an image not
    given and what such a dispatch counts as written, the regions a T# is
    looked for in, the wide entry's root signature, the images an entry hands
    on, one read and stored to, a T# of zeros, each S# field refused, a point
    sample's own bits and a denormal coordinate. Not proven by a test: the
    barrier after a store, which a software adapter does not need, and that a
    draw counts a texture nothing wrote, as every made draw counts. Not run
    in the game. To read from the next run: the `not given` lines by reason,
    the placeholder count, and the compute programs that stop at an image.
88. Built, programs marked for waves of 32 lanes run as such waves. The low
    half of the dword at +0x14 of a stage's record is 0x20 in 1,531 of run
    334's 2,682 compute programs and in 904 of its 8,522 pixel programs, and
    0 in the rest of both. Of the compute ones, 225 of more than one
    dimension were refused for it (step 82), 1,300 of one dimension ran as
    waves of 64 lanes, as every pixel did, and 6 have more than 256 threads a
    group. Read as a wave of 64 lanes such a program can be wrong with no
    stop: a compare writes two SGPRs where the program means one, and so
    overwrites the next.

    **The rule.** `Evidence::marked_wave` reads the mark: 0x20 is a wave of
    32 lanes and 0 one of 64. The size goes with a group's form
    (`GroupForm::wave`), a pixel's launch (`LaneLaunch::wave`) and each
    decoded instruction, and the interpreter and the lowering both ask it
    wherever it changes a meaning. In a wave of 32 lanes:
    - a lane mask is one SGPR, of any number: what a compare writes, a
      select reads and a carry takes and gives. VCC is its low half alone,
      for `vccz` too, and its high half is an ordinary register;
    - the EXEC operations are the twelve 32-bit ones, `s_and_saveexec_b32`
      and the others, and EXEC's upper half stays 0;
    - `v_readlane_b32` and `v_writelane_b32` take their lane modulo 32;
    - a group has one wave for each 32 threads, so up to eight, and up to 32
      since step 133, and the last one starts with the lanes of the threads
      left;
    - an image sample in a pixel keeps its footprint when EXEC is narrowed
      by `s_and_b32` of its one dword, and loses it when a 32-bit EXEC
      operation may widen it.

    The other lane operations (DPP, `v_permlane16`, `ds_swizzle_b32`,
    `s_wqm_b32`) already work inside 32 lanes or on one dword. The reports,
    the survey and the slots a dispatch writes through follow the size too.

    **What steps 84, 85, 87 and 90 added** was written for waves of 64 lanes
    and joined with this step afterwards. It follows the size as well. The
    image accesses, a sample's footprint with the levels and the taps it
    chooses, and the half-float operations go over the lanes the wave holds.
    The second lowering, which places a program's images, is of waves of the
    same size. An `s_cselect_b32` between two lane masks, `vcc_lo` and
    `exec_lo` among them, moves a mask, so a lane alone runs it (§1 rule 3); an
    `s_cselect_b64` that names EXEC is refused as below. The entries of a mesh
    shader (step 86) have waves of 64 lanes alone, as its records have no mark.

    **What ran before.** A program without the mark keeps its text byte for
    byte: 22,359 texts of 798 programs, in every form and entry, are equal to
    the ones made before this step, and so are the interpreter's results. So
    are 24,578 texts of 847 programs, those with images, half floats and a
    mesh shader's eight regions among them, before and after this step was
    joined with steps 80 to 87. The text of each marked program changes, so
    up to 1,525 compute and 904 pixel entries miss the DXC folder and the
    driver's cache once.

    **Refused by name:** an instruction that names EXEC's upper half, or
    EXEC as two dwords, in a wave of 32 lanes ("EXEC's upper half in a wave
    of 32 lanes"), as no document says what a read of it gives; a 64-bit EXEC
    operation there, and a 32-bit one in a wave of 64 lanes, as an opcode not
    run; a `ds_permute_b32` or `ds_bpermute_b32` whose address names a lane
    past the wave; and a compute or pixel record whose mark is neither 0 nor
    0x20 ("marked 0x.., no known wave size", `ComputeUndescribed` for a
    compute program; no record of either stage in run 334 has one). A vertex
    or primitive entry runs waves of 64 lanes alone, so none is made of a
    record marked with anything but 0, or the 4 that a vertex record which
    calls a fetch holds there: 337 of run 334's 7,848 such records hold that
    4 and the rest 0, so none is refused. Still refused, until step 133, are
    the 6 marked programs of more than 256 threads a group.

    **The mark is a correlation.** No document names the field. Each of the
    551 compute programs of run 334 seen to stop at a 32-bit EXEC operation
    has it and none without it does, and the public LLVM AMDGPU usage
    document has a flag of each program for waves of 32 lanes, so a size a
    program is what the GPU family takes. `Hatch::ComputeLaunchAssumed`, which
    every made dispatch counts, lists it among its assumptions, and a made
    draw whose pixel is so marked counts `Hatch::InterpolationAssumed`, the
    hatch of a pixel's assumed launch. No new hatch and no switch.

    **Limits.** How much code the host now compiles and runs is not
    measured. Nothing behind an instruction that always stops is lowered, and
    547 of the compute programs held a 32-bit EXEC operation that stopped
    them: of their 9,511,886 dwords of code 331,474 instructions were
    lowered, about 606 in a program of 17,389 dwords. What is behind those
    operations now becomes shader text for the first time, as far as no other
    stop cuts it off, so the texts, the compile times of DXC and of the
    driver, the `PipelineCompiling` refusals and the GPU's time may all grow
    many times over. The step limit is each wave's own, and one host thread
    runs all the waves of a group, so a marked group of 256 threads that
    never ends runs 8 times 65,536 steps before it is stopped, where it ran
    4 times. A pixel that reads VCC's high half as a
    number stays refused as a lane mask read as a number, though in a wave of
    32 lanes it is an ordinary register. A marked group of 33 to 256 threads
    has up to twice as many waves as before, and so up to twice the scalar
    work: on the software device below, 20,000 groups of 64 threads took
    54 ms in waves of 32 lanes and 48 in waves of 64, and of 32 threads 28
    and 44. Neither is measured on a graphics card.

    Proof: unit tested: each rule above; the lowered text and its stops against
    the interpreter's in whole waves, lanes alone and pixels with helper lanes;
    passes of groups of 16 to 256 threads, in x and in y and z; the records
    with each mark, in the entries, the reports, the log lines and the slots;
    and the flag of a draw. Seen failing, one rule at a time, 68 in all: each
    place above that asks the size asking for 64 lanes instead, each refusal
    let through, the refusals of EXEC's upper half given in waves of 64 lanes
    too, a mark taken for the wrong size, a second lowering of one program
    forgetting its size, the flag and the log lines without the size, a vertex
    or a primitive entry made whatever its mark, and each part of what counts
    as EXEC narrowed. Five rules of the shader's text show only when it runs,
    and were seen failing on the software device. Run on a software Vulkan
    device in a container, not on a graphics card: 816 programs in whole waves
    of 32 lanes, the 171 of them whose instructions follow the size as lanes
    alone too, ten pixel programs with helper lanes, 48 writing programs, and
    the passes, with each register, the memory and the stops as the
    interpreter's. Left out there: four programs of signed atomics, which its
    compiler turns into unsigned ones in waves of both sizes. On WARP, in
    Windows CI: the same 171 programs in both forms, the helper programs, and
    the passes compiled by FXC and by DXC. The one line that
    hands a dispatch's size to the check of its table slots is compiled for
    Windows only, and no test sees it.

    Proof of the join with steps 84, 85 and 87: in the interpreter, the two
    halves of a wave's lanes, run as waves of 32 over the same images, leave
    what the wave of 64 does, for each access through each S# and for the
    program of four images; a select between masks gives one dword, whole and
    alone; and two waves of 32 lanes load what the group's other two stored
    before a barrier. On the software device, 857 programs in waves of 32
    lanes and 807 in waves of 64, whole and as lanes alone, the half floats
    and the selects among them, leave the interpreter's registers. Seen
    failing: the second lowering without the size, an operation on a 32-bit
    mask or a select taken for a mask read as a number, `s_and_b32` not
    taken as EXEC narrowed, the survey of waves of 64 lanes alone, EXEC's
    upper half let through, and a store over lanes the wave does not have.
    Under Wine, over vkd3d-proton on the same device, with the entries
    compiled by FXC: each of the nine image accesses and the program of four
    images, with what the stores left, in waves of 32 lanes as in waves of
    64, and the pixel draws that sample and that interpolate half floats, in
    both too. So do step 87's dispatches through the title's own lists, as
    passes of groups of two waves of 32 lanes: the second wave stores the
    texels that the later draws and dispatches look at (seen failing with its
    threads numbered as the first wave's). Of the programs in waves of 32
    lanes one of the two parts passes there. The other fails on the last bit
    of a float. Seven of the eight parts in waves of 64 lanes fail too, on
    such a bit or on a refusal that hangs on one, and so does the
    interpreter's own test of its float arithmetic in that build, with no
    device in it.
    On WARP, in Windows CI, all of these pass: the accesses, the two draws
    and those dispatches in waves of 32 lanes, and both parts of the programs,
    with the five that the half floats and the selects add to the 171.

    Proof of the join with steps 89 and 90: in the interpreter, in waves of 32
    lanes as in waves of 64, the level and the taps each quad asks for, the
    stop where the wave does not hold a quad's lanes, and the footprint of an
    interpolation; and the two halves of a wave over an image of several
    levels leave what the wave does. In the lowering, in both sizes, what
    breaks the chain a footprint is formed from, the half-float interpolations
    and a select into EXEC now among it. Seen failing: a footprint of a quad,
    and one of an interpolation, given in waves of 64 lanes alone; one of
    lanes the wave was not launched with; a half float taken for an
    interpolated coordinate; a select into EXEC taken for a narrowing; and a
    wave asked for 64 lanes before its quads count as whole. Under Wine as
    above, in both sizes: the accesses of an image of several levels, and the
    draw of step 90. Both pass on WARP in both sizes, in Windows CI.
    Not run in the game. To read from the next run: how far
    `ComputeUndescribed` falls (225 programs fewer); which stops name EXEC's
    upper half, and how many marked programs have none, as such a stop, a
    64-bit EXEC operation in a marked program or a 32-bit one in an unmarked
    one speaks against the reading of the mark; whether `s_and_saveexec_b32`
    is gone from the survey lines; the `waves of 32 lanes` on the launch
    and draw lines; and what the code behind the old stops costs: the
    instructions lowered of the marked programs, their compile times, how
    often `PipelineCompiling` refuses, and the waits for the GPU.
89. Built, the textures the title streams from its files, in the shaders
    that read them (§11.10). Until now each lane that reached one stopped, as
    the host made no T# for it, and no texel was copied.

    **How they arrive.** The title asks its storage queue for a texture's
    bytes, which go as they lie in the file into memory it holds for the
    texture, in the console's order (layout field 0x10a for nearly all). Once
    the batch is done it makes the view with device method 70, which takes a
    resource description and an address and no resource object, and makes it
    again after each streaming change. The host served only the buffer form
    of that method. This was read from the title's code; that its streamed
    textures take this path is still to be read from a run.

    - **The view** (`TextureView::at_address`). Method 70 takes the 2D
      texture form too: the checks of method 18, and the console's own fields
      as the title's call sites leave them. Ten block formats are added, for
      methods 18 and 19 too: BC1, BC3 and BC7 as UNORM and sRGB, BC4 and BC5
      as UNORM and SNORM. Every call is told to the resolver, as an equal one
      may follow new bytes. A texture of layout 0x10a is sized by its 64 KiB
      tiles, which can take more than its rows do (12 tiles for 11 in a chain
      of 1024 by 512).
    - **The order** (`anaconda_texture::Order`). Mode 10 is the vendor's 64
      KiB `D` order with no pipe XOR: a table of 16 offset bits for each
      element size, the tail of small levels first, then the whole-tile
      levels from the smallest to the largest (CREDITS.md). Refused by name:
      4-byte elements, which two variants of the chip order in two ways
      (taken since step 140);
      formats of depth and stencil, which lie apart; several levels of sides
      that are not powers of two; arrays; each other mode; and the title's
      own rows (0x100) where the console pads them (arrays and these taken
      since step 139).
    - **The load** (`gpu::loaded`). When a draw or dispatch first names a
      level, the CPU reads its bytes from title memory, puts them in rows in
      a 32 MiB staging ring, and a copy ahead of the list that reads it
      puts them in a texture of that one level (until step 90; now all the
      levels the T# names go in one). It is kept until the title's next
      view at the address: the next read there lets go of every level loaded
      from it and loads anew, never into the old texture, which a list may
      still read. Past 2 GiB the levels read longest ago go. A full ring
      waits for the GPU, which the loads' own line counts and not that of the
      waits inside an execute (step 82); a level larger than the ring, one not
      wholly readable and one whose sides are not whole blocks are refused by
      name.
    - **Several levels.** A T# of several levels is given its base level
      (since step 90 all of them), which is all `image_load`,
      `image_sample_lz` and `image_gather4_lz` read. An S# that may move that
      level (a least level of detail, or a bias of either kind) is then
      refused by name, a T# whose last level is before its base one too. An
      `image_sample` of several levels still stopped each lane that reached it,
      until step 90.

    Assumed, and counted for each made draw and dispatch that reads such a
    texture (`Hatch::TextureLoadAssumed`): that the order is the one the
    library gives for this console, and that the title makes its view again
    whenever it changes the bytes. Neither is checked against the game yet.
    A store through such a T# is refused by name. No switch: each form was
    refused before, but for the size of a texture of layout 0x10a, which was
    its rows' and so could end before its last tile.

    **Left out:** the level `image_sample` chooses, and with it loading more
    than the base level (step 90); arrays and cubes (until step 139), 3D
    textures, BC2 and BC6H, and layout 0x105; a texture viewed through a
    resource object (method 18) whose bytes the title streamed; and a budget
    for the loaded textures, which are not counted in `ANACONDA_VRAM_MIB`. The
    ring's and the kept bytes' sizes are proposed, not measured.

    Proof: unit tested: each check of the view, each format's numbers, the
    order of each element size against the library's own bits written out a
    second time, the tail's places, each refusal by name, and the base level
    and the refusals of several levels in the interpreter and the lowering,
    compared with each other on a software adapter. On a D3D12 device: a
    level's texels row by row and once for each view, level 1 alone, the old
    texture kept until its lists have run, the ring and the lists reused only
    then, the ring's last piece given back by a load that fails, the levels
    read longest ago let go first and none the last execute read, and which
    of a resource, an address and a target a T# means. End to end through the
    title's own lists, a dispatch reads three levels of a full BC5 chain,
    bytes changed in place show after the next view and not before, BC1, BC3,
    BC4 and BC7 blocks give their texels, and a draw and a mesh draw read
    them. Each of these was seen failing without its rule. Joined with steps
    82 and 86, the mesh waves' T# there lies in their third region, and a
    dispatch that gets a host list of its own after that draw reads a texture
    loaded for it while the draw's list was still open. Both run on
    WARP in Windows CI, and were seen failing in a container, with the real
    FXC on a software adapter, with the T# looked for in the first two regions and with the
    image heap set on an execute's first list only. Not proven by a test: the
    sRGB and SNORM forms on a device (their numbers are), what
    `ANACONDA_DRAW_PROBE` says of a loaded texture, and that the library's
    order is the console's. Not run in the game.

    To read from the next run: the `textures loaded so far` line (its waits,
    its time and what it holds, for the two proposed sizes), the `not given`
    lines by reason, `Hatch::TextureLoadAssumed`, and a picture, as a wrong
    order shows as scrambled blocks.
90. Built, the level of detail and the anisotropic taps of an `image_sample`
    (§11.10). Until now one whose T# names several mip levels stopped each
    lane that reached it, and so did one through an S# that allows anisotropy,
    as the title's known one does, where the footprint was not square.

    - **The level** (`anaconda_wave::image::Reads::chosen`). Direct3D's
      reference rule for an anisotropic filter, which with a ratio of 1x is
      its rule for the others: the base-2 logarithm of the footprint's minor
      side in texels of the base level, or of the major side over the S#'s
      ratio where that is larger. The ratio is of the anisotropic filters
      alone; the plain ones take 1x. The S#'s bias is added, then its most and
      its least level hold it. The mip filter takes the base level alone, the
      nearest, or the two nearest and their blend, weighted in 256ths.
    - **The taps.** As many as the ratio of the two sides rounded up, at most
      the S#'s, and at most the major side in texels where the minor one is
      under a texel; a ratio up to a 1024th part over a whole number is taken
      for it, as the coordinates' own rounding gives that. They lie along the
      major side at the places Khronos' extension for anisotropic filtering
      gives (CREDITS.md), and each is blended into the mean of those before
      it, so an image of one colour gives that colour.
    - **The same bits everywhere.** Direct3D lets a host's division and root
      be a last bit off and its logarithm more, so none is used: sides are
      compared squared, the ratio by multiplying, and the logarithm is taken
      from the float's exponent and by squaring its fraction. The interpreter
      and the lowered text are compared bit for bit.
    - **The levels** (`gpu::resolve`, `gpu::loaded`). A program's view of an
      image is of all the levels its T# names. Those of a streamed texture
      are loaded together, in one texture, one piece of the staging ring and
      one copy list, and one of them that is not readable refuses them all.
      Only the first must be of whole blocks.

    Assumed, and counted for each made draw given an image an `image_sample`
    reads (`Hatch::SampleFootprintAssumed`): that the console's level, taps
    and their places are these. No source read here gives its own. It also
    counts what is known to be left out: the S#'s `PERF_MIP`, which snaps a
    level near a whole one to it, and a round before the S#'s limits rather
    than after them (`MIP_POINT_PRECLAMP`), which moves a level only for the
    nearest-level filter and limits that are not whole. An anisotropy ratio
    past the guide's table is taken for its last, 16x. No switch: each form
    was refused before.

    **Left out:** coordinates computed from interpolated ones, interpolated as
    half floats (step 85), or read past a branch, which stopped where a
    footprint is needed until step 91, as they need the quad's other lanes; an
    `image_sample` in a program that is no pixel program, which has no quads; a
    magnification filter of another kind than the minification one, or only one
    of them anisotropic with a ratio above 1x; an S# with a second bias, or a
    mip filter of the value no name has, for several levels; and
    `image_sample_d`, `_l` and `_b` (the last two until step 98). An image
    read only by accesses of the base level is still loaded with every level
    its T# names. The cost of the text is the filter's: a sampling pixel of one image grows by about a thirtieth,
    and DXC took twice as long on one of 41 (2.4 to 4.8 seconds on the cloud
    container); the frame's cost is not measured.

    **Proof:** unit tests without the game, on Linux: the logarithm, the
    levels and the taps against values worked by hand from Direct3D's text,
    for square, stretched, skewed and magnified footprints, each S# field
    that moves them, and an image of one value; what stops, and that one
    level at 1x looks at no footprint. On a software adapter, and in CI on
    WARP: a draw of 20 footprints through 14 S#s, of an image of one level
    and of seven, gives the interpreter's bits in every pixel, or stops where
    it stops (since the join with step 88 in waves of 32 lanes too); the whole
    chain of a streamed texture loaded with each level's own texels; a view of
    several levels, by its size and count as a shader reads them; and a draw
    that samples a streamed BC5 texture in the console's order at the level a
    pixel of it covers, and at the one a bias leads to. Each rule was taken out
    in turn and its test seen to fail, but for the flushes of denormals in the
    level and the ratio, which follow Direct3D's order and change no result.
    Not run in the game or on a real card, and no one has looked at a picture
    of it.

    **To read from the next run:** `Hatch::SampleFootprintAssumed`, the
    stops' `LOD_FROM_QUAD` count (since step 91 only of footprints that are
    not finite, mixed filters, programs too large for the quad form and
    samples in programs that are no pixel program), the `textures loaded so
    far` line for whole chains, the frame time, and a picture: wrong levels
    show as shimmer or blur, wrong taps as blur on slanted ground.
91. Built, the quad launch (§11.7): a pixel program that needs its
    neighbours' values runs as a wave of its whole 2x2 block. Until now one
    stopped each pixel that reached a `ds_swizzle_b32` or a DPP move (a
    derivative the program takes itself), an `image_sample` whose coordinates
    were computed or read past a branch (`launch::LOD_FROM_QUAD`), or a
    compare under `s_wqm` (`launch::HELPER_MASK`). Of the 370
    pipeline descriptions refused in the scene of a long run, 39 stopped at a
    `ds_swizzle_b32`, 26 of them with no other stop seen.

    - **The interpreter** (`Wave64::quad`, `launch::stays_in_quad`) runs a
      quad of a wave alone, and the packing check compares its lanes with the
      whole wave's, as it does for one lane.
    - **The lowering** (`lower_quad`) is the one emitter's with four lanes
      held, and the program's text is else the same.
    - **The pixel entry** gets its neighbours' I, J and coverage through
      `ddx_fine` and `ddy_fine` of 16-bit halves, and checks by a mark that
      they came whole.
    - **The pipelines** (`container::pixel_entry`) take the quad form only
      where the one-lane form can stop for want of a neighbour (`quad.rs`).

    What is assumed is in §11.7 and counted by `Hatch::InterpolationAssumed`,
    now also for a pixel that runs its whole quad and interpolates nothing.
    No switch: each of these programs was stopped before.

    **Left out:** DPP on a float opcode (`v_sub_f32_dpp`, by which one
    compiler takes a derivative in one instruction), which every wave still
    refuses; a move out of the quad; a mask read as a number; a rectangle
    list's exact EXEC on its diagonal; and a cheaper form for a program that
    needs only a derivative.

    **Proof:** unit tests without the game, on Linux: the interpreter's quad
    against the whole wave's lanes, each rule of `stays_in_quad`, and 24
    programs, all the corpus's moves inside a quad and helper programs among
    them, lowered for a quad. Which programs need their quad: each rule of
    the masks followed, on straight code, branches and a loop. On a software
    adapter: the same programs and every sample of computed coordinates give
    the interpreter's bits, and a draw of a pixel program that uses each way
    to read a neighbour, on two triangles that cover quads whole and in
    part, exports the interpreter's bits at each pixel; with one derivative
    of the exchange spoilt nothing is drawn and the only stop is
    `QUAD_NOT_READ`. Each rule was taken out in turn and its test seen to
    fail. The cloud container's software adapter gives a helper pixel a
    coverage that is not 0, against Direct3D's text, so there the draw
    passes only with the coverage worked out from I and J; WARP in CI runs
    it as it is. Not run in the game or on a real card.

    Proof of the join with steps 85 and 88, in waves of 32 lanes as in waves
    of 64: which programs need their quad, where a mask is one SGPR, `s_wqm`
    and the operations on masks are the 32-bit ones, and a half-float
    coordinate has no footprint; the quad of a wave against the whole wave's
    lanes; and the programs, lowered for a quad. A pixel whose record marks it
    so is lowered so in the quad form too. Seen failing: a mask of one SGPR
    lost to a write of the next; an operation on a mask of the other size
    followed; a quad lowered as one of waves of 64; a quad, or a wave of 32
    lanes, not counted as assumed; and a quad cut from its wave without the
    wave's size or its rounding of half floats. On the cloud container's
    software adapter, in both sizes: the programs, every sample of computed
    coordinates, a draw of step 85's half-float program as its quad (seen
    failing with the right word taken in lane 0 alone), and, with the
    coverage worked out from I and J, the draw above. The same tests pass on
    WARP in Windows CI.

    **To read from the next run:** the stops' counts of `ds_swizzle_b32`,
    `HELPER_MASK`, `LOD_FROM_QUAD` and `(quad-not-read)`, which should stay
    0; which pixel programs take the quad form; and the frame time, as each
    of their pixels costs four lanes.

92. Built, `v_sin_f32` and `v_cos_f32`. Of the 370 pipeline descriptions
    refused in the scene of a long run, 145 held one of the two, more than
    any other opcode, always beside another stop.

    Both count turns: the sine is that of the value times two pi. The RDNA 2
    guide gives five results of each and does not say how near the
    console's others are to the true value, so they run as the power and the
    logarithm do (step 14): a stand-in in integers alone, the same in the
    interpreter (`float::turn`) and in the lowered text, until a capture of
    the console gives the real ones.

    - The nearest quarter turn is taken off, which drops no bit, so a large
      value or one beside a half turn is as near as any other.
    - A series of six terms, for the sine or the cosine by the quarter, and
      one rounding to nearest even. Over every rest of a quarter turn the
      result is within 0.508 units in the last place of the true one.
    - The guide's results hold: an infinity gives a NaN, which is refused as
      everywhere; a zero's sine keeps its sign; a quarter turn gives 1 and
      0; the lowest finite float, a whole number of turns, gives +0 and 1.
      From the last it is taken that every whole number of turns does, and
      that a half turn's sine and three quarters' cosine are +0. A denormal
      read is refused, as by every float opcode, though the guide says these
      two take one: the float mode is not known yet.

    Counted by `Hatch::ShaderApproximate`, as every shader with a stand-in.
    No switch: both were refused before. Left out: the two of half floats.

    **Proof:** unit tests without the game: the guide's results, others
    worked out to 80 digits, and a sweep of every exponent against the
    host's double-precision functions. On a software adapter, and in CI on
    WARP: over two thousand values of every exponent, both signs, and those
    beside each eighth of a turn, give the interpreter's bits. The lowered
    text, built as C++, gives them for every one of the 2^32 inputs. Ten rules
    of the interpreter and ten of the lowered text were taken out in turn and
    a test seen to fail. Not run in the game or on a real card.

    **To read from the next run:** the `survey:` lines, in which neither
    opcode may be left (but with SDWA or DPP, which stay refused; an output
    modifier runs since step 97), and the next stop of the programs that held
    them. The `stops
    at:` lines still name both, for a NaN or a denormal read, as they name
    every float opcode.

93. Built, a vertex or pixel entry whose stage names the table of a root
    parameter other than 0 is given a region for each table it names and for
    the buffers those tables name, as a compute dispatch (step 80) and a mesh
    draw's waves (step 86) are. Two kinds of entry still had the root view's
    commit and the first table's alone: the pixel entry of every mesh
    pipeline, and the vertex and pixel entries of plain draws. Run 334 made
    22,374 descriptions of a mesh pipeline with a pixel entry. The launch rows
    of 22,352 were read from its log: every pixel stage names table 1, and
    20,375 of them table 2. It made 54,913 plain descriptions with a pixel
    entry. Of the 54,901 whose rows were read, 2,642 name such a table, a
    later one in what follows. They are few but the scene's: of the 365
    descriptions the scene's draws asked for and were refused, 224 are of mesh
    pipelines with a pixel and 59 of these plain ones. Such an entry stops at
    its first load through the later table.

    **The rule**, for each stage alone and from its container: an entry reads
    eight regions when its own launch rows name the descriptor table of a
    root parameter other than 0 or, since step 104, the view heap
    (`Evidence::lane_launch`), and two when they
    do not. A mesh stage reads eight always, as since step 86, and so does a
    vertex entry that stores, since step 130, a pixel entry that stores,
    since step 138, and a vertex entry that fetches from several buffers,
    since step 141. So whoever
    keeps an entry by its container and targets needs no more to tell the two
    forms apart: a fetch is planned once a container (§4). An entry of eight regions has step 86's read-only form
    (`regions_read.hlsl`, `regions.hlsl` since step 137; t0, t3 and t71 to
    t76); nothing in the HLSL files changed.

    A pixel that needs its neighbours runs as its quad (step 91) all the
    same. Its rows say how many regions it reads and its program how many
    lanes it holds, neither asking the other. So the quad's four lanes, in
    waves of 64 or of 32, read the eight regions a lane would, by the same
    launch block and root signature, and a program too large for its quad
    keeps one lane and its eight regions.

    **One list a draw.** A draw with such an entry gets one list of regions,
    in its one launch block, which both stages read (`given_regions`): the
    root view's or the fetched vertex buffer's, the first table's, then each
    further table's either stage names, then the buffers of the named slots.
    The slots of the vertex or mesh stage come first and then those the pixel
    stage alone names, as the list ends at eight: a pixel that misses a buffer
    loses itself, or its quad's four where it runs as one (step 91), and a
    wave that misses one its whole group. In run 334, 1,685 mesh descriptions
    have a slot of table 1 that only the pixel names. In 1,052 of them the
    mesh stage names table 2, before whose slots it would come in one sorted
    list. A stage of two regions beside one of eight reads the first two of
    the list. So that these are the ones it had, the second region is now that
    of the bound table of the least root parameter and not of the first SGPR;
    the two are the same in every row of run 334. A table both stages name in
    an SGPR each is given, read and counted once.

    **A second root signature** (`root_signature`): the old parameters and
    six more root views, 28 of 64 dwords (33 since step 134), for a pipeline
    with an entry of eight regions. Every other pipeline keeps the old signature, and its
    draws the old launch block, text and path through the resolver but for
    one test.

    **The slots are read in runs.** A mesh draw of run 334 names 207 slots at
    the middle, and each took a lookup of its page. Adjacent named slots are
    now one read, about three a draw. No byte between two runs is read, as
    before, and a run that no one commit holds, as where a table runs on into
    the next, is read slot by slot. This is for mesh draws too.

    **Shared functions, against a written rule.** Steps 31 and 73 keep a draw
    entry's functions unshared below 1 MiB of case text (256 KiB since step
    137), as its registers are
    an array and not a buffer: an index read from a table makes indexed
    temporaries, slower on the GPU, and FXC once failed on such a pixel
    entry. Steps 77 and 86 could share since a wave's registers are in a
    buffer. That does not hold here. These entries share all the same, while
    their constant arrays fit the 62 KiB of step 77, as eight tests at each
    load would cost more. DXC (`-O0`) under Wine in a container, over made-up
    programs, DXIL and time:

    | entry | two regions | eight, written out | eight, shared: built |
    |---|---|---|---|
    | pixel, 112 dwords, 4 images | 196 KB, 1.4 s | 318 KB, 2.9 s | 88 KB, 0.6 s |
    | pixel, 400 dwords, 12 images | 692 KB, 9.4 s | 1,201 KB, 17.2 s | 177 KB, 1.4 s |
    | pixel, 768 dwords, 20 images | 1,340 KB, 33.3 s | 2,370 KB, 55.6 s | 270 KB, 1.9 s |
    | vertex, 324 dwords | 481 KB, 5.6 s | 908 KB, 13.3 s | 35 KB, 0.2 s |

    The title's are larger: those the scene asked for have 1,306 dwords at
    the middle for mesh draws and 6,378 for plain ones. A program of over
    about 2,000 passes 1 MiB, as over half of the plain ones and a quarter of
    the others do, and was shared already; there the step adds about 4 % of
    code (5,728 dwords: 362 KB before, 375 KB now). A quad gains as much: one
    of 481 dwords and 12 images took 751 KB and 11.9 s with two regions, and
    takes 227 KB and 2.1 s with eight, shared. What a shared case costs the
    GPU in a pixel, or in its quad, is not measured.

    These entries need DXC once they are long. FXC takes constant arrays of at
    most 4,096 values. A shared entry's are soon past that, where the same
    entry of two regions had few below 1 MiB of case text. A pixel of 900
    `v_add_f32` had 904 values and has 6,304, and FXC under Wine refuses it;
    those of 300 and 400 compile. Such an entry already goes to DXC
    (`FXC_SHAPE_ENTRIES`). Without DXC, or with `ANACONDA_DXC_LEAST_BYTES=0`,
    it does not compile and its draws are refused as `PipelineNotMade`. By
    that rate the title's entries at the middle are past the limit too, which
    was not tried with them.

    **What is refused and was drawn before.** Each case of step 86's list, as
    `Memory`, now for plain draws with such an entry and for slots only a
    pixel names; and a vertex or pixel stage that names a later table and a
    slot past 64 Ki, as `LaunchSgprs`. A stage of table 0 alone with such a
    slot is made as before. The rows do not say which slots an entry reads,
    so a draw that was right can be refused over leftover bytes in a slot it
    never reads. A named buffer not given to its end is not refused, and
    counts `Hatch::SlotInNoCommitPassedOver`, as in step 86; a pixel that
    reads the missing part stops, counted. No switch and no new hatch.

    **Limits.**

    - 217 of the 224 mesh pixels and 43 of the 59 plain ones the scene asked
      for launch with a row of kind 5, left 0 in a graphics stage until step
      104. Their stop
      moves from the first later table to the load through that register, so
      this step alone will not give most of the scene its colour.
    - **Wrong bytes with no stop.** A load through an SGPR left 0 has an
      address near 0, which any region that answers a 32-bit address and
      covers that low half serves, and the title's main commit covers it in
      run 334. That holds for a first region of every draw today; what is new
      is that these draws get that far, and that a later table's commit may
      answer. Of the 2,671 plain descriptions with such an entry (the 2,642
      and 29 with no pixel shader) 220 fetch their vertices, have no root view
      and have a row of kind 5; none of them is one the scene asked for. No
      hatch names it for a plain draw. Since step 104 only a row of kind 6 is
      left 0.
    - Constant arrays over 64 KiB. A driver refused compute pipelines of more
      (step 36), and draw entries have no table buffers. A pixel of about
      2,600 dwords or more has more, before this step as after it. No run has
      made such a graphics pipeline, so whether the driver takes it is open.
    - The driver's time. The times of 0 to 2 ms a graphics pipeline seen so
      far are its cache. Each of these texts is new to it, and about 220
      pixel texts at step 73's rate come to minutes in the first run. The old
      texts would have cost about as much. With this step they were made on
      the replay thread, where the title's own watchdog may end such a run;
      step 105 makes them on the compile workers.
    - The T#s of a pixel entry of eight regions are looked for in all of
      them, so the streamed textures it names through a later table are found
      for the first time. Each is loaded on the replay thread (step 89), read
      and put in rows by the CPU, with a wait for the GPU when the staging
      ring is full. That falls in the same first run as the new pipelines, so
      its slow frames are not the pipelines' alone.
    - A region is a whole commit, and more of them are noted as read, so more
      lists are split before a dispatch that writes one.
    - **No bound on a list's pixels.** Pixels that stopped at their first load
      now run whole programs, as mesh waves did from step 86 on, and four
      lanes of them where they need their quad. A list the
      GPU works on for too long can lose the device, which ends the replay
      for the run. Step 86 counts a mesh draw's compute passes towards the
      1,024 a list holds; nothing counts the pixels of a mesh draw or of a
      plain one. How many a draw covers is not known before it runs, so no
      count is made up here. Since step 111 a list holds at most 16 draws,
      which bounds how many it has to finish, not their pixels. The stops at a
      row of kind 5, above, may hide this until they are gone.

    The time it takes to give a draw its list, or refuse it there, is counted
    in the `[measure] replay:` line: `draw regions N totalling T ms, longest
    L ms` (`draw regions busy` while the resolver is at work). The time to
    load textures is not in it.

    Proof: unit tested, and each seen failing with its rule out: the form of a
    vertex entry, fetching or not, and of a pixel entry by its rows, for a
    later table beside table 0 and alone, and the old text byte for byte with
    table 0 only; a slot past 64 Ki in either kind of stage; functions shared
    in the small; the block with its vertex buffer, every header and then the
    count; the slots from the container to the resolver, each stage's once,
    the first stage's before the pixel's, and none for a draw of two regions;
    the second region by the least parameter; a table named twice taken once;
    the last free region given to the first stage's buffer and not the
    pixel's; a run of slots read at once, nothing between two runs, a run
    ended with its table though the next table's first named slot has the next
    number, and a run through two commits slot by slot. Besides the pinned
    digests, 7,960 texts of the forms that should not change, of 886 test
    programs as lanes, vertices, pixels, compute programs, mesh waves and
    their assembly, were made by this tree and by the one before it, and are
    the same.

    The tests written for WARP were run under Wine, over vkd3d-proton on a
    software Vulkan adapter with the entries compiled by FXC, and pass on WARP
    in Windows CI; not on a graphics card. Passed under Wine: points, a
    triangle and the sampling pixel in waves of 64 and 32 lanes, with their
    memory cut into eight regions, the first dwords in the last, as the
    interpreter's (seen failing with the last region not bound); a pixel's
    load by a low half only the sixth region holds, drawn when six answer and
    not when five do, beside a vertex entry of two regions (seen failing with
    the count in another place). Through the resolver: the pixel of a mesh
    draw coloured through a table it alone names, table and buffer in commits
    of their own; a plain draw with a fetched vertex buffer, a position
    through one table and a colour through another; a pixel whose T#s lie in
    its third region; a draw of each form in turn in one list; a named slot in
    no held commit passed over, counted; the later table in none refused; and
    a dispatch that writes the later commit starting a new list. Seen failing:
    the later regions not bound, the pixel's slots or its table left out, the
    T#s looked for in the first two regions, the old block, one root signature
    for both, the slot not counted, and two regions noted as read. Not run in
    the game, and no title entry was compiled.

    Proof of the join with steps 91, 92 and 94 to 97. Unit tested, and each
    seen failing with its rule out: a pixel entry's regions by its rows with
    each form its program asks for, which are one lane, its quad, and one
    lane where the quad's state is too large, in waves of 64 lanes and the
    first two also in waves of 32; a fetching vertex entry of eight regions
    reading half floats as one of two does; and every later function of the
    shared text in the read-only form too. 15,284 texts of the forms that
    should not change, of 1,177 test programs, were made by this tree and by
    the one it was joined to, and are the same. On a software adapter in a
    container, compiled by glslang, with the memory cut into eight regions:
    every program of the corpus alone in its lane, the quads, the helper
    lanes and the fetches leave the interpreter's bits, in waves of both
    sizes; but those quads read no memory. Under Wine one that samples by its
    memory does: a pixel that needs its quad, with its memory cut the same,
    draws what the interpreter's quad hands on, in waves of both sizes
    (seen failing with the quad given two regions and with the last region
    read in the one before); as step 91 says of its own, there with the
    coverage worked out from I and J, and WARP in CI runs it as it is.

    To read from the next run: the names of the pixel stops, and whether a
    load from memory not given is among them; the `waves given` lines of plain
    descriptions; the `draw regions` times; the `SlotInNoCommitPassedOver` and
    `list splits` counts and the GPU waits; the `memory:` lines that start
    with a description; the `ps_6_0` compile lines; `made in N ms` on the
    `host pipeline` lines and the calling-thread creates, the times from the
    second run on; the `textures loaded so far` line, its time and its waits,
    and the images `not given`; a lost device, and the draws named by the
    lines that start `replay: the list that failed`; and any refused pipeline
    whose pixel has over 64 KiB of constant arrays.

94. Built, what a program stops at is named whole. Of run 334's scene, the
    word that does not decode is what is left most often: 31 of the 370
    descriptions refused there have one, 23 of them with no other stop seen,
    and so have 128 of the 1,094 pipelines not linked, 118 of them alone.
    An output modifier is the only stop of 47 more. The log could name
    neither: its `stops at:` lines said `(undecoded word)` and `v_fma_f32`,
    and only a survey run (`ANACONDA_SHADER_SURVEY`), which lowers each
    shader twice, says more.

    The name now holds what of the word does not decode, as the decoder says
    it (the encoding and the opcode, the field and its code, the modifier),
    or its six high bits where no encoding has them; and the modifier or the
    operand where that is what is refused of an instruction. A stop that
    hangs on a wave's values keeps the bare mnemonic. Nothing else changes:
    what is lowered and what stops is as before, and no switch or hatch is
    needed.

    **Proof:** unit tests without the game: an opcode and high bits no
    encoding has, an output modifier, an aperture as a source, and the
    survey's forms; each name seen missing with its rule taken out. Not run
    in the game.

    **To read from the next run:** the words after `(undecoded word:` and
    after `(modifier not applied:` on the draw, mesh and compute entry lines,
    with their counts. They decide which opcode or form is built next.

95. Built, 21 small opcodes that stop run 334's scene, each refused by name
    before. Of the 370 descriptions refused there `v_fma_mixlo_f16` stops 23,
    alone in each, `v_fma_legacy_f32` 6, `v_pack_b32_f16` 5, `v_fmaak_f32`
    2, and `v_bfi_b32` and `v_med3_u32` one each. Of the 1,094 pipelines not
    linked, `s_cmpk_gt_u32` stops 43, `v_fma_mixlo_f16` 12,
    `v_fma_legacy_f32` 10, `v_bfi_b32` 6, `s_cmpk_lg_i32` 4 and `v_fmaak_f32`
    2. Run since: the twelve `s_cmpk_*`, `v_bfi_b32`, `v_med3_u32`,
    `v_med3_i32`, `v_pack_b32_f16`, `v_fmaak_f32`, `v_fmamk_f32`,
    `v_fma_legacy_f32`, `v_fma_mixlo_f16` and `v_fma_mixhi_f16`.

    What each gives is the vendor's guides' (CREDITS.md). An `s_cmpk_*` reads
    its destination field's register, sign-extends its constant for the
    signed relations and zero-extends it for the others, and writes SCC
    alone. In the legacy fused multiply-add a zero times anything is +0
    before the sum, so with a third source of -0 it gives +0; the next
    generation's guide gives -0 there. `v_pack_b32_f16` takes either word of each source by
    op_sel. A mixed half result is the sum rounded twice, to a single float
    and then to a half one by the mode's half-float rounding, into the word
    its name says; the other word is kept.

    A mixed source now takes a constant too: a single float's whole, a
    literal's low or high word, an inline constant's as a half float in the
    low word. Its high word is refused by name: this generation's guide does
    not say what it holds (the next one's says zeros). A half
    denormal in a mixed source is read as the value it is and no longer
    stops, which is the assumption `v_cvt_f32_f16` already makes (§5), so
    one function widens every half float. Those that round or rest on half
    denormals count `Hatch::ShaderApproximate`, as their kinds did; the
    others are exact. No switch and no new hatch.

    Left out, and refused by name as before: the output modifier (step 97),
    abs and neg on `v_pack_b32_f16`, its clamp, `v_fmac_legacy_f32`, and every other
    opcode of packed halves.

    **Proof:** unit tests without the game of each opcode, its edges and its
    refusals, in the interpreter. Seen failing, one rule at a time: 34 of the
    interpreter and of the survey's pass, 11 of the shader text. On a software
    adapter in a container every program of the corpus, with these in it,
    leaves the interpreter's bits in waves of 64 and of 32 lanes, and the
    same on WARP in Windows CI. Not run in the game or on a real card.

    **To read from the next run:** none of the 21 may be left in the
    `survey:` lines but with a modifier above or, by its bare name, for the
    high word of an inline constant, and the next stop of the programs that
    held them.

96. Built, three more formats of a vertex input. A vertex program's fetch is
    written by the host (§4) and read four formats; another one refused the
    whole fetch, and the program stopped at its first dword. In run 334 that
    is 48 draw entry lines, of four input layouts: one or two inputs of four
    half floats (DXGI format 10), of four floats (format 2), and one of these
    with an input of one float (format 41). In 19 of them the
    pipeline was made with no entry that runs: 11 with colour targets, 8 of
    depth alone.

    Four floats and one are fetched as two and three are, bit by bit. Four
    half floats are two dwords, x in the low word of the first. Each word is
    widened by the function of `v_cvt_f32_f16` (step 85), in the interpreter
    and in the lowered text. That is exact, but for a NaN, which that opcode
    is taken to make quiet: `Hatch::VertexFetchAssumed`, which every made
    fetching draw counts, names it now. The log's line of vertex 0 says half
    floats as numbers. The text of a program without such an input is as it
    was, byte for byte. No switch and no new hatch.

    Left out, and refused by name as before: every other format, an input on
    a second vertex buffer (`Slots`, four lines of run 334; taken since step
    141), and an offset that is not a multiple of 4.

    **Proof:** unit tests without the game: each word of the two dwords, a
    denormal and a NaN among them, used and unused; the components and bytes
    of each format; the lowered text with each mix of kinds; and the line of
    vertex 0. Seen failing, one rule at a time, 11 in all. On a software
    adapter in a container: the lowered fetch of the corpus, whose second
    plan now ends in an input of half floats, leaves the interpreter's bits
    in whole waves and in lanes alone, compiled by glslang and by FXC. The
    same test runs on WARP in Windows CI, not yet with that plan. Not run in the game.

    **To read from the next run:** `fetch refused:`, in which `Format` may be
    left for no layout of run 334, and the vertex 0 lines of the new inputs,
    whose numbers should be those of a position.

97. Built, the output modifier: a float result times 2, times 4 or halved,
    before the clamp. By its counts of stops, run 334 has 44 of the 1,094
    pipelines not linked that stop at nothing else, and 3 of the 370
    descriptions refused. That it is this modifier those stop at is worked
    out from the counts: the log did not name it before step 94.

    The vendor's guide applies it only where the float mode flushes
    single-float denormals in results and the IEEE bit is clear, and then a
    result of -0 is +0. That the clamp comes after it is from a public
    compiler's tests (CREDITS.md). The mode a launch gives is not read, so this is an
    assumption: every stage record studied holds 0xc0 at +0x44, which, read
    as the mode, flushes them (question 11 of §11.9), and nothing seen says
    what the IEEE bit is. A program with an output modifier counts
    `Hatch::ShaderApproximate`, those of an otherwise exact opcode (a
    maximum, a rounding to a whole number) too. A write of the mode that keeps
    these denormals is refused by name; no program surveyed has one (run 82).

    Doubling or halving drops no bit of a result between the smallest normal
    and the largest float, so it does not matter that the result is rounded
    first. Outside, a doubled result past the largest float is an infinity; a
    halved one at or below the smallest normal stops, as every such result
    does; and a halved infinity stops, as it may have been a value too large
    only before the halving.

    Left out, and refused by name as before: the modifier of an integer or
    half-float result, of a half float (`v_cvt_f32_f16`) or a byte made a
    single one, of an interpolation and of an SDWA form. No switch and no new
    hatch.

    **Proof:** unit tests without the game: each factor over each exponent,
    of both signs, against the exponent moved by hand, and the clamp after it;
    each opcode's stops against what a grid of results gives; ten rows of
    eight opcodes; the mode writes. Seen failing, one rule at a time: 14 in
    the interpreter and the lowering, 9 of the shader text. On a software
    adapter in a container every program of the corpus, with these in it,
    leaves the interpreter's bits in waves of 64 and of 32 lanes. The same
    tests pass on WARP in Windows CI, with these programs. Not run in the game
    or on a real card.

    **To read from the next run:** `(modifier not applied: omod)` may be left
    only for the forms above. If the dword at +0x44 of any stage record is
    not 0xc0, this step's assumption is wrong for that shader.

98. Built, `image_sample_l` and `image_sample_b` of a 2D image (§11.10). By
    the counts of run 334, a given level is all that stops 2 of the 370
    descriptions refused in the scene, and a bias all that stops 5. Two of
    the 1,094 pipelines not linked stop at a given level beside something
    else.

    The vendor's guide places the two numbers: a bias comes before the
    coordinates, a level after them, whether the addresses are a run of VGPRs
    or each named. What they do is Direct3D's reference rule, as step 90's:
    the bias is added to the footprint's level before the S#'s limits, and a
    given level is biased and limited by the S# like a worked out one, with no
    anisotropy. The guide says no more of either: it gives no step they are
    rounded to, and no largest bias, where Direct3D's 16 is taken. So both
    count as an `image_sample` does.

    `Hatch::SampleFootprintAssumed` was counted for draws alone, for their
    pixel programs. A given level needs no footprint, so these samples run
    in vertex, mesh and compute programs too. It now counts every made draw or
    dispatch that is given an image one of the three reads. No switch and no
    new hatch.

    Left out, and refused by name as before: `image_sample_d`, the forms with
    an offset, a clamp or a depth compare, a 1D, 3D or array image (but see
    step 102 for a given level), an S# with a second bias, or a mip filter of
    the value no name has, for several levels, and a magnification filter that
    is not the minification one: which of them a given level takes is not
    established.

    **Proof:** unit tests without the game: where each opcode takes its level
    or bias from, the addresses in a run and each named; both held to their
    limits, at a tie, and a NaN refused only where it is looked at; the S#'s
    own bias and limits after them; the level each lane gives itself; that a
    given level asks for no footprint; and the count for a dispatch and for
    each stage of a draw. Seen failing, one rule at a time: 25 of the
    interpreter, the lowering and the count, and, on a software adapter in a
    container, 12 of the shader text and the resolver. There both opcodes leave
    the interpreter's bits in waves of 64 and of 32 lanes and in the pixels of
    a draw. The same tests pass on WARP in Windows CI. Not run in the game or
    on a real card.

    **To read from the next run:** neither opcode may be left among the
    `first stops:` of the `survey:` lines (§10), but in the forms above; and
    `Hatch::SampleFootprintAssumed`, which may rise by more than these
    programs, as it counts dispatches and the other stages of a draw now.

99. Built, the values a pixel interpolates from packed by the dword (§11.5).
    Each parameter's P0, P10 and P20 took a register of its own between the
    setup geometry entry and the pixel, whichever of its channels the pixel
    reads, and a stage has 32. In run 334, 28 mesh pipelines were refused for
    that alone, at 33. The geometry entry now hands on just the dwords the
    pixel reads, four to a register. That is never more registers than before,
    and no value changes.

    Those 28 read 31 registers of values, 124 dwords if every channel is read,
    and 120 fit. So each of them fits if two channels of its interpolated
    parameters are not read. The log does not say which are. No switch and no
    new hatch.

    The line of a refused pipeline (step 53) no longer names what its geometry
    entry hands on: that and what the pixel takes are written by one function,
    and neither holds a `PARAMn` any more.

    **Proof:** unit tests without the game: the dwords handed on and their
    order, a half float's two words in one dword, the registers counted, and
    the most a stage has. Each of 12 rules was seen failing when taken out. On
    a software adapter in a container, a pixel that reads many parameters draws
    each from its place, and the other interpolating pixels draw what the
    interpreter gives. The same tests pass on WARP in Windows CI. Not run in
    the game or on a real card.

    **To read from the next run:** `pixel inputs, a stage has 32` may be left
    for none of those 28; its number counts packed registers now, so a
    pipeline still refused reads more than 120 dwords.

100. Built, the differences of a setup geometry entry made in one loop
     (§11.5), to compile it faster. The loop was unrolled, so FXC wrote out the
     software subtraction once for each difference, two for each channel the
     pixel interpolates. Timed with the real FXC in a container, before and
     now:

     | Parameters and channels of each | Differences | Triangle list | Rectangle list | Code bytes of the first |
     |---|---|---|---|---|
     | 5 of 2 | 20 | 1.4 s, 0.15 s | 2.0 s, 0.25 s | 68,244, 9,600 |
     | 10 of 2 | 40 | 6.7 s, 0.26 s | 8.8 s, 0.38 s | 134,608, 13,664 |
     | 10 of 3 | 60 | 12.2 s, 0.31 s | 19.0 s, 0.51 s | 196,864, 18,544 |
     | 10 of 4 | 80 | 24.3 s, 0.45 s | 35.4 s, 0.61 s | 258,408, 19,624 |

     A run compiles with DXC where it finds it. That took 3.8 s before and
     0.08 s now for a copy of the last row's triangle entry, of 193,764 and
     30,816 bytes.

     Every pipeline whose pixel interpolates has such an entry, compiled on the
     threads that compile the others. How many seconds of a run this saves is
     not measured.

     FXC follows a value copied from the entry's input back to the input, and
     an input takes literal indices only (X4576). With the three corners in an
     array of three arrays it refused the loop for an entry of many values.
     They lie one after another in one array now. The subtractions, their order
     and the reason a primitive is dropped for are the same. No switch and no
     new hatch.

     **Proof:** the draw tests on a software adapter in a container draw what
     the interpreter gives, as before. The loop kept, each corner's own place
     for its values, and the order of a subtraction were each seen failing when
     taken out. The same tests pass on WARP in Windows CI. Not run in the game
     or on a real card.

     **To read from the next run:** the lines `gs_6_0 compiled by DXC in N ms`
     (`gs_5_0 compiled in N ms` where DXC is not found): their sum and their
     largest, against run 334's.

101. Built, twenty instructions no scene step had named, and SDWA on an
     integer compare. Run 82's survey of 4,865 of the title's shaders gives
     how many hold each: `v_cmp_class_f32` 1,197, `v_alignbit_b32` 714, the
     cube map ones about 345 (`v_cubeid_f32`, `v_cubesc_f32`,
     `v_cubetc_f32`, `v_cubema_f32`), `v_lshrrev_b16` 195, a compare with
     SDWA about 300, `v_cvt_pk_u8_f32` 63, `v_lshlrev_b64` 54, and
     `v_mul_i32_i24`, `v_mul_hi_i32`, `v_bfm_b32`, `s_bfm_b32` and
     `s_abs_i32` 5 to 35 each. The rest complete a kind:
     `v_cmpx_class_f32`, `v_mul_hi_i32_i24`, `v_lshlrev_b16`,
     `v_ashrrev_i16`, `v_lshrrev_b64` and `v_ashrrev_i64`. How many stop at
     nothing else is not counted.

     What each gives is the vendor's guide's (CREDITS.md):

     - A float's class is one of ten, a bit of source 1 each. Whether the
       float mode makes a denormal a zero first is not said, so one whose two
       classes the bits do not treat alike stops the lane, by the stop the
       other opcodes give a denormal.
     - The cube map four pick the axis furthest from 0, z before y before x
       where two are equal, and give the face's number, its two coordinates
       not yet divided, and twice that axis. Only the last rounds, and only
       past the largest float, so it counts `Hatch::ShaderApproximate` as
       every result that rounds does. They stop at a NaN or a denormal.
     - `v_cvt_pk_u8_f32` writes a byte of source 2 over. The guide says
       neither how it rounds nor what a value outside 0 to 255 gives: toward
       zero, as by the other conversions to an integer, and the nearer end
       are taken, and it counts `Hatch::ShaderApproximate`.
     - A 16-bit shift reads and writes low words; its destination's high word
       is kept, as that of a half float's result is.
     - A 64-bit shift reads both dwords before it writes either, as they may
       be the same registers.
     - A compare with SDWA reads the fields its sources name and writes a
       whole lane mask. A source neg or abs bit on an opcode that takes
       neither is refused by name, where the decoder dropped it before.
     - EXEC or VCC shifted as a 64-bit number is refused in a wave not
       launched whole, as by every other opcode.

     The other eighteen are exact. No switch and no new hatch.

     Left out, and refused by name as before: `v_alignbyte_b32`, whose count
     the guide takes from five bits, for shifts past the 64 it shifts; the
     high words of a 16-bit shift (op_sel); SDWA on `v_cmp_class_f32`, on a
     float compare and on a conversion of a float to an integer; the other
     16-bit integer opcodes; and the arithmetic of half floats, packed or
     not.

     **Proof:** unit tests without the game: the values of each opcode at its
     edges, every stop by name, and the words against an assembler's. The
     corpus runs each row through the lowering as well, on a software adapter
     in a container, where every wave ends as the interpreter's. Each rule was
     seen failing when taken out, on both sides. The same tests pass on WARP in
     Windows CI. Not run in the game or on a real card.

     **To read from the next run:** none of the twenty may be left in the
     `survey:` lines but with a modifier named above, nor an integer
     compare's SDWA form, and the next stop of the programs that held them.

102. Built, 1D, 3D and 2D array images (§11.10), in the interpreter, the
     lowering and the host's views. Run 82's survey of 4,865 shaders has them
     in every access of step 84 and 98: a 3D image is loaded from in 799 and
     stored to in 265, an array sampled at level zero in 697 and loaded from
     in 505, a 1D image sampled at level zero in 798 and loaded from in 717,
     counting one form of each instruction alone. Each of them stopped there,
     or before it.

     The instruction names the shape. A T# is of one shape too, and one of
     another stops the lanes (`image::TEXTURE_FORM`). The coordinates, and
     the T#'s depth and first layer, are where the vendor's guide has them.
     That an array's layer is rounded to the nearest, a tie to the even one,
     is Direct3D's rule; the guide gives none, so the console's is not
     established. Nor is how the console blends two slices of a 3D image: an
     S# has a field that snaps a z close to a slice to it (`PERF_Z`), which is
     not looked at. Both count `Hatch::ShaderApproximate`, as every image
     access does.

     Device methods 18 and 19 write the T# of a view of each shape
     (`list::shader_view`), and the resolver gives a program a view of the
     shape it declares, a null one of that shape where the image cannot be
     given. A view of an array is of the slices the T# names. What was drawn
     or stored is kept by mip level and slice, so a read of one slice nothing
     wrote counts `Hatch::PlaceholderTexture` though its neighbour was drawn.
     No switch and no new hatch.

     The filter's text counts the coordinates it cannot run. Kept as a bool
     through its loops, which run once for these samples, FXC took the answer
     for true and dropped the stop at a NaN in a 1D image's coordinate.

     Left out, and refused by name as before: an `image_sample` or
     `image_sample_b` of a 1D image (21 shaders) or a 3D one (14; both built
     in step 110), a gather of an array (5, built in step 120), and a cube
     (step 131), a 1D array and a multisampled image. A texture the title
     streams (step 89) is loaded for a 2D image alone (since step 139 for an
     array's slices and for cubes too). A store to a 3D image
     must be to all the slices of its level, as Direct3D's views may name fewer
     and the T# cannot.

     **Proof:** unit tests without the game: each shape's coordinates in a run
     of VGPRs and each named, its edges, its levels and its filter; the layer
     at each tie and past both ends; each access of each shape run or refused
     by name; the title's view descriptions of each shape against the T# they
     give; and the host's views of them. On a software adapter in a container,
     waves of 64 and of 32 lanes and the pixels of a draw leave the
     interpreter's bits over each shape, access and filter. Each rule was seen
     failing when taken out, on both sides. The same tests pass on WARP in
     Windows CI, once the two that read what nothing stored to write a 0 there
     first (§11.10). Not run in the game or on a real card.

     **To read from the next run:** no access but those left out may be among
     the `first stops:` of the `survey:` lines (§10) with
     `dim:SQ_RSRC_IMG_1D`, `dim:SQ_RSRC_IMG_3D` or `dim:SQ_RSRC_IMG_2D_ARRAY`;
     the `not given` lines that name a shape, and those of memory the title
     views as another than a 2D image; `Hatch::PlaceholderTexture`, which may
     rise as draws that were refused are made; and the line of each view made,
     which names its shape.

103. Built, the LDS atomics, the 16-bit forms of the typed buffer loads and
     stores, and the global loads. The shaders surveyed (run 82) hold them in
     these numbers: `ds_add_u32` in 71 and with its return in 50, `ds_max_u32`
     40, `ds_min_u32` 36, `ds_wrxchg_rtn_b32` 27, `ds_cmpst_rtn_b32`,
     `ds_max_i32` and `ds_and_b32` 2 each; `buffer_store_format_d16_xyzw` 65,
     `buffer_load_format_d16_x` 38 and `_xyzw` 37; `global_load_dword` 55, `x2`
     45, `x3` 31 and `x4` 20. Each stopped its program at the first one met.

     The LDS atomics are the 32-bit integer operations of the buffer atomics
     (`store::Atomic`, one function for both), with and without a return. The
     compare value of `ds_cmpst*` is its first data register, the reverse of
     the buffer one. Lanes that meet at a dword take it in ascending order,
     which is this project's choice: the vendor's guides give no order, and
     the later ones say there is none to count on. So a program whose result
     hangs on it, by a return or a compare, counts `Hatch::ShaderApproximate`;
     a plain sum or maximum does not. In the lowered text each is plain code
     on the group's array, as one host thread runs the whole group. The
     result is always kept, even where no register takes it: FXC had not
     finished after six minutes on a program that called one such function
     both ways, and takes seconds once both keep it.

     A 16-bit typed load packs two results a register, the first low, and
     keeps the last high half of an odd number. Each result is the 32-bit
     form's made 16 bits: a 32-bit float rounded toward zero, a normalized
     value to the nearest, an integer clamped. The vendor's later guides say
     the first two of a buffer, and a public driver's authors say all three;
     this generation's guide says none, so a program that holds such a load
     counts `Hatch::ShaderApproximate`. A store widens each half, a NaN with
     its payload as step 85 takes the converts to, and then stores by the
     32-bit form's rules, so a value its format does not hold exactly is still
     refused (`STORE_VALUE`). A format of 16- or 32-bit integers or floats
     holds nearly all; a normalized one holds few halves, an 8-bit one 0, 1
     and -1 alone.

     A global load reads at a 64-bit address, an SGPR pair plus the lane's
     register zero-extended or the lane's own pair, plus a signed offset. An
     address in none of the regions the program is given, or not a multiple of
     4, stops by name (`NOT_GIVEN`) before anything is written. A high half of
     0 is read as every other load reads it, as the 32-bit form of an address
     in the region (`memory::widened`), so a null pointer can read a region's
     bytes where the console would fault. The load names no buffer, so the
     host opens nothing for it: a table slot whose pointer only such loads use
     counts as one that holds no buffer (`container::non_buffer_slots`).

     Left out, and refused by name as before: LDS accesses of 8, 16 and 64
     bits (`ds_read_u16` 14 shaders, `ds_write_b16` 9) and the other LDS
     atomics; global stores, atomics and loads of 8 or 16 bits
     (`global_load_ushort` 2, taken since step 142), every flat access, and `glc`, `slc` and `dlc`
     on a global load. No switch and no new hatch.

     **Proof:** unit tests without the game: each atomic with and without its
     return, over its own address register, where lanes meet and where the
     order shows; each 16-bit form, and each numeric kind, with every 8- and
     16-bit normalized value against the exact quotient; global addresses
     across a 4 GiB line both ways; and what each refuses, writing nothing.
     Seen failing with each of 34 rules broken, one at a time: 25 of the
     interpreter's and 9 of the shader text's. On a software adapter in a
     container every program of the corpus, with these in it, and a group of
     each atomic leave the interpreter's bits, compiled by FXC. That run found
     what reading had not: FXC takes a hexadecimal literal as unsigned, so a
     signed clamp between two of them gave its upper limit. The same tests
     pass on WARP in Windows CI with these programs, the group of atomics by
     FXC and by DXC. Not run in the game or on a real card.

     **To read from the next run:** no stop line should say `opcode not run by
     the reference interpreter` at one of these. `a load from memory the wave
     was not given, or not dword-aligned` at a `global_load_*` means its
     memory is in no region the host gives; a compute program of more than
     three regions also logs `a wave was not given 0x...`, which names the
     memory to add and adds it for later dispatches (step 56). `a typed store
     of a value its format does not hold exactly` at a `_d16_` store is to be
     expected where the format is normalized: how the console rounds it is the
     next thing to settle.
104. Built, a graphics stage's launch row of kind 5 is the bound view heap's
     base, and a draw that has one is given the heap's own commit as a region.
     Step 21 did this for compute programs; a graphics stage's SGPR was left 0.
     In run 334 the row is in 7,282 of 8,522 pixel, 6,545 of 6,685 mesh and 642
     of 1,163 vertex shaders. Of the 365 descriptions the scene's draws asked
     for and were refused, 271 mesh ones and 44 plain ones have it. A load
     through such an SGPR has an address near 0, so it stopped, or was served
     bytes of whatever region covers that low half.

     **That it is the heap's base** is inferred, not read from a source, and no
     log holds the text of a graphics load through the register. All 2,614
     programs of run 334 that load more descriptors of eight dwords than they
     declare textures have the row, and of the 2,934 programs without it none
     does. In every stage the row comes after those of the root arguments, as
     in a compute program, whose code shows it. Kind 6 comes right after it
     where a program has both, and by the programs that sample with no sampler
     declared it is the sampler heap's base. That SGPR is still 0: the title
     writes its samplers through calls not served here, so a right base would
     lead to no sampler.

     **The value.** A draw carries the heap bound by slot 32
     (`Bindings::view_heap`), and `launch_sgprs` gives the SGPR the low half of
     its start, as a dispatch's. With no heap bound the draw is refused as
     `ViewHeapUnbound`.

     **The region.** The list a wide draw is given (steps 86 and 93) holds the
     heap's commit after the root view's and the first table's and before the
     later tables' and every buffer's (`given_regions`). It must be among those
     that answer a 32-bit address, and before a large commit of buffers, which
     could serve the heap's low half. No region is opened when one of the first
     two holds the heap's start. `heap_region` now checks the heap against both
     of them and not against one, each for bytes it would serve in the heap's
     place, before it asks which holds the start: the root view's could
     misread a heap that the table's holds. `table_regions` calls it, for a
     draw and a dispatch alike, and then checks each later table's region
     against the same heap.

     **Entries.** A vertex or pixel stage reads eight regions when its rows
     name a later table, as before, or the view heap. That changes the text of
     4 vertex and 4 pixel programs of run 334, which name table 0 and the heap,
     in 306 of its 81,506 descriptions. Without it such an entry could be given
     no region for the heap, and its first region might serve the heap's low
     half with wrong bytes. Every other text is as it was, byte for byte.

     **What is refused and was drawn before**, as `Memory` and logged once a
     description: a heap in no held commit, or in one that cannot be opened;
     one whose low half crosses 4 GiB; and one that the root view's region, the
     first table's or a later table's would serve at another address. So too a
     later table, or a named buffer based below 4 GiB, that the heap's region
     would serve. A heap that a region would serve is said with the first such
     region only (`Said::HeapShadowed`): a title's root views lie in a great
     many. The rows say that a stage may use the heap and not that it
     does, so a draw that never reads it can be refused as well. A vertex or
     pixel stage that names the heap and no table slot is refused
     (`HeapWithoutTable`): an entry is known to be wide by its slots. No such
     stage is in run 334. Nothing is skipped or approximated that was not
     before: no switch and no new hatch.

     **Limits.**

     - A texture's descriptor loaded off the heap at a constant offset is found
       as one in a table is. At an offset in a register it stopped by name
       until step 108: the host must know the texture before the draw. Of the
       scene's 271 mesh descriptions with the row, between 35 and 143 have a
       stage that needs such a descriptor or a sampler off a heap; of the 44
       plain ones, two at most.
     - A buffer that a heap record names is read when a region given for
       something else holds it. No region is opened for it, and a wave that
       reads it elsewhere stops, counted, until step 134 at every draw.
       Step 52 opens one for a dispatch, by a walk too slow for each draw.
     - A heap record whose view was made by a call the host does not serve
       still holds a free-list link. Read as a buffer's descriptor it bounds no
       bytes, so each load through it gives 0, and the wave runs on with no
       stop. Only a dispatch has a count for that, of its scalar loads
       (`ScalarLoadPastBoundZero`, step 32); a draw has the blanket
       `ShaderApproximate` alone. Before, such a load stopped, or read near
       address 0. Item 50 tells what the same zeros did to a cull program:
       every lane exited and mesh draws stayed 0. So where a draw that names
       the heap has no stop and shows no triangles, look at the records on its
       `first made: view heap` line.
     - The heap's region is one of the eight, so the last buffer of a draw that
       filled them is now past the most: passed over, counted
       `SlotInNoCommitPassedOver`, and a wave that reads it stops.
     - A heap runs on past its own commit: in run 334 through table 0's and a
       ring's, which most of these draws have as tables. A byte of it in no
       region given stops, unless a buffer's region based below 4 GiB answers
       its low half, as for a dispatch (step 80).
     - Programs run further than before, so what step 93 says of long lists of
       pixels holds the more.

     **The line that shows it.** At a description's first made draw that names
     the heap, the heap records at its root constants are logged, as step 49
     does for a dumped compute program: `first made: view heap ... records by
     root constant: [...]`. It knows buffer records the host wrote: a
     texture's descriptor says `no tag` too, as a free-list link does (a null
     one `null view`, since step 122), so read the eight raw dwords. The
     `waves given` line names the heap's region when
     one was opened for it. When the root view's or the first table's commit
     holds the heap's start, it does not speak of the heap: compare the heap's
     span on the other line with regions 0 and 1.

     **Proof.** Unit tested, and each seen failing with its rule out: kind 5 is
     the heap and kind 6 is not; the SGPR holds the low half and not the high
     one; a draw, an indexed draw and a mesh draw each carry the heap bound
     before them, and none once it is unbound; a heap that is not named gives
     no region; each check of `heap_region`, that either region's alias is
     refused, that either may hold the start, and their order; the heap's
     region counted among those that answer a 32-bit address and among the
     eight; a later table it would serve, and one that would serve its bytes,
     refused; an image's descriptor found in it; the wide entry;
     `HeapWithoutTable`; and a heap that one region after another would serve
     said once a description. 21,152 texts of 1,177 test programs, made by this
     tree and by the one before it, are the same. So are 406 of 442 entries made
     from containers with 13 sets of rows; the other 36 are the vertex and
     pixel entries whose rows name table 0 and the heap.

     One test is written for WARP: a mesh stage, a vertex stage and the pixel
     of each load a buffer's descriptor off the heap at a root constant, with
     the heap's commit 4 GiB below the buffers', then are refused with no heap
     bound and with the heap in no held commit. It passes on WARP in Windows
     CI. Under Wine, over vkd3d-proton on a software Vulkan adapter with the
     entries compiled by FXC, it passes too, and was seen failing with the
     heap's region left out and with it given after the buffers'. The unit
     tests of a draw's regions go through `table_regions`, as the resolver
     does. Not run in the game, and no title entry was compiled.

     **To read from the next run:** the records on the `first made: view heap`
     lines: descriptors or free-list links at the indexes say the base is
     right, other bytes that it is wrong, and links alone that the index is no
     root constant; any draw refused as `ViewHeapUnbound`, and `memory:` lines
     that name the view heap; the `waves given` lines with the heap's region,
     and how many buffers are past the eight; the names the draws stop at now;
     the `draw regions` times; and the `list splits`, as the heap's commit is
     now read by draws and bound writable to compute programs.
105. Built, a graphics pipeline state that may take the driver long is made on
     a compile worker. Steps 30 and 55 moved the compute states there; the
     graphics state was still made by the draw that found its entries
     compiled, on the replay thread and under the draws lock. The runs so far
     do not show what that costs: run 334 made 13 states in 10 ms, the longest
     1 ms, as the driver had each in its cache. New code costs the driver
     seconds. The compute states of runs 330 and 334 that took over 20 ms took
     7 to 13 ms a KiB below 200 KiB of code and 16 to 17 above 300, the
     longest 6.7 s; what a graphics state costs is not measured. Of the 365
     descriptions whose draws run 334's scene asked for and was refused, 283
     have a pixel entry and draw over step 93's list of eight regions, with
     about 220 different pixel texts. By the sizes of step 93's table they are
     some 60 MB of code, and by those rates 9 to 17 minutes of the driver's
     time. They are not asked for one by one: 152 descriptions were first
     refused `PipelineCompiling` in the one frame 4224. The title's own
     watchdog ends a run after about 30 s with no frame.

     **The rule** (`compile_queue::state_at_once`). A state is made where it
     was, by the draw that finds the entries compiled, unless one of these
     holds; then a job of the compile workers makes it, and its draws are
     refused `PipelineCompiling` until it has, as they are while the entries
     compile.

     - It has a pixel entry and the root signature of eight regions: every
       mesh pipeline with a pixel entry, also one that only exports to `null`
       (step 106), and the plain ones steps 93 and 104 widened. Many of these
       may take under a second each, so the third test would never see them,
       and all of them take minutes.
     - Its entries' code is over 256 KiB, a third more than the largest made in
       run 334, 196,648 bytes. Of those, 64,560 were a setup geometry entry from
       before step 100 made such entries smaller. A state over the bound would
       take many seconds alone: at the rates above, 256 KiB is about 4.5 s.
     - A create on the calling thread was slow before in the run, over 1 s by
       step 53's counter. The driver's cache is then cold, and the next ones
       are due in the same few frames.

     So the loading screens' and menus' plain states, which are in the
     driver's cache, stay with the draw: of the 13 of run 334 one, a mesh
     pipeline's, would go to a worker. No draw of theirs is lost, and a menu
     description whose entries another one had compiled is still made by its
     first draw.

     **The job.** It is queued once the entries and the waves' state are done,
     and raised to `Tier::DrawRefused` (step 70) there and then, a mesh
     pipeline's too: a description is raised once, mostly before this job
     exists, and with no tier it would wait behind every compute entry. It is
     not before `Wide`: a refused draw costs that draw, a dispatch also what it
     would have written (step 56). States are kept by the pipeline's key
     (`DrawPipelines::states`), so the descriptions of one key wait on one job.
     Whichever asks first after it is over takes its answer, and the others
     then find the pipeline. The driver's refusal is kept too, so the others
     are refused by it with no second create. The step uses what waves and
     compute programs use (`Compile`, `queue_job`, `JobOver`): no new tier, no
     new thread. `finish_wanted` (step 59) needs two executes for such a
     pipeline, one that queues the state and one that takes it.

     With `wait` (pipelines made at creation, or without `compile_aside`)
     nothing changes. No switch: the old path is the fault. No hatch: a draw
     is refused by name and counted, nothing is approximated.

     **What is refused and was drawn before.** Draws of a pipeline whose state
     is on a worker, for at least one frame, also when the driver has it in its
     cache. After a slow create that is every new pipeline for the rest of the
     run.

     **Limits.**

     - No frame of a run with a cold cache is the scene's picture: its parts
       come over minutes, as their states finish. A create the run's end cuts
       off is begun again in the next run.
     - Until the first slow create the calling thread still makes the small
       states of two regions and those with no pixel entry when the cache is
       cold, each under 1 s. It also makes again a state let go past
       `ANACONDA_PIPELINES_KEPT` (step 67.13), whatever its size.
     - In its tier a state waits behind the plain draws' entries queued before
       it, and while states are queued no compute entry but the wide ones is
       taken, so what those programs write stays stale for longer. A run whose
       compiled code is kept and whose driver cache is cold queues hundreds of
       states together.
     - A queued job holds the code of its entries, also past the bound of step
       67.13 on compiled code, until it has run, and its description's texts
       are kept until the state is taken. A pipeline nothing asks for
       again keeps its texts, which can still be dropped for their own bound,
       and its made state for the run. That state is not counted in `host
       pipelines` or `draw driver`, and is not under the cap of step 67.13.
     - The workers make more large states, and step 73 saw the process hold
       0.66 MiB a KB of code while the driver works. Whether these fit under
       the memory cap was not seen.
     - Whether the driver holds a lock that the replay thread's submits wait
       on while a worker creates is not known.

     **Log lines.** `[graphics] description D: making its graphics state from B
     bytes, W ms after it was asked for`, on the thread that makes it, in place
     of `host pipeline N: making it from entries DXC compiled`; W is the time
     in the queue. `host pipeline N: ..., made in T ms on a compile worker, for
     description D`; without those words the draw made it. In the measure line
     `draw driver` is all graphics states, `calling-thread creates` those made
     there, `driver` the workers' of both kinds, and the queue's `draw` and
     `urgent` counts include the states queued.

     **Proof.** Unit tested headless: the largest state made so far and one at
     the bound are made at once, one byte more, a small one with a wide pixel
     and a small one after a slow create are not; seen failing with each of
     the three tests taken out, and with `<` for `<=`. Compiled for Linux and
     for a Windows target.

     The tests written for WARP were run under Wine, over vkd3d-proton on a
     software Vulkan adapter with the entries compiled by FXC, and pass on WARP
     in Windows CI; not on a graphics card. Passed under Wine, each with what
     was seen to fail it there:

     - A mesh description refused `PipelineCompiling` while its waves' job
       runs and then its state's, and made with neither create on the calling
       thread: no state made aside; the pixel's form not looked at.
     - Two mesh descriptions of one key given one state, made once; and the
       same pipeline without its pixel made by its first draw: the state asked
       for not looked up by its key, or the depth-only one taken for a wide
       one.
     - A mesh state of nine targets refused on the worker: the refusal
       dropped; and another description of its key refused by it at its first
       draw: the refusal not kept.
     - A plain pipeline, and another of the same entries made by its first
       draw: every state made aside; every pixel taken for a wide one.
     - In the D3D12 crate, a small plain state left to a worker after a slow
       create and raised to `Tier::DrawRefused`, one waited for made in line
       all the same, one over 256 KiB only by the sum of its three entries,
       and the driver's time of a create in line counted, without the time a
       refusal takes to read its texts: the slow create not passed on; the
       raise, or the look at `wait`, taken out; the code of any one entry left
       out of the sum; no time given to `calling-thread creates`, or to
       `draw driver`; the reading of the texts timed too.

     The other tests of the draws and the resolver pass there as well, but for
     the four of a pixel that needs its quad, which that adapter does not run
     as WARP does (step 91).

     Not tested: what a graphics state costs a real driver, and, here, any of
     this with entries DXC compiled. Not run in the game.

     To read from the next run: `calling-thread creates` with 0 or 1 slow, and
     no watchdog exception; `made in T ms on a compile worker` against the
     bytes of its `making its graphics state` line, the first times of a
     graphics state not from the cache; the longest W; the `draw driver`
     total; the `PipelineCompiling` refusals, and whether they stop growing;
     and the memory the process holds against its cap.

106. Built, an export to `null` (§3): 203 of the 1,669 pixel shaders in run
     82's survey end with `exp null off, off, off, off done vm`. It sends no
     data. Its EXEC says which pixels are valid, so a program that cuts holes
     in a shape and draws its depth alone ends with it, and so may one that
     found its pixel cut out before it has a colour. Before, each pixel that
     reached it was stopped and counted: a program of depth alone drew
     nothing, and one with a colour path lost the pixels it cut out to a stop
     each, not a discard.

     By the vendor's guide (CREDITS.md), it is a colour export of no channel:
     its `done` ends the colours'. Of several exports with `vm` the EXEC of
     the last one says which pixels are valid (`export::valid`), and a pixel
     that is not is discarded. Until this step one not active at any of them
     was, so an EXEC that grows from one to the next lost pixels. The last one
     is the one with `done`; where none with `vm` has it and they differ, the
     pixel is refused and counted. So a pixel entry with no colour target
     draws the depth of each pixel an export says is valid. With a target, a
     pixel that is not valid needs no colour; one that is and that exports
     none is still refused and counted. An export to `null` that sends data is
     refused by name, as is one in a vertex or mesh program. No switch and no
     new hatch.

     With no colour the first target's alpha is not known, so a pipeline that
     makes its coverage of it is refused by name, whether the program exports
     none or has no target for it.

     Left out, and refused by name as before: a depth the program itself
     exports (`mrtz`), in 7 of those shaders.

     **Proof:** unit tests without the game: what the export gives a lane that
     is active and one that is not, its `done`, its refusals, which export says
     what is valid, the blend that needs a colour, and the entries' text with a
     target and with none. On a software adapter in a container, eleven
     programs draw three points each with a depth target: the depth, the
     colours and the stops counted are what the interpreter's exports say. Each
     rule was seen failing when taken out. The same tests pass on WARP in
     Windows CI. Not run in the game or on a real card.

     **To read from the next run:** no `target 9` or `exp null` may be left in
     the `survey:` lines, and what the programs that held it stop at next.

107. Built, `image_sample_c_lz`, a depth compare at level zero (§11.10). Run
     82's survey has it in 725 shaders, 705 of them compute and 20 pixel: 605
     read a 2D image by it with each address VGPR named, 205 with them in a
     run, and 531 an array (one shader may do more than one). It is how a
     shader looks up a shadow. Each of them stopped there, or before it.

     The vendor's guide places the reference before the coordinates and names
     the S#'s compare; what it gives is Direct3D's reference rule (CREDITS.md).
     Each of the texels a filter reads is compared on its own and the 1.0 or
     0.0 it gives is what the filter blends, so a bilinear one gives the share
     that passed. All eight compares run. With a NaN on either side of a
     `32_FLOAT` compare only "always" and "not equal" hold; a NaN reference to
     a `16_UNORM` image is 0, as a stored depth is.

     The reference is rounded to the steps of a `16_UNORM` image before it is
     compared, and a denormal is taken as 0 on both sides, as Direct3D asks.
     The guide says neither, so that the console does the same is not
     established. It counts `Hatch::ShaderApproximate`, as every image access
     does. No switch and no new hatch.

     Left out, and refused by name as before: a compare at a given level, with
     a bias, a footprint, an offset or a clamp, and a gather of one; a compare
     of a 1D or cube image (a cube's by an instruction that names an array runs
     since step 131); an S# that clamps to a border, which a shadow lookup may
     ask for; and an image of another format than the two.

     **Proof:** unit tests without the game: where the reference and the
     coordinates come from, in a run of VGPRs and each named; each compare
     below, at and above the texel and with a NaN; the steps of a 16-bit depth;
     the share a bilinear filter gives; an array's layer; and each refusal. On
     a software adapter in a container, waves of 64 and of 32 lanes leave the
     interpreter's bits over each shape, format, filter and compare. Each rule
     was seen failing when taken out, on both sides. The same tests pass on
     WARP in Windows CI. Not run in the game or on a real card.

     **To read from the next run:** the opcode may not be left among the
     `first stops:` of the `survey:` lines (§10), but in the forms above. How
     many of its stops are then `TEXTURE_FORM` (another format) and how many
     the S#'s form (a border), and how many of its images are not given, as a
     shadow map may be a depth target the host does not bind yet.

108. Built, a T# at an address the program works out is found by the host
     before the draw (§11.10). Until this step only one loaded at a constant
     offset from an address in launch SGPRs was. Any other access stopped as
     "not one scalar load through a launch address", with no word of why.

     In run 334 all 278 mesh descriptions that the scene's draws asked for
     and were refused load a buffer's dword and have root constants. Between
     21 and 85 of them have a mesh stage that loads a T# it declares no
     texture for, which is one off the view heap (step 104), and so do 14 to
     65 of their 224 pixel stages, and none to two of the 81 pixel stages of
     plain draws. The low ends count programs with a listed image
     instruction, the high ends any load of eight dwords past the declared
     textures. No log holds the instructions between. That the heap's index
     is a dword of the draw's own block, found by a root constant, is
     inferred: no root constant logged is an index itself. Between 24 and 89
     of the 278 have no other stop at a T# or an S#.

     **The rule.** The provenance pass already knew which values are the same
     for a whole draw (`Uniform`). `ImageSources::site` now walks such a
     value back to the launch SGPRs and constants and gives the host a list
     of steps (`anaconda_wave::image::ImageSite`): whole scalar loads, and
     scalar operations the interpreter runs as a function of their sources,
     `s_mulk_i32` and `s_bfe_u32` among them. Each instruction is one step
     however often its value is used, and the list, the T#'s own load
     counted, is at most 32 long. A tree of values could be read 2^30 times,
     on the replay thread.

     `image_address` runs the list once, in order, before each draw or
     dispatch. It uses the interpreter's own functions and the wave's regions
     in the wave's order, so each load is one read, a dword past a buffer's
     bound is 0, and an address the wave would stop at is none. It does not
     read an SGPR that the launch does not fill as 0, as it did: the image is
     then not given, with the SGPR's name. The same for a load whose dwords
     lie in two regions that are not one run of title memory.

     **What keeps it exact.** The shader's texts do not change but for those
     whose stop goes: the wave still loads the T# itself and compares its
     eight dwords with the ones the host bound a texture for, and the lanes
     stop if they differ (`image::NOT_GIVEN`). So an index that changes after
     the host read it stops lanes and never shows a wrong texture. No hatch
     and no switch.

     **What still stops, now by what the T# rests on** (`provenance::Leaf`).
     The stop's text and `stops_by_name`, so the `draw entries:` lines, say
     which. Of several the one furthest down this list is said:

     - eight dwords that are not one load's run;
     - more than 32 steps;
     - a scalar instruction not followed: among them `s_bitset*`, `s_cmov*`,
       `s_cmpk_*`, `s_addk_i32` and `s_bfe_i32`, which the pass knows and the
       host does not run yet;
     - M0 or EXEC; VCC; neither is followed by the pass;
     - what a call with no callee linked left;
     - a value that differs by the path taken or in a loop;
     - a vector instruction's result, such as `v_readfirstlane_b32`. If that
       is lane data, no work before the draw can find it. But a value of the
       whole draw that only passed through a VGPR (`v_mov_b32` and then
       `v_readfirstlane_b32`, or a spill by `v_writelane_b32` and
       `v_readlane_b32`) is named so too, and the host could follow it.

     The passes that name the table slots a program writes, or reads as
     buffers (`writes_within_tables`, `table_slots_read_as_buffers`), still
     take a descriptor loaded at an offset in a register for one of no known
     slot. If they followed it as a T# is, a store through any slot could be
     booked to the first, and the memory it wrote would not be marked.

     **Limits.**

     - Whether the scene's chains are of this kind is not known. Run 86's
       survey of the start-up shaders has 1,310 of 1,459 image accesses of
       mesh programs at such an address, and 14,511 of 35,826 of pixel
       programs, the T#s in tables among them.
     - Mesh stages that stopped now draw, and their pixels run whole
       programs, so what step 93 says of long lists of pixels holds the more.
       A list the GPU works on for too long can lose the device.
     - The streamed textures such a program names are loaded at the first draw
       that reads them, on the replay thread (step 89).
     - Three or four reads of title memory a T# where there was one, some of
       them uncached. Two T#s of a draw that share a load read it twice.
     - An image more in a program can push a later one past the 64 that are
       bound (`TOO_MANY_IMAGES`).
     - An image more is also 40 bytes more in the draw's launch block and a
       view more in the image heap. The draws of one execute share a launch
       ring of 4 MiB and a heap of 65,536 views. Once either is full, whole
       draws are refused, as `arguments refused: the launch ring has no room
       for its blocks` or `arguments refused: the image heap has no room for
       its views`, where only some lanes stopped before. Run 334 had about
       2,380 refused draws a frame: were they all in one execute, with a wide
       entry and one block each, 24 images for each, its stages together,
       would be too many for the ring, and 28 for the heap. A mesh draw takes
       a block for each of its passes, so its ring fills sooner.
     - A program's S# may still come from the sampler heap, whose SGPR is 0
       (step 104), and stops there.

     **Every sampler in the log.** Device method 61 makes a sampler's
     descriptor from a description, and method 24 copies it into the heap the
     shaders read. Run 334 has 54 samplers, and its log 13 of their
     descriptions, as it keeps a method's first calls and three frames. Method
     61 is now logged as the view creations are, each call with its heap
     index and the first 24 dwords of its description, as `view creation by
     method 61 not served: ...`. It is no more served than it was.

     **Proof.** Unit tested headless, and each seen failing with its rule
     out. Through the lowering, the host and the interpreter on one memory,
     14 programs: an index in a block; one past the block's bound; both sides
     of a select; a field times a stride; a field of 32 bits or more, where
     the wave stops; two negative factors; a sum with its carry; operations on
     two dwords; a pointer in memory; a high half of 0; an offset register off
     a dword; part of a wider load; and a pointer off a dword, where the wave
     stops. In the walk: 32 steps followed and 33 not, in a chain and side by
     side, each instruction one step, each reason above by its name, the later
     of two in either order, and one T# one image however its address is made.
     In the host: the order of the regions and which answer a 32-bit address,
     a T# past its buffer's bound or its region's end, an SGPR not launched,
     dwords in two regions, 31 loads each read once, and an index that changes
     between two draws. A store and a buffer read at an offset register are
     still of no known slot.

     23,326 texts of the test programs in every form of entry, and 468 of
     entries made from containers, made by this tree and by the one before it,
     are the same, byte for byte. Of the 5,634 programs the crate's tests
     lowered before, two differ, whose T# is now followed: one with the high
     half in another launch SGPR than the next, one at an offset register.

     These pass on WARP in Windows CI, and under Wine, over vkd3d-proton on a
     software Vulkan adapter with the entries compiled by FXC. The 14 programs
     leave waves of 64 and of 32 lanes as the interpreter does, and stop where
     another image than the T#'s is given. A mesh stage and its pixel stage
     read three textures off the heap, in a commit of its own, at indexes in a
     block, each draw at the indexes of its time; when a dispatch of the same
     execute writes the mesh's index or the pixel's after the host read it, the
     lanes stop and no colour is drawn. That was seen failing with the shader's
     compare out, where the mesh drew on with no stop. Not run on a graphics
     card or in the game, and no title entry was compiled.

     **To read from the next run**, in this order:

     - a lost device, and the lists before it;
     - `textures loaded so far`, its time and `let go for room`;
     - the reasons above by stage, on the `draw entries:` and stop lines. Many
       of VCC say that the pass should follow it. Many of a vector
       instruction's result may say that the shader must index the textures
       itself, but values that only passed through a VGPR are counted there
       too. Before that is built, see which instructions they are: no line
       says, the entries' texts do (`ANACONDA_HLSL_DUMP`);
     - why images are `not given`, on the `resolve:` lines, which hold each
       T#'s steps: null views (heap indexes 0 to 9) are likely (given since
       step 122, a cube's at index 2 since step 131). Each image of a
       description is logged once, with its first reason, though its index may
       change at each draw: a later reason is not seen, and the lines are no
       count of draws;
     - the 54 descriptions of method 61;
     - `T#s N totalling T ms, longest L ms` in the `[measure] replay:` line:
       the time to find and read the T#s alone, without the textures' loading
       (`T#s busy` while the resolver is at work).

110. Built, the image accesses of run 82's survey whose address was the stop
     (§11.10). `a16`, coordinates of 16 bits: a load from a 2D image in 206
     shaders, a sample of one in 25 and of an array in 12, a store in 16 and a
     sample at level zero in 13. `image_load_mip` in 92. `image_get_resinfo`,
     the size of an image, in 24. And an `image_sample` of a 1D image in 21
     and of a 3D one in 14, which step 102 left. One shader may be in several.

     The vendor's guide places the 16-bit coordinates, the level and what the
     size query writes; that the size halves from the T#'s base level on, and
     that a load's level is counted from it, is Mesa's reading (CREDITS.md).
     The guide says nothing of a level past the T#'s last. It gives 0 here,
     for the load and for each side of the size, as Direct3D has it of both.
     That the console does the same is not established, so the size query
     counts `Hatch::ShaderApproximate`, as every image access does.

     The footprint is each coordinate's change across the quad: one of a 1D
     image, three of a 3D one, by Direct3D's rule for the length of each. It
     takes anisotropic taps of two alone and reads the other shapes without;
     the console is not known to, so an S# with them stops those lanes by
     name. Every footprint still counts `Hatch::SampleFootprintAssumed`. An
     image a program loads a given level of is bound with all its levels,
     and its placeholder count looks at all of them, as a sampled one's
     does. No switch and no new hatch.

     Left out, and refused by name as before: 16-bit data (`d16`, about 15
     shaders; loads and samples built in step 120), 16-bit coordinates beside
     a level, a bias or a reference, the image atomics (about 30; built in
     step 114), a gather at a given level or with an offset (about 10; the
     level-zero one with an offset built in step 120), a gather of an array
     (5; built in step 120), the size of an image that is not 2D or with its
     depth asked for, and the ray tracing node tests (20).

     **Proof:** unit tests without the game: both halves of each VGPR, an
     odd count of them and the negative ones; each level, the one past the
     last and the one a T# with a base level counts from; the size of each
     level and the channels of its mask; the footprint of each shape, from
     its quad and from its interpolation, the lowered form of the second by
     its text alone; and each refusal. On a software adapter in a container,
     waves of 64 and of 32 lanes leave the interpreter's bits for sixteen
     accesses and three size queries. Each rule was seen failing when taken
     out, on both sides. The same tests pass on WARP in Windows CI. Not run in
     the game or on a real card.

     **To read from the next run:** no `a16`, `image_load_mip` or
     `image_get_resinfo` may be left among the `first stops:` of the `survey:`
     lines (§10), but in the forms above; the programs that held them, and
     what they stop at next; and `Hatch::PlaceholderTexture`, which may rise
     as levels are now asked for.

111. Built, a bound on the draws of one host list. The system resets a graphics
     card that works on one list for more than about 2 s, and the device and
     every replay after it are lost. Step 82 bounds a list's compute passes at
     1,024; a plain draw counted as nothing and a mesh draw as its own few, so
     nothing bounded a row of draws with no dispatch between them. In run 334
     the longest wait for a list was 139 ms and 32 loading lists of 11 or 12
     draws at 3840 by 2160 took 87 to 121 ms, with pixels that stopped early.
     The scene asks for some 780 draws in one execute, and no run has timed
     its pixel programs run to their end.

     **The rule.** A draw counts as at least 64 passes of the 1,024
     (`DRAW_PASSES`, `draw_passes`), so a list holds at most 16 draws; a mesh
     draw of more passes counts its own. It is 1,024 over `HANG_PIECES_LOGGED`,
     so the lines of a list that is lost name every draw it held when it held
     draws alone. 16 is proposed, not measured: it stays under 2 s while the
     draws of a list take under 125 ms each on average.
     `Recorder::split_before_passes` submits a full list and waits for it,
     once nothing but the host can refuse the draw and before its index
     buffer, its memory or anything else is noted for a list; a refused draw
     counts nothing. A draw or dispatch is never cut, and lists run in order,
     so no pixel changes. A dispatch counts as before. No switch and no new
     hatch: nothing is skipped or approximated.

     **What the slowest list ran is logged.** In run 334 the 32 slow waits a
     run logs were all used up before the scene. A later one is now logged too
     when it is the longest yet (`GpuWaits::add`), in steps of 50 ms, so waits
     that grow little by little add some 40 lines up to those 2 s and not one
     each. A longest wait in the same step of 50 ms as one before it has no
     line of its own: it shows as "longest" in the measure line alone. A
     logged wait of 250 ms or more, which the hang watch calls slow, is
     followed by at most 16 lines that name the draws and dispatches of its
     list, as a lost list's do. They start with "before that wait": "ran" and
     "not shown to have run" say what was known then, so the second are the
     list's. After a split the draw or dispatch the next list is for is made
     already and is counted as the last piece. Each of those lines says "piece
     N of N is the next list's"; a slow list of 16 draws has lines for pieces 1
     to 16 of 17, all its own, and none for piece 17.

     **Limits.** One draw over 2 s by itself still loses the device, and so do
     16 draws of more than 125 ms each. A list may still hold 1,024 passes of
     dispatches, whose time no log has. The wait for an execute's last list
     starts when the title comes back, so it can be shorter than the list ran
     and leave it unnamed; the hang watch's own line is timed from the submit.
     A full list costs one more submission and wait: some 160 a frame of the
     scene if all its 2,580 draws are made. By the totals of runs 329, 330 and
     334 a wait for a scene list took 0.6 to 0.8 ms with the list's own work in
     it. What a split costs by itself is not measured.

     **Proof:** unit tests without the game: 16 draws fit a list and a 17th
     does not; a mesh draw counts its own passes and no less than a plain one,
     and the largest still runs alone; a late wait is logged when it is the
     longest yet and not otherwise, 36 times while they grow from 300 ms to
     2.1 s by 1 ms each. Under Wine, over vkd3d-proton on a software Vulkan
     adapter: 16 plain draws go in one list and 17 in two, with refused draws
     before and after them that count nothing; the 17 blended draws, on each
     other and each with a factor of its own, leave the pixels 17 executes of
     one leave; the draw that starts a list is noted as reading its index
     buffer there, so a dispatch that writes it starts a third; a mesh draw
     with 960 dispatches goes in one list and with 961 in two, in either
     order; an indirect mesh draw whose wait submits a full list starts one
     and splits none; a wait of 250 ms asks for its list's lines, one
     under it does not; and a list the GPU is held from for 500 ms as it is
     split asks for them with none of its draws shown to have run. Each rule was
     seen failing when taken out. The lines themselves were read in a run with
     the 250 ms and 50 ms set to nothing. The tests of lists pass on WARP in
     Windows CI too. Not run in the game or on a real card.

     **To read from the next run:** `list splits` and the waits `inside an
     execute`; "GPU submission ... the longest yet" and "unfinished after
     1000 ms"; the lines "before that wait"; and, if the device is lost, how
     long the lost submission ran and the pieces named. Run with
     `ANACONDA_D3D12_DRED=1` and nothing else on the graphics card: in run 338
     the loading lists took a median of 243 ms beside another program. If
     every list stays far under 250 ms, 16 can rise.

112. Built, a program's own address (`s_getpc_b64`) and SDWA on two more
     conversions. Run 82's survey has `s_getpc_b64` in 200 shaders, 177 of them
     compute: 584 reads, about three a shader. It is how a shader finds the
     constants its compiler put after its end, a table it looks a value up in.
     That these do so is inferred: no log shows what they do with the address.

     Where the console runs a program is not known, so a wave is given a
     made address, past every one memory can have (`jump::CODE_ADDRESS`),
     with the low eight bits the title's container gives the program's
     start. At it the wave reads the dwords after the program's last
     `s_endpgm`, up to 4,096 of them, which the entry holds as a constant
     array; all its loads look there first, then in the memory the wave is
     given. Nothing else answers there: a load past those dwords or of the
     instructions, and a write, stop as memory not given, and a jump to an
     address made from it stops as one to no known entry. So what is read is
     the program's own or nothing. A program that used the address as a
     number would take the made one, so a shader that holds an `s_getpc_b64`
     counts `Hatch::ShaderApproximate`. An entry without one is the text it
     was. No switch and no new hatch.

     `v_cvt_u32_f32_sdwa` (88 compute shaders) places its integer in the byte
     or word it names, as an integer opcode does; its source must be the whole
     float. `v_cvt_f32_ubyte0_sdwa` (23) takes the low byte of the field it
     names.

     Left out, and refused by name as before: a source abs or neg, a clamp
     and an output modifier with SDWA on those; SDWA on `v_cvt_f32_ubyte1`
     to `3`, which no shader has; and a read of its own address by a callee.
     Data that holds the word of an `s_endpgm`, as a float -1.0078125, is
     given from after that word on.

     **Proof:** unit tests without the game: the address, the data at each
     of its edges, through each kind of load and with none; the last of
     several ends; a callee; the entry's text in four forms and its count of
     table entries; and each conversion's field. On a software adapter in a
     container, a whole wave, a lane alone and a compute program leave the
     interpreter's bits over programs that read their data by a scalar load,
     by one from an address in each lane and by one of a buffer, and that
     miss it on each side. Each rule was seen failing when taken out, on
     both sides. The same tests pass on WARP in Windows CI. Not run in the game
     or on a real card.

     **To read from the next run:** no `s_getpc_b64` may be left in the
     `survey:` lines, and what its programs stop at next. An address in a
     stop line that starts with `0xc0de` is one made from it: less
     `0xc0de00000018` it is a byte of the program. One past the container's
     code says the constants are not behind the program but elsewhere in the
     container; one inside it, that the data holds the word of an
     `s_endpgm`, or that the program reads its own instructions.

113. Built, arithmetic and compares of half floats, which step 85 left out.
     In run 82's survey all of it is in compute shaders: 832 packed opcodes,
     814 of one value and 96 compares. `v_pk_mul_f16` is there 309 times, in
     35 shaders, `v_pk_fma_f16` 248 in 20, `v_pk_add_f16` 207 in 26, and
     `v_add_f16`, in three encodings, 574.

     Now run: `v_add_f16`, `v_sub_f16`, `v_mul_f16`, `v_fma_f16`,
     `v_fmac_f16`, `v_min_f16`, `v_max_f16`, `v_trunc_f16`, `v_rcp_f16`,
     `v_sqrt_f16`, `v_exp_f16`, `v_sin_f16` and `v_cos_f16`; the packed add,
     multiply, fused multiply-add, minimum and maximum; and the 16 compares
     and their `v_cmpx` forms. Each source is widened to the single float it
     is, the single floats' operation runs, and the result is rounded to a
     half float as the wave's mode says (`half.rs`). A source's word is the
     low one, or the one op_sel or SDWA names. A result leaves the other word
     of its register as it was, but where SDWA says it is cleared. SDWA also
     makes a constant of a second source that is else a register: the decoder
     now gives it the first one's width, a half float here, which for single
     floats is what it had.

     Two roundings are not one. A single float holds every product of two
     half floats, so those are rounded once, but not every sum: 2048 less
     the least half denormal is 2048 as a single float, and then 2048 toward
     zero too, where the sum itself gives the half float below. A sum is so
     first rounded to odd: the single float below it in magnitude, its last
     bit set if anything was lost. Any rounding to a half float then gives
     what it gives of the sum itself (CREDITS.md). That is one argument more
     of the prelude's sum and fused multiply-add, whose other callers round
     to nearest as they did.

     A packed opcode gives a lane two values. Each float function is called
     once in a program, in the float unit (§11.6), so the unit takes as many
     values a lane as its program's widest opcode asks for. A program without
     a packed one keeps the unit it had.

     The reciprocal, the root, the power of two, the sine and the cosine are
     the single floats' stand-ins, rounded: the console may be 0.51 units in
     the last place off in the first three, and its rule for the others is
     not published. Those, and half denormals being read and given as the
     values they are, count as `Hatch::ShaderApproximate`, which every shader
     that holds one of these opcodes sets. No switch and no new hatch.

     Left out, and refused by name as before: DPP (`v_add_f16_dpp`, 32 times
     in 2 shaders), an output modifier, the high word of an inline constant,
     and every half-float opcode no shader of the survey holds
     (`v_med3_f16`, the roundings but one, and more); with SDWA, a byte as a
     half float, a whole dword as a result, a clamp, and abs or neg on a
     compare; any modifier bit the opcode does not take; and by value a NaN
     in the arithmetic, and a minimum or a maximum of zeros of both signs.

     **Proof:** unit tests without the game: each opcode's words against an
     assembler's and its values at their edges; sum, difference, product and
     fused multiply-add against whole-number arithmetic over every exponent,
     in both roundings; each word and each modifier read and written; the
     compares on denormals, zeros, a NaN and an infinity; and every refusal.
     On a software adapter in a container, every program of the corpus leaves
     the interpreter's bits in whole waves and in lanes alone, in waves of
     both rounding modes. Each rule was seen failing when taken out, on both
     sides. The same tests pass on WARP in Windows CI. Not run in the game or on
     a real card.

     **To read from the next run:** which of these are left in the `survey:`
     lines, where only `v_add_f16` with DPP and the SDWA forms left out may
     be, and what their programs stop at next. A stop that names a NaN at
     one of them says a program works with half NaNs, whose bits are not
     established.

114. Built, the atomics of an image, and images of whole numbers (§11.10).
     Run 82's survey has `image_atomic_umax` 28 times in 11 shaders, `_or` 14
     in 10, `_umin` 12 in 6, `_add` 6 in 6 and `_cmpswap` once, on a 3D image.
     Of these, in compute shaders: 6, 9, 2, 2 and 1. The views the title makes
     name the formats 32_UINT, 16_UINT and 8_UINT, which no access could read.

     A texel of those three is loaded and stored as the number it is. An
     atomic runs on the 32_UINT one alone, as Direct3D has it: swap, compare
     and swap, add, subtract, the unsigned minimum and maximum, and, or and
     exclusive or, each as the buffer atomic of its name (step 32) does on a
     dword. The HLSL has to say whether an image holds floats or numbers,
     which only the T# does as the program runs. So an image a program loads
     from or stores to is declared twice, over the same views, and used by
     the one its format asks for. No switch and no new hatch: a program with
     any image access counts `Hatch::ShaderApproximate` as before.

     Left out, and refused by name: a pixel program's stores and atomics, as all
     its writes (run since step 124); signed minimum and maximum, counts up and
     down, and the float ones, which the survey does not hold; an atomic that
     returns what was there from past the image's edge, which Direct3D leaves
     undefined; an atomic through a T# of 8 or 16 bits, or of several levels; an
     image one program both loads from and counts in; a stencil plane; and
     numbers in an image past a program's 51st, as no register is left for the
     second declaration.

     **Proof:** unit tests without the game: each instruction's words against
     an assembler's; each atomic on numbers of both signs, with lanes that
     meet at a texel and lanes past each edge; what each format holds of a
     number; the declarations; and each refusal. On a software adapter in a
     container, waves of 64 and of 32 lanes leave the interpreter's bits and
     its images for 26 accesses, each format on both sides of what it holds;
     and a dispatch counts in an image whose numbers the next one loads. Each
     rule was seen failing when taken out, on both sides, but which of its
     image's two declarations a load reads, in a unit test alone: that adapter
     gives the same bits through either. The same tests pass on WARP in
     Windows CI. Not run in the game or on a real card.

     **To read from the next run:** no `image_atomic_*` may be left among the
     `first stops:` of the `survey:` lines (§10) of the compute programs; what
     those programs stop at next; and the count of the stop `the value an
     out-of-range atomic returns`, which should stay 0.

115. Built, the compares of 64-bit integers, which step 101 left out, and
     those of 16-bit ones. In run 82's survey 15 shaders, 13 of them compute,
     hold 34 of the first: `v_cmp_eq_u64` 17 times, `v_cmpx_ne_u64` 10,
     `v_cmp_ne_u64` 4, `v_cmpx_lt_u64` 2 and `v_cmpx_eq_u64` once. Of the
     second it has `v_cmpx_ne_u16` and `v_cmp_eq_u16` with SDWA, one each.

     Now run: the eight conditions of a signed and of an unsigned 64-bit
     integer, the six of a 16-bit one, and the `v_cmpx` forms of all. A
     source of 64 bits is two VGPRs, or a scalar every lane reads, as step
     101's shifts read theirs; a literal is extended by its sign for a signed
     compare alone. A 16-bit compare reads the low word of each
     source, or with SDWA the field it names. What each gives is the
     vendor's guide's (CREDITS.md), and exact. No switch and no new hatch.

     Left out, and refused by name as before: a literal with bit 31 set as a
     64-bit source of no type (`b64`), of which the guide does not say how it
     is extended; an inline float as a 16-bit source, the high word of an
     inline integer, and the high words op_sel names, as for step 101's 16-bit
     shifts.

     **Proof:** unit tests without the game: each condition's words against an
     assembler's, on sources that are equal, that differ in one dword, and
     whose order is another signed than unsigned; a lane that is not active
     gives a 0; each mask written; a scalar source; and every refusal. The
     lowered program agrees with the interpreter on all of them. On a software
     adapter in a container, waves of 64 and of 32 lanes leave the
     interpreter's bits. Each rule was seen failing when taken out, on both
     sides. The same tests pass on WARP in Windows CI. Not run in the game or
     on a real card.

     **To read from the next run:** no `v_cmp_*_u64` may be left in the
     `survey:` lines, and what those programs stop at next.

116. Built, the two moves through a register index, `v_movrels_b32` (249
     times in 12 compute shaders of run 82's survey) and `v_movreld_b32` (80
     times, in 8 compute and 3 pixel shaders): M0 is added to the number of
     the VGPR the first reads, or of the one the second writes.

     Up to now the lowering gave state only to the VGPRs a program names,
     in the order it names them. An index names a VGPR by its place, so a
     program with such a move is lowered a second time, as one that samples
     is, with state for every VGPR it is given, in order. That makes its
     state larger and no other program's text changes. How many VGPRs it is
     given is its stage record's count (+0x50), which the compute, pixel,
     vertex and mesh entries all hand on.

     Left out, and refused by name: an index that reaches past that count
     while a lane is active, where the hardware reads v0 or writes nothing
     and no compiled program should rest on either; the same moves with SDWA
     or DPP; and the other opcodes that index (`v_movrelsd_*`,
     `v_movrelsd_2_b32`, `s_movrel*`), which the survey does not hold. A
     vertex program with one behind its fetch call keeps its
     `LinkUnchecked` (§10).

     **Proof:** unit tests without the game: each move's words against an
     assembler's, with a VGPR, an SGPR and a constant as the source; every
     other register and every lane that is not active is left alone; the last
     register given is reached and the next refused, and with no lane active
     nothing is; a moved register ends what a sample knew of its coordinates;
     the places of the state; and the refusals. The lowered program agrees
     with the interpreter on all of them. On a software adapter in a
     container, waves of 64 and of 32 lanes leave the interpreter's bits. Each
     rule was seen failing when taken out, on both sides. The same tests pass
     on WARP in Windows CI. Not run in the game or on a real card.

     **To read from the next run:** no `v_movrel*` may be left in the
     `survey:` lines; what those programs stop at next; and the count of the
     stop `an index in M0 past the program's VGPRs`, which should stay 0.

117. Built, three forms of instructions that stopped compute shaders, by
     run 82's survey:

     - **DPP on float arithmetic:** `v_add_f32` (1,000 times in 30 shaders),
       `v_min_f32` (248 in 24), `v_max_f32` (164 in 14), `v_add_f16` (32 in
       2), and every other float opcode that takes DPP, but the compares. It
       is the move the integer opcodes already made: source 0 is read from
       the lane DPP names, and a lane with none adds 0 or keeps its
       destination, as the instruction says. A lane that is kept reads
       nothing, so no value of its own stops it.
     - **16-bit accesses of shared memory:** `ds_read_u16` (71 in 14),
       `ds_write_b16` (25 in 9), and their forms of a register's high word
       (4 in 2). Which words of a dword were written is now kept and not
       which dwords, so a read of the word nothing wrote is refused, and two
       lanes that write a word of one dword each do not count as an order
       chosen. An odd address is refused by name.
     - **Two small ones:** `v_alignbyte_b32` (9 in 5), whose count is always
       a constant of 0 to 3 there, and `v_add_nc_u16` (1), which keeps the
       high word of its destination as the 16-bit shifts do.

     A pixel program with such a DPP opcode, a derivative taken in one
     instruction, now runs as its whole quad (step 91).

     Left out, and refused by name: a DPP16 source's neg or abs; DPP on a
     float compare and on the moves of step 116; any other count of
     `v_alignbyte_b32`, as the guide takes five bits of it and the two dwords
     hold eight bytes; `ds_read_i16`, `ds_read_u16_d16` and the accesses of a
     byte; and the opcodes of step 121 (6 shaders) and `global_load_ushort`
     (2; step 142).

     **Proof:** unit tests without the game: each opcode's words against an
     assembler's, each form of DPP over the lanes with its rows, its bound and
     its lanes that are kept, each word of a dword read and written from each
     word of a register, the words nobody wrote, and the refusals. The lowered
     program agrees with the interpreter on all of them. On a software adapter
     in a container, waves of 64 and of 32 lanes leave the interpreter's bits,
     and the waves of a group its shared memory. Each rule was seen failing
     when taken out, on both sides. The same tests pass on WARP in Windows CI.
     Not run in the game or on a real card.

     **To read from the next run:** none of these opcodes may be left in the
     `survey:` lines but in the forms left out; what those programs stop at
     next; and the count of the stop `a read of an LDS dword no wave wrote`,
     which should stay 0.

118. Built, a view of a buffer that the title makes with device method 18
     (`CreateShaderResourceView`). Step 83 left it out. 124 of the 251 refused
     calls of it that run 334 logged were of a buffer, in 18 forms. The
     descriptor then keeps what the title left in it, the link of its free
     list, and the title copies that into its tables. 608 of the 971 compute
     programs that run's scene asked for declare a read of a slot with such a
     link. A typed load through it stops its lanes. A raw or structured load
     through it reads 0 and no line says so; only a dispatch's scalar loads
     have a count, a blanket one (`ScalarLoadPastBoundZero`, step 32).

     **The rule.** A view of dimension 1, over a resource the host made over
     title memory, makes the 32-byte record method 19 makes of the same
     elements, tagged read-only (`BufferView::shader_resource`). It is a
     structured view (no format, a stride, no flag), a raw one (format 39, no
     stride, flag 1) or a typed one (a format of the table, no stride, no
     flag), with the default mapping, one element or more and the last one
     inside the resource. The dwords at 0x0c and 0x24 are padding and are not
     read: in 47 of the 124 the first holds what the call site's stack held.
     The resource may not lie at address 0, which now holds for method 19 too.

     The table of typed formats has 39 rows, where it had 12: each format
     Direct3D takes for a typed buffer whose channels are of 8, 16 or 32 bits
     in memory order. Method 19 reads the same table, so its 31 refused calls over a
     buffer that run 334 logged (formats 62, 57 and 50) are served as well.

     A typed read-only record keeps its element's bytes as its stride. That
     tells it from a raw view at an address (method 70), which keeps the
     console's own code where the other keeps its format, and may have the
     same number there.

     **A store through a read-only view is refused.** A wave reads no tag, and
     a dispatch's regions are all writable, so such a store would land and no
     later pass would know. A dispatch whose program is known to store through
     a table slot that holds a read-only record, or through such a record of
     the view heap's first eight, is refused as `ComputeStoreReadOnly`. What it
     would have written is then not known, as for a `ComputeDescriptor`
     refusal. The refusal is by the program's code, not by a store that ran:
     Direct3D takes any descriptor in a slot whose store no wave reaches, so a
     refusal can be wrong. So each program's first ones are logged, however
     many were logged for other reasons (step 129), and each line ends with the
     table and the slot. Run 334 logged no program with one. A program whose
     stores are not known is not refused: it is taken to write every open
     buffer, as before. The waves of a draw stored nothing then; a vertex's may
     since step 130 and a pixel's since step 138, by the same rule.

     **The log names each refused form once.** A method's first 256 calls are
     logged, and run 334 had used them up before its scene. A refused call of
     method 18, 19 or 70 is now logged too when it is the run's first of its
     method, of the check that refused it and of its form (`RefusedView`). The
     form is the description's dimension, format and mapping, and a buffer's
     stride and flags. At most 256 are kept. The line ends with the check and
     the form, as in "refused: form not taken, a view of dimension 1, format
     24, typed".

     Only the check "form not taken" says that no view of the form is made;
     since step 122 "no resource" says so too, of a null view of a dimension
     or a mapping that is not made. The others of methods 18 and 19 are "lists
     not replayed", "not the
     device", "a counter resource", "no resource", "not a resource over title
     memory", "view description not readable", "form taken, but not its other
     fields or its resource" and "descriptor not writable". The last but one is
     one name for elements past the buffer and for a texture's levels, slices,
     plane and format family, so past the first 256 calls only the first of
     these is logged for a form; the dwords on its line tell which it was.
     Method 70's "form not taken" is of both its descriptions, as in step 50:
     it also stands for elements that do not fill the buffer. Each refused call
     has its checks run again and takes a lock; a served one does neither.

     No switch and no new hatch: each view was refused before and none is
     approximated. No shader's text changes.

     **Still refused, by name:** a view of no resource (until step 122); a
     cube (until step 131) and a multisampled view; another mapping; a typed
     buffer of a packed or scaled format (step 119 runs an access in one, and
     leaves these views), an sRGB or a B8G8R8A8 one; a resource in host memory.

     **Proof:** unit tests without the game: each of the 18 logged forms makes
     its record; each other form is refused, also a first element whose bytes
     pass 64 bits; the record of each of the 39 formats, in both kinds of view,
     gives the format, the channel selects and the element addresses a wave's
     typed load takes, against numbers written out a second time (no wave runs
     there); the 14 formats a texture's view takes too have the same number
     there; a raw view at an address stays raw; the slot is given its region,
     with no write, for a dispatch and for a draw; the store above is refused,
     each table and the view heap's records by their own store slots, and its
     line names the slot; the call writes the record and tells the GPU of no
     texture; each check has its name beside the form; a refused call through
     the vtable is kept, and the first of each is logged once, after 100,000
     calls too. Each rule was seen failing when taken out. Under Wine, over
     vkd3d-proton on a software Vulkan adapter, a dispatch reads an 8-bit typed
     and a structured view through a table and stores both, element by element,
     with 0 past the typed view's end, and the same program said to store
     through the typed view's slot is refused; the resolver's other tests
     and those of the device's views pass there too. The new one passes on
     WARP in CI as well. No test reads a refused call's line as it
     is printed: what decides that it is, and its text, are tested. Not run in
     the game or on a real card.

     **To read from the next run:** no "view creation by method 18 not served"
     line with a resource and dimension 1, but of the forms above; the forms
     named "form not taken", each a candidate for a step; the other checks
     named, each to be looked at by its line; any `ComputeStoreReadOnly`, with
     its slot; stops with "a typed buffer format" only where the instruction
     itself holds the format; and the wide entries asked for and the refusals
     `PastMost` and `Straddles`, which may rise, as a buffer passed over before
     now needs a region.

119. Built, typed buffer loads and stores in the packed and the scaled formats.
     A typed access reads its element by a format number, and 39 of the 77
     numbers ran: those of whole channels. Every other stopped as "a typed
     buffer format other than 8-, 16- or 32-bit UNORM, SNORM, UINT, SINT or
     FLOAT channels". In run 334, 58 of the 365 draw descriptions that the
     scene asked for and did not get hold that stop, 45 of them the
     G-buffer's, and 46 hold no other known one; so do 159 of the 1,094
     pipelines logged as not linked. It was the largest stop left that a log
     names. No log names the format, which is part of what was wrong: the
     numbers above were worked out from counts of stops, and which formats
     the title reads is not known. So every one whose values are settled
     runs, 24 more.

     **The rule.** `anaconda_wave::memory::TYPED_FORMATS` holds 63 formats. A
     scaled one (`USCALED`, `SSCALED`) is of 8 or 16 bits a channel and gives
     its whole number as a float. A packed one is a dword that holds channels
     of 2, 10 or 11 bits: `10_11_11` and `11_11_10` as `FLOAT`, `10_10_10_2`
     as `UNORM`, `SNORM`, `UINT` and `SINT`, and `2_10_10_10` as those and
     scaled. Each value is exact. A quotient is rounded once, as one of 8 or
     16 bits was. A float of 11 or 10 bits has no sign, 5 bits of exponent and
     6 or 5 of fraction; it is a half float less its sign and its last bits,
     so its denormals are made normal, its infinity is kept, and its NaN stops
     as a half float's does (`HALF_NAN`). A packed element is aligned to 4
     bytes (`UNALIGNED`) and checked against its range whole, as a 32-bit
     channel is. A channel select of 1 gives 1.0 wherever the channels are
     read as floats, the scaled formats too: Mesa's Vulkan driver gives the
     scaled formats of 8 and 16 bits that select for the alpha they lack, on
     this generation too, and Vulkan asks for 1.0 there (that last is recalled,
     not read). The 16-bit (`d16`) loads narrow the new values by step 103's
     rules.

     A typed store takes the same formats by the rule it had, which chooses no
     rounding: a value is stored as the bits that read back as it, and one that
     no bits give stops (`STORE_VALUE`). So most computed colours still stop at
     a store to an 11-bit float or a 10-bit quotient.

     **Where the numbers and the order come from.** The numbers are those
     llvm-mc names for this generation. Mesa's register database, the
     vendor's RDNA 1.0 guide and the header of its open driver (PAL) give the
     same for all 77, and the vendor's RDNA 2 guide for the 63 it lists, which
     are the 63 that run. The guides do not say where in the dword a channel
     lies. By Mesa a name lists its channels from the highest bits down, so x
     of `2_10_10_10` is bits 0 to 9 and w bits 30 and 31. That is Direct3D's
     R10G10B10A2, and `10_11_11` is its R11G11B10. `10_10_10_2` is in Mesa's
     table as a format of another driver, and `11_11_10` is not there. The
     vendor's shader compiler (LLPC) takes both apart by that rule where it
     loads them as bytes: from bit 0 up, 2, 10, 10 and 10 bits, and 10, 11 and
     11. Its list for `10_11_11` is 11, 10 and 10, a bit short of the dword,
     which is read as a slip there.

     **What stays refused**, by name (`FORMAT`): the 14 formats the RDNA 2
     guide leaves out (`10_11_11` and `11_11_10` other than `FLOAT`, and
     `10_10_10_2` scaled), 0 and the numbers past 77; and a `d16` load of a
     scaled format of 16 bits, as a half float does not hold every whole number
     past 2,048 and how the rest round was read nowhere. The views the title
     makes of its buffers have a table of their own
     (`crates/memory/src/list/view.rs`, step 118), which this step leaves as it
     was. No switch and no new hatch: a `d16` load counts as approximate as
     before, and nothing else is.

     **The shader.** One function loads every format and one stores it,
     `typed_lane` (`typed.hlsl`) and `typed_store` (`store.hlsl`). Each finds
     the element, then goes over its channels, a packed element's one dword
     counting as one, in a loop that names no channel by its number: a loop
     that indexes a vector FXC unrolls, and the memory's regions are read by
     four copies of its body. The values are made from the channels' bits, and
     the bits from the values, four at once and in one way for every format
     (`field_channels`, `fields_stored`). A store's lanes are checked and then
     written by two turns of one loop, so its function is called once; a pixel's
     (step 138) is checked in the case and written in its commit, by a call
     each. A format's facts hold the bits of each channel, and a number of at most 16
     bits is made a float by one conversion, which is exact; the rest is
     arithmetic on integers, as before. A channel moves to and from its byte
     by constant shifts, as before, since WARP has read wrong bits by a
     computed one (`permuted_byte` in `prelude_rest.hlsl`); the fields of a
     packed dword still move by computed ones, as with two conversions. No side
     of a choice in the two files reads memory or state, and none in the text
     of an access writes any, so the text means the same where a compiler takes
     both.

     These helpers and the table of the formats left the prelude, which every
     program holds, and a program with a typed access adds them. So the text of
     every program changed once more. The 5,780 texts of the corpus's 1,156
     programs without a typed access lost those lines and one comment and are
     otherwise the same, and ten of them gave the same bytes by either
     compiler.

     This step was first built with the functions of the plain formats as they
     were and a second conversion around them, as a `buffer_load_format_*`
     takes its format from the descriptor as it runs. Each access then paid for
     both conversions, a channel at a time and four at once, and a store for
     each of them twice. CPU seconds and bytes of that text and of this one by
     FXC, under Wine, on a machine shared with other work, where one text took
     up to twice as long from one time to the next:

     | FXC | two conversions | one |
     |---|---|---|
     | 1 `buffer_load_format_xyzw`, a wave | 12.4 s, 46,640 | 0.8 s, 22,404 |
     | the same, a vertex | 2.4 s, 38,628 | 0.3 s, 14,636 |
     | the same, a pixel | 2.7 s, 38,620 | 0.3 s, 14,628 |
     | 1 `buffer_store_format_x`, a pass | 36.8 s, 47,204 | 1.0 s, 15,756 |
     | 1 `buffer_store_format_xyzw`, a pass | 45.9 s, 82,340 | 1.3 s, 16,964 |
     | 3, a pass | 323 s, 229,396 | 6.6 s, 35,200 |
     | 1 `tbuffer_store_format_xy`, a wave | 9.4 s, 21,164 | 0.9 s, 9,972 |
     | the corpus's 8 slowest that write | 817 s, 1,353,424 | 56 s, 485,176 |

     The run compiles with DXC (step 42), which writes a function out at each
     call. Bytes and CPU seconds of a pass that holds nothing but accesses in
     the descriptor's format, each with a function of its own, with the bytes
     from before this step, all as HLSL 2021, which the run was told until
     step 137:

     | DXC | before | two conversions | one |
     |---|---|---|---|
     | 1 `buffer_store_format_x` | 48,612 | 59,220, 0.5 s | 13,780, 0.1 s |
     | 7 | 324,572 | 401,960, 12.8 s | 67,820, 0.7 s |
     | 1 `buffer_store_format_xyzw` | 48,864 | 67,088, 0.4 s | 16,612, 0.1 s |
     | 7 | 326,536 | 462,148, 5.5 s | 87,684, 0.4 s |
     | 7 `_d16_xyzw` | 368,068 | 503,732, 6.5 s | 106,896, 0.5 s |
     | 1 `buffer_load_format_xyzw` | 23,924 | 30,332, 0.1 s | 14,784, 0.1 s |
     | 16 | 334,632 | 444,916, 5.8 s | 164,432, 0.9 s |

     Told to read HLSL 2018, which takes both sides of a choice, and not 2021,
     DXC took 2.7 s over the 7 `buffer_store_format_xyzw` of two conversions
     and 0.3 s over those of one, 339,608 and 67,912 bytes. With step 137's one
     loop over the regions as well, 7 of them come to some 66 KB, one to 14,
     and 7 `buffer_load_format_xyzw` to 57.

     By step 73's rule, a case counts as the text of other cases that compiles
     to as much. A typed access now compiles to as much as 3 to 5 KB of them,
     but counts as it did with two conversions: a load in the descriptor's
     format and a store in the instruction's as 16 KiB, and a store in the
     descriptor's as twice that. So eight of either of the first share a
     function in whole waves, and four of the last, which still compiles in far
     less time. Over four `buffer_store_format_xyzw` that share FXC took 1.4 s,
     and DXC 0.06 s for 17,172 bytes; with a function each FXC took 11.7 s, and
     DXC 0.21 s for 51,644 bytes. In a vertex's or pixel's lane each counts as
     its text: step 137's bound there stands for the code that the text comes
     to, and sharing costs a lane indexed temporaries. What the shared form
     costs the graphics card is not known, as step 73 says, nor is what a loop
     over the channels costs it against four copies of the loop's body.

     **Proof:** unit tests without the game check each of the 24 formats, its
     channels' order and widths against the name the disassembler prints for
     its number, and the values against ones worked out apart in exact
     rationals. Every float of 11 and 10 bits is checked, as are every `UNORM`
     and `SNORM` of 2 and 10 bits a `d16` load narrows, the values a store
     refuses, and the alignment, range and overlap of a packed element. Each
     rule was seen failing when taken out, one at a time: 68 in the interpreter
     (each new format's number kind, each packed one's order, each scaled one's
     width; 11 bits read as 10 and 10 as 11; the signs; subnormals, infinity
     and NaN; the select of 1; the alignment; the `d16` refusal; the store's
     exactness), and 108 in the shader's helpers and their calls as they are
     now, run on the graphics adapter below. One more, the rounding of a stored
     quotient, no test can see: of every quotient of 16 bits or fewer the
     product is the whole number already, and no other value is stored. A
     review then found three rules that no test saw, and each was seen failing
     since: the select of 1 for `USCALED` by itself, in the interpreter and in
     the shader; the shader's refusal to store -0.0 as 0; and the order of the
     channels' bits in a format's facts. So were the three of what a typed
     access counts as: the load, the store, the store counted twice, and none
     of them in a lane. So was, with the learned commits of step 123, that a
     typed load reports the address it was not given and none past its buffer's
     bound.

     39 programs went into the corpus that compares the shaders with the
     interpreter: 20 that load and 19 that store. Under Wine, over vkd3d-proton
     on a software Vulkan adapter, its 1,024 programs on this step's own
     branch, before the join with the steps after it, compiled by FXC, leave
     each wave as the interpreter does, and the 82 that write the memory too;
     so do the 39 compiled by DXC. Two of the 39 were changed after that, for
     the review's first two rules, and run again, with the parts of the corpus
     that hold them; eight loads that share a function were run there by FXC.

     That was with two conversions. With one, every value of a channel of 16
     bits or fewer, and some 4,000 of one of 32, was loaded there in each of
     the 63 formats, and what each gives was stored, with the floats next to
     it, its negative and others: 5,774,480 loads and 24,540,968 stores of a
     channel, by FXC and by DXC, each as the interpreter has it. The corpus's
     115 programs with a typed access, the 49 of them that write with memory to
     write too, leave each wave and the memory as the interpreter does, by FXC
     and by DXC told to read HLSL 2021 and then 2018. Eight of them are new: no
     program had shown the refusals of a channel not given before one that is,
     of an element past its stride or a raw bound, of a NaN before a channel
     not given and of an SGPR offset that leaves the range, nor an offset of 4
     GiB by each range check, nor that an unaligned element past its range is
     refused for the range. One more stopped at its third store of six, whose
     SGPR offset was a constant, and now goes through them all. The whole
     corpus passes there by FXC as well; the parts of it that take longest took
     115 s at the most with no shader compiled before. All of it passes on WARP
     in Windows CI too, where no part that writes is among the slowest tests.

     As the corpus grew and FXC takes longer over it, its tests went from 8
     parts to 12 (16 since the join with the steps after this one), and those
     of the programs that write from 24 to 40 (60 since that join, as one of
     the 40 took 252 s of CI's 300 with no shader compiled before). With the
     two conversions they pass on WARP in Windows CI. Part 7 of the 16 first
     ran into CI's 300 s there, with no shader compiled before: the new
     programs had moved two of step 121's into it that summed fourteen pairs of
     doubles each, and FXC's time grows with the square of the sums in a
     program. They are now programs of two pairs. With one conversion FXC takes
     less and the parts stay as many. Nothing here was run on a real card. Not
     run in the game.

     **To read from the next run:** no stop should say `a typed buffer format
     other than`. `a typed buffer format the vendor's RDNA 2 table does not
     list, or a 16-bit scaled one loaded as 16 bits` means one of those left
     out, and that its number is the next thing to log; `a 16-, 11- or 10-bit
     float NaN widened by a typed load` and `a typed store of a value its
     format does not hold exactly` mean that the title needs a rule that was
     read nowhere. Read how long the compute pipelines take to make, and the
     largest of them, against the run before: this step makes each typed access
     smaller, and the loads in the descriptor's format share functions too.

120. Built, the image reads that steps 84 to 114 left out and run 82's survey
     holds, all in compute shaders: `image_gather4_lz_o` (55 times in 6
     shaders), a gather of an image array (7 in at most 5), and the reads of
     16-bit results, `d16` (`image_sample_lz` 28 times, `image_load` 18 and
     `image_sample_l` 9, in at most 10, 6 and 3 shaders). The rules are in
     §11.10.

     `d16` now runs on every sample, gather, compare and load, and the gathers
     on 2D images and arrays. No switch, no new hatch and no new way to bind an
     image. The text of a program without these changes only where it has an
     image: the filter helpers take an offset, a gather is written as a depth
     compare is, and its helper comes with each 2D and array shape the program
     reads.

     Left out, and refused by name as before: a store of 16-bit data, the
     other gathers, and a gather of a cube (step 131). `image_gather4_l` and
     its form with an offset still give the assumed far depth of step 24.

     **Proof:** unit tests without the game: each access's words against an
     assembler's; the texels of every offset in both address modes, for
     coordinates far outside the image too, against whole-number arithmetic;
     offsets that differ from lane to lane, beside 16-bit coordinates and in
     an array; the layer of a gather; two results to a register and the half
     that is kept; each format's rounding, a tie too; and the refusals. On a
     software adapter in a container, waves of 64 and of 32 lanes leave the
     interpreter's bits for each of these reads, and a read of 16 bits for an
     image of single floats too. Each rule was seen failing when taken out, on
     both sides. The same tests pass on WARP in Windows CI. Not run in the game
     or on a real card.

     **To read from the next run:** no `image_gather4_lz_o`, and no image read
     with `d16`, may be left in the `survey:` lines; and what those programs
     stop at next.

121. Built, the last arithmetic run 82's survey holds, all in compute shaders:
     the sum of doubles `v_add_f64` (216 times) and the conversion to a single
     float `v_cvt_f32_f64` (36), both in the same 5 shaders; the exchange of
     two registers `v_swap_b32` (2 in 1); and the packed 16-bit shifts
     `v_pk_lshlrev_b16` and `v_pk_lshrrev_b16` (1 each, in 1).

     The doubles are worked out on their bits (`double.hlsl`), as single
     floats are, so the host need not have them; a program that holds none has
     none of that text. A sum rounds once, as the mode says of half floats and
     doubles. By which field of the mode the conversion rounds is not
     established, as the two open drivers differ. They agree but where doubles
     round toward zero, so there an inexact one stops by name; the title sets
     that mode only in programs that interpolate half floats, which are no
     compute shaders. A NaN, a denormal and a result at or below the smallest
     normal stop by value, as with single floats. No switch and no new hatch:
     a shader with doubles is counted by `Hatch::ShaderApproximate`, as its
     mode at launch is assumed.

     An exchange writes its source too, which a sample's coordinates and the
     vertex fetch's registers are checked for.

     Left out, and refused by name as before: every other operation of
     doubles, an output modifier or a clamp of these, a packed shift with a
     clamp or of an inline float, the other packed integer opcodes, and
     `global_load_ushort` (step 142).

     **Proof:** unit tests without the game: each instruction's words against
     an assembler's; the interpreter's sum of 50,000 pairs of doubles against
     whole-number arithmetic, each way of rounding; the edges by hand, ties, a
     carry between the dwords, cancelled terms and both ends of the range
     among them; and the refusals. The lowered program agrees with the
     interpreter on those edges and refusals, and on sums of the values the
     test waves hold. On a software adapter in a container, every program of
     the corpus that holds one leaves the interpreter's bits, in whole waves
     of both sizes and in lanes alone. Each rule was seen failing when taken
     out, on both sides. The same tests pass on WARP in Windows CI. Not run in
     the game or on a real card.

     **To read from the next run:** none of these opcodes may be left in the
     `survey:` lines; what those programs stop at next; and the count of the
     stop `a double rounded to a single float while doubles round toward
     zero`, which should stay 0.

122. Built, a view of no resource, Direct3D's null descriptor, by device
     methods 18 and 19. The title makes ten of them at frame 0 of run 334,
     into the heap's indexes 0 to 9: by method 18 a 1D, a 2D, a cube's, a 3D
     and a buffer's, by method 19 a 1D, a 2D, a 2D array's, a 3D and a
     buffer's, all of format 42 and the default mapping. Each was refused, so
     the descriptor kept the link of the title's free list, which the title
     copies into its tables. 60 of the 971 compute programs that run's scene
     asked for have such a link in a slot they declare. It changes the answer
     of 17. 12 have it in an image's slot, where every lane stops as "an image
     the wave was not given", one of them the last temporal pass, program 2185.
     5 have it in a typed buffer's, where a load stops: 591, 1274, 1275, 1276
     and 2681. A raw or structured load through it already read 0.

     **The rule.** A program reads 0 in every channel through a null
     descriptor, its store is discarded, and the size it asks for is 0, its
     levels too (the Direct3D 11.3 specification and Microsoft's page of the
     method, [CREDITS.md](../CREDITS.md)). Of the description only the
     dimension counts, and the mapping, which has to be the default one, as
     another may give a 1 (`Form::null`). The host writes one of five
     descriptors (`NullView`):

     - a buffer's is a V# of no records, so that every index and offset is
       out of range, with the selects x, 0, 0, 0. It has no record's tag, as
       it names no bytes, so a dispatch needs no region for it, a program
       that stores through it is known to write nothing, and it is no
       read-only view that step 118 would refuse;
     - a 1D, 2D, 3D or 2D array texture's is a T# of one texel at address 0
       (`Shape::null`) with a mark in its last dword, the address of
       compression data, which a T# that says it has none gives no meaning to.

     All eight dwords tell a null T# (`null_shape`): eight zero dwords are
     none, nor is a T# of a title's own at address 0.

     **What a wave does through the null T#.** A load, a sample and a gather
     read the one texel, which is 0. A store writes nothing and counts no lane
     order. `image_get_resinfo` compares the T#'s eight dwords with the null
     one's and gives 0. An atomic is refused by name, as the T#'s format is not
     32_UINT (`TEXTURE_FORM`). Direct3D has no rule for the number one with
     `glc` would give back. One without it is refused too, which is stricter
     than Direct3D: its write is discarded, as it is here through a null
     buffer. A wave and the lowered text tell an atomic's T# by its format
     alone, so add that case when a run stops there. A depth compare is
     refused by the same name, though Direct3D gives 0: no program is seen to
     do one. An image an atomic and a store both name is given, and only the
     atomic stops its lanes.

     **The host** gives the program a null view of the shape it declares, in
     the one place that both its declarations name, of floats and of numbers
     (step 114). Such an image has no texture. It marks nothing as a
     placeholder, and a draw or a dispatch that reads it still counts as
     having written its targets and its stored images (`GivenImage::key`). A
     null T# in the place of an image of another shape is refused by name, as
     Direct3D leaves that undefined.

     A view made over a slot now also takes away what was noted of the view
     that was there before by the other method, so a null view over a
     texture's unordered one is no slot unserved, and the reverse. A record of
     the view heap that is a null view is said to be one (`null view`, beside
     `no tag`).

     No switch and no new hatch: each view was refused before and none is
     approximated. Each counts `Hatch::GraphicsNotServed` as every made view
     does. The line that says one was made has a count of its own, 16 for a
     run: the title makes these ten before any other view, and they would use
     up the four lines that methods 18 and 19 each have. Of 28,582 texts of
     the corpus's programs, those of the three with `image_get_resinfo` changed
     and no other. No pinned digest did.

     **Still refused, by name:** a cube's null view (heap index 2), as no T#
     of a cube is made (until step 131); a 1D array's and a multisampled
     one's; another mapping; eight zero dwords as a T#; an atomic and a depth
     compare through a null T#; through a null buffer, an atomic that returns
     a value (`ATOMIC_RETURN`) and a typed store of two channels or more whose
     format is the instruction's (`STORE_SELECT`).

     **Proof:** unit tests without the game: each descriptor against dwords
     written out a second time, and each of its 256 bits changed in turn is no
     null view; each dimension and mapping; each access of each shape reads 0
     and keeps no store; the sizes, and those of a T# at address 0 without the
     mark; what is refused; a table's slot with a null view has its writes
     known, as none, and a replayed dispatch that stores through it stales no
     buffer; the call through the vtable writes the descriptor, tells the GPU
     of no texture, and clears the notes, over a real view and under one; the
     ten take none of the lines a real view's are logged in.
     Each rule was seen failing when taken out, those below too.

     Under Wine, over vkd3d-proton on a software Vulkan adapter: every access
     of the corpus through the null T# of its shape leaves waves of 64 and of
     32 lanes as the interpreter does, and so do the accesses through the null
     buffer; a dispatch stores through a null T# and the image that was in the
     slot keeps its texels, and a load through one reads 0, with no stop and no
     placeholder; a dispatch reads 0 from null buffers and keeps no store. The
     resolver gives a null T# as above and refuses one of another shape. The
     tests of images, those of whole dispatches and draws through the resolver
     and the resolver's own pass there. The new ones pass on WARP in CI as
     well. Not run in the game or on a real card.

     **To read from the next run:** at frame 0 nine lines of a view made that
     hold `null view of` a shape or a buffer, and one refused call of method
     18, with "no resource" and dimension 9 (ten and none since step 131);
     after them four lines of real views by each of methods 18 and 19; no
     `resolve:` line of an image not given whose T# came from heap index 0 to
     9 (from 2 neither, since step 131); what program 2185 stops at next, if
     at anything; a stop of "an image descriptor other than an image of the
     instruction's shape" in a program with an image's atomic or a depth
     compare, which may be of a null view.

123. Built, a table of learned commits for wide compute entries. The cull
     programs (653, 654, 655, 657 and 659 of run 334) load through buffer
     descriptors they read from the view heap at an index out of their
     data, so no table and no root constant names the buffer, and it lies
     in one of many small commits, each a view of its own over the page
     pool. Step 56 learns such a commit from a stop, but kept four a
     program and gave each one of the eight regions. The four programs
     needed about a hundred: in run 334 stops taught a commit in place of
     an older one 5,019 times, and 16 times in a free place. A stopped cull
     leaves the arguments of its mesh draws stale: 1,249,121 indirect mesh
     draws were refused so, 742,117 of them behind a stopped wave first.

     **The rule.** A program keeps up to 256 commits its stops named
     (`LEARNED_COMMITS_MOST`), the oldest replaced past them. Its wide entry
     reads them through a table of 256 raw views after its eight regions, for
     reading alone: a load no region gives, dword-aligned and with a high half
     other than 0, is looked up in the table, sorted by base, in eight halving
     steps, and read when it lies inside the one commit found. Any other stops
     the wave and is reported, as before. The host looks for the descriptor of
     an image the program names as the waves do: in the regions, then in the
     table's commits, and a 32-bit address in the regions alone. The launch
     block of a wide entry holds after the groups in x and y the count, 0 with
     none, then each commit's base and dwords; an entry of three regions and
     every graphics entry keep their text, their block and their pinned
     digests. The wide entry's text grew, so its one pinned digest moved, and
     each wide entry is compiled again once. A dispatch of three regions or
     fewer takes the wide entry too when its table holds a commit
     (`entry_regions`), as the default entry has none.

     The table is made at the dispatch, once, after its last region is given:
     from the commits held now, each opened as a draw's regions are. One the
     title freed is forgotten, and one it mapped again is read as it is now;
     nothing frees or maps one before the GPU has read it, as for a region. A
     commit that a region holds is not in the table. One that shares a page of
     the pool with a region is not either, as the waves may write that region:
     it takes a region as before this step, looked for before the heap records'
     walk and once more after it, for the regions the walk gave. Where none is
     free, or only a region given in that last look lies over its page, it is
     left out, which is said once a commit. So no buffer is bound for writing
     and for reading over the same bytes in one dispatch. One of 2^27 dwords or
     more, past what one view holds, takes a region too. A view of a pool page
     is read where the page lies in the twin of its chunk, when the pool is
     kept in card memory (step 67.11). A later dispatch of the list that writes
     a commit the table read splits the list first, as it does after a draw's
     reads.

     The views lie in the image heap, from the same count as the tables of
     images. With no room there the dispatch is refused
     (`ArgumentsRefusal::ImageHeap`), logged and counted as one whose images
     find none; no view is written over before the GPU has run the execute. The
     part of a table without a commit holds no view, which takes resource
     binding tier 2 or more.

     A miss inside a commit of the table would be a fault of ours. It is
     told as `inside learned commit 0x..+0x.. given` and teaches nothing.
     The headers the waves search are made from the list that the report is
     judged against.

     Only DXC takes such an array of buffers, and every entry goes to it by
     default. The table and its lookup stand under
     `#if __SHADER_TARGET_MAJOR >= 6`, so FXC still compiles the same text
     without them. The host keeps with a wide entry which of them compiled it
     (`Pipeline::reads_learned`): for an FXC one it makes no table, keeps four
     commits a program and gives each as a region, as before this step.

     An indirect mesh read says whether its counts were read after GPU
     work, and those have 32 log lines of their own: run 334 spent all 32
     in one frame on counts the CPU wrote.

     **What is newly refused:** a store or an atomic into a learned commit
     that the table holds. Before, up to four learned commits were regions,
     which a wave may write; now only those that take a region are. A wide
     program that stores to a commit only its data names, learned from a
     load there, could run before and now stops at every dispatch: a store not
     given is not reported, so it teaches nothing. The culls store only to
     buffers that their table slots name.

     **What stays refused:** an address with a high half of 0, which names no
     one commit; one in no held commit; a load not dword-aligned; and the
     loads of default entries and, until step 134, of mesh, vertex and pixel
     waves, which learn nothing. The first dispatch that meets a new commit
     still stops, and each stopped dispatch teaches one. No new switch:
     `ANACONDA_LEARNED_REGIONS_NOT_GIVEN` gives no table either. No new hatch:
     each report that teaches counts `RegionLearnedFromStop`.

     **Cost.** On two synthetic wide entries the design compiled with DXC
     the table took the code from 157,912 to 177,568 bytes and the compile
     from 1.68 to 2.05 s, and with 95 loads from 882,244 to 1,015,428 bytes
     and from 47.3 to 53.0 s. On the replay thread each dispatch opens its
     commits and makes its views anew. That time is logged beside its
     walk's in the learned totals, `tables N of V views, made in T us,
     longest L us, beside walks of W us`; nothing waits on the GPU for it.
     Not measured in the game: the walk took 73 us a dispatch in run 334,
     and a hundred commits may take several times that. If so, keep a
     program's views for the execute. Each commit also adds 12 bytes to every
     pass's launch block, which is 640 bytes with at most one (624 with none
     until step 134) and 3,696 with 256, in the 8 MiB ring of step 82.

     **Proof:** unit tested without the game: the 257th commit, the fifth where
     the entry has no table, the order, the commits freed, too large, held by a
     region or over its pool page, the walk's regions, a miss inside a commit
     of the table, the choice of entry, the block, the guard, and the lines. On
     a software adapter in a container, with DXC: a dispatch whose loads walk
     twelve commits stops at each in turn and then runs whole with the right
     sum; a commit's first and last dword are read, and a load past its end or
     with a high half of 0 stops; a dispatch that writes a commit the table
     read splits the list once, and the next reads the new bytes; a commit
     freed stops the wave, and one mapped again gives its new bytes; a view
     over a region's pool page takes a region, also where the walk gave that
     region; a view is read at its page of its chunk's twin, and after a write
     through another view of the page in the same list gives the bytes written;
     and a full image heap refuses the table. With FXC, a dispatch is given the
     commit it missed as a region. That adapter reads an address all lanes
     share also in a branch no lane took, so an entry DXC made faults there at
     a region not given, before this step too: one line of the wide entry's
     text was changed for these runs. Each of these was seen failing with its
     rule taken out, but that a commit mapped again is opened anew, which that
     adapter cannot show: two heaps over one address read the same bytes. No
     test has an image whose descriptor lies in a learned commit, a learned
     commit that does not open, or the log lines of indirect mesh reads after
     GPU work. On WARP in CI the six tests of the table with DXC pass, with the
     entry's text as it is. Not run in the game or on a real card.

     **To read from the next run:** `replaced` near 0 and `learned` level after
     the first seconds (if `replaced` grows, 256 is too few); then no new `a
     wave was not given` line for 653, 654, 655 and 657, and `no stop reached`
     for each; `MeshIndirectStale` growing by almost nothing once 656, 658 and
     659 are made, with no stopped wave among its first stalers; indirect mesh
     reads `after GPU work` with counts that are not 0; any wide program whose
     stop lines now name a store to memory it was not given; no `inside learned
     commit` line; the twins of pool pages and their bytes, 200 to 320 MiB more
     at a guess, not the title heaps; `list splits`, 4 in run 334; the tables'
     time beside the walks'; any compute dispatch refused as `the launch ring
     has no room`; and, for the compute dispatches, the reason in
     program 1275's entry line past its `v_permlanex16_b32`.

124. Built, the image writes of pixel shaders, which step 114 left out. Run
     82's survey has `image_store` 42 times in 17 of its 1,669 pixel shaders,
     `image_atomic_umax` 14 times in 5, `_umin` 4 in 4, `_add` 4 in 4, on a 3D
     image, and `_or` once; none of the atomics returns what was there.

     They run by the rules of §11.10, each pixel for itself: in the form of one
     lane, and in a quad's wave, where each of the quad's pixels makes its own
     lane's writes alone (§11.7). The pixel entry has the registers and the
     table of stored images a compute entry has, over two more root signatures;
     the draw's textures are found, opened and counted as written by the code
     that did it for a dispatch. The text of a program that writes no image is
     the same as before. No switch.

     One assumption, counted by `Hatch::PixelStoreDepthAssumed`: where a depth,
     stencil or depth bounds test may reject a pixel, its writes are kept, as
     the host tests after the program. The console may test before it: the
     dword at +0x18c of the pixel's record looks like the register that says so
     (0x10, early, in each of the few records read), but that is not
     established, and the host follows nothing there.

     Left out, and refused by name: a pixel program's buffer writes, in at most
     6 of those shaders (run since step 138); an image atomic that returns; an image one program
     both reads and writes, of which a pixel's reads run, as before; a write
     while a helper lane is active; every write of a vertex or mesh program; a
     rectangle list whose pixels write an image, in wireframe, with
     conservative rasterization or with several samples a pixel, as the host
     draws it as two triangles and would run a pixel on their shared edge
     twice; and a draw with no colour and no depth target, which is not made at
     all whatever its pixels write. The survey (§10) runs each program as a
     whole wave with read-only memory, so it still lists these writes among a
     pixel's stops.

     **Proof:** unit tests without the game: both refusals and what each program
     of them leaves; the images a pixel's program names; which tests may reject
     a pixel; which rectangle lists are refused; the count; and that the packing
     check (§6) sees a write that differs alone. On a software adapter in a
     container, each store and atomic of steps 84, 102 and 114 and a 3D
     `image_atomic_add`, each atomic that returns also as one that does not, and
     each store through a null view (step 122), run as a pixel's lane and as a
     quad's wave with all, some and none of its pixels covered, in both wave
     sizes, leaves the interpreter's bits and its images; drawn pixels leave
     theirs, each once, a discarded one and one that stops later too, whole
     quads and ones the triangle's edge cuts; and through the resolver a narrow
     draw and a mesh draw store and count, one given a list of regions stores,
     and a later dispatch reads it. Each rule was seen failing when taken out,
     but three: the wait after a draw, which no software adapter needs; that a
     draw's store is no read of its image, as every draw counts a placeholder
     today (a dispatch's was seen); and that the draw probe passes over the
     images a pixel stores to, as no test probes. One test needs WARP: that the
     adapter in the container covers a pixel Direct3D says it does not (step 91)
     lets a write with a helper active run there. Run on WARP in CI, where all
     pass. Not run in the game or on a real card.

     **To read from the next run:** the count of `PixelStoreDepthAssumed`; the
     12 values the dword at +0x18c takes, each against whether its program
     discards, gives its depth or writes an image, which would settle it; the
     count of the stop `a memory write by lanes while a lane the wave does not
     hold is active`; and how many draws are refused for having no target.

125. Built, a barrier state for each mip, slice and plane of a texture. The
     host kept one state for a whole texture, so it refused every barrier
     record on part of one (`Unresolved::Range`) and left the whole texture out
     of step. Run 334 refused 99,678 records so and left 244 textures out of
     step for it: 208 depth arrays of three or six slices, the main depth,
     whose depth and stencil planes are moved apart, three colour chains of 12
     mips and others. It also refused 69,811 draws because a target was out of
     step. How many of them were for these textures the log does not say.

     A record names a run of mips, of slices and of planes, or one subresource
     by its number, or all of them, as Direct3D's own record does. To know
     which numbers those are, the host writes the texture's counts of mips,
     slices and planes into the padding of the record it copies. Each
     subresource then has a state of its own in the two places that had one for
     a resource: the headless list of what is out of step (`Stale`) and the
     host textures' states (`DrawResolver`). A refused record leaves out of
     step only what it names, and a draw or a clear asks only for the mip,
     slices and planes of its target, a depth clear only for the planes it
     clears. The host makes one barrier of the whole texture where every
     subresource moves alike, and else one for each that moves. A shader's
     image is given when each level and slice its T# names is in the state the
     program needs; its log line names the first that is not.

     A record that took a texture back to the layout it had before a refused
     one used to put it back in step with the host unasked, as if the host's
     were in that layout. A subresource that no record had named before need
     not be: it starts where its texture's first use needs it. So that record
     too is now made from the state the host holds, and moves only what is not
     in the one it wants.

     The title moves the slices of an array apart before the first draw has the
     host make the texture, and Direct3D makes a texture in one state. So it is
     made in the state its first use needs, and the moves of the other
     subresources are owed: they are recorded before anything else in the next
     host list (`Resolve::owed`).

     **What stays refused:** a range past the texture's end or of nothing, by
     `Range`; a layout with no host state, a depth texture into unordered
     access, and a texture whose format the host makes without it, each now for
     the subresources named alone; and a record for other counts than the
     host's texture has, by `Resource`. A record refused by `Range` may have
     meant any subresource, so it leaves the whole texture out of step, in a
     layout not known, which the log prints as 0xffffffff, until a later record
     moves it. No new switch and no new hatch: `BarrierFromHostState` also
     counts a partial record now, and one back to the layout before a refused
     one.

     **Limits.** The layout the title makes a resource in is not known where
     the host makes its texture, so a subresource that no record named starts
     in the state of the texture's first use. A shader that reads it in another
     state is refused, and so is a copy from or onto it. A draw to it is right
     unless a store, or a copy since step 128, had the texture made first: then
     it starts in unordered access or as a copy's destination, and nothing
     checks a target's state. None of run 334's textures is known to be used
     so; three could be by their flags, and no copy it logged is known to go
     onto a target. A record into unordered access still marks the
     whole texture as not written, so reads of a chain made level by level may
     be counted as a placeholder's too often. A group of 1,024 records (run
     183) is still 1,024 calls to the host. The planes of video formats are not
     counted. A resource with host textures of two descriptions or kinds takes
     no record, as before, and now stays out of step from the first refused
     one on, so no draw into it is made after that. Run 334's log shows no
     resource with a second texture.

     **Proof:** unit tested without the game: the counts, the three forms of a
     range and its ends, the one barrier or several, and for each rule of
     `Stale` that it holds for the subresources named and no others. On a
     software adapter in a container: down a chain each draw reads the mip
     level the draw before it drew, and each dispatch the one the dispatch
     before it stored; one slice of a depth array is drawn while another is
     read; a draw writes the stencil plane while its pixels read the depth
     plane; after a record of the whole every level is read; what a texture is
     owed is recorded in the next list and before a read-back; a record for
     other counts is refused; a resource of two textures has no state and
     takes none; a slice that no record had named is moved from where its
     texture started; and only the levels and the slices a T# names are asked,
     every face of a cube's. Each was seen
     failing with its rule taken out, the draws and dispatches with every
     partial record refused as before. No such adapter shows a wrong state: it
     draws the same pixels. That each host barrier names the right subresource
     and the state it is in, and that a copy out of a texture moves only the
     subresource it copies, is left to one test with Direct3D's debug layer,
     `records_on_parts_give_no_message_of_the_debug_layer`. It needs the
     Graphics Tools of a Windows machine, is ignored by default and was not
     run: run it there before this step is called proven. The other tests pass
     on WARP in Windows CI. Not run in the game or on a real card.

     **To read from the next run:** `Range` among the refused records, which
     should be 0. If it is not, the out-of-step lines now end with the range's
     six words and the texture's counts, and show a form not taken here. The
     records made should rise by 143 a frame at least and the draws refused for
     `Barrier` fall among the draws not refused `Marked`: steps 81 and 126 let
     draws reach this check that a mark refused before, so the count by itself
     may rise. The records refused for it, 526,620 in run 334, should fall
     and `BarrierFromHostState` rise, as one back to the layout before a
     refused one moves from the first count to the second. Then whether the 208
     depth arrays get host textures, and any line `its texture is in state`,
     with its level and slice: a state this step has wrong would show there.

126. Built, the title's occlusion queries: list slots 28, `BeginQuery`, 29,
     `EndQuery`, and 30, `ResolveQueryData`, the PC's slots 52 to 54. None was
     served, so each call marked its list and every later draw and dispatch on
     it was refused. Run 334 made such calls from frame 4224 on, on a list of
     the scene. They do not show in its count of marked draws (slot 61 marked
     220,403 of 244,028), as an earlier call had marked that list; with slot 61
     served (step 81), slot 28 is likely the next first mark there (inferred:
     why 28 and 29 never were one is not known).

     Run 334 shows four occlusion heaps of 2,460 queries, each made with a
     buffer of 19,680 bytes, 8 a result. The queries overlap, and the title
     resolves them from query 0 on in another list. Read from its code in run
     76: its CPU copies a buffer three frames later and checks only that the
     query was issued; a query with no result keeps 0xffffffff, and its
     visibility callbacks are skipped for it. Inferred, not read: a count of 0
     hides the object, and so, as the buffers never changed from the 0 they
     were made with, every object it asked about was hidden.

     The rule: a query counts for real, on the host's own query heap. A D3D12
     query must end in the list it began in, and replay cuts its lists (steps
     82 and 111), so a query of the title is counted in parts: one host query
     for each host list its draws went to, begun before the first of them there
     and ended with the title's query or with the list. Their sum is the count
     one query over the same draws gives. The resolve itself records nothing:
     its buffer lies in host memory that no GPU heap covers, so the CPU writes
     the sums there once the GPU has run the execute, with the title's value
     writes and before its signals. The buffer is marked as one written out of
     order with replay, as a list copy's is (step 6), so no indirect argument
     is read from it.

     The title has more than one queue, and the replayer gives the results of
     its last execute, so a second execute waits until the first has taken
     them. A resolve whose buffer the title has released since, or whose object
     is now another buffer's, writes nothing.

     A count the host does not know is written as 0xffffffff, the title's own
     value for no result, and counted by `Hatch::QueryResultUnknown`, one a
     result: a draw of the query was refused, or reached a shader stop (step
     136); an indirect count in it may be old (below); the list was marked
     before the query's end; the query was not ended, or begun twice; its list
     was never executed; or the host had no query left, which is logged once,
     or refused the execute. A GPU that fails after it took the execute leaves
     the counts not known too, which the log says and no hatch counts: nothing
     is replayed after it. That the callbacks' skip leaves the object shown is
     inferred, not seen in a run.

     An indirect mesh dispatch whose count reads 0 draws nothing and is not
     refused, but that 0 may be an old one: run 334 read 983,632 mesh counts
     as 0 and made 20,561 draws. A query is not known when one of its
     dispatches read a 0 assumed to be the CPU's, or a count past work that may
     have written it (`Hatch::MeshIndirectAssumed`, `ComputePartialWriter`,
     `IndirectUnseenPastUnknown`, `IndirectSeenPastUnknown`; run 334 counted
     1,127,176 of the last, both kinds of dispatch). Whether the queries' draws
     are such dispatches is not known; if they are, few counts will be known.

     None of the three slots marks its list any more, served or not, as the
     draws are right without the query. Refused by name, so logged and
     counted: another type of query or heap (the title makes a pipeline
     statistics heap of 4 that no logged call uses), a query or a range outside
     its heap, and a resolve to title memory, past its buffer or to an offset
     that is no multiple of 8. No switch.

     What a count is not: a draw made over contents the host does not carry
     counts as it is (`Hatch::PlaceholderTexture`, which every made draw counts
     today). A draw whose shader stops leaves its query not known since step
     136. But an indirect count is not doubted that a refused draw, or a vertex
     or a pixel that stopped, was to store: nothing marks what such a store
     would have written (step 130, "Not followed"), so an old count is read as good, and a
     query over the mesh dispatch of an old 0 that a barrier ordered is a known
     0.

     **Proof:** unit tested without the game: which heaps, queries and ranges
     are taken; the sum over cut lists; overlapping queries; each way a count
     is not known, and its value; the order of the results, the writes and the
     signals; the bytes named to a free; a buffer released before the execute,
     or whose object is another's, and that the next resolve keeps its own
     results; two threads' executes; the buffer's mark; that a refused call
     marks nothing; and what a reset counts. On a software adapter in a
     container: two overlapping queries over 20 and 16 samples whose draws go
     to two host lists, a query over a refused draw, one whose draws pass no
     sample, one never begun, one begun again in the next execute, a count
     asked for before the GPU ran, more counts than the host has queries, and a
     query over a mesh draw. Each was seen failing with its rule taken out. They
     pass on WARP in Windows CI too. Not run in the game or on a real card.

     **To read from the next run:** no `Marked by list slot` entry for 28, 29
     or 30, and which slot marks these lists next; the `query resolve` lines,
     which say how many results were counted, how many of those are 0, the
     most samples, and how many were not known for a shader stop (step 136);
     and `QueryResultUnknown`, which falls as more of the queries' draws are
     made and fewer of them stop. If nearly every counted result is 0 while
     the scene's draws are made, the queries' own draws are wrong, and not for
     a stop.

127. Built, a dispatch is given a region for each held commit that a buffer its
     table slots name runs through, as a draw is since steps 86 and 93.
     **Why:** in run 334, 20 compute programs were refused `Memory` with
     `Straddles`: the commit at the buffer's first byte did not hold all of it.
     14 of them, about 497 dispatches a frame, name the same buffer of
     0xae00000 bytes, which lies in three commits side by side (0x1b00000,
     0x2f00000 and 0x6400000 bytes), and may write it.

     **The rule.** `dispatch_regions` walks the buffer's bytes as
     `table_regions` walks a table's, in one function (`give_span`): a byte
     that a given region holds moves on to that region's end, and at any other
     the commit there is opened and given, in order. So a commit given before,
     for a table or another buffer, is not opened twice, wherever in the buffer
     it lies. A held commit is one heap and one host buffer, so two of them
     cannot be one region; the wave picks the region dword by dword, and no
     dword lies in two, as commits start at multiples of 64 KiB. A program that
     needs more than three regions asks for its wide entry as before (step 46).
     A buffer of no bytes takes no region.

     A buffer based below 4 GiB is walked too, and each piece of it is checked
     against the regions given before the one that holds it: one of those that
     would answer its low half refuses it (`BufferShadowed`), as before. A
     draw's buffers based below 4 GiB go through the same function (step 86)
     and are given their commits by the same rule.

     **What writing it needs was there**, a region at a time, as a view heap
     record's buffer over two commits is given to a dispatch since step 52. The
     host splits its list before a dispatch that writes any region a draw in
     the list read, puts a barrier on each after every dispatch, and opens each
     to write, which takes its card memory twin (step 67) or its pool chunk's
     away. All of these go by the commit, not by the buffer, so two buffers
     over the same bytes meet on the same one. What a refused dispatch leaves
     stale goes by the bytes of its views. The commits of step 123's table
     leave out every region given, these too.

     **What stays refused:** a buffer that runs on into no held commit, or into
     one that cannot be opened (`Straddles`, whose line now names the byte and
     why); and one whose commits do not fit in the eight regions with the rest
     (`PastMost`, whose line now says that the buffer `is not whole in` the
     regions, as some may hold a part of it). The other six programs of run 334
     start in commits of 64 KiB and need more than eight. A dispatch refused so
     has by then opened up to eight commits to write, where it opened one
     before, and each of them that is a view of pool pages keeps its chunk of
     2 MiB in system RAM for the run. One of the six had no wide entry in that
     run and will now have one compiled, and be refused on it. As before, two
     views of one pool page are two host buffers, and a barrier names the one
     written. No switch, and no new hatch, as nothing is skipped or
     approximated.

     **Proof:** unit tested without the game: a buffer from inside the first of
     three commits to inside the third given each, in order; each of the three
     given before, and not opened again; one commit past the most, which asks
     for the wide entry; one that runs into a gap, refused by its byte; a
     buffer below 4 GiB over two commits, given both, and refused only when a
     region before one of them would answer that one's part of it, for a
     dispatch and for a draw; a buffer of no bytes; the line; and a table whose
     region would serve the heap's bytes, refused for that though it runs on
     past the most. On a software adapter in a container, with FXC: a dispatch
     stores through a buffer over two commits, one record lying over the
     boundary, and over three, on the wide entry, in all of them and with a
     record over each boundary, with no stop and no other byte changed, and is
     refused when the buffer runs on past the last; a mesh draw that read the
     second commit through another buffer puts such a dispatch in a list of its
     own, a dispatch after it in one list adds to what it stored, and the draw
     after both draws as before. Each rule was taken out in turn and a test
     seen failing. That adapter cannot show a missing barrier, and no test
     writes such a buffer with twins on or in the title's page pool. The same
     tests pass on WARP in Windows CI. Not run in the game or on a real card,
     so its cost is not measured.

     **To read from the next run:** `first made dispatch` for the 14 programs,
     with the three commits among its regions, or a `PastMost` line that names
     a later slot of theirs: that all their buffers fit in eight regions is
     read from a program with the same kind of table, not seen; any `runs on
     past the regions given for it` line, with its reason; the `Memory`
     refusals of those programs, about 497 a frame in run 334 (the total may
     hide the fall: a program that steps 131 to 133 no longer refuse may be
     refused `Memory` next); the count of list splits, 4 in run 334, which steps
     123 and 125 may raise too; the pool chunks kept as `GPU-written`, 65 in
     run 334, and `ShaderStopped`, which the storing draws of step 130 may
     raise too.

128. Built, the title's copies between textures: list slots 86,
     `CopyResource`, and 85, `CopyTextureRegion`, the PC's slots 17 and 16.
     Neither was served, so each call marked its list. At the end of run 334
     slot 86 was the mark of 9,354 refused draws and 1,145 dispatches, and
     slot 85 of 99 and 1,115. What they copied was lost too, and no count
     said so.

     Run 334 logged 8 calls of each, and runs 327, 329 and 330 the same ones.
     Slot 86 copies a whole resource: three render targets of 2560x1440, one
     level, formats 0x1d, 0x1c and 0x1c, each onto a texture last seen in the
     shader read layout, and, three times to and fro, two textures of which
     one is 256x256 in format 0x2a. Slot 85 copies subresources 0 to 7 of one
     texture onto the same of another, each whole. The log does not say what
     the destinations are, nor the textures of two more slot 86 calls, nor
     which barriers stand around any of them.

     The rule: a copy into a texture is made in command order between the
     host's own textures, `CopyResource` for all of it and
     `CopyTextureRegion` for one subresource. The list keeps what both
     resources are, as it does for a target. Nothing is moved for the copy:
     each subresource it copies from must be in the copy source state (layout
     7, or the read layout 0x13, which has it) and each it copies onto in the
     copy destination state (layout 8), where the title's own barriers put
     them (step 125 keeps a state for each). Where the others are does not
     matter, so a copy of one level is made while another is a target, and
     one from a slice of a texture onto another slice of the same.

     The destination's texture is made when it has none. The source's is not:
     nothing the host made wrote it, so the host holds none of its texels. The
     title's memory may, where the title laid the texture there itself (steps
     89 and 139), but no copy is made from there. What is known of the texels
     goes with them: each level of the destination is then written if the
     source's was, and otherwise a placeholder's, also where a draw had
     written it before. None is written where the title viewed the source's
     address itself (method 70) since the host last wrote there: the copy takes
     the host's texels, and the title's own may stand there (step 139). A T# at
     the destination's address means the destination from then on, until
     something else comes there (step 139).

     Refused by name, and logged with the size and format of both: a box, an
     offset or rows in a buffer; two resources that differ in dimension, in
     samples or in the size of what is copied; formats of two families; a
     depth texture with another, or one subresource of one; a texture, or a
     subresource of one, onto itself; a subresource out of range or of a
     second plane (all `Unresolved::CopyForm`); a source with no host texture
     (`CopySource`, or `CopySourceAtAddress` where the title viewed the
     source's address with no resource object, by method 70, so that its
     texels are likely the bytes there); a subresource copied from or onto
     that is out of step or in another state (`Barrier`); and a copy after a
     mark (`Marked`), as the lost call may have written its source.

     A refused copy does not mark its list. It sets no state, so the work
     after it is right but for what reads the destination, and that is taken
     as not written, so a draw or dispatch that samples it counts
     `Hatch::PlaceholderTexture`. That holds too where the title made no view
     of the destination and viewed its memory by the address alone: a T# there
     is given the destination, not the older bytes, until the title views the
     address again. From then on it is given those bytes, which lack the copy,
     and the read still counts (step 139). As every made draw counts that one
     today, the copy itself counts `Hatch::CopySkipped`, in a list that is
     reset unexecuted too. A copy into a buffer, or to or from what is no live
     resource, still marks: nothing else would say that its bytes are missing.
     No switch.

     Slot 85's source in run 334 has a barrier that names a part of it. Step
     125 applies it, so those copies should be made. What stays: a clear does
     not count as a write, so a copy of a texture only cleared is taken as a
     placeholder's; and a copy whose source's texels lie in title memory alone
     is refused, and they are lost to its destination.

     **Proof:** unit tested without the game: which calls are recorded and
     which mark; the offset, box and location forms; each refusal above and
     the order of those replay gives; the levels a copy names, of arrays and
     3D textures too, and the subresources, of both planes of a depth texture;
     that only those it copies must be in step; which copies get a line in the
     log and what it says; and the counts, a reset's among them. On a software
     adapter in a container: a whole copy of two levels, a copy of one level
     into a smaller texture and the texels of both read back; one of a level
     and one of a slice onto another of its texture, while the rest is in
     other states, and their texels; the states, and that what the destination
     is owed is recorded before the copy; the levels written and not, also
     after a view of the source's address; unordered access for a destination
     made by a copy, where the title allows it; the texture an address means,
     after a refused copy too, of one slice and of an array; and the two
     reasons for a source with no host texture.
     Each of these was seen failing with its rule taken out. Not tested: the
     log's totals by reason. The same tests pass on WARP in Windows CI. Not run
     in the game or on a real card.

     **To read from the next run:** the `Marked by list slot` entries for 85
     and 86: one that remains is a copy into a buffer, or to or from what is
     no live resource, as the log does not say what two of slot 86's calls
     copy. The `a texture copy made` and `a texture copy refused as` lines
     give two textures once for each thing that became of a copy between them,
     not once a level, up to 64 lines for each slot, with what both are, and
     so settle whether the destinations are of the source's size. One refused
     as `Barrier` gives the states of what is copied on each side, where a copy
     needs ones with 0x800 in them for its source and 0x400 for its
     destination: so it says in which layout the title copies, if not in 7 and
     8. One refused as `CopySourceAtAddress` says that a copy's source has to
     be loaded from title memory. A texture out of step has a line of its own.
     And `texture copies refused so far`, by reason.

129. Built, what the log says of refused work in a first scene run. Several
     bounded lines of run 334 were used up before its scene or early in it, so
     that a run would not say what to build next. Only the log changes: what is
     made and what is refused, and every hatch count, are as before.

     **Dispatches.** Each program's first eight refused dispatches were logged,
     whatever the reason. 944 of 982 programs used all eight up, 209 of them
     only on a pipeline still compiling, and the 23 programs with a `Memory`
     refusal have no line of such a dispatch. The eight are now of each program
     and reason, so step 118's rule of its own for `ComputeStoreReadOnly` is
     gone. The queue still reads tables for the lines by program alone, as it
     cannot know the reason yet. The tables of every dispatch that is not after
     a mark are read anyway (step 18), so the line of a later reason lacks them
     only after a mark. It may say that its buffers were not checked.

     **Draws refused before the host is asked.** Run 334 refused 2,097,154
     draws. The host names the ones it refuses. One refused after a mark, for a
     stale count, for its state or for a target out of step was only counted.
     Replay now shows each to the host (`Host::refused_draw`), which logs it
     once for each description, reason and set of targets (`FirstDraws`), a
     target by its resource, mip and first slice. The line has the targets'
     formats and sizes and the mips and slices drawn to (`slices 2+1` is one
     from slice 2 on), with `no view` for one bound without a view, the call,
     and after a mark every list slot that marked before it. `State` stands for eight gaps, so the
     line names the one found, such as a sample mask with its value. Each of
     the 105 shadow pipelines may draw into 208 maps, so only the first four
     sets of a description and reason are logged, and 4,096 lines a run.

     **Marks.** A recording kept its first mark only, so the totals named one
     slot for a list with several. It now keeps the first mark of each slot,
     and a refused draw, dispatch or texture copy counts at every slot that
     marked before it.
     The counts of `Marked by list slot` may so add up to more than the
     refusals: a slot's count is the work that waits for it, perhaps among
     others.

     **Indirect mesh draws and unknown writers.** The 32 lines of the first
     went to four draws of each arguments buffer, 20 of them to draws that were
     read and made, and 12 lines named five descriptions. Now the first refused
     one of each description is logged, 256 a run. The queue reads the tables
     before it is known which draws are refused, so it reads those of the first
     four of each description that may be. A line has no tables when four such
     draws of its description came before it. How often is not known: of run
     334's draws that were read, the log names the first 32, of three
     descriptions, and none of those is among the five refused. An unknown
     writer was already logged once for each program and reason, but the 256
     lines were used up about 4,000 lines into the scene, with 467 programs
     still to come. The bound is now 1,024.

     **Stops.** A stop for a modifier, an operand or the form of an image
     instruction now has the instruction's words after its text, in the line of
     a wave that stopped and in the line of an entry, which shows the first
     such instruction of each name. The text has no name for some bits: a
     `v_permlanex16_b32` refused for one of op_sel's two high bits reads as one
     that is served. A pointer load stops a wave whose pointer is not a
     canonical address. That was named `operand not modelled`, as a form is, in
     the line of every entry with a served load. It now has a reason of its
     own (`LOAD_POINTER`), and such a load shows its name and count alone.

     **Left out.** What a refused or partial barrier names is in the lines of
     step 125, which keeps a state by subresource. No lines were added for
     a list's marks: each list slot already has eight of its own, and the 64
     that run 334 used up early are of buffers marked GPU-written, not of
     lists. No switch and no new hatch.

     Run 334 would have had about 1,500 to 3,500 more lines, of 394,762, by a
     count of its programs, descriptions and reasons. That is a guess. The
     bounds allow about 8,700: 4,096 of draws, 244 more of mesh draws, 768 more
     of unknown writers, and about 3,600 of dispatches if each of the 372
     programs that used their eight up on stale counts met one more reason. The
     dispatches have no bound for a run, as before, only the eight.

     **Proof:** unit tested without the game: a program's first eight of one
     reason, then of the next; a recording with three marks at two slots;
     draws, a mesh draw and a direct and an indirect dispatch counted at each
     slot before them and not at one after; the line of a draw refused at each
     place replay refuses one, with a colour and a depth target without a view
     and with the gap of each kind of draw refused for its state, and no line
     of one that is made or that the host refuses; one line for each
     description, reason, set of colour targets and depth target, none past
     four sets and none past the bound of a run; the first refused mesh draw of
     each description after one that was made, and the bound of a run; the
     tables the queue reads for the first four; the words of a modifier's and
     an operand's stop in the interpreter; and the line of an entry with two
     permlanes, an image sample of another form, and a served pointer load and
     an opcode that is not served, which have no words. Each rule was taken out
     in turn and a test seen failing. The change of the 256 to 1,024 has no
     test. The graphics tests of the resolver ran on a software adapter in a
     container, with FXC and DXC, and the new line of a refused mesh draw was
     read in the output of one; no test checks what the host prints. To look a
     refused draw up took 0.1 to 0.3 microseconds there with one target, and
     0.6 with six colour targets and a depth target, on a busy machine. Run 334
     refused about 2,500 such draws a frame late in the run, so this costs a
     frame up to 1.4 ms until a run's 4,096 lines are used up. The same tests
     pass on WARP in Windows CI. Not run in the game.

     **To read from the next run:** `a draw refused before the host`, by
     reason: which passes wait for a mark, a barrier or a count, and which
     list slots stand before the scene's draws; `a dispatch refused as Memory`
     and the other reasons that come after `PipelineCompiling`; the words of
     each `v_permlanex16_b32` and image instruction in a `stops at:` line; and
     the number of lines in all.

130. Built, the buffer stores of vertex programs. Run 334 made no host
     pipeline for 449 descriptions whose pixel reads an attribute the vertex
     entry does not link: that entry stops before its exports. They come from
     224 vertex programs, each with one `buffer_store_dword`, and for 343 of
     the 449 that store is the one thing that stops it.

     **The entry.** A vertex entry is lowered as before. Only when a store
     stops it there is it lowered again to store
     (`container::vertex_entry`, `LaneLaunch::stores`), so the text of every
     other entry is the same as before. That form reads eight regions whatever
     its rows name (step 93), and may write one of them, which its launch block
     names after its regions (`give_written`). It writes that one
     through a buffer of its own (u8; u1 before step 138), and reads it through the same buffer, so
     a vertex loads back what it stored (`regions_stored.hlsl`, a part of
     `region_load` since step 137). An address is
     answered by the same region as in a load; when that is not the region it
     may write, the store stops by name. Only stores of whole dwords run
     (`store::VERTEX_WRITE`).

     **Which region.** The base of the store's V# is followed back to the
     launch as a T#'s address is (step 110, `ImageSources::buffer`). The host
     works it out for each draw (`resolve::written_base`), also through a buffer
     the draw's rows name, opens the commit that holds it to write, and gives
     the draw that region before those of the buffers its rows name, as the
     regions may run out. The buffers based below 4 GiB alone come first, and
     since step 141 the vertex buffers of a draw that fetches from several,
     each of which may take several regions (step 127): if they fill the eight,
     the vertices are given none to store to. It is opened as a
     second buffer over the same heap (`TitleMemory::writer`), because the draw
     may read the region too, in its other stages or as its index buffer, and
     one Direct3D resource cannot be in both states. Each storing draw waits
     for what used the memory before it, and what comes after waits for the
     draw, so the list is not split for it. A V# the host made read only, one
     whose last view the host did not serve, and one in no held commit give no
     region; so does one that a select or a sum made, when any descriptor it
     may come from is such a one. The draw is then made all the same, says so
     once a description, and only the vertices that reach the store stop.

     **An indirect argument** in a region such a draw was given is read only
     after the draw has run, as one that a dispatch wrote is. Replay's own
     account of who wrote an argument still knows dispatches alone, so it is
     the host that waits (`Recorder::read_argument`).

     **One assumption**, counted by `Hatch::DrawStoreAssumed` for each made
     draw given a region. A host runs a vertex as often as it likes and in any
     order, as the console may in its own way, so a store that is not of a
     value the vertex alone makes may leave something else. And which bytes the
     draw's other stages and its index buffer see where a vertex stores,
     Direct3D does not say: the first draw that stores in a commit may read
     there what its card copy held before.

     Left out, and refused by name: a vertex's atomics and typed stores; its
     image writes; the stores of mesh programs; stores through V#s from more
     than one place, which make the entry stop as before; what such a buffer
     holds past the end of its commit; and a 32-bit address that the regions
     given before the buffers do not answer. As every draw given a list of
     regions (steps 86 and 93), one whose tables, or a buffer its rows name
     below 4 GiB, cannot be given is refused whole, for its memory, also when
     none of its vertices reaches the store. Not followed: what a refused draw
     or a stopped vertex, or since step 138 a stopped pixel, would have stored;
     the tables, the T#s and the bytes of a texture at an address (step 139)
     that the host reads as it replays, which are read before a storing draw of
     the same execute has run; and an argument stored through one view of a pool page and read
     through another, as with a dispatch's. The survey (§10) still lists the
     store among what stops a vertex program, and the draw's entry line says
     `stores`, or why the store was not followed.

     **Proof:** unit tests without the game: which writes run in a vertex's
     wave and which stop by name; which programs are lowered again, and what
     the entry of each of the others says; a V#'s base followed to a table, to
     a buffer, through a select and a sum, and back to each descriptor it may
     come from; the regions a storing draw is given and their order; an
     argument read after a wait that replay did not ask for; the count; and
     that the packing check (§6) sees a dword that differs alone. On a
     software adapter in a container, drawn vertices leave the interpreter's
     dwords in the region they are given to write, whichever it is, and no
     other changes; and through the resolver a draw's vertices store to the
     buffer their table names, and through a V# that only such a buffer holds;
     a later draw fetches them as its vertices, later dispatches add to them
     and run the groups they say, and a second storing draw reads them; and a
     buffer in no held commit, or whose view was not served, stops the
     vertices alone. Each rule was seen failing when taken out, but the two
     barriers around a storing draw, which no software adapter needs. The same
     tests pass on WARP in Windows CI. Not run in the game or on a real card.

     **To read from the next run:** the count of `DrawStoreAssumed`; the
     lines `what its vertices store to is not given`, by reason; the draw
     entries' `store not followed`; how many of the 449 descriptions still get
     no host pipeline; and whether `IndirectFlush` rises with no dispatch
     before the wait.

131. Built, cube maps: their views, which were refused, so that their
     descriptors kept the link of the title's free list, and the reads of them
     by the image instructions that name an array. 254 of the scene's compute
     programs declare a cube, nearly all of them the many-variant lighting
     programs of its passes 7 and 10. No image instruction of a cube's own
     dimension is in the 4,865 shaders of run 82's survey.

     **The views.** The one of no resource (heap index 2 in run 334) is the
     null one of a 2D array: its texels are all 0, so no access tells the two
     apart. That of a cube's texture, or of an array of cubes, gets the T# it
     has on the console: the one of the array of its faces, six a cube, but for
     its type (11). Whole cubes of square faces alone are taken. To the host it
     is the view of that array (`shader_view::sampled`), and no store is given
     one.

     **The reads.** A load names a face's layer as it does an array's. A
     sample, a compare and a gather name it by 8 times the cube and the face,
     and a place on the face by an x and a y from 1 to 2, as AMD's guide and its
     article on cubes give it, and two open drivers write it. Both sides work
     out the place in the array of the faces from that
     (`anaconda_wave::image::on_face`, and `image_on_face` in the lowered
     text), which is then read as any array is.

     **A guess that checks itself.** The documents say all that of an
     instruction of a cube's dimension. What one of an array's dimension does
     with a cube's T# is in none of them, and the title's programs hold that
     one. It is taken that the T# decides. If that were wrong, x and y would run
     from 0 to 1, so a place that is on no face stops its wave by name
     (`CUBE_COORDINATE`) and the run says so.

     **One approximation.** Past a face's edge a blend or a gather takes the
     texel at the edge. That is what the S#'s bit `DISABLE_CUBE_WRAP` asks for;
     without it the console goes on with the next face's texels, so a seam may
     show where two faces meet. It is counted by `Hatch::ShaderApproximate`, as
     every image access is. The sampler's own clamps are not looked at past the
     check of what runs. No switch and no new hatch. The text of every program
     that reads an array changed, so its host shader is compiled once more.

     **A count that was missing.** In a run only draws counted
     `Hatch::ShaderApproximate`, each of them for its launch SGPRs. Now each
     made dispatch of a program that holds an instruction whose result is not
     established counts it too (`MadeDispatch::approximate`). Every store and
     every image access is one, so nearly each dispatch does, and the count
     rises by about as many.

     **Still refused, by name:** an instruction of a cube's dimension; a sample
     of a cube that takes its level from its quad (`image_sample`,
     `image_sample_b`), as two lanes may be on two faces; a store through a
     cube's T#; a 1D array's and a multisampled view; a cube viewed at an
     address (method 70; until step 139).

     **Proof:** unit tests without the game: the T#'s dwords against the
     array's, of one cube, of two, and of one that starts at a later face;
     each form that is not whole cubes of square faces is refused, a count of
     cubes that wraps in 32 bits among them; the null views, through the
     vtable too, and none of an unordered view, which cannot be of a cube;
     `image_sample_lz`, `image_sample_l`, `image_sample_c_lz` and
     `image_gather4_lz` of two cubes against the same of the array of their
     faces; and each edge of the faces, the last place on it and the first
     past it. The corpus has every read of an array it knows through two
     cubes' T#, those of 16-bit coordinates, of a given level and moved by an
     offset among them, which the lowered form and the interpreter agree on,
     and on a software adapter in a container the text leaves the
     interpreter's bits in waves of both sizes; there the resolver gives the
     T# the view of the array of its faces, and only to a program that reads
     an array. The count is unit tested from the program to the hatch. Each
     rule was seen failing when taken out, but the lowered text's own look for
     a NaN in the third coordinate: on that adapter the compare with 0 fails
     for one as well. The same tests pass on WARP in Windows CI. Not run in
     the game or on a real card.

     **To read from the next run:** stops at "a sample of a cube map at
     coordinates on none of its faces". One means that the guess above is wrong
     for that program, or that a lane's coordinate was a NaN or its cube past
     the last. Dump it (`ANACONDA_DUMP_COMPUTE`) and read the constant added to
     `v_cubesc_f32`'s result over `v_cubema_f32`'s: 1.5 means the guess holds.
     Stops at "an image descriptor other than an image of the
     instruction's shape" in a program that declares a cube; and a seam where a
     lit surface goes from one face to the next.

132. Built, `v_permlane16_b32` and `v_permlanex16_b32` with op_sel bit 3 set
     beside bit 0. 7 of the 971 compute programs run 334's scene asked for stop
     at op_sel bits past the two this project knew (469, 532, 563, 1275, 1305,
     2112 and 2396). 1275 matters most: with 1274 it writes the arguments of 85
     to 124 indirect programs.

     AMD's guides give op_sel a meaning of its own here: bit 0 fetches from
     inactive lanes, bit 1 is the bound control, and the others are reserved.
     LLVM 9 to 16 set bit 3 with every bit 0, by a mistake that LLVM 17 mended
     ([D144519](https://reviews.llvm.org/D144519)), and the drivers of those
     years made every subgroup scan with it, whose 32-bit results came out
     whole. So bit 3 is taken to do nothing beside bit 0 (`PERMLANE_WITH_FI`).

     **One assumption**, as no document says so: a shader that holds such an
     instruction counts `Hatch::ShaderApproximate`. Its text is the one it has
     without the bit. Still refused, by name: bit 2, bit 3 without bit 0, and
     abs and neg, which LLVM 15 and 16 set by the same mistake.

     That the 7 programs hold this bit is not read yet: the line of a stop
     names the field and not its bits.

     **Proof:** unit tests without the game: both opcodes with the bit leave
     what they leave without it, with the bound control and without, in waves
     of both sizes; each other use of the two bits is refused; the text and
     the count. The corpus has a program of each pair of bits, which the
     lowered form and the interpreter agree on, and on a software adapter in a
     container its text leaves the interpreter's bits. Each rule was seen
     failing when taken out. The same tests pass on WARP in Windows CI. Not
     run in the game or on a real card.

     **To read from the next run:** whether one of the 7 still stops with
     `modifier not applied: op_sel`, `abs` or `neg`. If so, dump it
     (`ANACONDA_DUMP_COMPUTE`) and read bits 8 to 14 of each dword 0xd777....
     and 0xd778...., and bits 29 to 31 of the dword after it.

133. Built, compute groups of up to 1,024 threads, the most Direct3D lets a
     group have, where 256 was the most. 54 of run 334's 2,682 compute programs
     have more than 256, 6 of them marked as of waves of 32 lanes, and 11 of
     them are among the 971 its scene asked for: 94, 155, 158, 211, 811, 2339
     and 2678 (1024, 1, 1), 234 (32, 32, 1), 812 (256, 2, 1), 1228 (8, 8, 8) and
     2382.

     The form is the one of step 35: one host thread runs each wave of the
     group in turn from barrier to barrier. `COMPUTE_GROUP_WAVES` is 16 waves of
     64 lanes, or 32 of 32, in place of 4, and nothing else changed: the text
     of every program of up to 256 threads is the same. No switch and no new
     hatch.

     **Limits.** A group of 1,024 threads is one thread to the card, so it runs
     in series what the console runs in parallel. How long that takes is not
     measured on a card; a pass of many such groups may take longer than the
     driver waits. The state of a dispatch's waves is kept in one buffer, whose
     size grows with the waves of a group: one of the most groups a pass runs
     takes about 14 MB for a program of 24 VGPRs and about 130 MB for one of
     256. `ANACONDA_PARTIAL_WRITERS` and `GroupSharedPassSkipped` stay for
     groups of more threads, which Direct3D has none of: both go once a run
     shows the count at 0.

     **Proof:** unit tests without the game: groups of each shape above in
     waves of both sizes, and the first count past 1,024 refused; 16 waves
     that share what each stored across a barrier, in the interpreter; and
     that pass in waves of both sizes, its text against the interpreter's.
     On a software adapter in a container, compiled by FXC, it leaves the
     interpreter's bits. Each rule was seen failing when taken out. The
     same tests pass on WARP in Windows CI. Not run in the game or on a
     real card.

     **To read from the next run:** that `GroupSharedPassSkipped` and the
     refusals `ComputeGroupShared` are 0; what the 11 programs stop at; and
     their time on the card.

134. Built, a table of learned commits for draws, as step 123 built one for
     wide compute entries. The 278 mesh descriptions whose draws run 334's
     scene had refused all load through buffer descriptors, and nearly all
     have a launch row for the view heap. They read a descriptor from the heap
     at an index out of their data, so no table and no root constant names the
     buffer. The steps since let those draws be made, but a wave that reaches
     such a buffer is given no region and stops, at every draw: nothing read
     its address, so no later draw was better off.

     **The rule.** An entry of a draw learns (`Lowered::learns`,
     `DrawEntry::learns`) when its launch names the view heap and it reads
     eight regions: the waves of a mesh draw, and the wide entry of vertices
     or pixels. The held commits that stops of such entries named are kept
     once for all draws (`Learner::Draws`), up to 1,024
     (`DRAWS_LEARNED_MOST`), the oldest replaced past them. One list and not
     one a description: hundreds of descriptions are taken to draw out of the
     same buffers of meshes, and each would stop once for what another had
     learned. A load no region gives, dword-aligned and with a high half other
     than 0, is looked up in the list as a wide compute entry does it, in ten
     halving steps, and read through a table of raw views. For a stage that
     learns the host looks there too for the T# of an image, and for the V#
     it stores through.

     Any other load stops the wave, and its entry reports the address after
     its stop slots, as a wide compute entry does; the compute entry of a mesh
     draw's waves binds the `stops` of the draw's assembly entry for it. Each
     stage has its own report, the first stopped wave's, so a draw teaches two
     commits at most. So a draw reports only an address that could name a
     commit, dword-aligned and with a high half other than 0, and one it was
     given the table for: an entry FXC compiled reports none. A wide compute
     entry still reports every address, for its lines in the log (step 56).

     What a report may say was made strict, for wide compute entries too: only
     where memory not given stopped the wave, and only the first address in
     its buffer's bounds that the stopping step was not given. Before, the
     address of a later dword or lane took its place, or one past the bound,
     which reads 0. A commit could then stay unlearned for ever, as at a
     buffer that ends with its commit. This is in the functions all loads call
     and in the report, not in each instruction's text: a program's wide and
     default compute entries must have the same, as its size chooses the form
     of the tables both read (step 73). The text of the wide compute entry
     moved, and its pinned digest with it. Steps 123 and 134 have both not run
     in the game, so that costs no compile more. An entry of a draw without a
     heap row keeps its text and its digest.

     **One table an execute.** The first draw that learns makes the table,
     from the commits held then, and every later one of the execute reads the
     same one (`DrawResolver::draws_table`), in whatever regions it is given.
     The list of bases and lengths is a buffer of its own, not part of each
     draw's launch block, where it would be 12 KB a draw. It is made again
     after a twin in card memory was let go of (step 67): GPU work recorded
     since then writes the title's memory under it, and a view made before
     would read the old copy. A commit past 256 MiB is read through several
     views of that size, as a draw has no region to give such a one: a view
     holds 512 MiB at most, and half of it lets a test have two in half the
     memory. The draws' root signatures declare the table and the list for
     every stage: 33 dwords for a wide draw, 26 for a mesh draw's waves.

     What the table holds is read alone. A draw writes title memory only
     through the region it stores to (steps 130 and 138). It is ordered with
     the draws around it, and a load of the same draw beside that store is
     what `DrawStoreAssumed` counts. A later dispatch that writes a commit
     the draws read splits the list first, as for a draw's regions. The title
     maps one page of its pool at many addresses, each a resource of its own
     here, so a dispatch's barriers now come between two aliasing barriers of
     every resource: what was read through one address is done before it is
     written through another, and the next read sees it.

     The tables have views of their own in the image heap, past those of the
     images and of the dispatches, so they refuse no draw its images: 4,096
     (`DRAWS_TABLE_VIEWS`, proposed), for one table of 1,024 an execute and
     those made again. Past them, or where a commit does not open, the commits
     left over, taken in the order of their bases, are left out and counted in
     the line below. No draw is refused for it, as most draws reach none of
     them. A draw whose list finds no room in the launch ring is refused as
     one whose block does not (`ArgumentsRefusal::LaunchRing`). A commit whose
     open failed is skipped for its next 1,024 tries (step 52), which is as
     many executes here, so it is now tried at once when the title has
     committed pages there since.

     **What stays refused:** an address with a high half of 0; one in no held
     commit; a load not dword-aligned; a draw's store into a learned commit
     that is not its one region of steps 130 and 138; and
     the loads of an entry without a heap row, of a narrow entry, and of one
     FXC compiled, which has no table. The first draw that meets a new commit
     still stops. A wave names one address a stop, so a mesh that walks
     several unknown buffers needs as many executes. No new switch:
     `ANACONDA_LEARNED_REGIONS_NOT_GIVEN` gives draws no table either. No new
     hatch: each report that teaches counts `RegionLearnedFromStop`.

     **Cost.** On a synthetic program of 28 shapes of loads, compiled by DXC
     as the host does it, the entry of a mesh draw's waves went from 626,040
     to 710,532 bytes of code and from 4.3 to 5.4 s, and the pixel entry from
     619,816 to 706,472 bytes and from 4.6 to 5.3 s (the best of five each, on
     a slow cloud machine). Each draw entry with a heap row is compiled again
     once. A dispatch records two aliasing barriers more, whether or not a
     draw learned. On the replay thread the table is made once an execute, and
     once more after each twin let go of: each commit is opened and its view
     made. That time has a line of its own, `learned commits of draws so far:
     learned L, replaced R, not learnable U; tables N of V views, C commits
     left out, made in T us, longest M us`. Not measured in the game.

     **Proof:** unit tested without the game: the 1,025th commit, and that
     programs and draws learn apart; the views of large commits, and the ones
     left out; the list; where each stage's slots and report lie in a draw's
     piece, and that only a stage that a load not given stopped reports; which
     entries learn, what a report may say, and that every other text is what
     it was; that a program's two compute entries have the same text for each
     instruction; and a failed open tried again after a commit of its pages.
     On a software adapter in a container, with DXC: a mesh, a vertex and a
     pixel stage that each read a buffer nothing names stop, and the next
     draw, of another description too, reads it whole; a dispatch that writes
     what draws learned splits the list once, and the next draw reads the new
     bytes; draws read the new bytes after a twin was let go of, in the same
     execute; a commit is read over the border of two views; a draw is given
     the texture whose T# is in a learned commit, and its vertices store
     through a V# in one, where they learn and not where they do not; a wave
     reports the first address in its bound that it was not given, a commit's
     last dword, where the next dword and every other lane miss too, and where
     lanes past the bound come first; and one table serves the draws of an
     execute, takes no view of the images, holds nothing once its own are
     used, and forgets a commit the title freed. Each rule was seen failing
     when taken out, but the two barriers round a dispatch, which that adapter
     does not need. In those runs, and in no other, each region is read before
     the test of it, as that adapter reads an address all lanes share also in
     a branch that no lane took. The seven tests passed on WARP too, in 1.5 to
     4.7 s each. Not run in the game or on a real card.

     **To read from the next run:** the line above, where `replaced` and the
     commits left out should stay 0 and `learned` go level after the first
     seconds (if not, 1,024 is too few); the time of its tables beside the
     run's executes; the lines `a wave was not given` of descriptions, which
     should end once the scene's buffers are learned, by what each taught; the
     waves stopped for memory not given among the scene's mesh draws; and
     `list splits`.

135. Built, compute tables read to slot 511. Step 41 reads each compute table
     as far as its program's launch rows name, to 256 slots at most. In run
     334, 11 scene programs have rows up to slot 260, and three of them, 1040,
     1042 and 1043, read a buffer there: 1040 and 1042 were refused
     `ComputeDescriptor` at slot 256 of their first table. The most is now 512
     (`SLOTS_READ_MOST`, 16 KiB a table, proposed). Only a program that names
     a slot past 255 has more read: the others' tables are read no further
     than before. A store through a slot past 63 stays not known, as the masks
     of step 41 have a bit for the first 64 alone.

     No switch and no hatch. Cost: up to 160 bytes more a table for each of
     those programs, read once an execute. Not measured.

     **Proof:** unit tested without the game: a program that names 261 slots
     has all of them read, and one that names 513 is read to the most and said
     in the log. Not run in the game.

     **To read from the next run:** no line `rows name ..., past the 512 slots
     read of a table`, and what stops programs 1040, 1042 and 1043 next.

136. Built, a count of the title's occlusion queries (step 126) is not known
     when a draw of the query reached a shader stop. Until now it was the
     samples that were drawn. A draw whose vertices stop draws nothing, or too
     little, so its query read a known 0, and the title hides an object whose
     count is 0 and leaves one with no result shown (both inferred in step
     126): our fault hid the object. Step 130 made one case of it that was not
     there before: a vertex program that stores, given no region to store to,
     was refused, so its query was not known; now the draw is made, every
     vertex that reaches the store stops, and its query read a known 0. No run
     has counted a query yet, as run 334 served none; it counted 33,536 stop
     reasons reached (`Hatch::ShaderStopped`), by draws and dispatches
     together.

     **The rule.** A result is not known, and written as 0xffffffff, when any
     draw or mesh dispatch its query counts reached a stop, in any stage: a
     vertex or a mesh group that stops leaves triangles out, and a pixel that
     stops writes nothing and is not counted. It is not known either when the
     resolver cannot say whether a draw stopped. A query whose draws reached no
     stop keeps its exact count, also over a store through a V# of zeros, a
     buffer of no bytes, for which no region is given and no vertex stops.

     **How it is known.** The counters of a draw's stops are read on the CPU
     after the GPU has run it, in two places that race: the thread that writes
     the results, and the settle of the execute, which then frees the counters'
     space for the next draws. So each host query keeps where the counters of
     its draws are (`queries::Part`), and whether one of them stopped is read
     once, by whichever asks first, and kept. The settle asks for every host
     query its execute began before it frees the space, also as a later execute
     may resolve the query, and waits if the other thread is reading just then.
     To read a stop the other thread takes the resolver's lock, never the
     replayer's, which the settle holds. A wait inside an execute frees
     nothing. A draw outside every query does nothing more than before.

     **The count.** A result not known for a stop is counted by
     `Hatch::QueryResultUnknown` once, when its execute is settled, and
     reported by the next execute, or by its own when that leaves the GPU
     nothing to run, as the stops are (`StopsRead::query_results`); one known
     to have no count when it is recorded is counted there as before, and not
     again. The `query resolve` line says how many of its results were not
     known for a stop. No switch, and no new hatch.

     **What stays:** an indirect count that a refused draw, or a vertex or a
     pixel that stopped, was to store is not doubted for a query over its mesh
     dispatch, as step 126 says. And a draw that stops in a pixel or a triangle the query
     would not have counted leaves it not known too.

     **Proof:** unit tests without the game: a sum with a stop in any of its
     parts; which parts each draw is told to, over cut lists and where queries
     overlap; the sum of what settles say and its hatch; and the line. On a
     software adapter in a container, with FXC: a draw whose vertices stop for
     a buffer in no held commit, and one whose pixels do, each with its count
     not known and counted once, where the same draw with its buffers held, or
     with a V# of zeros, reads the pixels it drew; one with a refused draw
     beside the stopped one, counted once too; a query over two host lists with
     the stop in the first, beside one that overlaps it over draws that stop
     nowhere, which keeps its exact count, both read before the settle of their
     execute, after the next execute has settled it, and resolved by a later
     one, also by one that does nothing else; two such queries with a wait
     inside their execute after the stop; a mesh dispatch of which one group
     stops and the other draws; and a settle that comes while another thread
     reads a stop, which waits for it.
     Each rule was taken out in turn and a test seen failing. The same tests
     pass on WARP in Windows CI. Not run in the game or on a real card.

     **To read from the next run:** how many results the `query resolve` lines
     say were not known for a shader stop, beside those counted and those 0. If
     they are most of them, few objects are hidden for a count of ours, and the
     stops to fix first are those of the queries' draws: the lines `stopped at`
     of their descriptions, and `what its vertices store to is not given` or
     `what its pixels store to is not given` (steps 130 and 138).

137. Built, entries that DXC compiles two to sixty times as fast. Some of
     the scene's programs are long, and each is compiled once, on this machine
     and on every other. DXC's own times by pass (`-ftime-report`) showed that
     little of it goes to the program: most goes to two passes that go over a
     whole entry again and again, once for each loop they unroll ("Dxil Loop
     Unroll") and for each branch whose value is not used ("Dxil Erase Dead
     Region"). By then every helper has been put in every place that calls it.

     **Three cuts.**

     - **Regions are read by one loop that is not unrolled, in one text for
       every entry** (`regions.hlsl`). A wide compute entry had two unrolled
       loops over its eight regions in each function that reads or writes
       memory (step 46), and a mesh draw's waves and wide lanes had the eight
       tests written out (step 86). Now a loop ends at the first region that
       gives the address, and the dword is then read from that one
       (`region_load`, a chain of branches by the region's number). What is
       given is the same: the first region wins, a 32-bit address asks the low
       regions alone, and a vertex that stores reads that region through the
       buffer that writes it. `regions_wide.hlsl`, `regions_read.hlsl` and
       `regions_stored.hlsl` are gone, and so is the editing of the text for
       entries that learn: `mem_dword_in` is every entry's. A load or store of
       a lane also looks at the memory once, whether its descriptor is raw or
       has records (`lane_at`), where it had a look for each.
     - **HLSL 2018 in place of 2021.** From 2021 on `?:`, `&&` and `||` are
       branches. In 2018 both sides are evaluated, as FXC does, so the
       compiler has hundreds of branches fewer. The text may no longer lean on
       a side not being evaluated: each read of the state or the memory that
       could lie out of bounds is now in an `if`, and a divisor is never 0.
     - **A vertex's or pixel's lane shares functions from 256 KiB of cases**
       (`LANE_SHARE_LEAST_BYTES`, proposed), not 1 MiB. Below the bound each
       instruction keeps a function of its own, and a pixel of 862
       instructions just under 1 MiB had that many.

     **Measured,** DXC 1.9 as the host calls it, on programs made up of the
     scene's opcodes in their own shares, each opcode's encodings from the
     tests (processor time of the whole call, the best of three, before the
     best of two, on a cloud machine):

     | entry | before | now |
     |---|---|---|
     | compute, 2,765 dwords of all opcodes, three regions | 7.0 s, 705,940 bytes | 2.4 s, 532,856 bytes |
     | the same, eight regions | 22.2 s, 1,101,036 bytes | 2.9 s, 609,992 bytes |
     | compute, 169 dwords of stores and atomics, three regions | 2.6 s, 693,356 bytes | 1.2 s, 403,320 bytes |
     | the same, eight regions | 87.6 s, 1,570,592 bytes | 1.4 s, 440,432 bytes |
     | compute, 1,273 dwords of a draw's opcodes, eight regions | 5.6 s, 528,756 bytes | 1.3 s, 350,064 bytes |
     | the waves of a mesh draw, the same dwords | 2.9 s, 506,376 bytes | 1.4 s, 350,968 bytes |
     | pixel, the same, two regions, unshared before | 37.8 s, 1,631,176 bytes | 1.4 s, 290,008 bytes |
     | pixel, the same, eight regions | 3.2 s, 507,976 bytes | 1.7 s, 350,612 bytes |

     FXC takes about as long as before: a sixteenth of the tests' programs
     126 s before and 136 s now, which ran beside other work.

     **What it costs, not measured:** the GPU's time. A loop that ends early
     runs fewer tests than eight written out, but a loop has a cost of its
     own. A shared function in a vertex or pixel entry reads its registers at
     indices from a table, which makes indexed temporaries; that was the
     reason for 1 MiB. Every entry's text changed, so every entry is compiled
     once more; no run was made since step 123, whose entries were new too.
     **Where DXC is missing** (or `ANACONDA_DXC_LEAST_BYTES` is 0) a vertex or
     pixel entry that shares only since this step may hold more than the 4,096
     constant values FXC takes, as a wide one may since step 93: it is then
     refused by name, where FXC compiled it before. The pixel above would be.
     Image accesses cost little (16 of them under half a second) and were left.
     The typed loads' and stores' helpers, the largest part left by this step,
     were cut by step 119's one conversion.

     No switch and no hatch: nothing is skipped or approximated.

     **Proof:** unit tested: the text of each kind of entry, that it reads
     each of its regions once, and the two bounds for sharing. On a software
     adapter in a container, built with FXC and then with DXC: the tests of
     compute passes, draws, mesh draws and the resolver; and built with FXC,
     every instruction's. All have the results they had. Seen failing when
     taken out: the low regions alone for a 32-bit address, the first region
     winning, the read of the second and of the last region, the place of a
     write, which region a vertex writes and that it is read back, the bound
     of an address that is reported, a raw descriptor apart from one of
     records, a load and a store past a raw one's bound (two programs new in
     the tests, as none asked that), and the permute of bytes written out.
     Not seen failing: the divisor of 0, whose result no compiler promises;
     and the reported address of a vertex buffer that runs past the top of
     the address space, which no draw is given. The same tests pass on WARP in
     Windows CI. Not run in the game or on a real card.

     **To read from the next run:** the compile times in the log beside run
     339's, above all of the programs over 10 s; the time the driver takes for
     their pipelines; the frame time of the scene, for the indexed temporaries.

138. Built, the buffer writes of pixel shaders, which step 124 left out: in at
     most 6 of the 1,669 pixel shaders of run 82's survey. Nothing counted yet
     how many draws of the scene run them.

     **The entry.** A pixel entry that a buffer write stops is lowered again to
     store, as a vertex entry is (step 130), as one lane or as its quad
     (`container::pixel_entry`). It may write one region, through the same
     buffer and by the same words of the launch block. That buffer is now at
     u8, one root parameter for both stages, as u1 is the setup geometry
     entry's stops. A pixel's other rules are those of its image writes (step
     124). Every buffer write a compute program runs, typed stores and atomics
     too, runs here, but an atomic that returns what was there
     (`store::PIXEL_RETURN`). In a quad's wave each
     pixel makes the writes of its own lane alone, and a write stops by name
     while a lane is active that the host does not cover (`HELPER_STORE`). The
     text of every other entry is the same as before, but for that register in
     a storing vertex's and a comment in that of a quad that writes images.

     **The draw.** Its region is found, opened and waited for as a storing
     vertex's, with the same lines and the same count, now
     `Hatch::DrawStoreAssumed`: in which order the pixels of a draw reach a
     dword is not known either, nor what its other stages see there; typed
     stores of narrow channels that meet may leave a mix of the two; and a
     pixel of a quad's wave that loads what it stored may miss what the other
     three stored. A mesh
     draw's pixels may store too, each pass waited for, and an indirect argument
     such a draw wrote is read after it ran. A test that may reject a pixel
     counts `Hatch::PixelStoreDepthAssumed`, and a rectangle list that may run a
     pixel twice is refused, both as for images.

     Left out: a second region for a draw whose vertices and pixels store to
     two commits. It is given its vertices', and its pixels stop at their store,
     by name; no program pair of the scene is known to do so. And still, as in
     step 124, a draw with no colour and no depth target, which is not made.

     **Proof:** unit tests without the game: which of a pixel's writes run, and
     that one with a helper active writes nothing; which programs are lowered
     again, in both forms; the text that keeps a quad's writes to its own lane;
     the two counts; the rectangle lists refused. On a software adapter in a
     container, one of the tests' programs for each list of buffer stores,
     typed stores and atomics, run as a pixel's lane and as a quad's wave with
     all, some and none of its pixels covered, in both wave sizes, leaves the
     interpreter's registers and memory; drawn pixels leave its dwords, each once, a discarded
     one and one that stops later too; and through the resolver the pixels of a
     draw and of a mesh draw store to the buffer their table names, a later
     dispatch adds to it, an indirect one runs the groups they stored, vertices
     and pixels store to one buffer, a buffer that is not given stops the
     pixels alone, and a V# in a commit draws learned is found for pixels as
     for vertices. Each rule was seen failing when taken out, but the barriers
     around a storing mesh pass, which no software adapter needs. As in step
     124, one test needs WARP, where a helper active is one Direct3D does not
     cover. It and the others pass there in Windows CI. Not run in the game or
     on a real card.

     **To read from the next run:** the count of `DrawStoreAssumed`, now of
     both stages; the lines `what its pixels store to is not given`, by reason;
     the entries' `store not followed`; and the draw entries whose pixel
     `stores`, which would say that the scene has any.

139. Built, the textures the title lays in its memory itself. Step 89 took the
     view the title makes of a texture at an address, with no resource object
     (device method 70), for a 2D texture of one slice alone. Run 339, built
     before step 89, was refused 30 such views: 21 of 1x1 texel, as
     default textures are, in R8G8B8A8_UNORM, R32_FLOAT and R8G8B8A8_UINT, of
     1, 2, 6 or 12 slices and some viewed as cubes; 6 of 128 by 72 texels in
     R32_FLOAT, the one whose fields were read of 7 levels in the title's own
     rows (layout 0x100), the only layout read; 2 of 1280 by 720 texels in
     R9G9B9E5_SHAREDEXP; and one of 256 by 128 in R8_UNORM. Step 89 takes those
     of one slice in a format served, but not the bytes of one with 7 levels in
     such rows. Each lane that reads one of the rest stops. These views are all
     taken now, and their bytes where they lie in rows.

     - **The view** (`TextureView::at_address`). Method 70 takes the views of
       an array's slices and of cubes that method 18 does, with the same
       checks, but for the stencil of an array. A 2D view of an array is of its
       first slice, as there. A 1D and a 3D view stay refused.
     - **The formats.** R9G9B9E5_SHAREDEXP (67) is viewed by methods 18, 19 and
       70 as `GFX10_FORMAT_5_9_9_9_FLOAT` (132, Mesa's value), red, green and
       blue and an alpha of 1; R8G8B8A8_UINT (30) as
       `GFX10_FORMAT_8_8_8_8_UINT` (60), four whole numbers, which a load gives
       as step 114's and no sample reads. Both are read only: method 19 makes a
       view in them, and a program that stores or does an atomic through it is
       not given the image, by name.
     - **The order** (`anaconda_texture::Order`). Each slice is a whole chain
       of levels, one straight after another: in rows, as the host's texture
       computer tells the title and puts its texels; in the 64 KiB tiles
       (0x10a) by the vendor's library's rule, as `Tiles` sizes such an array.
       The title's own rows are now taken with any row length and number of
       levels, as the same packed rows. The console would pad their rows and
       put the smallest level first, but the title does not know that: it
       asks the texture computer where each level and each row starts
       (`resource_layout`), and writes there. This was read in the code that
       fills the texture of 128 by 72 (title+0x3259290), whose place for a
       level comes from title+0x5121980. The layout is the title's own choice:
       it makes that texture with mode 0 (title+0x5b1b6a5), for which it sends
       0x100 without asking the host (title+0x4ecc940); where it asks
       (`XGSuggestSwizzleMode`), the host's answer is a 0 in the field. A
       file's texture in this layout would lie padded and come out skewed; no
       run showed one.
     - **The load** (`gpu::loaded`). The levels of the slices the T# names go
       in a texture of those alone, in one copy, which the view then reads
       from its first slice on. Another run of slices is another texture.

     A T# names what came last at its address: a resource bound as a target,
     cleared, stored to, put in unordered access or copied onto, by a refused
     copy too, or the title's newest view there, where that is of the address
     itself. The T# of a resource object laid there before that view, of the
     same description, is the same T#, so it is then given what the address
     holds, for one slice and for an array. Only a read means the view: a store
     still names the resource, and so does a read by a T# of another
     description. A view counts from the title's call, not from its place in the
     lists.

     A limit: a view after the host's work there may mean bytes the title wrote
     since, or what that work left, and nothing says which. The host takes it
     for the title's bytes. They lack what the host drew, stored or copied, so
     each read of them counts `Hatch::PlaceholderTexture` too, also where the
     host's work came after the view. That counts too many, as the bytes are
     right where the title did write them since; and too few where the work was
     at another address of the same memory or of a resource released since, as
     the host then knows of none there.

     Two uses still take the host's older texture after the title viewed the
     address: a read by a T# the newest view is not of, as where the title
     views the memory there in two descriptions, or views a resource there that
     nothing has used yet; and a copy from that resource (step 128). The title's
     newer bytes, if it wrote any, are missed. Such a read, and one of what such
     a copy wrote, count `Hatch::PlaceholderTexture` too, until the host binds,
     clears, stores to or copies onto the resource again, any level of it.

     No switch. Each draw or dispatch that reads one counts
     `Hatch::TextureLoadAssumed`, as since step 89: that the bytes lie in this
     order, and that the title makes its view again when it changes them.
     Cost: a load of each of these textures once a view, of at most 48 KiB for
     the small ones and 3.5 MiB for one of 1280 by 720, and at least 64 KiB of
     device memory for each.

     **Left out:** 1D and 3D textures at an address, as no run showed one; a
     store to R8G8B8A8_UINT; elements of 4 bytes in the 64 KiB tiles, as since
     step 89, which all of these formats but R8_UNORM have (taken since step
     140); and a run of slices
     whose rows pass the staging ring's 32 MiB, as those of a BC7 cube of 2048
     by 2048 do. The last two are refused by name at the load.

     **Proof:** unit tested without the game: the slices and the cubes a view
     at an address names, each against the same view of a resource object, and
     what is refused; the formats' numbers and selects; a load of four whole
     numbers in the interpreter; where each level of each slice lies, in both
     kinds of rows and in tiles with a tail, without one and with a tail alone.
     On a software adapter in a container: each level of each slice loaded,
     from the first slice and from a later one on; the texture a T# of slices
     or cubes is given; what a T# names after a view of the address, a copy
     refused and made, a view of a resource nothing used, a store and a target
     of another format, of one slice and of an array, and which of those reads
     count as a placeholder's, with the line said of them; the loads of whole
     numbers, of four too, against the interpreter; and end to end, a dispatch
     that reads the slices of a 1x1
     texture of 12 from the first and from the sixth, its two cubes and its
     first slice alone, a cube of R8G8B8A8_UINT, three of the 7 levels of a
     texture of 128 by 72 floats in layout 0x100, and a later level of two
     slices of R9G9B9E5_SHAREDEXP. The same tests pass on WARP in Windows CI.
     Not run in the game or on a real card.

     **To read from the next run:** the refused views of method 70, which
     should be none of these; the `not given` lines of a texture at an
     address, which name a layout whose order is not known; the lines of an
     image not given because no store runs through its format, as a refused
     view of either new format no longer shows that; and the `textures loaded
     so far` line, whose levels now count each slice's. And the lines `the
     texture at ..: resource .. was ..`, for each address at most one of a read
     given title memory's bytes and one of a read given a host texture: what the
     host did there, and whether before or after the title's last view by
     address. One `copied onto there before` it and given title memory's bytes
     is a texture the title moved by a copy and then viewed by its address,
     unless it wrote there since: if there are such, a copy has to outlast a
     later view.

140. Built, the textures in 64 KiB tiles (layout 0x10a) whose elements have 4
     bytes: R8G8B8A8, R11G11B10, R16G16, R32 and the others of that size that
     are viewed at an address (step 139). Step 89 refused each by name, as the
     vendor's library gives two orders for them, one for each variant of the
     chip, which swap two bits of an element's offset in its tile (bits 6 and
     7). Each lane that read such a texture stopped. For elements of 1, 2, 8 and
     16 bytes the library's two tables are the same, and no size's depends on
     the number of pipes.

     **Which variant the console is.** The title's shaders say it: in run 82's
     survey 573 of them use `v_fma_legacy_f32`. LLVM's assembler takes that
     opcode for the chips from gfx1030 on and for none before (gfx1010 and
     gfx1013 tried), and the library gives every chip from there on the second
     order (`supportRbPlus`). So `anaconda_texture::Order` has one more table,
     the second's.

     No switch. As with each other size, a made draw or dispatch that reads one
     counts `Hatch::TextureLoadAssumed`: that the console follows the library
     here is not checked against a picture. The other order would show in each
     square of 8 by 8 texels: two of its four squares of 4 by 4 change places.

     **Left out:** elements of 12 bytes, which the library's tables do not
     have; layouts 0x102 and 0x105; and R10G10B10A2, whose order is the same,
     but of which no view at an address is served.

     **Proof:** unit tested without the game: offsets worked out by hand, one
     of them where the two orders part; that a tile's elements fill it; each
     level of a chain of 256 by 256 texels, with whole tiles and a tail; and
     that no level of a tail lies on another. On a software adapter in a
     container: each level of a chain of 256 by 128 texels loaded, from the
     first and from the second on. The same tests pass on WARP in Windows CI.
     Not run in the game or on a real card. What to read from the next run is
     step 139's.

141. Built, vertex programs whose inputs lie in several vertex buffers. The
     fetch the host writes read one (§4), and a layout that puts an input on a
     second slot refused it whole (`Slots`), so that the program stopped at its
     first dword. In run 334 that is four draw entry lines.

     **The fetch.** The plan keeps each slot its inputs name, in the order they
     first name them, and how much of a vertex they read there. The
     interpreter's and the lowered fetch read every input from its own buffer,
     at that one's stride; a vertex past the last of any of them stops the wave
     by the same name as before, and so does a dword not given. The text of a
     fetch from one buffer is as it was, byte for byte.

     **The draw.** Such an entry reads eight regions whatever its rows name
     (step 93), as nothing says that two buffers lie in one. Each buffer, and
     here the first too, is given the regions that hold it whole, after the
     tables and the buffers based below 4 GiB and before the one the draw
     stores to (`named_buffer_regions`); when one cannot be, the draw is
     refused `Memory`, by the slot and why, as every vertex reads it (the first
     buffer of a draw with no root view by its address alone, as before). The
     V# a draw stores through may lie in one of them. A slot that is not bound,
     or whose view the fetch cannot read, refuses the draw `VertexBuffer` as
     before. The launch block says the first buffer where it always did and the
     others at its end (`launch_buffer`), after the word for the region an
     entry may write (step 130), which every wide draw's now holds, 0 for none.
     The log has a line of vertex 0 and one of what is assumed for each buffer.

     No switch and no new hatch: every made draw that fetches counts
     `Hatch::VertexFetchAssumed`, as before.

     **Left out:** a draw that fetches from one buffer outside its root view's
     region is still refused `FetchRegion`; and, by name as before, inputs that
     step an instance.

     **Proof:** unit tests without the game: the plan of inputs on two slots;
     each read at its own buffer's stride; a vertex past the end of either; a
     fetch given another number of buffers; the block's headers; where the
     regions come in the list, and each way a buffer is not given; the log's
     lines. On a software adapter in a container: the lowered fetch of two
     buffers, the second of bytes, leaves the interpreter's registers, in range,
     past either buffer and past the memory; a draw through the resolver whose vertices have each half in a commit of its own draws its
     triangle, from its second vertex on, with a root view and without one, and
     is refused when the second buffer is in no commit, runs past its own or is
     not bound; and one that stores through a V# in its second vertex buffer's
     commit stores. Each rule was seen failing when taken out. The same tests
     pass on WARP in Windows CI. Not run in the game or on a real card.

     **To read from the next run:** `fetch refused`, which those four lines
     should no longer say, and any `memory:` refusal of a vertex buffer.

142. Built, `global_load_ushort`, which two compute shaders of the survey of run
     82 hold and stopped at. It is the global load of step 103 of 16 bits: at a
     multiple of 2 it reads the half of the dword its address names and writes
     it zero-extended. An odd address stops by name as an unaligned dword does
     (`NOT_GIVEN`), before anything is written.

     Left out, and refused by name as before: the global loads of 8 bits, of a
     signed 16 and of 16 into a half of a register, and global stores and
     atomics. No switch and no new hatch.

     **Proof:** unit tests without the game: each half at both kinds of address,
     its high bit set; an odd address in either half, one past the memory. On a
     software adapter in a container the lowered text leaves the interpreter's
     registers. Each rule was seen failing when taken out. Not run on WARP, in
     the game or on a real card.

     What to read from the next run is step 103's.
