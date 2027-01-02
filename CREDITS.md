# Credits and third-party notices

Licence texts are kept in [`third_party/licenses/`](third_party/licenses/).

## RustXenon

- Project: https://github.com/mobdon/RustXenon (the owner's own previous-generation console
  recompiler)
- Licence: MIT, Copyright (c) 2026 mobdon. Same text as this repository's
  [LICENSE](LICENSE).
- Use: the repository layout, data rules, coding rules, pull request check
  (`tools/pr-check`) and the frame comparison in `crates/compare/src/lib.rs`
  come from RustXenon and were adapted here.
- Measurement and build id (port plan A1 and A2, design.md §5 step 0), from
  RustXenon commit `22254b71d6471eba4754a25e27591f7b56eda59e`:
  `crates/host/build.rs` (build id) became `crates/host/build.rs`; the
  `.prev.log` log keeping in `crates/host/src/lib.rs` became
  `crates/host/src/log.rs`; `crates/window/src/pace.rs` became
  `crates/measure/src/pace.rs` (hitch limit made relative to the requested
  frame interval; its per-refresh counts and shortest interval left out
  until the window, port plan step C7, needs them); the counting allocator, `rust_heap` and `host_rss` in
  `crates/host/src/lib.rs` became `crates/measure/src/memory.rs`; and
  `utc_now` and `utc_text` in `crates/draw/src/lib.rs` became
  `crates/measure/src/utc.rs`.
- Regression runner: `crates/regress/src/{lib,main}.rs`,
  `crates/regress/src/bin/xenon-regress-fake.rs` and
  `crates/regress/tests/runner.rs`, plus the job object in
  `crates/play/src/job.rs`, at commit
  22254b71d6471eba4754a25e27591f7b56eda59e, adapted into `crates/regress`
  (`anaconda-regress`).
- Window and present loop (port plan C7, design.md §5 step 3), from
  RustXenon commit `22254b71d6471eba4754a25e27591f7b56eda59e`, adapted into
  `crates/window` (`anaconda-window`):
  - `crates/window/src/lib.rs`: `Link` became `crates/window/src/link.rs`,
    holding only the newest frame (port plan: the newest frame wins); the CPU bilinear blit, `fit` and `taps`
    became `crates/window/src/blit.rs`; the text stop screen (`tail`,
    `text`) became `crates/window/src/text.rs`; the event loop with
    borderless full screen and monitor detection became
    `crates/window/src/window.rs`; the XInput port search became
    `crates/window/src/xinput.rs`. The wgpu presenter (`gpu.rs`), the
    keyboard and mouse controls, the vehicle state and the window icon were
    left out; a `Presenter` trait takes the GPU presenter's place.
  - `crates/window/src/pace.rs`: `near_sixty` became `refresh_matches`
    (reported rate) and `interval_matches` (measured interval) in
    `crates/window/src/vblank.rs`, for any title rate.
  - `crates/host/src/kernel/video.rs`: `start_vblank`, `start_display_vsync`,
    `display_raises` and `DISPLAY_SLACK` became the raiser, the display
    waiter, `display_blank` and `DISPLAY_SLACK_SHARE` in
    `crates/window/src/vblank.rs`, with the waiter's timed retries replaced
    by waiting for the window to report another monitor.
  - `crates/window/src/vsync.rs` became `crates/window/src/vsync.rs`.
  - `crates/input/src/lib.rs`: `Pad`, the dead zones, `dead_zone` and
    `filtered` became `crates/window/src/pad.rs`.
- D3D12 presenter (port plan C8, design.md §5 step 3), patterns only (the
  RustXenon code is wgpu; this crate is new D3D12 code), from RustXenon
  commit `22254b71d6471eba4754a25e27591f7b56eda59e`, in `crates/d3d12`
  (`anaconda-d3d12`):
  - `crates/draw/src/watch.rs`: `Ring`, `KEPT`, `UNFINISHED`, `SLOW`,
    `describe` and their tests became `crates/d3d12/src/watch.rs`, one ring
    per timeline fence keyed by fence value; finishes are seen when the
    fence's event fires instead of by a 50 ms look, so the "seen late"
    bound (`LATE_LOOK`, `seen_open`) was left out.
  - `crates/draw/src/lib.rs`: the `Submitter` pattern (one submit thread
    fed by a channel, jobs queued behind the first merged into one submit)
    became the queue's submitter thread in `crates/d3d12/src/gpu/queue.rs`.
  - `crates/window/src/gpu.rs`: the present settings (non-sRGB format,
    frame latency 2, swapchain remade when stale or lost, frames drawn
    bilinear into the `fit` rectangle over black) and its WGSL present
    shader, rewritten in HLSL, became `crates/d3d12/src/gpu/presenter.rs`
    and `crates/d3d12/src/gpu/blit.rs`.

## N64Rusty

- Project: https://github.com/mobdon/n64rusty (the owner's own N64
  recompiler)
- Licence: MIT OR Apache-2.0, Copyright (c) 2026 The N64Rusty contributors.
  Both texts and its notice are in
  [`third_party/licenses/`](third_party/licenses/) (`N64Rusty-LICENSE-MIT`,
  `N64Rusty-LICENSE-APACHE`, `N64Rusty-NOTICE`); used here under MIT.
- Use: `Pacer` and its test in `crates/host/src/session.rs`, at commit
  `de348d533d49dce5f62f2e4062763a61624a8f4c`, became
  `crates/window/src/pacer.rs` (port plan C7), with the frame rate now
  checked so a zero or unusable rate (period zero or over an hour) is an
  error instead of a busy loop or an overflow.

## DirectX Shader Compiler (run-time tool only)

- Project: https://github.com/microsoft/DirectXShaderCompiler (DXC:
  `dxcompiler.dll` and `dxil.dll`, as installed with the user's Windows SDK)
- Licence: nothing of DXC is copied, linked or shipped, so no licence text
  is kept.
- Use: the host loads `dxcompiler.dll` at run time, when present on the
  user's machine, by full path (`crates/d3d12/src/gpu/dxc.rs`), to compile
  entries too large for FXC (docs/shader-draw-form.md §12.4 step 30). No
  DXC source or header is used; the interface definitions are the
  `windows` crate's.

## DirectX 12 Agility SDK (run-time files only, fetched at set-up)

- Package: `Microsoft.Direct3D.D3D12` 1.620.2 on nuget.org
  (https://www.nuget.org/packages/Microsoft.Direct3D.D3D12/), pinned with
  its SHA-256 in `tools/agility-sdk/fetch.py`.
- Licence: the files under `build/native/bin/` are under the Microsoft
  Software License Terms, Microsoft DirectX (the package's `LICENSE.txt`,
  kept as [`third_party/licenses/DirectX-Agility-SDK-LICENSE.txt`](third_party/licenses/DirectX-Agility-SDK-LICENSE.txt),
  line endings changed only): install and use "solely for use on Windows".
  Its `distributable files.txt` lists `D3D12Core.dll`, `d3d12SDKLayers.dll`
  and `d3dconfig.exe` as files that may be distributed, under the licence's
  conditions (significant primary functionality added, end-user terms at
  least as protective, indemnity, no source-disclosure licence). Its Data
  Collection clause says the software may send information about its use
  to Microsoft, and that not every such scenario can be opted out of. The headers and
  metadata are MIT (`LICENSE-CODE.txt`); none are used.
- Use: `tools/agility-sdk/fetch.py` downloads the package to the user's
  own machine and writes `D3D12Core.dll`, `d3d12SDKLayers.dll` and the two
  notices outside git; the host loads them at run time
  (`crates/d3d12/src/runtime.rs`, docs/shader-draw-form.md §12.4 step
  67.0a). Nothing of the SDK is in this repository or covered by its MIT
  licence; the interface definitions are the `windows` crate's. Putting
  the two DLLs in a packaged build would take on the conditions above; that
  is the maintainer's decision, not made here.

## LLVM llvm-mc (tool only)

- Project: https://llvm.org (the LLVM MC assembler and disassembler,
  version 18, as installed at `/usr/bin/llvm-mc`)
- Licence: Apache-2.0 WITH LLVM-exception. Nothing of LLVM is copied or
  shipped, so no licence text is kept.
- Use: opcode numbers and encodings generated by querying LLVM llvm-mc 18;
  no LLVM source copied. What is generated and what is not:
  - Generated: `tools/rdna-tables/gen_tables.py` runs llvm-mc
    (`-triple=amdgcn -mcpu=gfx1030 --disassemble`) on probe words and writes
    what it prints to `crates/rdna/src/tables.rs`: the valid opcode numbers
    and mnemonics, operand shapes (which field each printed operand comes
    from, its size, which register kinds and constants it accepts),
    constant and modifier printing, which opcodes take DPP16, DPP8 and SDWA,
    image sizes, and the hardware register, message, buffer format and image
    dim names.
  - Worked out by hand: the field layouts the probes are built from
    (encoding prefixes, opcode and register field positions, modifier bit
    positions, and the whole EXP encoding) were read off llvm-mc
    `-show-encoding` output for instructions assembled one at a time. They
    are written in `gen_tables.py` and `crates/rdna/src/layout.rs`, and the
    `crates/rdna` llvm-mc cross-check tests check them: those tests run
    llvm-mc on random words of every encoding, on every value of the fields
    with their own syntax, and on assembly written for this project.
- No TableGen file and no AMD manual text or table was read or copied.

## LLVM AMDGPU code generator (reference only)

- Project: https://github.com/llvm/llvm-project, tag `llvmorg-18.1.3`,
  `llvm/lib/Target/AMDGPU/SIModeRegister.cpp` and `AMDGPUSubtarget.cpp`,
  read on 2027-01-01.
- Licence: Apache-2.0 WITH LLVM-exception. No LLVM code is copied.
- Use, for the half floats of `crates/wave` (docs/shader-draw-form.md §12.4
  step 85): that the half-float interpolations want the half- and
  double-float round mode at toward zero, which is the one other mode the
  title's programs write (run 82: 24 programs write it and 24 hold the
  interpolations), and that on gfx10 an instruction with a
  16-bit result leaves the other half of its register as it was.
- Use, for the doubles of `crates/wave/src/double.rs` (§12.4 step 121),
  `VOP3Instructions.td` at the tag `llvmorg-18.1.8` and `SIModeRegister.cpp`
  on the main branch (sha256
  `4163fd9b59d1a6b0171f1ac045d1a8e3bda05ca07ec68c511173c32e573917c3`), read
  on 2027-01-02: that `v_add_f64` rounds by the half- and double-float round
  mode, and that the same one is set for `v_cvt_f32_f64`, of which Mesa
  (below) says otherwise.
- Use, for op_sel bit 3 of `v_permlane16_b32` and `v_permlanex16_b32`
  (`crates/wave/src/lanes.rs`; §12.4 step 132): `VOP3Instructions.td` and
  `SIInstrInfo.td` of the release branches 9 to 20 and the change that mended
  them (https://reviews.llvm.org/D144519, commit `80a8e6805ab8`), read on
  2027-01-02: that LLVM 9 to 16 set the bit with every bit 0, by mistake.
- Use, for `v_fma_legacy_f32` (§12.4 step 95): that a zero times anything,
  a NaN or an infinity included, gives +0, which is then added to the third
  source, so a -0 there gives +0 (`AMDGPUInstCombineIntrinsic.cpp`, as
  https://llvm.org/doxygen serves it, read on 2027-01-01). The RDNA 2
  guide's formula gives the same. The "RDNA3" guide's text of the opcode
  differs for this one input: it gives the third source as it is, so a -0
  there stays -0. This generation's guide is followed.
- Use, as checks of what the guides below give for §12.4 step 103
  (`DSInstructions.td`, `AMDGPU.td`, `GCNSubtarget.h` and
  `FLATInstructions.td` on the main branch, read on 2027-01-01): the order
  of the data registers of `ds_cmpst*` before gfx11, that gfx10 packs 16-bit
  typed data two to a register and keeps the half a load does not write, and
  that the register of a global address with an SGPR pair is zero-extended.

## LLVM "User Guide for AMDGPU Backend" (reference only)

- Document: https://llvm.org/docs/AMDGPUUsage.html, read for behaviour only;
  nothing of it is copied. Licence: Apache-2.0 WITH LLVM-exception.
- Use: the fields of `COMPUTE_PGM_RSRC2` and the order of the launch SGPRs
  and VGPRs (`compute::GroupForm`, docs/shader-draw-form.md §12.4 step 82),
  and that a program says by itself whether its waves are of 32 lanes
  (`ENABLE_WAVEFRONT_SIZE32`, step 88).

## iced-x86

- Project: https://github.com/icedland/iced (x86/x64 decoder)
- Licence: MIT, Copyright (C) 2018-present iced project and contributors.
  The text is in
  [`third_party/licenses/iced-x86-LICENSE-MIT`](third_party/licenses/iced-x86-LICENSE-MIT)
  (from the project's repository; the crate archive ships none).
- Use: a crates.io dependency of `crates/scan` (`anaconda-scan`, design
  step 1 PR 3), version 1.22.0 pinned in `Cargo.lock`, with default
  features off and only `std`, `decoder` and `instr_info` on. No iced code
  is copied into this repository. It pulls in `lazy_static` 1.5.1 (MIT OR
  Apache-2.0), used under MIT.

## miniz_oxide

- Project: https://github.com/Frommi/miniz_oxide (pure Rust deflate/zlib)
- Licence: MIT OR Zlib OR Apache-2.0, used under MIT. The text is in
  [`third_party/licenses/miniz_oxide-LICENSE-MIT`](third_party/licenses/miniz_oxide-LICENSE-MIT)
  (from the crate archive).
- Use: a crates.io dependency of `crates/api` (`anaconda-api`, design §5
  step 8), version 0.8.9 pinned in `Cargo.lock` (already in the tree
  through `png`), to inflate the title's zlib-compressed storage reads, and
  of `crates/shader` (`anaconda-shader`, design §5 step 5), to inflate the
  console shader packed in a shader container. No miniz_oxide code is
  copied into this repository.

## bcpack-rs

- Project: https://github.com/Ahmet-Dedeler/bcpack-rs (a BCPack decoder),
  by Ahmet Dedeler.
- Licence: MIT OR Apache-2.0, used here under MIT. The texts are in
  [`third_party/licenses/`](third_party/licenses/) (`bcpack-rs-LICENSE-MIT`,
  `bcpack-rs-LICENSE-APACHE`), with the project's own notices in
  `bcpack-rs-THIRD_PARTY_NOTICES.md`.
- Use: `crates/bcpack` (`anaconda-bcpack`, design §5 step 8) is a port of its
  `src/{rans,tables,format,bc1,bcn,bc7,encode}.rs`, `data/*.json` and the
  synthetic tests in `tests/{modes,roundtrip}.rs`, at commit
  `c23cf5cef7e4aa94f505734a76ebb25c42dc5621`. Each file keeps its header.
  The command line tool, texture store reader and pixel decoder are not
  ported. `tools/bcpack-fit` reads the texture stores with the layout that
  reader uses (described, not ported), corrected on the player's stores: the
  chunk table starts at 0x10.
- Clean seeds in `crates/bcpack/data/measured/` (clean BCPack tables plan,
  step 3): the BC3, BC4 and BC5 pair ranks and the 205 BC7 control codes of
  modes 1, 3, 4, 5, 6 and 7 come from bcpack-rs commit `8b86a5e`, and the
  BC1 window seed (254 slots, `bc1_window_seed.json`) from commit `10bb2c3`.
  bcpack-rs solved both
  from retail data before any reference tables entered it. Its git history
  shows both commits are ancestors of, and earlier than, the GPL fill
  (`c55c5fa`) and the window corrections (`b1c3099`). The control codes also
  equal the rank rule that `crates/bcpack/tests/measured.rs` derives. The 80
  control codes of modes 0 and 2 are this project's own measurement (step 4,
  `tools/bcpack-fit` censuses 3 and 4 on the player's stores), judged with the
  public BC7 partition and anchor tables. The decoder takes the BC7 control
  codes and the BC3, BC4 and BC5 pair ranks from these measured files: the
  run thread found all four equal to the reference tables, entry for entry
  (2026-12-06), so the reference copies of them are no longer read. The
  measured BC1 window (`bc1_window.json`, step 4) keeps the seed in 179
  slots and guesses the other 76 from this project's own `bcpack-fit`
  reports (`tools/bcpack-fit/window_table.py`); it is not exact, so the
  decoder reads it only with `ANACONDA_BC1_WINDOW_GUESS`.
- Microsoft silicon-rans (https://github.com/microsoft/silicon-rans, MIT,
  commit `2f6827d`): bcpack-rs generated its rANS model tables
  (`crates/bcpack/src/tables.rs`) from that project's `mdu_minirans.v`, and
  its lane decoder (`src/rans.rs`) ports that file's `decoder` module. The
  licence text is in `bcpack-rs-THIRD_PARTY_NOTICES.md`.
- **GPL-derived tables, kept by the owner's decision (2026-12-04).** The
  dictionary tables in `crates/bcpack/data/reference/` (`bc3.json`,
  `bc4.json`, `bc5.json`, `bc7.json`, and 75 slots of `bc1_window.json`)
  were filled by bcpack-rs from the tables of a GPL-licensed reference
  decoder (its commit `c55c5fa`; `bc4.json` says so). DATA-RULES.md rule 6
  keeps GPL code out; the owner chose to keep these values as constants of
  the format. They are isolated in that folder and are to be replaced by
  tables rebuilt from the public format description alone, checked against
  this decoder's output; that change deletes the folder and this paragraph.

## Mesa register database (reference only)

- Project: https://gitlab.freedesktop.org/mesa/mesa,
  `src/amd/registers/gfx10-rsrc.json` (tag `mesa-24.0.0`)
- Licence: MIT (Advanced Micro Devices, Inc. and Mesa contributors).
- Use: the bit positions of the gfx10.3 buffer descriptor
  (`SQ_BUF_RSRC_WORD1` and `SQ_BUF_RSRC_WORD3`, and the values
  `GFX10_FORMAT_32_UINT` and `OOB_SELECT_STRUCTURED`) were read from it to
  name the fields `crates/wave` (`anaconda-wave`, design §5 step 5) checks
  in `memory.rs`. No Mesa code or file is copied into this repository.
- Use: the bit positions of the gfx10.3 image descriptor and sampler
  (`SQ_IMG_RSRC_WORD0..3` and `SQ_IMG_SAMP_WORD0..3`, the `gfx103`
  variants) and the value `GFX10_FORMAT_8_8_8_8_UNORM` were read from the
  same file, at
  https://gitlab.freedesktop.org/mesa/mesa/-/raw/mesa-24.0.0/src/amd/registers/gfx10-rsrc.json
  (unchanged on `main` for those registers when read); the values of
  those registers' enumerated fields (`SQ_TEX_CLAMP`, `SQ_TEX_XY_FILTER`,
  `SQ_TEX_DEPTH_COMPARE`, `SQ_IMG_FILTER_TYPE`, `SQ_SEL_XYZW01`,
  `SQ_RSRC_IMG_TYPE`), which that file does not carry, from
  `src/amd/registers/gfx9.json` at the same tag; and that the width and
  height hold the size less one and the base address its bits 47:8, from
  RADV's `src/amd/vulkan/radv_image_view.c` at the same tag. They name the
  fields `crates/wave` decodes in `image.rs` (image sample plan PR 2).
  No Mesa code or file is copied into this repository.
- Use: for the texture view formats of
  `crates/memory/src/list/shader_view.rs` (docs/shader-draw-form.md §12.4
  steps 83, 89 and 139), read at the tag `mesa-24.0.0` on 2027-01-01, and for
  step 139 on `main` on 2027-01-02: the values of the `GFX10_FORMAT_*` it
  names (`gfx10-rsrc.json`), and which of them D3D's packed 11-11-10 float is
  (`src/amd/common/gfx10_format_table.py`). No Mesa code or file is copied
  into this repository.
- Use: for the packed and scaled typed buffer formats of
  `crates/wave/src/memory.rs` (docs/shader-draw-form.md §12.4 step 119), read
  at the tag `mesa-24.0.0` on 2027-01-02 through the mirror
  https://github.com/chaotic-cx/mesa-mirror: the numbers of the
  `GFX10_FORMAT_*` from 0 to 77 (`gfx10-rsrc.json`, SHA-256
  `ab6deb6cea2daf6ef546b8ae5eff105d5939c9d8cd76a710f9f8064e6a2cf820`); that a
  packed format's name lists its channels from the highest bits down
  (`src/amd/common/gfx10_format_table.py`, SHA-256
  `e44f49e5b5c94c305c3c4f80bf1b3f3ea84092572c80f21896dec258b1e34733`), with
  the layouts of the formats it maps (`src/util/format/u_format.csv`, VMware,
  Inc., MIT, SHA-256
  `58d1a7a884bd41f2160105fb725e614bc0d8f2caee4646e795bd01d4fb3d1bd3`); and
  that R10G10B10A2 is `2_10_10_10` with its channels in order, whose alpha
  this generation reads signed without help (`src/amd/common/ac_shader_util.c`,
  SHA-256 `0f0843ccd47797bca88eecb739c985e1612057f7c7c22b829e70135590d40416`);
  and that the same table gives the scaled formats of 8 and 16 bits with fewer
  than four channels a channel select of 1 for alpha, which RADV writes into
  the descriptor beside the scaled format on gfx10
  (`src/amd/vulkan/radv_cmd_buffer.c`, SHA-256
  `f99d595dd913b24c4248f6c93d7f78ae6c519f3bc56825407ea15965e5d44be1`).
  Numbers and facts only: no Mesa code or file is copied into this repository.
- Use: for the size of an image and a load of a given level in
  `crates/wave/src/image.rs` (docs/shader-draw-form.md §12.4 step 110), read
  at the tag `mesa-24.0.0` on 2027-01-01: that an image's size is its T#'s
  sides halved by its base level and the one asked for, and its levels the
  last one less the base one and one more
  (`src/amd/common/ac_nir_lower_resinfo.c`); and that a level is given to
  `image_load_mip` counted from the view's first, which is the T#'s base level
  (`src/amd/compiler/aco_instruction_selection.cpp`,
  `src/amd/vulkan/radv_image_view.c`). No Mesa code or file is copied into
  this repository.
- Use: for the filters, the anisotropy fields and the footprint of an
  `image_sample` in `crates/wave/src/image.rs`,
  read on `main` on 2026-12-06: the sampler fields `ANISO_THRESHOLD`,
  `ANISO_BIAS` and `ANISO_OVERRIDE` (`gfx10-rsrc.json`), the values of
  `SQ_TEX_XY_FILTER` and `SQ_TEX_MIP_FILTER` (`gfx9.json`), that
  `src/amd/common/ac_descriptors.c` leaves `ANISO_OVERRIDE` clear by
  default (anisotropy kept on single-level images), that
  `src/amd/vulkan/radv_sampler.c` picks `ANISO_BILINEAR` for a linear
  filter whenever anisotropy is above 1x, and the quad lanes coarse
  derivatives subtract (lane 1 less lane 0 along x, lane 2 less lane 0
  along y) from `ac_build_ddxy` in `src/amd/llvm/ac_llvm_build.c`. No Mesa
  code or file is copied into this repository.
- Use: for the half-float interpolation in `crates/wave/src/input.rs`, read
  on `main` on 2027-01-01: that a pixel stage's parameter control registers
  each hold a half-float interpolation mode (`FP16_INTERP_MODE`,
  `src/amd/registers/gfx103.json`), so it is a whole parameter's, and which
  16-bit instructions keep the other half of their register on gfx10
  (`instr_is_16bit` in `src/amd/compiler/aco_ir.cpp`), the three 16-bit
  shifts of docs/shader-draw-form.md §12.4 step 101 among them. No Mesa code
  or file is copied into this repository.
- Use: for the constants of a mixed fused multiply-add
  (docs/shader-draw-form.md §12.4 step 95), read at the tag `mesa-24.2.0`
  on 2027-01-01: that a constant in a source read as a single float is that
  float's 32 bits, and that one literal holds two half floats, a source
  reading either by its select (`src/amd/compiler/aco_ir.cpp`,
  `aco_optimizer.cpp` and `tests/test_optimizer.cpp`). No Mesa code or file
  is copied into this repository.
- Use: for the 16-bit typed loads (docs/shader-draw-form.md §12.4 step 103)
  and the 16-bit results of an image read (step 120), read on 2027-01-01: the
  messages of the commits `9f155c21`, `3a35522c` (a 32-bit float rounds toward
  zero, a normalized value to the nearest half float) and `77252687` (a 32-bit
  integer clamps), written of texture reads, which
  `src/compiler/nir/nir_lower_mediump.c` on `main` counts on for buffers too;
  that gfx10 packs two results to a register (`src/amd/common/ac_gpu_info.c`)
  and keeps the half a load does not write (`src/amd/compiler/aco_ir.cpp`). No
  Mesa code or file is copied into this repository.
- Use: for the doubles (docs/shader-draw-form.md §12.4 step 121),
  `src/amd/compiler/aco_insert_fp_mode.cpp` on `main` (last changed by commit
  `e030ac5d537344dfa66917cf1509de4ac70afb18`; sha256
  `0476e9cf35c0357b38d8eaef0ef75ffc433bcd672a8757cf098d8379a2ff36b2`), read on
  2027-01-02: that a result of 64 bits is rounded by the half- and
  double-float round mode, and one of 32 bits, so that of `v_cvt_f32_f64`, by
  the single-float one. No Mesa code or file is copied into this repository.
- Use: for the output modifier (`float::Output` of `crates/wave`;
  docs/shader-draw-form.md §12.4 step 97): that the clamp is done after it
  (`src/amd/compiler/tests/test_optimizer.cpp`, same tag). No Mesa code or
  file is copied into this repository.

## AMD address library, as shipped in Mesa (reference only)

- Files, read on 2027-01-01, in `src/amd/addrlib/src/` on `main` of
  https://gitlab.freedesktop.org/mesa/mesa (compared with the mirror
  https://github.com/chaotic-cx/mesa-mirror): `gfx10/gfx10addrlib.cpp`
  (SHA-256
  `56e014dc21d1369e946a4b3ae954a2ab0aab7918e9dc247d75190c5bfecc0925`),
  `gfx10/gfx10SwizzlePattern.h` (SHA-256
  `9eebab3b83d184ff13ee856c3b6e0d02426d56f70f56bf7f3255c81fbf0c7012`) and
  `core/addrlib2.cpp` (SHA-256
  `72aa7593a401c9f2c07515eb10c466013ff0a55902ae0d3727369ec05368cb14`).
- Licence: MIT, Copyright (C) 2007-2026 Advanced Micro Devices, Inc.
- Use: in `crates/texture`, which coordinate bit gives each offset bit of a
  64 KiB block in `ADDR_SW_64KB_D` and where the levels in a mip tail start
  (`order.rs`, docs/shader-draw-form.md §12.4 step 89), and the block's
  shape, the tail's largest level and the order of a chain's blocks
  (`tiles.rs`); what `order.rs` refuses for: that a level's side is rounded
  up; that the chip's variants order 4-byte elements in two ways, and which
  chips have which (step 140); and what it says the console would do with
  rows: pad each to 256 bytes and put the smallest level first (step 139).
  The tables and rules are written anew from what those files say; no Mesa or
  AMD code or file is copied into this repository.

## AMD rectangle facing sources (reference only)

- Files and document, read on 2027-01-01:
  - Mesa's r600 driver, `src/gallium/drivers/r600/r600_state_common.c` on
    `main` of https://gitlab.freedesktop.org/mesa/mesa, read through the
    mirror https://github.com/chaotic-cx/mesa-mirror (SHA-256
    `f85cf694665c2d297a6e9ca18fee2050e30b12f310bd7d0235ed2bf2cef19b87`).
    Licence: MIT (Red Hat Inc. and Jerome Glisse).
  - AMD's LLPC, `lgc/lowering/CollectResourceUsage.cpp` on `dev` of
    https://github.com/GPUOpen-Drivers/llpc (SHA-256
    `9b59d209ecab22b1221cc41dc05559a42c4e223bc5ab50aff38a18a87f59a4c4`).
    Licence: MIT (Advanced Micro Devices, Inc.).
  - "Radeon Sea Islands 3D/Compute Register Reference Guide", revision 1.0,
    19 September 2012, https://www.x.org/docs/AMD/old/CIK_3D_registers_v2.pdf
    (SHA-256
    `3322089c5d6b5f211a15bdad30b72f18d48ad48e05207241cc9d398bd20a59d3`).
    By Advanced Micro Devices, Inc.; a public document, not a licensed
    source.
- Use: how AMD GPUs treat a rectangle list's facing, for the rule in
  `crates/pipeline/src/carried.rs` (docs/shader-draw-form.md §12.4 step
  68). Only behaviour was read; no text or code is copied into this
  repository beyond the words that step quotes.

## AMD cube map sources (reference only)

- Files and document, read on 2027-01-02:
  - "Fetching from cubes and octahedrons", T. Lottes, AMD, 2016,
    https://gpuopen.com/learn/fetching-from-cubes-and-octahedrons/ (SHA-256
    `e0c486ca7539c1103d3de828aa54cfe54599b53c12b2c7eebb6ccb866b07553b`). A
    public article, not a licensed source.
  - Mesa's `src/amd/common/nir/ac_nir_lower_tex_coords.c` on `main` of
    https://gitlab.freedesktop.org/mesa/mesa (SHA-256
    `64ad430f148fea29868044baafec93323933a5f619a0ce491535c5f552d79036`).
    Licence: MIT (the notice in the file).
  - AMD's LLPC, `lgc/builder/ImageBuilder.cpp` on `dev` of
    https://github.com/GPUOpen-Drivers/llpc (SHA-256
    `115837c89e7dd54202d754865029a525af7cf6187efc1479d6647ac4003e2854`), and
    PAL, `src/core/hw/gfxip/gfx9/gfx9Device.cpp` on `dev` of
    https://github.com/GPUOpen-Drivers/pal (SHA-256
    `577e618c48b3266183247d1f07c534033bdccf36dd23d65a1004364c229409f2`).
    Licence: MIT (Advanced Micro Devices, Inc.).
- Use: that a face runs from 1.0 to 2.0 in x and y and is named by 8 times the
  cube and the face, and that a cube's T# counts its depth and first layer in
  faces, for `on_face` in `crates/wave/src/image.rs`
  (docs/shader-draw-form.md §12.4 step 131). Only behaviour was read; no text
  or code is copied into this repository.

## AMD open source Vulkan driver, LLPC and PAL (reference only)

- Files, on `dev` when read on 2027-01-02. Licence: MIT (Advanced Micro
  Devices, Inc.).
  - LLPC, `lgc/lowering/VertexFetch.cpp` of
    https://github.com/GPUOpen-Drivers/llpc (SHA-256
    `b577c47abce04fdf3e5353936c8834debb4222cbc5dc2d75f6f413fd6e23b2b8`).
  - PAL, `src/core/hw/gfxip/gfx9/chip/gfx9_plus_merged_enum.h` of
    https://github.com/GPUOpen-Drivers/pal (SHA-256
    `f0bc4888b3cc78809b5098a6c24729436cfb3ca58ed4ea95f6f13b7f4153d5a5`).
- Use: for the packed typed buffer formats of `crates/wave/src/memory.rs`
  (docs/shader-draw-form.md §12.4 step 119): from LLPC, the bits of each
  channel of `11_11_10`, `10_10_10_2` and `2_10_10_10` from bit 0 up (its list
  for `10_11_11` comes to 31 bits and is not followed); from PAL, the numbers
  of the 77 `BUF_FMT_*` of this generation. Numbers and facts only: no code or
  file is copied into this repository.

## Direct3D 11.3 functional specification (reference only)

- Document: `d3d/archive/D3D11_3_FunctionalSpec.htm` as
  https://microsoft.github.io/DirectX-Specs/ serves it, fetched 2026-12-06
  (SHA-256
  `b3eeee598d3d0737f6aaff7121cd0fff9a2265e35b682ab7f6e62b4b45f476f9`).
- Use: the rules `crates/wave/src/image.rs` follows for a bilinear sample
  and its footprint: linear sample addressing (§7.18.8), the float to
  fixed point conversion (§3.2.4.1), 8 bits of subtexel precision
  (§7.18.16.1), mipmap selection (§7.18.10), the anisotropic ratio
  (§7.18.11) and the sampling invariants (§7.18.16.3). Only behaviour was
  read; no text or code is copied into this repository.
- Use, for the image loads, stores and gathers there and in
  `crates/shader/src/emit.rs` (docs/shader-draw-form.md §12.4 step 84), the
  same copy read again on 2027-01-01: a load past an edge reads 0 (§22.4.6),
  a typed store there writes nothing (§22.4.9), a gather's four texels and
  their order (§22.4.2), a float stored as UNORM, its clamp, its NaN and the
  0.6 ULP a host may be off by (§3.2.3.6), and the min and max of a NaN.
  That the console's image unit meets these rules is assumed, not checked
  on hardware. For a texture of several levels (step 89): a sampler's bias
  is added to a level given too, which is then held to its least level
  (§7.18.10, §7.18.11).
  For the level and the taps of an `image_sample` (step 90): the whole of
  §7.18.10 and §7.18.11, and the 0.5 ULP of an addition and a
  multiplication against the 1 ULP of a reciprocal and a root (§3.1.3.1,
  §3.1.3.2), and the error a logarithm may have (§22.10.8).
  For a bias and a level a program gives (step 98): `sample_b` (§22.4.16),
  with the range of its bias, and `sample_l` (§22.4.18). For 1D, 3D and 2D
  array images (step 102): an array's layer is the coordinate rounded to
  nearest even (§5.3.6.1) and is not filtered across. For a depth compare
  (step 107): `sample_c` and `sample_c_lz` (§22.4.19, §22.4.20), the compare
  of each texel before the filter, and the reference held to the format. For
  a level past the last (step 110): a load of it reads 0 (§22.4.6) and its
  sides are 0 (§22.4.14). For whole numbers and atomics (step 114): a number
  past what a format holds is stored as the largest it does (§3.2.3.13), and
  the atomics (§22.17.19 to §22.17.28): the format they ask for, that they
  write nothing past an edge, and that what one returns there is undefined.
  For a gather with offsets (step 120): the range of those of `gather4_po`
  (§22.4.4), and that an offset comes before the address modes (§22.4.15).
  For a view of no resource (step 122), read again on 2027-01-02: a load and
  a sample where nothing is bound give 0 in every channel (§7.18.17, §22.4.6,
  §22.4.15 to §22.4.20) and a size query 0 for the sides and the levels
  (§22.4.14). That a store through one is discarded is Microsoft's reference
  page of `ID3D12Device::CreateUnorderedAccessView`.
- Use, for a pixel program run with its whole quad (`crates/shader/src`,
  docs/shader-draw-form.md §11.7): the input coverage is 0 on a pixel that
  runs only for its neighbours (§16.3.2), and the fine derivatives are the
  differences along the pixel's own row and column (§22.5.4, §22.5.5).
- Use, for the typed buffer loads in `crates/wave/src/memory.rs` and
  `crates/shader/src/prelude.hlsl` (docs/shader-draw-form.md §12.4
  step 5), the same copy read again on 2026-12-07: integer conversions
  are exact, to 1/2 ULP of the infinitely precise result (§3.2.3.2);
  SNORM is `c / (2^(n-1) - 1)` with the most negative value -1.0
  (§3.2.3.3); UNORM is `c / (2^n - 1)` (§3.2.3.5); the float16 layout
  (§3.1.5); and widening to a wider float keeps infinities and makes a
  denormal normal (§3.2.2). It asks for a NaN to stay a NaN but not
  which, so a half-float NaN is refused (`memory::HALF_NAN`). That the
  console's buffer unit meets these rules is assumed, not checked on
  hardware. That a 32-bit channel is passed on unchanged is recalled, not
  read in any source. For the packed formats (step 119), the same copy read
  again on 2027-01-02: the floats of 11 and 10 bits, which have no sign, 5
  bits of exponent and 6 and 5 of fraction, and denormals, infinities and NaNs
  as a half float has (§3.1.6), and the bits of R10G10B10A2's channels.

## Khronos ARB_texture_compression_bptc specification (reference only)

- Document: the OpenGL extension specification
  `extensions/ARB/ARB_texture_compression_bptc.txt`, revision 9 (last
  modified 30 October 2019), as
  https://raw.githubusercontent.com/KhronosGroup/OpenGL-Registry/main/
  serves it, fetched 2026-12-04 (SHA-256
  `ab85a0e9b885a0fa1d23e18606b4bad1ab1eacc2bc18011806ea43d9c51bf666`).
- Licence: the document's own lines: "Copyright (c) 2010-2013 The Khronos
  Group Inc. Copyright terms at
  http://www.khronos.org/registry/speccopyright.html". No text of it is
  copied; only format constants are.
- Use: its partition tables `Table.P2` and `Table.P3` are `P2` and `P3` in
  `tools/bcpack-fit/src/flat.rs`; its 2-, 3- and 4-bit interpolation
  weights are `WEIGHTS_2`, `WEIGHTS_3` and `WEIGHTS_4` there, and that file
  builds BC7 colours by its rules (p-bits below the stored bits, the top
  bits repeated into the low ones). Its anchor tables equal the crate's
  `ANCHOR_2`, `ANCHOR_3A` and `ANCHOR_3B`, which a test checks.

## Khronos EXT_texture_filter_anisotropic specification (reference only)

- Source: `extensions/EXT/EXT_texture_filter_anisotropic.txt` of
  https://github.com/KhronosGroup/OpenGL-Registry, last updated 2018-05-23,
  fetched 2027-01-01 (SHA-256
  `609f6de39c38a99ba21d2e59b335fa7db92a453cf23b82ad0e42c9be695f6392`).
  Copyright NVIDIA Corporation.
- Use: where the taps of an anisotropic sample lie along its footprint and
  that each counts alike (`crates/wave/src/image.rs`,
  docs/shader-draw-form.md §12.4 step 90): the formula only, which
  Direct3D's specification leaves out. No text or code is copied into this
  repository.

## AMD machine-readable GPU ISA specification (reference only)

- Project: https://gpuopen.com/machine-readable-isa/, the archive
  `AMD_GPU_MR_ISA_XML_2026_08_06.zip` from
  https://gpuopen.com/download/machine-readable-isa/latest/, downloaded
  2026-12-04 (SHA-256
  `82404f1126761b7877595b622afa7e1f311f2f41e89a3abe9aaf8ad045c082e2`); its
  file `amdgpu_isa_rdna2.xml`.
- Licence: MIT. The file's own lines: `<Copyright>Copyright (c) 2026
  Advanced Micro Devices, Inc., or its affiliates.</Copyright>`,
  `<License>MIT</License>`, `<ReleaseDate>2026-02-20</ReleaseDate>`.
- Use: the instruction descriptions of `V_CVT_F32_UBYTE0`..`3`,
  `V_MUL_HI_U32`, `V_LSHL_ADD_U32`, `S_MULK_I32` and `S_BFE_U32` were read
  as the rule of each opcode `crates/wave` (`anaconda-wave`) runs and
  `crates/shader` lowers (`vector.rs`, `float.rs`, `scalar.rs`). They give
  `v_mul_hi_u32` and `s_mulk_i32` whole. They do not say that a shift
  count is masked, which bits a byte is, or where `s_bfe_u32`'s second
  source holds the offset and the width: those are from the guide below.
  No text or table of the file is copied into this repository.
- Use, for the first integer batch (`vector.rs`, `prelude.hlsl`): the
  descriptions of `V_MIN_U32`, `V_MAX_U32`, `V_MIN_I32`, `V_MAX_I32`,
  `V_MIN3_*`, `V_MAX3_*`, `V_FFBH_U32`, `V_FFBL_B32`, `V_FFBH_I32`,
  `V_LSHL_OR_B32`, `V_ADD_LSHL_U32`, `V_XAD_U32`, `V_OR3_B32`,
  `V_AND_OR_B32`, `V_ADD3_U32`, `V_MAD_U32_U24`, `V_MAD_I32_I24`,
  `V_BFE_U32`, `V_BFE_I32` and `V_PERM_B32` were read as the rule of each
  (which source holds which bytes of the permute; -1 when a bit search
  finds nothing). Where a description gives no rule, the interpreter's
  choice is its own and not checked on hardware: `V_BFE_I32` with a field
  that runs past bit 31 fills from bit 31.
- Use, for the scalar batch (`scalar.rs`, `prelude.hlsl`): the
  descriptions of `S_BREV_B32`, `S_MUL_HI_U32`, `S_MUL_HI_I32`,
  `S_MIN_U32`, `S_MAX_U32`, `S_MIN_I32`, `S_MAX_I32`, `S_ADDK_I32`,
  `S_BFE_I32` and `S_WAITCNT_VMCNT`, `_EXPCNT`, `_LGKMCNT` and `_VSCNT`,
  and their operand lists, were read as the rule of each: the minimum and
  maximum set SCC when the first source is the one selected; the
  reversal and the high products name no SCC output and leave it; the
  counter waits read their SDST operand and write nothing. Where a
  description gives no rule, the interpreter's choice is its own and not
  checked on hardware or against the guide below: on equal sources a
  minimum selects the second, so SCC is clear, and a maximum the first,
  so SCC is set (the rule of the later generations' guides, S0 < S1 and
  S0 >= S1, not re-read here); `S_ADDK_I32`'s
  "carry-out" SCC is the signed overflow, as the same words for
  `S_ADD_I32` are already run; `S_BFE_I32` takes its offset and width
  from the bits `S_BFE_U32` does and gives 0 for a width of 0; and a
  signed field that runs past bit 31 is refused
  (`scalar::SIGNED_FIELD_END`), as is a width of 32 or more.
- Use, for the provenance pass of `crates/shader` (`provenance.rs`): the
  value of `HW_REG_MODE` in the SIMM16 ID field (1); that
  `S_SETREG_IMM32_B32` writes the low bits of its literal; which scalar
  instructions take SCC as an implicit input (`S_ADDC_U32`, `S_SUBB_U32`,
  `S_CSELECT_B32`/`_B64`, `S_CMOV_B32`/`_B64`, `S_CMOVK_I32`) and which
  take M0 as one for a relatively indexed destination (`S_MOVRELD_B32`/
  `_B64`, `S_MOVRELSD_2_B32`); and the descriptions of `S_SWAPPC_B64`,
  `S_CALL_B64`, `S_SETPC_B64`, `S_ROUND_MODE` and `S_DENORM_MODE`; that
  the `S_CMPK_*` compares read their SDST operand and write only SCC, and
  that `S_ADDK_I32` adds to its SDST operand. Where `S_CALL_B64` jumps to
  is from the guide below.
- Use, for `s_setreg_imm32_b32` in `crates/wave` and `crates/shader`
  (`scalar::set_mode`): the same two facts (`HW_REG_MODE` is 1; the
  literal's low bits are written), and the description of
  `V_CVT_PKRTZ_F16_F32`, which rounds toward zero whatever the current
  round mode, so the half and double round mode changes no result the
  interpreter gives. The description does not say the pack ignores the
  denormal mode, so a value not zero below the smallest normal half float
  is refused by value (`vector::PACKED_HALF`). What MODE's bits hold is
  from the guide below.
- Use, for the typed buffer loads (`memory.rs`, docs/shader-draw-form.md
  §12.4 step 5): the descriptions of `BUFFER_LOAD_FORMAT_X` (the
  resource descriptor gives the data format) and `TBUFFER_LOAD_FORMAT_X`
  (the instruction's format overrides the descriptor's), and the MTBUF
  `FORMAT` field (7 bits at 19, read as the unified format; its legacy
  split is not used). The numbering of the unified formats
  (`memory::TYPED_FORMATS`) is the `BUF_FMT_*` names llvm-mc 18 prints for
  gfx1030 (the LLVM entry above); the RDNA 2 guide below gives the same
  numbers (step 119). Not read in any source, and so refused rather than
  guessed: what a channel select of a missing channel gives
  (`memory::SELECT`), how an element not aligned to its channel size reads
  (`memory::UNALIGNED`), and how an element that straddles the stride or
  `num_records` is range-checked (`memory::ELEMENT_STRADDLES`).

## AMD "RDNA 2" Instruction Set Architecture reference guide (reference only)

- Document: AMD publication 70648, dated 30 November 2020, as
  https://docs.amd.com serves it
  (`rdna2-shader-instruction-set-architecture.pdf`), fetched 2026-12-04
  (SHA-256
  `22aec03f2706dba2e148ffde1f3a25d5cdd42c71a96f95240aeb48d995d44795`).
- Licence: not an open one. The Specification Agreement inside the document
  lets it be reviewed as a reference and forbids duplicating any part of
  it. It is used as a reference for behaviour only: no text, table or
  pseudo-code of it is copied, and the rules are written in this
  project's own words and code.
- Use, by opcode entry: the shift count of `V_LSHLREV_B32`,
  `V_LSHRREV_B32`, `V_ASHRREV_I32` and `V_LSHL_ADD_U32` is bits 4:0 of its
  source; `V_CVT_F32_UBYTE0`..`3` read bits 7:0, 15:8, 23:16 and 31:24;
  `S_BFE_U32` takes the field's first bit from bits 4:0 of its second
  source and its width from bits 22:16, and sets SCC when the result is not
  zero; `S_MULK_I32` leaves SCC alone. The guide's overview of the four
  bit field extracts together gives the first bit as bits 5:0; the
  `S_BFE_U32` entry itself gives 4:0, as the 32-bit signed one does, and
  the two 64-bit entries give 5:0. The opcode's own entry is followed, so
  bit 5 is ignored. The guide does not say what
  `S_BFE_U32` gives for a width of 32 or more, so the interpreter refuses
  that (`scalar::FIELD_WIDTH`).
- Use, for `s_setreg_imm32_b32` (`scalar::set_mode`): the mode register's
  table (section 3.5) and the round and denormal modes' table (section
  6.4). MODE bits 3:0 are the round mode, bits 1:0 of it for single floats
  and 3:2 for double and half floats, and 0 rounds to nearest even; bits
  7:4 are the denormal mode, split the same way. The two tables write the
  denormal split differently (relative to the field in one, as MODE bits
  5:4 and 7:6 in the other); both give the same bits. The bits above 7
  (the NaN clamp and IEEE bits among them) are not run. The access
  instructions' table asks for an `S_NOP` between two consecutive
  `S_SETREG` of one register, while the section on wait states says none
  is needed for correct operation; the interpreter runs each instruction
  before the next, and a write it runs changes no state it keeps, so it
  does not depend on which holds.
- Use, by opcode entry, for the jumps and calls `crates/wave` runs
  (`jump.rs`, and `step` in `lib.rs`) and for the survey of
  `crates/shader` (`emit.rs`): `S_CALL_B64` goes to the instruction after
  it plus its signed immediate in dwords, as a branch does (so a survey
  walks into that place), and writes the return address to its SDST;
  `S_SWAPPC_B64` jumps to the address in SSRC0 and writes the return
  address to SDST; `S_SETPC_B64` jumps to the address in SSRC0;
  `S_GETPC_B64` (step 112) gives the address of the instruction after it. The
  return address is the instruction after the call by the entries' words
  and the PC plus 4 by their pseudo-code. These agree for a one-dword
  call but not when a literal dword follows the instruction word, so a
  call with a literal source is refused (`jump::CALL_LITERAL`); the
  machine-readable specification above lists `S_SWAPPC_B64`'s SSRC0 as a
  register operand.
- Use, for a scalar load through a buffer descriptor (`crates/wave`
  `memory.rs` and the prelude's `buffer_past`;
  docs/shader-draw-form.md §12.4 step 32): section 7.2.1 (a scalar buffer
  read uses only the descriptor's base address, stride and `num_records`,
  the stride only for the bound) and section 7.5 (the range check is per
  dword, and an out-of-range dword's read is not performed). The guide
  does not say what the register then holds; the zero is taken from the
  RDNA3 and RDNA4 guides below.
- Use, for the typed buffer formats (`memory::TYPED_FORMATS`;
  docs/shader-draw-form.md §12.4 step 119), the same copy read again on
  2027-01-02: section 8.2.8's table of the data formats. Each number it gives
  is the one llvm-mc prints. It leaves out 14 that llvm-mc and Mesa name (30
  to 35, 37 to 42, 46 and 47), which are refused (`memory::FORMAT`). It does
  not say where in the dword a packed format's channels lie.
- Use, for the image accesses of `crates/wave` (`image.rs`;
  docs/shader-draw-form.md §12.4 step 84), the same copy fetched again on
  2027-01-01: section 8.2 (UNRM is set for loads and stores; the dmask of
  a read, a store and a gather; addresses in VGPRs of their own; integer
  addresses without a sampler, and the order of x and y), and the opcode
  entries of `IMAGE_LOAD`, `IMAGE_STORE`, `IMAGE_SAMPLE_LZ` and
  `IMAGE_GATHER4_LZ`. It does not say what an access past an edge does nor
  the order of a gather's texels: those are the Direct3D specification's
  above. For an image of several levels (step 89), the same sections and the
  tables of the T# and S#: a load and the `_LZ` forms read the T#'s base
  level, and the S#'s least level counts from it. For the level and the taps
  of an `image_sample` (step 90), the S#'s table again: what its limits, its
  biases, its mip filter, its anisotropy ratio and the bit that takes the
  anisotropy off for one level do. For `IMAGE_SAMPLE_B` and `IMAGE_SAMPLE_L`
  (step 98): sections 8.2.4 and 8.2.5 (where the address VGPRs hold the bias
  and the level) and their opcode entries. For 1D, 3D and 2D array images
  (step 102): the address VGPRs of each (sections 8.2.3 to 8.2.5), the T#'s
  types, depth and first layer, and the S#'s clamp and filter along z. For
  `IMAGE_SAMPLE_C_LZ` (step 107): section 8.2.5 (where the address VGPRs hold
  the reference) and the S#'s compare function. For step 110: how 16-bit
  coordinates are packed (table 41), where the level of `IMAGE_LOAD_MIP` is
  (table 42), and its entry and that of `IMAGE_GET_RESINFO`. For the image
  atomics (step 114): the dmask each takes, where its data is read and given
  back (section 8.2.5), and the opcode entries. For step 120: which address
  VGPR holds the offsets and their bits (section 8.2.5), and how 16-bit
  results are packed (table 41). For cube maps (step 131): what names a face
  and a place on it, with an S# and without (tables 42 and 43), the T#'s type,
  depth and first layer (table 45), and the S#'s bit that keeps a filter on one
  face (table 46).
- Use, for waves of 32 lanes (`Wave64::wave`; docs/shader-draw-form.md
  §12.4 step 88): sections 2.1, 3.3, 3.9 and 6.2.3 (a program is compiled
  for one wave size; in a wave of 32 lanes the upper halves of EXEC and VCC
  are not used, and EXECZ and VCCZ follow the lower ones; which operands are
  lane masks), and the entries of `V_READLANE_B32`, `V_WRITELANE_B32` (the
  lane modulo the wave's size), `V_MBCNT_HI_U32_B32` and the 32-bit
  `S_*_SAVEEXEC` and `S_*_WREXEC`. The guide does not say what a read of
  EXEC's upper half gives there, so it is refused (`access::EXEC_UPPER`).
- Use, for `V_SIN_F32` and `V_COS_F32` (`crates/wave/src/float/turn.rs`;
  docs/shader-draw-form.md §12.4 step 92): their opcode entries, which give
  the unit of the input and the results of five values each.
- Use, for half-float arithmetic (`crates/wave/src/half.rs`;
  docs/shader-draw-form.md §12.4 step 113): the opcode entries of the `_F16`
  opcodes it names and of the packed ones (sums, products and the fused
  multiply-add are rounded once, by the round mode; the reciprocal, the root
  and the power of two are within 0.51 units in the last place; the sine and
  the cosine take turns), and the VOP3P fields (op_sel and neg_lo are the low
  result's, op_sel_hi and neg_hi the high one's). The packed entries give no
  precision: they are taken to round as the others.
- Use, for the doubles (`crates/wave/src/double.rs`), the exchange and the
  packed shifts (docs/shader-draw-form.md §12.4 step 121): the opcode entries
  of `V_ADD_F64`, `V_CVT_F32_F64` (each half a unit in the last place),
  `V_SWAP_B32`, `V_PK_LSHLREV_B16` and `V_PK_LSHRREV_B16`, and table 24 (the
  round mode doubles share with half floats).
- Use, for the output modifier (`float::Output` of `crates/wave`;
  docs/shader-draw-form.md §12.4 step 97): section 6.2 (the three factors; a
  result of -0 is made +0; ignored where the mode keeps denormals in results,
  or where the IEEE bit is set).
- Use, for docs/shader-draw-form.md §12.4 step 103: the `DS_*` entries of
  section 12.13 (what each LDS atomic does and returns, and that the compare
  value of `DS_CMPST_B32` comes first); section 8.1.4 (two 16-bit results to
  a register); and sections 9.1 and 9.3.1 (a global access's two forms of
  address, and its signed 12-bit offset). The guide calls the LDS atomics
  unordered and gives no order of the lanes.
- Use, for the small opcodes of docs/shader-draw-form.md §12.4 step 95: the
  entries of the `S_CMPK_*` (which relations sign-extend the constant and
  which zero-extend it), `V_BFI_B32`, `V_MED3_U32`, `V_MED3_I32`,
  `V_PACK_B32_F16`, `V_FMAMK_F32`, `V_FMAAK_F32`, `V_FMA_LEGACY_F32` (a zero
  times anything is 0), `V_FMA_MIXLO_F16` and `V_FMA_MIXHI_F16`, with what
  `OP_SEL` and `OP_SEL_HI` select for the three mixed opcodes.
- Use, for the opcodes of docs/shader-draw-form.md §12.4 step 101: the
  entries of `V_CMP_CLASS_F32` and `V_CMPX_CLASS_F32` (the ten classes, in
  the order of their bits), `V_CUBEID_F32`, `V_CUBESC_F32`, `V_CUBETC_F32`
  and `V_CUBEMA_F32` (the axis taken of two equal ones, and each face's
  signs), `V_CVT_PK_U8_F32`, `V_ALIGNBIT_B32`, `V_BFM_B32`, `S_BFM_B32`,
  `S_ABS_I32`, `V_MUL_HI_I32`, `V_MUL_I32_I24`, `V_MUL_HI_I32_I24`, and the
  16-bit and 64-bit shifts (how many bits of the count each reads). It does
  not say whether the float mode makes a denormal a zero before its class is
  read, nor how `V_CVT_PK_U8_F32` rounds or what a value outside 0 to 255
  gives.
- Use, for the integer compares of docs/shader-draw-form.md §12.4 step 115:
  section 12.9's tables of compares (the conditions of `V_CMP_*` and
  `V_CMPX_*` of the types `I16`, `U16`, `I64` and `U64`; a 16-bit type has no
  `F` and no `T`), and section 6.2.1 (how a literal is made 64 bits).
- Use, for the indexed moves of docs/shader-draw-form.md §12.4 step 116:
  section 6.6's table of opcodes (what `V_MOVRELS_B32` and `V_MOVRELD_B32`
  add M0 to) and sections 3.6.1 and 6.2.6 (what a VGPR number past those a
  wave is given reads and writes).
- Use, for the opcodes of docs/shader-draw-form.md §12.4 step 117: sections
  6.9 and 13.3.9 (what DPP does to source 0, and to a lane whose source is
  outside its row), section 12.13's entries of `DS_READ_U16`,
  `DS_READ_U16_D16_HI`, `DS_WRITE_B16` and `DS_WRITE_B16_D16_HI`, and section
  12.12's of `V_ALIGNBYTE_B32` and `V_ADD_NC_U16`. It takes
  `V_ALIGNBYTE_B32`'s count of bytes from five bits, more than the two dwords
  it shifts hold.
- Use, for an export to `null` (docs/shader-draw-form.md §12.4 step 106):
  sections 11.1, 11.2.1 and 12.17 (it sends no data, only it may enable no
  channel, EXEC at an export with VM is which pixels are valid, and the last
  export has DONE).
- The sentence under LLVM llvm-mc above ("no AMD manual text or table was
  read or copied") is about `crates/rdna`'s tables and still holds for
  them.

## AMD "RDNA 1.0" Instruction Set Architecture reference guide (reference only)

- Document: "RDNA 1.0" Instruction Set Architecture Reference Guide, dated
  25 September 2020, as https://gpuopen.com/download/RDNA_Shader_ISA_25September2020.pdf
  serves it, fetched 2026-12-07 (SHA-256
  `4c0de2f448343fc2ced043a1485bf987f7b8b9283ac97747efbca231764adf4d`).
  `crates/wave/src/memory.rs` already named it for MUBUF addressing; the
  RDNA 2 guide above could not be fetched again on 2026-12-07.
- Licence: not an open one. Its Specification Agreement, like the RDNA 2
  guide's, lets it be reviewed as a reference and forbids duplicating any
  part of it. It is used for behaviour only: no text, table or
  pseudo-code of it is copied, and the rules are written in this
  project's own words and code.
- Use, for the lane buffer writes of `crates/wave` (`store.rs`; compute
  replay plan C1): section 8.1.5.1 (an out-of-range write writes nothing;
  an atomic is range-checked whole), section 8.1.3 (an atomic reads its
  data from the VGPRs from VDATA and returns to VDATA), section 8.1.10.1
  (`glc` on an atomic returns the value before the operation), and the
  MUBUF opcode entries of section 12.14 for `BUFFER_ATOMIC_SWAP`,
  `_CMPSWAP` (the new value in the first data dword, the compare value in
  the second), `_ADD`, `_SUB`, `_SMIN`, `_UMIN`, `_SMAX`, `_UMAX`, `_AND`,
  `_OR` and `_XOR`. The descriptions of the same opcodes in the
  machine-readable specification above agree (the original value is
  returned only with `glc`).
- Not stated in the guide, and so refused rather than guessed: what an
  out-of-range atomic with `glc` returns (`store::ATOMIC_RETURN`). A write
  past a raw descriptor's bound is refused (`memory::NOT_GIVEN`), as a load
  there already is.
- Not stated in the guide either: the order in which the lanes of one
  instruction write. The interpreter's rule is its own, one order the
  hardware may take and not measured on it: lanes write in ascending
  order, lane 0 first, each lane's atomic seeing what the lanes before it
  wrote, so a later lane's store to a dword is the one kept. Each
  instruction where two active lanes write one dword is counted in
  `Wave64::lane_order_chosen`, and the shaders lowered from such programs
  are to count it as `Hatch::ShaderApproximate`.
- Use, for the typed buffer formats (`memory::TYPED_FORMATS`;
  docs/shader-draw-form.md §12.4 step 119), the same copy read again on
  2027-01-02: its table of the data formats gives the numbers llvm-mc prints
  for all 77, the 14 that the RDNA 2 guide leaves out among them.
- Use, for the half floats of `crates/wave` (`input.rs`, `vector.rs`;
  docs/shader-draw-form.md §12.4 step 85): section 10.4.2.1 and the opcode
  entries of `V_INTERP_P1LL_F16` and `V_INTERP_P2_F16` (which operands are
  half and which single floats, and how a word of the attribute is picked),
  and those of `V_CVT_F16_F32`, `V_CVT_F32_F16` and `V_CVT_PKRTZ_F16_F32`
  (the first follows the round mode, the last does not, and the first two
  give and take half denormals).

## Published methods

- Rounding to odd: S. Boldo and G. Melquiond, "Emulation of a FMA and
  correctly rounded sums: proved algorithms using rounding to odd", IEEE
  Transactions on Computers 57(4), 2008. Use, for docs/shader-draw-form.md
  §12.4 step 113: a value rounded to odd with at least two bits more than a
  second rounding keeps is rounded by that one as the value itself would be.
- The error of a sum: D. E. Knuth, "The Art of Computer Programming", volume
  2, section 4.2.2. Use, for the same step: what rounding to nearest took
  from a sum, found with four more sums. Both are used as methods; no text or
  code of them is copied.

## AMD "RDNA3" and "RDNA4" Instruction Set Architecture reference guides (reference only)

- Documents: the "RDNA3" Instruction Set Architecture Reference Guide,
  dated 15 August 2023, and the "RDNA4" Instruction Set Architecture
  Reference Guide, as AMD publishes them. Neither could be fetched again
  from this environment on 2026-12-08 (AMD's site answered with a page,
  not the document). The first was fetched on 2027-01-01 (SHA-256
  `d87bdd09e85839e86c1374b5485f76c57cbb81a3bfbd4eb8a5ab197509151a72`); no
  SHA-256 of the second is recorded; record one when it is next fetched.
- Licence: not an open one. They are used as a reference for behaviour
  only: no text, table or pseudo-code of them is copied, and the rules
  are written in this project's own words and code.
- Use, for a scalar load through a buffer descriptor (`crates/wave`
  `memory.rs` and the prelude's `buffer_past`;
  docs/shader-draw-form.md §12.4 step 32): section 8.4.1 of each (the
  bound is `num_records` times the stride, or `num_records` bytes when
  the stride is 0, and a byte offset at or past it is out of range; the
  out-of-range dwords of a load read zero, and a partly out-of-range
  load's in-range dwords read as usual). The RDNA 2 guide above does not
  contradict this; the zero is counted as `Hatch::ScalarLoadPastBoundZero`.
- Use, for the mixed opcodes of `crates/wave/src/mix.rs` and
  `v_pack_b32_f16` (docs/shader-draw-form.md §12.4 step 95), the "RDNA3"
  guide alone: that a half result is the single-float sum rounded again,
  that a source not read as a half float is 32 bits read as a single one
  (section 7.5's table of `OP_SEL`), and that an inline constant read as a
  half float is in the low word. This generation's guide above says the
  first two less plainly and does not contradict them. It does not say what
  the constant's high word then holds; this one says zeros, and that read is
  refused.
- Use, for docs/shader-draw-form.md §12.4 step 103: section 9.3.1 of each
  (how a typed buffer load rounds to 16 bits) and section 12.5.1 of each (the
  lanes of an LDS atomic run in no stated order, one at a time); and the
  "RDNA3" guide's `BUFFER_LOAD_D16_FORMAT_X` and `_XYZ` (the last high half is
  kept). Its LDS compare-store takes its data registers the other way round
  from this generation's, whose guide is followed.
- Use, for docs/shader-draw-form.md §12.4 step 117, the "RDNA3" guide alone:
  section 7.7.1's table of what a DPP16 lane with an EXEC bit of 0 at its
  source does (with FI 0 and no bound control it writes nothing). Section
  13.3.9 of this generation's guide says only that FI 0 reads such a source
  as zero.

## AMD "Graphics Core Next Architecture, Generation 3" reference guide (reference only)

- Document: revision 1.1, dated August 2016, as
  https://gpuopen.com/download/AMD_GCN3_Instruction_Set_Architecture_rev1.1.pdf
  serves it, fetched 2026-12-08 (SHA-256
  `8e49a3767b337ec8aff451494c654c84c026720de8e3fa35177b0656f4bc2853`).
- Licence: not an open one; the document grants no licence. It is used as
  a reference for behaviour only: no text, table or pseudo-code of it is
  copied.
- Use, as a comparison only (docs/shader-draw-form.md §12.4 step 32):
  section 7.2.3 clamps a strided scalar buffer load only when the offset
  is greater than the stride times `num_records`, one byte off the RDNA3
  guide's at-or-past. Nothing is built on it.
