//! `anaconda-measure`: measure first, then build.
//!
//! A [`Recorder`] collects, frame by frame:
//!
//! - bytes copied between CPU and GPU, by [`Category`], and how many of those
//!   bytes were the same as last time (copies that need not have happened);
//! - dirty bytes found by write watching;
//! - every [`Hatch`]: a wait, draw, copy, readback or shader that was
//!   skipped, forced or approximated;
//! - CPU time per named thread;
//! - the bytes the Rust heap and the whole process hold ([`memory`]);
//! - and, once a second, how evenly frames were presented ([`pace`]).
//!
//! Title threads cannot reach the frame loop's `&mut Recorder`, so they count
//! their hatches in a shared [`HatchTally`], which [`Recorder::absorb`] folds
//! in at the end of each frame and of the run.
//!
//! [`Recorder::summary`] turns that into a [`Summary`]: mean, p95, max and
//! total per counter. The host stamps it with its build id. A summary saved
//! from a known-good run is the baseline; [`compare`] lists what got worse. Summaries hold game behaviour, so they
//! live in the local work folder, never in git (DATA-RULES.md).

pub mod memory;
pub mod pace;
pub mod utc;

pub use pace::{Pacing, Spread};
pub use utc::utc_now;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

/// Switch naming the file a run writes its [`Summary`] to. The host reads it;
/// a program that starts another one (the regression runner) sets it.
pub const OUT_SWITCH: &str = "ANACONDA_MEASURE_OUT";

/// What a CPU ↔ GPU copy was for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Category {
    Texture,
    Buffer,
    RenderTarget,
    Constants,
    Streaming,
    Readback,
}

impl Category {
    pub const ALL: [Category; 6] = [
        Category::Texture,
        Category::Buffer,
        Category::RenderTarget,
        Category::Constants,
        Category::Streaming,
        Category::Readback,
    ];
}

/// An escape hatch: work skipped, forced or approximated. The goal of every
/// build step is to bring its hatches to zero (`docs/design.md` §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Hatch {
    /// A fence or memory-value wait let work run before it was met.
    SyncForcedPass,
    /// A draw or dispatch dropped: its pipeline was missing or still
    /// compiling, or nothing replays it yet.
    DrawDropped,
    /// A pipeline the title asked for that could not be made.
    PipelineMissing,
    /// A shader run in an approximate form (for example wave64 not exact).
    ///
    /// A lowered shader counts it for float results that are not established
    /// (`anaconda_shader::Lowered::approximations`): once each time the
    /// outcome of a wave or of a draw is read, when the program holds such an
    /// instruction, whether or not that wave ran it. In a run each made
    /// dispatch of such a program counts it, and each made draw, whose launch
    /// SGPRs are assumed too. There are six kinds. A result that rounds
    /// assumes the console rounds to nearest even; that count goes when the
    /// program resource register, which holds the float mode, reaches the
    /// launch. A half float converted, packed, summed, compared and the like
    /// assumes that the console keeps half denormals, and a converted one
    /// that it keeps a NaN's payload; that count goes when that register does
    /// and a captured run shows the console's half NaNs. A result with an
    /// output modifier assumes that single denormals are flushed and the IEEE
    /// bit is clear, without which the console ignores the modifier; that
    /// count goes with that register too. A reciprocal, root, power of two or
    /// base-two logarithm runs as a stand-in for the console's, which is
    /// within about one unit in the last place (correctly rounded, but for
    /// `v_rsq_f32`, the reciprocal of the rounded root, and `v_exp_f32` and
    /// `v_log_f32`, within 0.51 units), and so does each sine and cosine
    /// (within 0.51 units too; no reference says how near the console's are);
    /// that count goes when a captured run establishes the console's results.
    /// A float made a byte of a dword (`v_cvt_pk_u8_f32`) is taken to round
    /// toward zero and to be held to 0 to 255; that count goes when a
    /// captured run shows the console's bytes. A typed buffer load of 16 bits
    /// a result (`d16`) assumes how the console makes a wider one 16 bits: a
    /// float cut toward zero, a normalized value rounded to nearest, an
    /// integer clamped; that count goes when a captured run shows its
    /// results.
    ///
    /// Every write whose result can hang on the lanes' order counts it too:
    /// a store or atomic to memory, an LDS write, and an LDS atomic that
    /// returns or compares; that goes when the order is measured, or is shown to
    /// decide nothing the title reads.
    ///
    /// Every image access counts it too (docs/shader-draw-form.md §11.10):
    /// a sample's bilinear weights, snapped to 256ths (a 3D image's along z
    /// too, whatever the S#'s `PERF_Z` asks for), and its footprint
    /// gate, a gather's order of texels, a store's rounding, and what a
    /// load or store past an edge does are D3D's rules, not established on
    /// the console; that goes when a captured run matches them. So is the
    /// texel a sample of a cube map takes past a face's edge, which is that
    /// face's and not the next one's (§12.4 step 131); that goes once the
    /// filter crosses the edge.
    ///
    /// A `v_permlane16_b32` or `v_permlanex16_b32` whose op_sel bit 3 is set
    /// beside bit 0 counts it too: the guides call the bit reserved, and it is
    /// taken to do nothing (docs/shader-draw-form.md §12.4 step 132); that
    /// goes when a captured run shows the results.
    ///
    /// A program that reads its own address (`s_getpc_b64`) counts it too, as
    /// the address is a made one; that goes when the console's is known, or
    /// the program is shown to read only its own data by it. No switch turns
    /// any off.
    ShaderApproximate,
    /// A made draw whose vertex entry fetches its inputs from a vertex
    /// buffer as the host writes the fetch (design vertex-fetch.md F8):
    /// the join of the layout to the shader's inputs by semantic, the
    /// registers the console's fetch writes and keeps, UNORM as the byte
    /// over 255, and a NaN of a half float widened to a quiet one are
    /// assumed, not read from the console. Counted once per such draw. Removed when a picture and a hardware reference
    /// confirm those assumptions (vertex-fetch.md F1, F4, F5).
    VertexFetchAssumed,
    /// A made draw whose pixel entry interpolates (reads I/J or a P10 or P20
    /// difference, docs/shader-draw-form.md §11.6), runs its pixel's whole
    /// quad (§11.7), or has the mark of waves of 32 lanes in its record, whose
    /// meaning is assumed as [`Hatch::ComputeLaunchAssumed`] says (§12.4 step
    /// 88). I and J from the host rasteriser, in v0 and v1 (PERSP_CENTER only,
    /// the input enables not read), the host geometry entry's vertex order,
    /// P10 and P20 as correctly rounded single-float differences of vertex 0,
    /// or half-float ones of each word, and a rectangle's fourth corner on the
    /// plane of the other three are assumed. So are, for a whole quad, I and J
    /// at the pixels of it the host does not cover, 0 in a register such a
    /// pixel never wrote, and EXEC at launch: the pixels the host covers,
    /// where one that failed an early depth test may count as covered, and
    /// where a rectangle list's quad on its diagonal is launched twice, once
    /// for each of the host's two triangles. Counted once per such draw. No
    /// switch turns it off.
    /// Removed when the pixel stage record's input enables and the console's
    /// attribute and provoking-vertex state are read (draw-form §8 step 7), a
    /// captured frame matches I/J and the interpolated values, a run has
    /// shown what the console launches a quad's other pixels with, and the
    /// mark's meaning is confirmed.
    InterpolationAssumed,
    /// A made draw of a rectangle list whose pipeline asks to cull back
    /// faces: the host draws it with no culling and its front stencil
    /// operations (docs/shader-draw-form.md §3). That a rectangle is never
    /// a back face on the console is inferred from public drivers, not seen
    /// on it. Counted once per such draw. No switch turns it off. Removed
    /// when a console picture of such a draw, or a hardware reference for
    /// its GPU, shows how it culls one.
    RectangleCullAssumed,
    /// A wave of a lowered shader stopped before `s_endpgm`, or never ran:
    /// it reached an instruction the translator refuses or does not lower
    /// yet, a word that does not decode, a branch outside the program, or
    /// the step limit that guards a runaway loop. What it had not yet done
    /// was not done. Counted once per such wave, when its outcome is read
    /// (`anaconda_shader::Lowered::outcome`). Removed when step 5's
    /// translator lowers every instruction the title's shaders run.
    ShaderStopped,
    /// A copy skipped because a target used a stand-in format, or a
    /// captured frame whose shown target could not be read back (not one
    /// 8-bit RGBA sample, or a host failure; first-draw PR L), or a copy
    /// into a texture of the title (list slots 85 and 86) not made: what its
    /// destination holds is then counted as `PlaceholderTexture` by each
    /// read, also one given the older bytes of title memory there
    /// (docs/shader-draw-form.md §12.4 steps 128 and 139).
    CopySkipped,
    /// A CPU read of GPU-written memory that was not read back.
    ReadbackDropped,
    /// A placeholder or neutral texture drawn instead of the real one, or one
    /// that may lack what the host or the title last put at its address
    /// (docs/shader-draw-form.md §12.4 step 139).
    PlaceholderTexture,
    /// A texture the host loaded from title memory, where the title reads
    /// its files' bytes or writes its own (docs/shader-draw-form.md §12.4
    /// steps 89 and 139). Three things are assumed: that its bytes lie, tiled,
    /// in the order the GPU vendor's public address library gives for the
    /// description's layout, or in rows, where the host's own answers put
    /// them, which no run has checked yet; that they do not change between
    /// two views the title makes of them, as nothing watches them; and that
    /// they lack nothing the host drew, stored or copied over them: a read
    /// where the host noted such work at their address counts
    /// `PlaceholderTexture` too, but none is noted at another address of the
    /// same memory, or of a resource released since.
    /// Counted once for each made draw or dispatch that reads one. Removed
    /// when a run has checked the order, the pool's write watch answers for
    /// the bytes, and what the host writes there reaches them.
    TextureLoadAssumed,
    /// An `image_sample`, `image_sample_b` or `image_sample_l` whose level of
    /// detail and anisotropic taps are not shown to be the console's own
    /// (docs/shader-draw-form.md §11.10): the level and the ratio come from
    /// D3D's reference rules, the taps' places from Khronos' anisotropic
    /// extension, a level or bias the program gives is rounded to 256ths, a
    /// bias past D3D's 16 either way is held to it, and its S#'s `PERF_MIP`
    /// and `MIP_POINT_PRECLAMP` are not looked at.
    /// Counted once for each made draw or dispatch that is given an image one
    /// of them reads, whether or not its S# and T# leave anything to choose.
    /// Removed when the console's rules are established.
    SampleFootprintAssumed,
    /// A draw whose pixel program stores to an image or a buffer, or counts
    /// in one, under a depth, stencil or depth bounds test that may reject its
    /// pixel (docs/shader-draw-form.md §12.4 steps 124 and 138): the host tests after
    /// the program, so a rejected pixel's store is kept, and which of the
    /// two comes first on the console is a field of the program's record
    /// whose reading no run has checked. Counted once for each such made
    /// draw, whether or not a pixel was rejected. Removed when the field is
    /// read and the host's entry follows it.
    PixelStoreDepthAssumed,
    /// A draw whose vertex or pixel program was given a region of title
    /// memory to store to (docs/shader-draw-form.md §12.4 steps 130 and
    /// 138). How often the host runs a vertex, and in what order it runs
    /// vertices or pixels, is its own choice, as it is the console's, so
    /// stores that meet may leave something else, and a typed store of
    /// channels narrower than a dword that meets another a mix of both. A
    /// pixel run with its quad stores its own dwords alone, so what it then
    /// loads may lack what the quad's others stored. And the host reads the
    /// same bytes through another buffer in the draw's other stages and in
    /// its index buffer, where D3D12 says nothing of which of the two a read
    /// sees. Counted once for each such made draw, whether or not a lane
    /// stored. Removed when the title's programs are shown to store and load
    /// nothing these can change.
    DrawStoreAssumed,
    /// A result of an occlusion query written for the title as not known
    /// (docs/shader-draw-form.md §12.4 steps 126 and 136), one for each: a
    /// draw of the query was not made, reached a shader stop or may have read
    /// an old count, the title did not end it, its list was never executed or
    /// the host could not count.
    /// The title skips its visibility callbacks for such a result (read in
    /// run 76); that this leaves the object shown is inferred. Removed when
    /// every draw is made and none stops.
    QueryResultUnknown,
    /// An unimplemented console function that returned a value under
    /// `ANACONDA_STUBS=log` (its declared failure, else 0) so the run could
    /// go on. Deleted in step 11, when the stub report is empty.
    StubReturned,
    /// A finished frame never shown: a newer one replaced it before the
    /// window took it, or the window took it but could not present it.
    FrameDropped,
    /// A GPU presenter could not be attached, so frames were copied to the
    /// window with the CPU instead. Also each captured frame read from the
    /// last draw's target, a stand-in for what the present-like call
    /// presents (first-draw PR L), until that call is read.
    PresentFallback,
    /// A clock stood in for the monitor's vertical blank (the display wait
    /// could not be opened, failed, was late or ran at another rate), so
    /// frame events only approximate it.
    VblankFromClock,
    /// Tearing presents were asked for (`ANACONDA_D3D12_SYNC=tearing`) but
    /// the display cannot tear, so presents wait for the vertical blank.
    TearingUnsupported,
    /// A patch-plan site found only by the linear sweep, never by
    /// recursive descent, patched at load: the bytes may be data decoded
    /// as code, so the rewrite could change data. Counted once per such
    /// patch applied. Removed when descent proves each site is code, for
    /// example by bounding the jump table in front of it through its
    /// caller.
    SweepOnlyPatch,
    /// A TLS callback changed the image's callback list. Windows re-reads
    /// the list after each callback; the host runs the list parsed at load,
    /// so an added callback is not run. Counted once per callback that
    /// changed it. Removed when the host walks the live list, which needs
    /// relocated list entries to be told from preferred-base ones.
    TlsCallbackListChanged,
    /// The title registered a function to run at exit (`atexit`); the host
    /// does not serve `exit` yet, so it never runs. Counted once per
    /// function registered. Removed when the host serves `exit`.
    AtExitDropped,
    /// The title asked for a module the host does not serve
    /// (`GetModuleHandle` of a console DLL), and got none, where the console
    /// has it loaded. Counted once per such call. Removed when every
    /// console DLL the title names is served.
    ModuleNotServed,
    /// The title opened a registry key the host does not serve, and was
    /// told it is missing, where the console may have it. Counted once per
    /// such open. Removed when every key the title reads is served.
    RegistryKeyNotServed,
    /// Console memory the GPU sees (graphics page protection, or the GPU
    /// virtual memory layout) served as plain CPU memory, which no GPU
    /// resource tracks: a commit the run's GPU memory refused, or a run
    /// with no GPU. Counted once per such commit or layout call. Removed
    /// in step 2, when every GPU allocation becomes a GPU resource.
    GpuMemoryNotTracked,
    /// A title `int3` (a debug assert, as `__debugbreak` compiles to) was
    /// stepped over under `ANACONDA_STUBS=log`, as the console's retail
    /// asserts carry on past it. Counted once per breakpoint hit. Under
    /// `trap` the run stops there instead. Removed when no assert fires.
    TitleBreakpointSkipped,
    /// The title set an unhandled-exception filter
    /// (`SetUnhandledExceptionFilter`) or a C runtime error handler
    /// (`_set_invalid_parameter_handler`, `_set_purecall_handler`); the host
    /// keeps it but never calls it, as a title exception nobody handles
    /// stops the run. Counted once per handler set. Removed when the host
    /// runs the handler before stopping.
    ExceptionFilterNotRun,
    /// The title's input has one gamepad, read from the PC's controller or
    /// keyboard, whose device description is a stand-in. Counted once per
    /// input object made and once on the first description read. Removed
    /// when the description is filled from the PC's device.
    InputNotServed,
    /// A call on the title's storage factory, which the host gives so
    /// start-up has it but does not serve yet. Counted once per call.
    /// Removed in step 8, when streaming serves the console's storage APIs.
    StorageNotServed,
    /// The title asked for a file and was told it does not exist, where the
    /// console has its packaged files. Counted once per open or lookup.
    /// Removed in step 8, when the title's files are served.
    FileNotServed,
    /// The title looked up a game runtime function the host's stand-in
    /// does not serve, or asked the runtime for an interface it does not
    /// serve, and got none. Counted once per lookup or query. Removed when
    /// the runtime functions and interfaces the title uses are served
    /// (step 11).
    GameRuntimeNotServed,
    /// The title started its network and was told it is not ready: the
    /// host serves no network, so the title runs offline. Counted once per
    /// start-up. Removed if a network is ever served.
    NetworkNotServed,
    /// A call on the title's graphics device, which the host gives so
    /// start-up gets past device creation but does not serve yet, or the
    /// device's creation itself. Counted once per call. Also a served call
    /// whose effect nothing reads yet: a buffer view made at an address
    /// (docs/shader-draw-form.md §9.2), until a root table is decoded.
    /// Also each list value write (slot 71): one an execute made, whose
    /// effect no run has shown yet and which lands at submission; one it
    /// could not write; and one no execute took.
    /// Removed in step 3, when the translator serves the device.
    GraphicsNotServed,
    /// A list barrier record (list slot 146) the host did not apply: its
    /// layouts have no host state (one to undefined needs none and is not
    /// counted), the host names no resource for it, the
    /// host failed, or its list was reset before any execute took it.
    /// Counted once per record. Removed in step 3, when the resolver names
    /// every title resource and every logged layout maps.
    BarrierNotApplied,
    /// A list buffer barrier record (list slot 146, a buffer group) checked
    /// and applied as nothing: the host keeps no state for title buffers,
    /// as a draw reads them from title memory. Counted once per record.
    /// Removed when the host keeps title buffers as host resources.
    /// Also each barrier on every resource (list slot 26, one unordered
    /// access record on a null resource), once per call: every dispatch the
    /// host makes already ends in a barrier on each title region it wrote.
    /// That part is removed when the call is recorded as a command, once
    /// host work is made without such a barrier.
    BufferBarrierSkipped,
    /// A list buffer copy (list slot 15) made on the CPU when its list is
    /// executed, before the replay, not in order with the draws on the host
    /// GPU's timeline; or one not made (unreadable or unwritable, or its
    /// list reset before any execute took it). Counted once per copy, made
    /// or not. Removed when copies are replayed on the host GPU in order.
    BufferCopyOnCpu,
    /// An unserved list call that `ANACONDA_LIST_UNMARKED` lets pass
    /// without marking its list, so the draws after it replay as if the
    /// call did nothing (first-draw PR M). Counted once per call. Removed
    /// with the switch, when those list methods are served.
    ListCallUnmarked,
    /// The title asked for a signed-in user and got the host's one local
    /// user, who has no account, profile or saves online. Counted once per
    /// user added. Stays while the host serves no account.
    UserStandIn,
    /// The title opened its save provider and got one that only reads:
    /// saves come from `ANACONDA_SAVE_DIR` when set, and nothing the title
    /// writes is kept past the run. Counted once per provider opened.
    /// Removed when saves are written to disk.
    SaveNotKept,
    /// The title opened a movie with the video middleware and got a handle
    /// that decodes nothing: the movie reports its size and frame rate, and
    /// no frame is ever drawn. Counted once per movie opened. Removed when
    /// movies are decoded.
    VideoNotDecoded,
    /// A storage read of BCPack texture blocks (§5 step 8) whose rebuilt
    /// blocks rest on a dictionary slot the ported decoder's tables do not
    /// fix, so those blocks may differ from the console's. Counted once per
    /// such block. Removed when the decoder's tables are complete.
    TextureBlocksUnfitted,
    /// A BCPack BC1 chunk decoded with the measured best-guess preset
    /// window that `ANACONDA_BC1_WINDOW_GUESS` selects (§5 step 8), whose
    /// blocks may differ from the console's where they read a wrongly
    /// guessed slot. Counted once per chunk. Removed with the switch.
    Bc1WindowGuess,
    /// A made mesh draw (docs/shader-draw-form.md §12.4 step 4), whose
    /// waves are launched as `anaconda_wave::mesh::launch` launches them:
    /// EXEC every lane, the wave's place in its group in bits 24 to 27 of
    /// `s3` (its other bits as the draw's launch block gives them), and
    /// `v5` the thread's number, group times 128 plus its place in the
    /// group. Those facts are read off the title's code, not seen on the
    /// console. Counted once per such draw. Removed when a console capture
    /// shows a mesh wave's launch registers.
    MeshLaunchAssumed,
    /// A made indirect mesh draw (docs/shader-draw-form.md §12.4 step 6),
    /// whose group counts were read from title memory when its list was
    /// executed, as three u32 x, y, z, with nothing showing the title's GPU
    /// does not write them. Counted once per such draw, and once per
    /// indirect mesh dispatch skipped for a count of 0 read from a buffer
    /// nothing marked GPU-written (compute replay plan C6). A buffer a
    /// barrier marked counts as no mark for the bytes of an argument that
    /// no writable view read from a dispatch's root table overlaps, as for
    /// `ComputeIndirectAssumed` (docs/shader-draw-form.md §12.4 step 19),
    /// whatever stales the buffer. Those reads past work whose writes are
    /// not known are counted again as `IndirectUnseenPastUnknown`. Removed when
    /// GPU-written memory is tracked and compute dispatches are replayed
    /// (docs/design.md §5 step 6).
    MeshIndirectAssumed,
    /// A made compute dispatch (compute replay plan C4), whose waves are
    /// launched as `anaconda_wave::compute::launch_wave` launches them:
    /// EXEC the lanes its threads fill, each thread's numbers in its group
    /// from `v0` and the group's numbers in the SGPRs after the user SGPRs,
    /// as many of each as the program's record asks for
    /// (docs/shader-draw-form.md §12.4 step 82), a group's threads in its
    /// lanes along x, then y, then z, and the threads a group read from the
    /// container's `PSV0` part. Those facts follow public descriptions of
    /// the GPU family, not a console capture; the order of the threads in
    /// the lanes is not in the document the rest is from. A wave is of 32
    /// lanes when the program's record is marked with 0x20 at +0x14 and of
    /// 64 when with 0 (§12.4 step 88). No document names that mark: it is a
    /// correlation of run 334, where each of the 551 compute programs that
    /// stopped at a 32-bit EXEC operation has it and no program without it
    /// stopped at one. The launch rows starting at s4 (compute replay plan
    /// D) are read off the title's compute programs' code, not a capture
    /// either. The lanes past a partial group's threads hold their lane
    /// number in `v0` (in a group of more than one dimension, numbers as a
    /// thread's) and zero or the head's values elsewhere, and run if the
    /// program widens EXEC; the hardware leaves their state undefined.
    /// Counted once per such dispatch. Removed when a console capture
    /// shows a compute wave's launch registers.
    ComputeLaunchAssumed,
    /// The host replayer submitted the work it had recorded so far in an
    /// execute and waited for it to run, so an indirect argument a made
    /// dispatch, or a made draw's stores, may have written could be read
    /// on the CPU (compute replay plan C6). A real wait, not a skipped one:
    /// it is counted because it splits the execute's host work and costs frame
    /// time. Counted once per wait. Removed by a host `ExecuteIndirect`
    /// (compute replay plan C10), built only if the count costs frames.
    IndirectFlush,
    /// A made indirect compute dispatch (compute replay plan C7), whose
    /// group counts were read from title memory in command order as three
    /// u32 x, y, z: the layout of the console's own dispatch argument type
    /// is taken to be D3D12's, and nothing shows that the title's GPU does
    /// not write a buffer no barrier or copy marked. Counted once per such
    /// dispatch, and once per indirect dispatch skipped for a count of 0
    /// read from such a buffer. A buffer a barrier marked counts as no
    /// mark for the bytes of an argument that no writable view read from a
    /// dispatch's root table overlaps (docs/shader-draw-form.md §12.4 step
    /// 18): nothing shows the title's GPU writes them through a view the
    /// host never saw. That holds whatever stales the buffer, even work
    /// whose writes are not known (step 19); those reads are counted again
    /// as `IndirectUnseenPastUnknown`.
    /// Removed when a run shows the argument's layout and
    /// GPU-written memory is tracked whole (docs/design.md §5 step 6).
    ComputeIndirectAssumed,
    /// An indirect argument read from a buffer that a refused dispatch of a
    /// compute program the owner accepts as a partial writer
    /// (`ANACONDA_PARTIAL_WRITERS`: a group-shared cull pass that writes
    /// only part of what it names) names through a writable view in its
    /// root tables, refused while the buffer was open
    /// (docs/shader-draw-form.md §12.4 step 18). The buffer is not left
    /// stale for it: the read goes ahead with the bytes the made work left.
    /// Every other refused writer stales what it names. Counted once per
    /// such read. Removed by the group form, compute replay plan step C8
    /// (LDS replay). An argument no writable view in its tables reaches
    /// is read as the CPU's and not counted here
    /// (`ComputeIndirectAssumed`, `MeshIndirectAssumed`).
    ComputePartialWriter,
    /// An indirect argument read as the CPU's because no writable view
    /// read from a dispatch's root table so far overlaps its bytes, from a
    /// buffer that work whose writes are not known left stale since it
    /// was last opened (docs/shader-draw-form.md §12.4 step 19): a mark, a
    /// refused dispatch whose descriptor slots hold no host record, a
    /// program that may reach heap records the queue does not read, a
    /// dispatch whose tables were not read whole, a made dispatch whose
    /// wave stopped, or work before the buffer's first barrier record.
    /// That writer may have written the argument through a view the host
    /// never read, or its tables may be read only in a later execute.
    /// Counted once per such read, made or of a count of 0, on top of
    /// `ComputeIndirectAssumed` or `MeshIndirectAssumed`. Removed when
    /// GPU-written memory is tracked whole (docs/design.md §5 step 6).
    IndirectUnseenPastUnknown,
    /// An indirect argument a writable view read from a dispatch's root
    /// table reaches, none of whose bytes is stale, read from a buffer that
    /// work whose writes are not known ran over while it was open
    /// (docs/shader-draw-form.md §12.4 step 47): a mark, a refused or
    /// stopped dispatch of unknown writes, or work before the buffer's
    /// first barrier record. Such work is taken to write only through the
    /// writable views its own tables showed the queue. It is wrong when
    /// the argument's producer wrote it through a view no table read
    /// showed (one refused after a mark): the read then takes what an
    /// earlier frame left there. `ANACONDA_UNKNOWN_STALES_ARGUMENTS=1`
    /// refuses such reads instead. Counted once per such read, made or of
    /// a count of 0. Removed when GPU-written memory is tracked whole
    /// (docs/design.md §5 step 6).
    IndirectSeenPastUnknown,
    /// A frame wait (device method 80, op 2) kept a shorter interval than
    /// the one the title set, because `ANACONDA_FRAME_HZ` asked for more
    /// frames a second. Frames may then run ahead of the title's own
    /// timing, which its animation and physics may assume, so such a run
    /// only measures how fast the host can go. Counted once per wait so
    /// shortened. Removed with the switch in step 3, when frame waits
    /// follow frame events and the GPU work their tokens stand for.
    FrameIntervalShortened,
    /// A made compute dispatch whose program gathers from an image
    /// (`image_gather4_l`, `image_gather4_l_o`): no image is bound, and
    /// every gathered texel is taken to be +0.0, the far plane of a
    /// reversed depth range, as if the depth pyramid a cull program tests
    /// against held no occluder, so nothing is culled by occlusion.
    /// Counted once per made dispatch of such a program, whether or not a
    /// lane reached a gather. Removed when the depth pyramid's pass is
    /// replayed and its image bound to the compute entry
    /// (docs/shader-draw-form.md §12.4 step 24).
    DepthPyramidAssumed,
    /// A dispatch refused only because its program is group shared (since
    /// §12.4 step 35, only a group of more waves than a compute entry runs
    /// together), of a program the owner names in
    /// `ANACONDA_PARTIAL_WRITERS`, whose writes are not known (its tables
    /// not read whole, a descriptor the host did not write, the view heap,
    /// or code writes its tables do not name): taken to have written
    /// nothing, so it stales no buffer and later readers take the bytes
    /// the made work left (docs/shader-draw-form.md §12.4 step 28). The
    /// risk is wrong counts or lists, so missing or extra draws, not a
    /// fault. Counted once per skipped dispatch. Removed with the switch in
    /// the step after a run shows it at 0 with the group form (§12.4 step
    /// 35).
    GroupSharedPassSkipped,
    /// A made compute dispatch whose program loads scalars through a
    /// descriptor, whose dwords wholly past the bound read 0
    /// (docs/shader-draw-form.md §12.4 step 32). The RDNA 2 ISA guide
    /// says only that the read "is not performed" for such a dword; the
    /// zero is the RDNA3 and RDNA4 guides' rule. Counted once per made
    /// dispatch of such a program, whether or not a dword was past: the
    /// lowered entry does not report the dwords it zero-filled (the
    /// interpreter counts them, `Wave64::past_bound_zeroed`). Removed
    /// when a hardware test of the console, or its own guide, settles the
    /// value.
    ScalarLoadPastBoundZero,
    /// A made compute dispatch whose program runs LDS instructions on an
    /// LDS of the assumed size, 32 KiB, the most a D3D compute shader may
    /// declare (docs/shader-draw-form.md §12.4 step 35): no container
    /// field giving a program's own size is known yet. Exact for a
    /// program that stays within its own allocation, not known otherwise.
    /// Counted once per made dispatch of such a program. Removed when the
    /// size is read from the container (step 35's evidence step, L0).
    LdsSizeAssumed,
    /// A table slot a made compute dispatch's program names, holding a
    /// buffer whose first byte is in no held commit and whose base has a
    /// high half other than 0, passed over with no region
    /// (docs/shader-draw-form.md §12.4 step 48): an access through it
    /// stops the wave, counted `ShaderStopped`, and the dispatch's writes
    /// go stale. Counted once per such slot of a made dispatch. Also
    /// counted for a made mesh draw (step 86), and for a made draw with a
    /// stage that names the table of a root parameter other than 0 (step
    /// 93) or the view heap (step 104): once per slot that its mesh stage
    /// or such a stage names, when
    /// the draw is not given the slot's buffer to its end. Such a buffer is
    /// in no held commit from its base or from a later byte, in a commit not
    /// opened, or past the most regions, and a read there stops the wave.
    /// Removed when a run shows what those slots hold and they are either
    /// given memory or shown never to be read.
    SlotInNoCommitPassedOver,
    /// A buffer view at an address (device slot 70) served though its
    /// bytes were past the 64 KiB cap of the creation-time check or not
    /// readable title memory when it was made (docs/shader-draw-form.md
    /// §12.4 step 50): on the console a view is an address and a size,
    /// and what a dispatch may touch through it is checked when it is
    /// used. Counted once per such view made. Removed when a run shows
    /// each such view's buffer in a held commit at its first use.
    ViewOverUncheckedBytes,
    /// A buffer a view heap record at a root constant's index names, its
    /// base in held memory, given regions for part of its span only (the
    /// held commits from its base, up to its entry's regions, a commit not
    /// opened ending the walk) or none of it (a low-half base an earlier
    /// region would misread) (docs/shader-draw-form.md §12.4 step 52).
    /// A load past them stops the wave, counted `ShaderStopped`. Counted
    /// once per such record of a made dispatch. Removed when adjacent
    /// pages of one section are one allocation (step 48, option 1) or a
    /// run shows no stop through such a buffer.
    HeapRecordPartlyGiven,
    /// A made dispatch on a wide compute entry, or a stage of a made draw
    /// whose launch names the view heap, that stopped at a load whose buffer
    /// only its waves knew, and reported its address: the held commit there
    /// is given to the program's later dispatches, up to 256 commits a
    /// program, four where FXC compiled the entry, or to every later draw, up
    /// to 1,024 in all, the oldest replaced (docs/shader-draw-form.md §12.4
    /// steps 56, 123 and 134). This one's waves stopped, counted
    /// `ShaderStopped`. Counted once per such dispatch or stage whose address
    /// was learned or replaced one. Removed when a run shows none.
    RegionLearnedFromStop,
    /// A list barrier record (list slot 146) that names a subresource the
    /// host holds out of step with the title's barriers, applied from the
    /// states the host holds what it names in to the record's after state,
    /// not from the title's before (docs/shader-draw-form.md §12.4 steps 57
    /// and 125). The host's contents are the ones its own barriers kept,
    /// which may not be the title's. Counted once per such record applied.
    /// Removed when every barrier record the title makes is applied, so no
    /// subresource is left out of step.
    BarrierFromHostState,
    /// A call or batch of the queue's page mappings (queue slot 31) not
    /// served: the title GPU ranges it maps or unmaps are not changed on
    /// the host, so the GPU side does not see the change
    /// (docs/shader-draw-form.md §12.4 steps 60 and 60b). Counted once
    /// per call refused whole (also under
    /// `ANACONDA_QUEUE_PAGE_MAPPINGS_REFUSED`), else once per batch
    /// refused. Removed when a run shows it at 0.
    PageMappingNotServed,
    /// A view the queue's page mappings made read-write on the host over a
    /// range whose protection gives the CPU no such access: the title
    /// could read memory the console faults on (it writes through its CPU
    /// twin address instead). Counted once per view
    /// (docs/shader-draw-form.md §12.4 step 60b). Removed in step 60c (a
    /// reserved buffer with tile mappings needs no host view) or step 2.
    PageMappingCpuVisible,
    /// A page the queue's page mappings map right after the run before it
    /// in address but not in pool pages, so one title GPU range becomes
    /// two views the GPU side sees apart (docs/shader-draw-form.md §12.4
    /// step 60b). Counted once per such split. Removed in step 60c.
    PageMappingSplit,
    /// A view the queue's page mappings made again for the pages of a view
    /// that lie outside a span unmapped: the host unmaps whole views, so
    /// those pages are dropped and mapped again, which the console never
    /// does, and a list executed on another thread in between finds them
    /// not committed (docs/shader-draw-form.md §12.4 step 60b). Counted
    /// once per view made again. Removed in step 60c (tile mappings
    /// change one page at a time).
    PageMappingRemade,
    /// A made draw's stage or a made dispatch whose lanes stopped at the
    /// GPU step limit, or were not launched after one did: what they had
    /// not done was not done (docs/shader-draw-form.md §12.4 step 61).
    /// Counted once per stage of a piece whose step-limit slot is nonzero,
    /// when the piece's stops are read; `ShaderStopped` still counts the
    /// same stop. `ANACONDA_GPU_STEP_LIMIT=0` removes the limit to
    /// compare. The guard stays (design §3): a frame is exact only with
    /// this at 0.
    GpuStepLimitHit,
    /// A mesh draw not made because its bound targets are the one
    /// signature every device loss followed (docs/shader-draw-form.md
    /// §12.4 step 64): the pipeline whose first submission lost the device
    /// is never submitted, so what it would draw is missing. Counted once
    /// per such refused draw (it is also counted `DrawDropped`).
    /// `ANACONDA_MESH_FAULT_GUARD=0` makes it, to compare and to read the
    /// device's own fault lines. Removed with the guard in the step that
    /// fixes the fault.
    MeshDrawFaultGuarded,
    /// A resource over title memory whose last reference the title
    /// released: its record and host textures are kept, as descriptors
    /// made from it name its object and may still be used
    /// (docs/shader-draw-form.md §12.4 step 66). Counted once per such
    /// resource. Removed when views carry what they need and the address
    /// table of design §2.1 replaces the object (step 67).
    ResourceKeptPastRelease,
    /// A draw entry text dropped to stay under `ANACONDA_DRAW_TEXT_MIB` was
    /// lowered again from the copy of the title's code kept for it when the
    /// host asked for it: the
    /// lowering ran twice, the second time on the thread that asked
    /// (docs/shader-draw-form.md §12.4 step 66). Counted once per such
    /// lowering. Removed, with the bound, once a run that lowers entries at
    /// the first draw (step 75) counts none.
    DrawTextRebuilt,
    /// A draw entry text dropped for the bound could not be lowered again:
    /// the lowering of its kept code failed, as it did not the first time,
    /// so this is a bug. Its pipeline is refused (§12.4 step 66). Removed
    /// with `DrawTextRebuilt`.
    DrawTextLost,
    /// A call of the queue's page mappings (queue slot 31) served as views
    /// of the pool's pages while `ANACONDA_QUEUE_TILE_MAPPINGS` asks for
    /// tile mappings (docs/shader-draw-form.md §12.4 step 67.3): the GPU
    /// reads the title GPU range through a host view of its own, not
    /// through a reserved buffer's tiles. Counted once per call served so.
    /// Removed when the tile path serves every call, or with the switch.
    PageMappingNotTiled,
    /// A write-watched title region that draws, or dispatches' tables of
    /// learned commits (§12.4 step 123), read, kept in system RAM while
    /// `ANACONDA_VRAM_TWINS` asks for a card-memory twin: it did not fit
    /// the card's budget less the reserve, or its buffer was refused
    /// (docs/design.md §2.5; docs/shader-draw-form.md §12.4 step 67.5).
    /// Counted once per region per open: a region opened again tries
    /// again. Removed when residency (design step 9) moves regions.
    TwinSpilled,
    /// A title region that is read as for `TwinSpilled` and the OS does not
    /// write-watch (a section view, a placeholder, a reserve made before the
    /// switch), so it keeps the in-place path with `ANACONDA_VRAM_TWINS` on
    /// (§12.4 step 67.5). Counted once per region, at its first read.
    /// Removed at stage 67.5d, with page protection or tile homes for
    /// views.
    TwinNotWatched,
    /// A title region that is read as for `TwinSpilled` and that a dispatch,
    /// or a draw that stores, is given as a region to write, or a
    /// value write names, so it keeps the in-place
    /// path with `ANACONDA_VRAM_TWINS` on: a twin the GPU writes needs the
    /// tracked readback of design §2.3 (§12.4 step 67.5). A twin made
    /// before is retired. A region only the GPU uses is not counted.
    /// Counted once per region. Removed at stage 67.5c.
    TwinGpuWritten,
    /// A twin's copy-in failed (its watch read, a written range outside
    /// it, the copy list or its send): the region left the twins (§12.4
    /// step 67.5). Counted once per region. Removed when a run shows it
    /// at 0.
    TwinCopyFailed,
    /// A twin let go of, or a region that was read kept in system RAM, with
    /// `ANACONDA_VRAM_TWINS` on, because more of the title's file reads
    /// were in flight than the host tracks: the OS may write such a read
    /// past the write watch (test W7), so no twin is trusted for the rest
    /// of the run (§12.4 step 67.5b). Counted once per region. Expected 0.
    /// Removed with the switch at stage 67.6.
    TwinUnseenReads,
    /// The spans of the title's ended file reads outgrew the list kept
    /// between two twin copy jobs, so every twin was copied whole once in
    /// place of the read pages (§12.4 step 67.5b): an approximated copy.
    /// Counted once per overflow. Expected 0. Removed with the switch at
    /// stage 67.6.
    TwinReadsCollapsed,
    /// A returned file read of the title's whose `OVERLAPPED` could not be
    /// read when polled, taken as ended on the assumption that the title
    /// lets go of an `OVERLAPPED` only once its read is over (§12.4 step
    /// 67.5b). Counted once per read. Expected 0. Removed with the switch
    /// at stage 67.6.
    TwinOverlappedUnreadable,
    /// A title reserve the OS refused with `MEM_WRITE_WATCH`, made again
    /// without it while `ANACONDA_VRAM_TWINS` is on: its regions keep the
    /// in-place path, counted `TwinNotWatched` when read (§12.4 step
    /// 67.5). Counted once per reserve. Removed with the switch at stage
    /// 67.6.
    TwinReserveUnwatched,
    /// The D3D12 Agility SDK was wanted (`ANACONDA_AGILITY_SDK=1`) and not
    /// used: its files were absent or the runtime refused them, so devices
    /// run on the OS's own D3D12, and what needs the newer runtime (GPU
    /// upload heaps, design §2.1) is not there (step 67.0a). Counted once
    /// per tally when the host's devices are made. Goes when the SDK is
    /// fetched (`tools/agility-sdk/fetch.py`).
    InboxRuntime,
    /// A title commit an upload home was wanted for (§12.4 step 67.6) kept
    /// system RAM because the device has no card memory the CPU writes
    /// (no GPU upload heaps, nor the vendor's CPU-visible video memory,
    /// step 67.14) or the start-up probe failed. Counted once per commit. Removed with
    /// `ANACONDA_UPLOAD_HOMES` in design step 9.
    UploadHomeNotAvailable,
    /// A title commit an upload home was wanted for kept system RAM: past
    /// the card's budget or `ANACONDA_VRAM_MIB` (with the padding a map
    /// off the 64 KiB grain needs), or its heap, buffer or map was
    /// refused. Counted once per commit. Removed with residency (design step 9).
    UploadHomeSpilled,
    /// A GPU-visible reserve and commit at no address, the shape an upload
    /// home takes, that the title did not declare `PAGE_WRITECOMBINE`: kept
    /// in system RAM, as the CPU may read it (design §2.1). Counted once per
    /// commit while `ANACONDA_UPLOAD_HOMES` is on. Removed once CPU reads
    /// are measured (sampled page protection) to choose homes by.
    UploadHomeNotDeclared,
    /// A decommit of part or all of an upload home: its pages are zeroed
    /// and kept committed, as card memory cannot be decommitted in place.
    /// Counted once per decommit. Removed with residency (design step 9).
    UploadHomeDecommitKept,
    /// The host's commit was over `ANACONDA_RAM_MIB` (§12.4 step 67.8):
    /// the kept draw text was dropped, to be
    /// made again if asked for. Counted once per shed. Removed when
    /// residency gives system RAM a budget of its own (design step 9).
    RamCapShed,
    /// The host's commit was still over `ANACONDA_RAM_MIB` at the check
    /// after a shed: the run was ended with its full report. Counted once.
    /// Removed with [`Hatch::RamCapShed`].
    RamCapStopped,
    /// A check of `ANACONDA_RAM_MIB` was skipped: the system gave no
    /// commit split that time, so the cap did not act. Counted once per
    /// skipped check. Removed with [`Hatch::RamCapShed`].
    RamCapUnread,
    /// A pool touch census (`ANACONDA_POOL_TOUCH_CENSUS`, §12.4 step
    /// 67.9) skipped work: the line was busy (a title thread held the
    /// physical-page table or the census), or the OS refused a view's
    /// working-set query or trim, so that view's pages are neither touched
    /// nor cold that line, or `ANACONDA_POOL_VRAM` is on, whose own trim
    /// the census would upset (step 67.12). Counted once per busy or
    /// refused line and per refused view. Removed with the switch in step
    /// 67.13.
    PoolCensusSkipped,
    /// A pool touch census's `VirtualUnlock` of a view succeeded: the
    /// view's pages were locked (no host code locks any, so a driver did),
    /// and the call unlocked them instead of trimming them, forcing a
    /// change of their state. It is the direct sign that something pins
    /// pool pages. Counted once per view per line. Removed with the switch
    /// in step 67.13.
    PoolCensusUnlocked,
    /// A host graphics pipeline state let go past `ANACONDA_PIPELINES_KEPT`
    /// was made again when a draw asked for it, on the replay thread, from
    /// its entries' kept code (docs/shader-draw-form.md §12.4 step 67.13):
    /// the driver's create ran twice. Counted once per remake, taken from
    /// the host's counts when they are read. Removed when a run shows the
    /// cap is never reached, or with the cap.
    PipelineRemade,
    /// A draw refused because a pipeline state let go could not be made
    /// again (its code was not read back from the spill file, step 67.13).
    /// It is tried again at the next draw. Counted once per refused draw.
    /// Expected 0. Removed with `PipelineRemade`.
    PipelineNotRemade,
    /// An execute that ended with more pipeline states kept than
    /// `ANACONDA_PIPELINES_KEPT`, as it drew all of them: the cap did not
    /// hold (step 67.13). Counted once per such execute. Removed with
    /// `PipelineRemade`.
    PipelinesOverKept,
    /// Compiled draw entry code read back from the spill file past
    /// `ANACONDA_COMPILED_CODE_MIB` (step 67.13): a file read on the replay
    /// thread in place of memory. Counted once per blob read. Removed when a
    /// run shows none, or with the bound.
    CompiledCodeReread,
    /// The compiled code's spill file could not be made or written: from
    /// then on all compiled code stays in memory, past
    /// `ANACONDA_COMPILED_CODE_MIB` (step 67.13). Counted once per run.
    /// Expected 0. Removed with the bound.
    CompiledCodeSpillFailed,
    /// `ANACONDA_POOL_VRAM` is on and the pool cannot be kept in card
    /// memory: the device has no card memory the CPU writes, the adapter is
    /// integrated, heaps open at commit, or the write-fault handler did not
    /// install (docs/shader-draw-form.md §12.4 step 67.11). Every pool view
    /// keeps the per-view path in system RAM. Counted once per run.
    /// Removed with the per-view path in design step 9.
    PoolVramUnavailable,
    /// A pool view the GPU used lies across two chunks, so each chunk it
    /// touches keeps the per-view path in system RAM (§12.4 step 67.11).
    /// Counted once per chunk. Removed when a run shows it at 0 or chunks
    /// follow the views.
    PoolChunkCrossed,
    /// A GPU-visible pool view of pages whose allocation the GPU was never
    /// told (no GPU at the allocation): kept on the per-view path (§12.4
    /// step 67.11). Counted once per view. Expected 0.
    PoolChunkNoSection,
    /// A pool chunk's twin was dirty in 16 of the last 64 copy jobs: the
    /// CPU writes it about every frame, so it leaves for the per-view path in system RAM
    /// (§12.4 step 67.11). Counted once per chunk. Removed with
    /// residency in design step 9.
    PoolTwinHot,
    /// The OS refused a page protection change over a pool chunk with a
    /// twin: the chunk leaves for the per-view path (§12.4 step 67.11).
    /// Counted once per chunk. Expected 0.
    PoolProtectRefused,
    /// A file read of the title's was refused with `ERROR_NOACCESS` while
    /// the pool had twins, which a protected page left unpinned would
    /// cause: every chunk leaves for the per-view path for the run (§12.4
    /// step 67.11). Counted once per run. Expected 0.
    PoolReadRefused,
    /// The OS refused to trim pool pages of a twinned chunk from the
    /// working set, or to say which are in it: those pages are not counted
    /// trimmed and keep their RAM until a later sample
    /// (docs/shader-draw-form.md §12.4 step 67.12). Counted once per
    /// chunk per sample. Expected 0. Removed with residency in design
    /// step 9.
    PoolTrimRefused,
    /// A trim of pool pages found pages someone had locked, and unlocked
    /// them: no host code locks any, so trimming stops for the run, with
    /// one loud line (§12.4 step 67.12). Counted once per run. Expected 0.
    /// Removed with residency in design step 9.
    PoolTrimUnlocked,
    /// The run's card memory the CPU writes is the vendor's CPU-visible
    /// video memory in upload-type heaps (docs/shader-draw-form.md §12.4
    /// step 67.14): a home there takes no GPU write, so a dispatch into one
    /// is refused (said once per program). Counted once per run, once the
    /// homes' probe passed. Not removed in design step 9 with the
    /// comparison switch: the vendor path stays while any supported system
    /// offers no GPU upload heaps; removed when homes written by
    /// dispatches are routed elsewhere.
    CardMemoryReadOnly,
}

impl Hatch {
    /// Every hatch, in declaration order: `ALL[h.index()] == h`. A hatch
    /// missing here has no summary line, so a gate on hatch counts would not
    /// see it.
    pub const ALL: [Hatch; 104] = [
        Hatch::SyncForcedPass,
        Hatch::DrawDropped,
        Hatch::PipelineMissing,
        Hatch::ShaderApproximate,
        Hatch::VertexFetchAssumed,
        Hatch::InterpolationAssumed,
        Hatch::RectangleCullAssumed,
        Hatch::ShaderStopped,
        Hatch::CopySkipped,
        Hatch::ReadbackDropped,
        Hatch::PlaceholderTexture,
        Hatch::TextureLoadAssumed,
        Hatch::SampleFootprintAssumed,
        Hatch::PixelStoreDepthAssumed,
        Hatch::DrawStoreAssumed,
        Hatch::QueryResultUnknown,
        Hatch::StubReturned,
        Hatch::FrameDropped,
        Hatch::PresentFallback,
        Hatch::VblankFromClock,
        Hatch::TearingUnsupported,
        Hatch::SweepOnlyPatch,
        Hatch::TlsCallbackListChanged,
        Hatch::AtExitDropped,
        Hatch::ModuleNotServed,
        Hatch::RegistryKeyNotServed,
        Hatch::GpuMemoryNotTracked,
        Hatch::TitleBreakpointSkipped,
        Hatch::ExceptionFilterNotRun,
        Hatch::InputNotServed,
        Hatch::StorageNotServed,
        Hatch::FileNotServed,
        Hatch::GameRuntimeNotServed,
        Hatch::NetworkNotServed,
        Hatch::GraphicsNotServed,
        Hatch::BarrierNotApplied,
        Hatch::BufferBarrierSkipped,
        Hatch::BufferCopyOnCpu,
        Hatch::ListCallUnmarked,
        Hatch::UserStandIn,
        Hatch::SaveNotKept,
        Hatch::VideoNotDecoded,
        Hatch::TextureBlocksUnfitted,
        Hatch::Bc1WindowGuess,
        Hatch::MeshLaunchAssumed,
        Hatch::MeshIndirectAssumed,
        Hatch::ComputeLaunchAssumed,
        Hatch::IndirectFlush,
        Hatch::ComputeIndirectAssumed,
        Hatch::ComputePartialWriter,
        Hatch::IndirectUnseenPastUnknown,
        Hatch::IndirectSeenPastUnknown,
        Hatch::FrameIntervalShortened,
        Hatch::DepthPyramidAssumed,
        Hatch::GroupSharedPassSkipped,
        Hatch::ScalarLoadPastBoundZero,
        Hatch::LdsSizeAssumed,
        Hatch::SlotInNoCommitPassedOver,
        Hatch::ViewOverUncheckedBytes,
        Hatch::HeapRecordPartlyGiven,
        Hatch::RegionLearnedFromStop,
        Hatch::BarrierFromHostState,
        Hatch::PageMappingNotServed,
        Hatch::PageMappingCpuVisible,
        Hatch::PageMappingSplit,
        Hatch::PageMappingRemade,
        Hatch::GpuStepLimitHit,
        Hatch::MeshDrawFaultGuarded,
        Hatch::ResourceKeptPastRelease,
        Hatch::DrawTextRebuilt,
        Hatch::DrawTextLost,
        Hatch::PageMappingNotTiled,
        Hatch::TwinSpilled,
        Hatch::TwinNotWatched,
        Hatch::TwinGpuWritten,
        Hatch::TwinCopyFailed,
        Hatch::TwinUnseenReads,
        Hatch::TwinReadsCollapsed,
        Hatch::TwinOverlappedUnreadable,
        Hatch::TwinReserveUnwatched,
        Hatch::InboxRuntime,
        Hatch::UploadHomeNotAvailable,
        Hatch::UploadHomeSpilled,
        Hatch::UploadHomeNotDeclared,
        Hatch::UploadHomeDecommitKept,
        Hatch::RamCapShed,
        Hatch::RamCapStopped,
        Hatch::RamCapUnread,
        Hatch::PoolCensusSkipped,
        Hatch::PoolCensusUnlocked,
        Hatch::PipelineRemade,
        Hatch::PipelineNotRemade,
        Hatch::PipelinesOverKept,
        Hatch::CompiledCodeReread,
        Hatch::CompiledCodeSpillFailed,
        Hatch::PoolVramUnavailable,
        Hatch::PoolChunkCrossed,
        Hatch::PoolChunkNoSection,
        Hatch::PoolTwinHot,
        Hatch::PoolProtectRefused,
        Hatch::PoolReadRefused,
        Hatch::PoolTrimRefused,
        Hatch::PoolTrimUnlocked,
        Hatch::CardMemoryReadOnly,
    ];

    /// The hatch's position in [`Self::ALL`].
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Hatch counts from threads that cannot reach the [`Recorder`], such as
/// title threads: one atomic counter per hatch. The run owns it and passes
/// it to whoever counts (an `Arc`, not a static); [`Recorder::absorb`] moves
/// its counts into the current frame.
#[derive(Debug)]
pub struct HatchTally {
    counts: [AtomicU64; Hatch::ALL.len()],
}

// Written out: `Default` is derived for arrays of 32 or fewer only.
impl Default for HatchTally {
    fn default() -> Self {
        HatchTally {
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

impl HatchTally {
    /// A tally with every count at zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one use of `hatch`. Safe to call from any thread.
    pub fn add(&self, hatch: Hatch) {
        // Relaxed: each count is independent and only its total matters; the
        // atomic add itself loses no update.
        self.counts[hatch.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// Records `n` uses of `hatch`: for counts kept as running totals
    /// elsewhere and taken as they grow.
    pub fn add_many(&self, hatch: Hatch, n: u64) {
        self.counts[hatch.index()].fetch_add(n, Ordering::Relaxed);
    }

    /// Uses of `hatch` not yet absorbed.
    pub fn get(&self, hatch: Hatch) -> u64 {
        self.counts[hatch.index()].load(Ordering::Relaxed)
    }

    /// Uses of `hatch` not yet absorbed, setting its count back to zero in
    /// the same atomic step, so an `add` racing with it is never lost.
    fn take(&self, hatch: Hatch) -> u64 {
        self.counts[hatch.index()].swap(0, Ordering::Relaxed)
    }
}

/// The counters of one frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame {
    pub copied: BTreeMap<Category, u64>,
    pub unchanged: BTreeMap<Category, u64>,
    pub dirty_bytes: u64,
    pub hatches: BTreeMap<Hatch, u64>,
    pub thread_ms: BTreeMap<String, f64>,
    /// Bytes the Rust heap held at the end of the frame, when sampled.
    pub rust_heap_bytes: Option<u64>,
    /// Resident bytes of the process at the end of the frame, when sampled
    /// and known on this system.
    pub host_rss_bytes: Option<u64>,
}

/// Collects counters frame by frame. Owned by the frame loop and passed to
/// whoever records into it.
#[derive(Clone, Debug, Default)]
pub struct Recorder {
    done: Vec<Frame>,
    current: Frame,
    spreads: Vec<Spread>,
}

impl Recorder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a copy of `bytes`, of which `unchanged` were the same as the
    /// previous copy of that memory.
    pub fn copy(&mut self, category: Category, bytes: u64, unchanged: u64) {
        debug_assert!(unchanged <= bytes, "more unchanged bytes than copied");
        *self.current.copied.entry(category).or_default() += bytes;
        *self.current.unchanged.entry(category).or_default() += unchanged.min(bytes);
    }

    /// Records bytes found dirty by write watching.
    pub fn dirty(&mut self, bytes: u64) {
        self.current.dirty_bytes += bytes;
    }

    /// Records one use of an escape hatch.
    pub fn hatch(&mut self, hatch: Hatch) {
        *self.current.hatches.entry(hatch).or_default() += 1;
    }

    /// Moves the counts of `tally` into the current frame. Called at the end
    /// of each frame and at the end of the run, so hatches from title
    /// threads land in the frame they happened in (or the one after).
    pub fn absorb(&mut self, tally: &HatchTally) {
        for hatch in Hatch::ALL {
            let n = tally.take(hatch);
            if n > 0 {
                *self.current.hatches.entry(hatch).or_default() += n;
            }
        }
    }

    /// Records CPU time a named thread spent in this frame.
    pub fn thread_time(&mut self, thread: &str, ms: f64) {
        *self
            .current
            .thread_ms
            .entry(thread.to_string())
            .or_default() += ms;
    }

    /// Records the memory held now: the Rust heap ([`memory::rust_heap`])
    /// and the process's resident bytes ([`memory::host_rss`]).
    pub fn memory(&mut self, rust_heap: u64, host_rss: Option<u64>) {
        self.current.rust_heap_bytes = Some(rust_heap);
        self.current.host_rss_bytes = host_rss;
    }

    /// Records one summary of frame pacing from [`Pacing`].
    pub fn pace(&mut self, spread: Spread) {
        self.spreads.push(spread);
    }

    /// Pacing summaries recorded so far.
    pub fn spreads(&self) -> &[Spread] {
        &self.spreads
    }

    /// Closes the current frame and starts the next.
    pub fn end_frame(&mut self) {
        self.done.push(std::mem::take(&mut self.current));
    }

    /// Frames closed so far.
    pub fn frames(&self) -> &[Frame] {
        &self.done
    }

    /// Statistics over every closed frame, plus the open frame when anything
    /// was recorded in it: work counted after the last [`Self::end_frame`]
    /// (a hatch on the way out, say) must not vanish from the summary, or a
    /// gate on hatch counts would pass a run that used one.
    pub fn summary(&self) -> Summary {
        let open = (self.current != Frame::default()).then_some(&self.current);
        let frames: Vec<&Frame> = self.done.iter().chain(open).collect();
        let mut series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let n = frames.len();
        let mut push = |key: String, i: usize, v: f64| {
            series.entry(key).or_insert_with(|| vec![0.0; n])[i] = v;
        };
        for (i, f) in frames.iter().enumerate() {
            for c in Category::ALL {
                let copied = f.copied.get(&c).copied().unwrap_or(0);
                let unchanged = f.unchanged.get(&c).copied().unwrap_or(0);
                push(format!("copied.{c:?}"), i, copied as f64);
                push(format!("unchanged.{c:?}"), i, unchanged as f64);
            }
            push("dirty_bytes".into(), i, f.dirty_bytes as f64);
            for h in Hatch::ALL {
                push(
                    format!("hatch.{h:?}"),
                    i,
                    f.hatches.get(&h).copied().unwrap_or(0) as f64,
                );
            }
            for (t, ms) in &f.thread_ms {
                push(format!("thread_ms.{t}"), i, *ms);
            }
        }
        // Sampled values only: a frame without a sample is not a zero.
        let sampled = |get: fn(&Frame) -> Option<u64>| -> Vec<f64> {
            self.done.iter().filter_map(get).map(|b| b as f64).collect()
        };
        for (name, get) in [
            (
                "mem.rust_heap_bytes",
                (|f| f.rust_heap_bytes) as fn(&Frame) -> _,
            ),
            ("mem.host_rss_bytes", |f| f.host_rss_bytes),
        ] {
            let values = sampled(get);
            if !values.is_empty() {
                series.insert(name.into(), values);
            }
        }
        // One value per pacing summary (about one a second).
        if !self.spreads.is_empty() {
            let per_spread = |get: fn(&Spread) -> f64| self.spreads.iter().map(get).collect();
            series.insert("pace.p50_ms".into(), per_spread(|s| pace::ms(s.p50)));
            series.insert("pace.p99_ms".into(), per_spread(|s| pace::ms(s.p99)));
            series.insert("pace.max_ms".into(), per_spread(|s| pace::ms(s.max)));
            series.insert("pace.hitches".into(), per_spread(|s| s.hitches as f64));
        }
        Summary {
            build: String::new(),
            frames: n as u64,
            stats: series.into_iter().map(|(k, v)| (k, Stat::of(v))).collect(),
            stubs: BTreeMap::new(),
        }
    }
}

/// Statistics of one counter over a run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stat {
    pub mean: f64,
    pub p95: f64,
    pub max: f64,
    pub total: f64,
}

/// Index of the 95th percentile in a sorted list of `n` values (nearest rank).
fn p95_index(n: usize) -> usize {
    const P95_PERCENT: usize = 95;
    (n * P95_PERCENT).div_ceil(100).saturating_sub(1)
}

impl Stat {
    fn of(mut values: Vec<f64>) -> Stat {
        if values.is_empty() {
            return Stat {
                mean: 0.0,
                p95: 0.0,
                max: 0.0,
                total: 0.0,
            };
        }
        values.sort_by(f64::total_cmp);
        let total: f64 = values.iter().sum();
        Stat {
            mean: total / values.len() as f64,
            p95: values[p95_index(values.len())],
            max: *values.last().unwrap(),
            total,
        }
    }
}

/// A run's measurement: the baseline file format.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    /// Build id of the host that ran (`git` commit, `-dirty` with local
    /// edits), so a baseline says which build it came from. Empty in
    /// summaries saved before it was recorded.
    #[serde(default)]
    pub build: String,
    pub frames: u64,
    /// Counter name → statistics. Names are `copied.<Category>`,
    /// `unchanged.<Category>`, `dirty_bytes`, `hatch.<Hatch>` and
    /// `thread_ms.<thread>`, one value per frame; `mem.rust_heap_bytes` and
    /// `mem.host_rss_bytes`, one per frame that sampled them; and
    /// `pace.p50_ms`, `pace.p99_ms`, `pace.max_ms` and `pace.hitches`, one
    /// per pacing summary.
    pub stats: BTreeMap<String, Stat>,
    /// Unimplemented calls by name → call count (from `anaconda-stub`).
    #[serde(default)]
    pub stubs: BTreeMap<String, u64>,
}

impl Summary {
    /// The summary as pretty JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a summary always serializes")
    }

    /// Reads a summary written by [`Self::to_json`].
    pub fn from_json(text: &str) -> Result<Summary, String> {
        serde_json::from_str(text).map_err(|e| format!("not a measurement summary: {e}"))
    }
}

/// How much a mean may grow before [`compare`] calls it worse. Runs with
/// several threads are not exactly repeatable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slack {
    /// Allowed growth of a mean, as a fraction (0.05 = 5 %).
    pub mean_growth: f64,
}

impl Default for Slack {
    fn default() -> Self {
        Slack { mean_growth: 0.05 }
    }
}

/// One thing that got worse against the baseline.
#[derive(Clone, Debug, PartialEq)]
pub struct Worse {
    pub counter: String,
    pub baseline: f64,
    pub now: f64,
}

impl fmt::Display for Worse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {:.1} -> {:.1} per frame",
            self.counter, self.baseline, self.now
        )
    }
}

/// Counter families that are only in a summary when they were sampled
/// (memory) or summed up (pacing). A baseline without one did not measure
/// it, which is not the same as measuring zero: baselines saved before these
/// counters existed must not make every run worse.
const SAMPLED_FAMILIES: [&str; 2] = ["mem.", "pace."];

/// Counters that are reported but never compared. The host's resident size
/// is the operating system's figure: it moves by several percent between two
/// runs of the same build (Windows working-set trimming, loader and runtime
/// pages), so a slack small enough to catch real growth would fail clean
/// runs. `mem.rust_heap_bytes` counts our own allocations exactly and is
/// compared instead.
const REPORT_ONLY: [&str; 1] = ["mem.host_rss_bytes"];

/// Counters whose mean grew past `slack`, plus any hatch or stub that went
/// from zero to non-zero (a new hatch is worse at any size). A sampled
/// counter ([`SAMPLED_FAMILIES`]) the baseline lacks is not compared, and
/// [`REPORT_ONLY`] counters never are.
pub fn compare(baseline: &Summary, now: &Summary, slack: Slack) -> Vec<Worse> {
    let mut worse = Vec::new();
    for (name, stat) in &now.stats {
        if REPORT_ONLY.contains(&name.as_str()) {
            continue;
        }
        let base = match baseline.stats.get(name) {
            Some(s) => s.mean,
            None if SAMPLED_FAMILIES.iter().any(|f| name.starts_with(f)) => continue,
            None => 0.0,
        };
        let is_hatch = name.starts_with("hatch.");
        let grew = if is_hatch {
            stat.mean > base
        } else {
            stat.mean > base * (1.0 + slack.mean_growth) && stat.mean > 0.0
        };
        if grew {
            worse.push(Worse {
                counter: name.clone(),
                baseline: base,
                now: stat.mean,
            });
        }
    }
    for (name, &calls) in &now.stubs {
        if !baseline.stubs.contains_key(name) {
            worse.push(Worse {
                counter: format!("stub.{name} (new)"),
                baseline: 0.0,
                now: calls as f64 / now.frames.max(1) as f64,
            });
        }
    }
    worse
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(frames: &[(u64, u64, u64)]) -> Recorder {
        let mut r = Recorder::new();
        for &(copied, unchanged, hatches) in frames {
            r.copy(Category::Texture, copied, unchanged);
            for _ in 0..hatches {
                r.hatch(Hatch::DrawDropped);
            }
            r.end_frame();
        }
        r
    }

    #[test]
    fn frames_keep_their_own_counters() {
        let mut r = Recorder::new();
        r.copy(Category::Buffer, 100, 40);
        r.copy(Category::Buffer, 50, 0);
        r.dirty(4096);
        r.thread_time("main", 3.5);
        r.end_frame();
        r.end_frame();
        let f = r.frames();
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].copied[&Category::Buffer], 150);
        assert_eq!(f[0].unchanged[&Category::Buffer], 40);
        assert_eq!(f[0].dirty_bytes, 4096);
        assert_eq!(f[0].thread_ms["main"], 3.5);
        assert_eq!(f[1], Frame::default());
    }

    #[test]
    fn summary_statistics() {
        let r = run(&[(10, 0, 0), (20, 0, 0), (30, 0, 1), (40, 0, 0)]);
        let s = r.summary();
        assert_eq!(s.frames, 4);
        let t = s.stats["copied.Texture"];
        assert_eq!((t.mean, t.max, t.total), (25.0, 40.0, 100.0));
        assert_eq!(t.p95, 40.0);
        assert_eq!(s.stats["hatch.DrawDropped"].total, 1.0);
        // Every category and hatch has a line, even at zero.
        assert_eq!(s.stats["copied.Readback"].total, 0.0);
        assert_eq!(s.stats["hatch.SyncForcedPass"].total, 0.0);
    }

    #[test]
    fn every_listed_hatch_has_a_summary_line() {
        // hatch_index_matches_all already proves each hatch is listed once.
        let mut r = Recorder::new();
        r.end_frame();
        let s = r.summary();
        for h in Hatch::ALL {
            assert_eq!(s.stats[&format!("hatch.{h:?}")].total, 0.0, "{h:?}");
        }
    }

    #[test]
    fn p95_index_uses_nearest_rank() {
        assert_eq!(p95_index(1), 0);
        assert_eq!(p95_index(20), 18);
        assert_eq!(p95_index(100), 94);
    }

    #[test]
    fn empty_run_summarizes_to_zero_frames() {
        let s = Recorder::new().summary();
        assert_eq!(s.frames, 0);
        assert!(s.stats.is_empty());
    }

    #[test]
    fn work_in_the_open_frame_is_summarized() {
        let mut r = run(&[(10, 0, 0)]);
        // Nothing recorded since the last end_frame: no extra frame.
        assert_eq!(r.summary().frames, 1);
        r.hatch(Hatch::CopySkipped);
        let s = r.summary();
        assert_eq!(s.frames, 2);
        assert_eq!(s.stats["hatch.CopySkipped"].total, 1.0);
        assert_eq!(s.stats["copied.Texture"].total, 10.0);

        let mut only_open = Recorder::new();
        only_open.hatch(Hatch::DrawDropped);
        let s = only_open.summary();
        assert_eq!(s.frames, 1);
        assert_eq!(s.stats["hatch.DrawDropped"].total, 1.0);
    }

    #[test]
    fn json_round_trip() {
        let mut s = run(&[(10, 5, 1)]).summary();
        s.stubs.insert("SomeCall".into(), 3);
        s.build = "0123456789ab-dirty".into();
        assert_eq!(Summary::from_json(&s.to_json()).unwrap(), s);
        assert!(Summary::from_json("{}").is_err());
    }

    #[test]
    fn a_summary_without_a_build_still_reads() {
        let s = Summary::from_json(r#"{"frames": 2, "stats": {}}"#).unwrap();
        assert_eq!((s.build.as_str(), s.frames), ("", 2));
    }

    #[test]
    fn memory_stats_cover_sampled_frames_only() {
        let mut r = Recorder::new();
        r.memory(100, Some(1000));
        r.end_frame();
        // Not sampled: not a zero in the statistics.
        r.end_frame();
        r.memory(300, None);
        r.end_frame();
        let s = r.summary();
        let heap = s.stats["mem.rust_heap_bytes"];
        assert_eq!((heap.mean, heap.max), (200.0, 300.0));
        assert_eq!(s.stats["mem.host_rss_bytes"].mean, 1000.0);
        assert_eq!(r.frames()[1].rust_heap_bytes, None);
        // A run that never sampled has no memory lines at all.
        assert!(!run(&[(1, 0, 0)])
            .summary()
            .stats
            .contains_key("mem.rust_heap_bytes"));
    }

    #[test]
    fn pace_stats_are_one_value_per_spread() {
        use std::time::{Duration, Instant};
        let ms = Duration::from_millis;
        let mut pacing = Pacing::new(ms(16)).unwrap();
        let mut r = Recorder::new();
        assert!(!r.summary().stats.contains_key("pace.p99_ms"));
        let t = Instant::now();
        for (i, d) in [0, 16, 32, 80, 96].into_iter().enumerate() {
            pacing.mark(t + ms(d));
            // Two summaries: the first after the 48 ms hitch.
            if i == 3 {
                r.pace(pacing.take().unwrap());
            }
        }
        r.pace(pacing.take().unwrap());
        assert_eq!(r.spreads().len(), 2);
        let s = r.summary();
        assert_eq!(s.stats["pace.hitches"].total, 1.0);
        assert_eq!(s.stats["pace.hitches"].max, 1.0);
        assert_eq!(s.stats["pace.p99_ms"].max, 48.0);
        assert_eq!(s.stats["pace.p99_ms"].mean, 32.0);
        assert_eq!(s.stats["pace.p50_ms"].total, 32.0);
        assert_eq!(s.stats["pace.max_ms"].max, 48.0);
    }

    #[test]
    fn compare_flags_growth_past_slack_only() {
        let base = run(&[(100, 0, 0)]).summary();
        let same = run(&[(104, 0, 0)]).summary();
        let more = run(&[(110, 0, 0)]).summary();
        assert!(compare(&base, &same, Slack::default()).is_empty());
        let w = compare(&base, &more, Slack::default());
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].counter, "copied.Texture");
    }

    #[test]
    fn any_new_hatch_is_worse() {
        let base = run(&[(100, 0, 0), (100, 0, 0)]).summary();
        let now = run(&[(100, 0, 0), (100, 0, 1)]).summary();
        let w = compare(&base, &now, Slack { mean_growth: 10.0 });
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].counter, "hatch.DrawDropped");
    }

    #[test]
    fn a_new_stub_is_worse() {
        let base = run(&[(1, 0, 0)]).summary();
        let mut now = base.clone();
        now.stubs.insert("NewCall".into(), 2);
        let w = compare(&base, &now, Slack::default());
        assert_eq!(w.len(), 1);
        assert!(w[0].counter.contains("NewCall"));
    }

    #[test]
    fn a_baseline_from_before_memory_and_pacing_is_still_compared() {
        // Saved before builds, memory and pacing were recorded.
        let old = r#"{"frames": 2, "stats": {
            "copied.Texture": {"mean": 100.0, "p95": 100.0, "max": 100.0, "total": 200.0},
            "hatch.DrawDropped": {"mean": 0.0, "p95": 0.0, "max": 0.0, "total": 0.0}
        }, "stubs": {}}"#;
        let base = Summary::from_json(old).unwrap();
        let mut r = run(&[(100, 0, 0), (100, 0, 1)]);
        r.memory(1 << 20, Some(1 << 24));
        let interval = std::time::Duration::from_millis(16);
        let mut pacing = Pacing::new(interval).unwrap();
        let t = std::time::Instant::now();
        pacing.mark(t);
        pacing.mark(t + 3 * interval);
        r.pace(pacing.take().unwrap());
        r.end_frame();
        let now = r.summary();
        assert!(now.stats.contains_key("mem.rust_heap_bytes"));
        assert!(now.stats.contains_key("pace.hitches"));
        let w = compare(&base, &now, Slack::default());
        let names: Vec<_> = w.iter().map(|w| w.counter.as_str()).collect();
        // The new hatch is still caught; the unmeasured families are not.
        assert_eq!(names, ["hatch.DrawDropped"], "{w:?}");
        // Once a baseline has them, they are compared.
        let mut grown = now.clone();
        for stat in grown.stats.values_mut() {
            stat.mean *= 2.0;
        }
        let w = compare(&now, &grown, Slack::default());
        assert!(
            w.iter().any(|w| w.counter == "mem.rust_heap_bytes"),
            "{w:?}"
        );
        assert!(w.iter().any(|w| w.counter == "pace.max_ms"), "{w:?}");
        // Resident size is reported, never compared.
        assert!(
            now.stats.contains_key("mem.host_rss_bytes")
                || cfg!(not(any(target_os = "linux", windows)))
        );
        assert!(
            !w.iter().any(|w| w.counter == "mem.host_rss_bytes"),
            "{w:?}"
        );
    }

    #[test]
    fn hatch_index_matches_all() {
        for (i, h) in Hatch::ALL.into_iter().enumerate() {
            assert_eq!(h.index(), i, "{h:?}");
        }
    }

    #[test]
    fn hatch_tally_sums_counts_from_four_threads() {
        const THREADS: u64 = 4;
        const ADDS: u64 = 10_000;
        let tally = HatchTally::new();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    for _ in 0..ADDS {
                        tally.add(Hatch::StubReturned);
                    }
                });
            }
        });
        assert_eq!(tally.get(Hatch::StubReturned), THREADS * ADDS);
        assert_eq!(tally.get(Hatch::DrawDropped), 0);
    }

    #[test]
    fn absorb_moves_tally_counts_into_the_current_frame() {
        let tally = HatchTally::new();
        let mut r = Recorder::new();
        tally.add(Hatch::StubReturned);
        tally.add(Hatch::StubReturned);
        r.hatch(Hatch::StubReturned);
        r.absorb(&tally);
        assert_eq!(
            tally.get(Hatch::StubReturned),
            0,
            "absorb empties the tally"
        );
        r.end_frame();
        // An empty tally adds nothing, not even a zero entry.
        r.absorb(&tally);
        r.end_frame();
        assert_eq!(r.frames()[0].hatches[&Hatch::StubReturned], 3);
        assert!(r.frames()[1].hatches.is_empty());
        assert_eq!(r.summary().stats["hatch.StubReturned"].total, 3.0);
        // Absorbed after the last end_frame (a title thread's hatch on the
        // way out), the count still reaches the summary.
        tally.add(Hatch::StubReturned);
        r.absorb(&tally);
        assert_eq!(r.summary().stats["hatch.StubReturned"].total, 4.0);
    }

    #[test]
    fn fewer_bytes_is_not_worse() {
        let base = run(&[(100, 0, 1)]).summary();
        let now = run(&[(50, 0, 0)]).summary();
        assert!(compare(&base, &now, Slack::default()).is_empty());
    }
}
