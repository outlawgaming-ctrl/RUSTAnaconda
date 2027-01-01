//! `anaconda-switch`: the switch census.
//!
//! Every environment variable the project reads is an `ANACONDA_*` switch
//! listed in [`REGISTRY`], with its kind, its default and, for switches that
//! keep an old path or an escape hatch alive, the build step that deletes it
//! (see `docs/design.md` §5). The environment is read once, by
//! [`Switches::from_env`], and checked:
//!
//! - an `ANACONDA_*` variable that is not registered is an error, so a typo
//!   or a switch removed from the code cannot silently do nothing;
//! - a value of the wrong type or outside its choices is an error;
//! - every switch set away from its default is listed by [`Switches::banner`],
//!   which the host prints at start, so what was tested and what ran can
//!   always be told apart.
//!
//! **Why:** a project that adds switches and never deletes them ends up
//! running, by default, something other than what its code says. The
//! `census` test fails if the code names a switch that is not registered.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

/// Prefix shared by every switch.
pub const PREFIX: &str = "ANACONDA_";

/// The last step of the build order in `docs/design.md` §5.
pub const LAST_STEP: u8 = 11;

/// What a switch is for. Decides whether it may stay for good.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Where files are. Never changes what runs.
    Setup,
    /// Logging, capture and checks. Never changes what is drawn.
    Debug,
    /// A speed or memory trade-off. Both settings must give the same frames.
    Performance,
    /// Selects an old path kept only to pixel-compare against the new one.
    /// Deleted, with the old path, in the given step.
    Compare { delete_in_step: u8 },
    /// Turns on a skip, force or approximation (an escape hatch). Every time
    /// it acts it is counted in `anaconda-measure`. Deleted in the given step.
    Hatch { delete_in_step: u8 },
}

/// The type and default of a switch's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Default {
    /// `0` or `1`.
    Flag(bool),
    /// A whole number.
    Count(u64),
    /// Free text, such as a path. Empty means unset.
    Text(&'static str),
    /// One of a fixed list of words; the first is the default.
    Choice(&'static [&'static str]),
}

/// One registered switch.
#[derive(Clone, Copy, Debug)]
pub struct Switch {
    pub name: &'static str,
    pub kind: Kind,
    pub default: Default,
    /// One line: what it does, in the words a tester would use.
    pub doc: &'static str,
}

/// Every switch the project reads. Add a switch here in the same commit that
/// first reads it, and remove it in the commit that deletes its last reader.
pub const REGISTRY: &[Switch] = &[
    Switch {
        name: "ANACONDA_GAME_DIR",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "The player's own unpacked game folder: the title's package drive (G:) is served from it, read-only. Tests that need it skip when it is unset.",
    },
    Switch {
        name: "ANACONDA_SAVE_DIR",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "The player's own saves folder, holding a folder per user id: the title's saves are read from it, never written. Unset, the title finds no saves.",
    },
    Switch {
        name: "ANACONDA_REQUIRE_GAME",
        kind: Kind::Setup,
        default: Default::Flag(false),
        doc: "1: a test that needs ANACONDA_GAME_DIR fails instead of skipping when it is unset.",
    },
    Switch {
        name: "ANACONDA_SHADER_CACHE_DIR",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "A folder where FXC and DXC compiles are kept by the SHA-256 of the compiler, entry, profile and HLSL, so each shader is compiled once across runs; CI keeps it between Windows jobs. Unset: no cache. Only successful compiles are kept; an unreadable file is a miss.",
    },
    Switch {
        name: "ANACONDA_WORK",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "Local work folder for builds, captures, baselines and the host's run log (never in git).",
    },
    Switch {
        name: "ANACONDA_STUBS",
        kind: Kind::Debug,
        default: Default::Choice(&["log", "trap"]),
        doc: "Unimplemented calls: log the first call of each by name, or stop the run at the first one.",
    },
    Switch {
        name: "ANACONDA_RUN_SECONDS",
        kind: Kind::Debug,
        default: Default::Count(0),
        doc: "Seconds after which a title run still going is ended with its full report (outcome, stubs, hatches, memory), so a run that waits forever still reports. 0: no limit.",
    },
    Switch {
        name: "ANACONDA_MEMORY_LINE_FRAMES",
        kind: Kind::Debug,
        default: Default::Count(600),
        doc: "Frames between two [measure] memory lines of a title run: resident memory, the Rust heap and the bytes each large holder keeps. 0: only the line at the end.",
    },
    Switch {
        name: "ANACONDA_IMAGE_BASE",
        kind: Kind::Debug,
        default: Default::Choice(&["preferred", "moved"]),
        doc: "Where the title's image is mapped: its preferred base, or moved elsewhere to exercise the relocated path. What runs never changes.",
    },
    Switch {
        name: "ANACONDA_CAPTURE_FRAMES",
        kind: Kind::Debug,
        default: Default::Text(""),
        doc: "Comma-separated frame numbers to save as PNG in ANACONDA_CAPTURE_DIR.",
    },
    Switch {
        name: "ANACONDA_CAPTURE_DIR",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "Folder for captured frames. Needed when ANACONDA_CAPTURE_FRAMES is set.",
    },
    Switch {
        name: "ANACONDA_MEASURE_OUT",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "File the run's measurement summary (JSON) is written to at exit.",
    },
    Switch {
        name: "ANACONDA_REQUIRE_LLVM",
        kind: Kind::Setup,
        default: Default::Flag(false),
        doc: "1: anaconda-rdna's llvm-mc cross-check tests fail instead of skipping when llvm-mc is not on PATH.",
    },
    Switch {
        name: "ANACONDA_REGRESS_PROGRAM",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "Program anaconda-regress runs for each test when --program is not given.",
    },
    Switch {
        name: "ANACONDA_PRESENT",
        kind: Kind::Setup,
        default: Default::Choice(&["window", "fullscreen", "none"]),
        doc: "Where frames are shown: a window, borderless full screen, or none (headless; the frame event runs on the clock).",
    },
    Switch {
        name: "ANACONDA_INPUT_SCRIPT",
        kind: Kind::Debug,
        default: Default::Text(""),
        doc: "Comma-separated BUTTON@FROM-TO presses, in seconds after the title creates its input object (e.g. A@20-20.5,DOWN@25-26; buttons A B MENU VIEW UP DOWN LEFT RIGHT): the gamepad reads those buttons as held, added to the PC controller and keyboard. Needs no focus, so a run in the background can press. A test driver standing in for a person. Empty: no scripted presses.",
    },
    Switch {
        name: "ANACONDA_WINDOW_FOCUS",
        kind: Kind::Setup,
        default: Default::Flag(false),
        doc: "1: the title's window takes the focus when shown, for a person working in it. Off (the default), it never activates: runs stay in the background.",
    },
    Switch {
        name: "ANACONDA_PRESENTER",
        kind: Kind::Compare { delete_in_step: 3 },
        default: Default::Choice(&["d3d12", "cpu"]),
        doc: "How frames reach the window: the D3D12 presenter, or the CPU copy (counted as a PresentFallback hatch) to compare against it.",
    },
    Switch {
        name: "ANACONDA_FRAME_HZ",
        kind: Kind::Hatch { delete_in_step: 3 },
        default: Default::Count(0),
        doc: "Frames a second for the frame clock, to measure how fast the host can go. 0: each frame wait keeps the interval the title sets. N: each frame wait lasts at most 1/N s; only ever shorter than the title's interval, never longer, and each wait so shortened counts Hatch::FrameIntervalShortened. Frames may then run ahead of the title's own timing (animation and physics may assume it), so it is for measuring only. Deleted in step 3 with the clock stand-in, when frame waits follow frame events and the GPU work their tokens stand for.",
    },
    Switch {
        name: "ANACONDA_D3D12_SYNC",
        kind: Kind::Performance,
        default: Default::Choice(&["vsync", "tearing"]),
        doc: "D3D12 presents: wait for the vertical blank, or tear (shown at once; counted as TearingUnsupported when the display cannot).",
    },
    Switch {
        name: "ANACONDA_D3D12_DEBUG",
        kind: Kind::Debug,
        default: Default::Flag(false),
        doc: "1: the D3D12 debug layer and DRED (breadcrumbs and page faults logged when the device is removed), on the title's device too, so a refused pipeline's line names the layer's errors. Slow. Needs Graphics Tools: without them the title runs with no GPU (\"no GPU for the title's memory\"); ANACONDA_D3D12_DRED gives DRED without them.",
    },
    Switch {
        name: "ANACONDA_D3D12_DRED",
        kind: Kind::Debug,
        default: Default::Flag(false),
        doc: "1: DRED's breadcrumbs and page fault reporting without the debug layer, logged when the device is removed. Needs no Graphics Tools; when Windows gives no DRED settings that is logged and the run goes on without. Costs a few percent.",
    },
    Switch {
        name: "ANACONDA_TITLE_MEMORY_OPEN",
        kind: Kind::Compare { delete_in_step: 3 },
        default: Default::Choice(&["first-use", "commit"]),
        doc: "When the title's GPU-visible memory is opened for the GPU (which makes it resident): on the GPU's first use of each commit, or every commit at once as it is made, to compare against.",
    },
    Switch {
        name: "ANACONDA_DRAW_PIPELINES",
        kind: Kind::Debug,
        default: Default::Flag(false),
        doc: "1: make a host draw pipeline (FXC and a D3D12 pipeline) for each graphics pipeline the title makes, with the title's blend, sample mask, rasteriser and depth-stencil state, and log whether it was made. Nothing draws with them until replay is built (docs/shader-draw-form.md §9.9 step 10); slows the start.",
    },
    Switch {
        name: "ANACONDA_HLSL_DUMP",
        kind: Kind::Debug,
        default: Default::Text(""),
        doc: "A local folder: each host draw entry's HLSL is written there as it is first compiled, as <profile>-<FNV hash>.hlsl, so its FXC time can be measured apart from a run (docs/shader-draw-form.md §9.6). Derived from the title's shaders: keep the folder out of git and the shared folder. Empty: nothing is written.",
    },
    Switch {
        name: "ANACONDA_DUMP_COMPUTE",
        kind: Kind::Debug,
        default: Default::Text(""),
        doc: "Comma-separated compute program numbers (as the '[shader] compute program N' lines name them): each named program's code is written once, as it is first seen, to the run's log folder (ANACONDA_WORK, else beside the program) as compute-program-N.bin, for llvm-objdump or llvm-mc (docs/shader-draw-form.md §12.4 step 7). The title's own bytes: keep the folder out of git and the shared folder. Empty: nothing is written.",
    },
    Switch {
        name: "ANACONDA_SHADER_SURVEY",
        kind: Kind::Debug,
        default: Default::Flag(false),
        doc: "1: each shader's line at pipeline creation also says how much of it is lowered and what stops a wave (docs/shader-draw-form.md §12.4 step 72), and the first time its code is seen one more line says what it holds behind those stops, in counts (§10). Each pipeline's draw entries are then lowered as it is made, not at its first draw, so that what stops them is logged for every pipeline (step 74). All of it runs inside the title's create calls; slows the loading.",
    },
    Switch {
        name: "ANACONDA_DRAW_REPLAY",
        kind: Kind::Hatch { delete_in_step: 3 },
        default: Default::Flag(false),
        doc: "1: record the title's command lists from the list methods the host serves (docs/shader-draw-form.md §9.5), and keep the GPU context (its queue, submit thread and fence watch) alive for the run under a replayer that resolves nothing, so every recorded draw and clear is refused and none is replayed yet (§9.9 step 10). 0: those methods stay unserved, the old path. Deleted, or made a compare choice, when replay becomes the default.",
    },
    Switch {
        name: "ANACONDA_DRAW_RESOLVE",
        kind: Kind::Hatch { delete_in_step: 4 },
        default: Default::Text(""),
        doc: "Comma-separated pipeline description numbers or inclusive ranges (e.g. 3 or 1-60000): with ANACONDA_DRAW_REPLAY=1, replay resolves those descriptions' host pipelines and makes host textures and views for the targets and barriers the lists name, so clears and barriers are made (docs/shader-draw-form.md §9.9 step 11, first-draw PR K). Draws stay refused until their shader inputs are resolved; every other description's draws are refused as before. Empty: nothing is resolved. Deleted when every description resolves.",
    },
    Switch {
        name: "ANACONDA_PLACEHOLDER_FILL",
        kind: Kind::Hatch { delete_in_step: 4 },
        default: Default::Flag(false),
        doc: "1: with ANACONDA_DRAW_RESOLVE, a placeholder render target (its earlier contents not carried) is filled with opaque magenta before the first draw made on it in each execute, so a capture shows which pixels the draws wrote. Counted with those draws as Hatch::PlaceholderTexture. Deleted when target contents are carried.",
    },
    Switch {
        name: "ANACONDA_DRAW_PROBE",
        kind: Kind::Debug,
        default: Default::Count(0),
        doc: "With ANACONDA_DRAW_RESOLVE, the number of made draws to probe: for the first made draw of each of the first that many descriptions, log one line on its targets (format, size), the blend state its host pipeline sets and, for a draw that samples, the T# base, the host texture it bound and whether a made draw wrote it; then copy five texels (centre and quarters) of each target and of the sampled texture right after the draw and log their raw bytes. Evidence only: what is drawn does not change. 0: off.",
    },
    Switch {
        name: "ANACONDA_UNKNOWN_STALES_ARGUMENTS",
        kind: Kind::Compare { delete_in_step: 6 },
        default: Default::Flag(false),
        doc: "1: the old rule for indirect arguments past work whose writes are not known (a mark, a refused or stopped dispatch of unknown writes, work before a buffer's first barrier record): an argument a writable view reaches is refused as stale while such work has run over its open buffer. Off (the default), such work is taken to write only through the writable views its own tables showed, and an argument none of whose bytes is stale is read and counted Hatch::IndirectSeenPastUnknown (docs/shader-draw-form.md §12.4 step 47). Kept to compare frames against; deleted in step 6, when GPU-written memory is tracked whole.",
    },
    Switch {
        name: "ANACONDA_MESH_TIERS",
        kind: Kind::Performance,
        default: Default::Flag(false),
        doc: "1: the compile queue keeps its two mesh tiers (the entries of a mesh pipeline a dispatch was refused for while they compile, and the programs that first left a refused indirect mesh dispatch's arguments stale) above urgent, the order of docs/shader-draw-form.md §12.4 step 51. 0 (the default): both are stored as urgent, the old order as the compare switch it replaced gave it; that is not quite the order before step 51, as a mesh dispatch refused while its pipeline compiles still raises the pipeline's entries to urgent. The wanted mesh pipeline counters and log lines count either way; with 0 the queue's wanted count reads 0, as no job is stored in a mesh tier. Nothing is skipped: the same jobs run in another order. Off by default because with it on the title's own hang watchdog ended every run before §12.4 step 55, likely as the waves' compute pipeline was made on the replay thread; step 55 makes it on a compile worker, and it is turned on once a run with it on is clean.",
    },
    Switch {
        name: "ANACONDA_PARTIAL_WRITERS",
        kind: Kind::Hatch { delete_in_step: 5 },
        default: Default::Text(""),
        doc: "Comma-separated compute program numbers (as the '[shader] compute program N' lines name them) the owner accepts as partial writers: a refused dispatch of one leaves the buffers its tables' writable views name fresh, not stale, and each indirect argument a writable view reaches later read from one counts Hatch::ComputePartialWriter (docs/shader-draw-form.md §12.4 step 18). A named program's dispatch refused only for its group-shared form (since §12.4 step 35 lowers groups of up to four waves, only a larger group) whose writes are not known stales nothing and counts Hatch::GroupSharedPassSkipped (§12.4 step 28). Empty: every refused writer stales what it names. Deleted in the step after a run with the group form (§12.4 step 35) shows Hatch::GroupSharedPassSkipped at 0.",
    },
    Switch {
        name: "ANACONDA_UNHELD_SLOT_REFUSED",
        kind: Kind::Compare { delete_in_step: 5 },
        default: Default::Flag(false),
        doc: "1 refuses a compute dispatch as Memory when a table slot its program names holds a buffer in no held commit, as before docs/shader-draw-form.md §12.4 step 48, to compare against; 0 passes the slot over with no region, counted Hatch::SlotInNoCommitPassedOver.",
    },
    Switch {
        name: "ANACONDA_EARLY_VIEWS_REFUSED",
        kind: Kind::Compare { delete_in_step: 5 },
        default: Default::Flag(false),
        doc: "1 refuses a buffer view at an address (device slot 70) past 64 KiB or over bytes not readable when it is made, as before docs/shader-draw-form.md §12.4 step 50, to compare against; 0 serves it when its descriptions pass, counted Hatch::ViewOverUncheckedBytes.",
    },
    Switch {
        name: "ANACONDA_HEAP_RECORDS_NOT_GIVEN",
        kind: Kind::Compare { delete_in_step: 5 },
        default: Default::Flag(false),
        doc: "1 gives a compute dispatch no region for the buffer a view-heap record at a root constant's index names, as before docs/shader-draw-form.md §12.4 step 52, to compare against; 0 gives the held commits from its base, counted Hatch::HeapRecordPartlyGiven when that is not its whole span.",
    },
    Switch {
        name: "ANACONDA_WIDE_ENTRY_NOT_FIRST",
        kind: Kind::Compare { delete_in_step: 5 },
        default: Default::Flag(false),
        doc: "1 leaves a wide compute entry's compile job in its program's tier, as before docs/shader-draw-form.md §12.4 step 56, to compare against; 0 puts it before every other queued job (the wide tier). Nothing is skipped: the same jobs run in another order.",
    },
    Switch {
        name: "ANACONDA_LEARNED_REGIONS_NOT_GIVEN",
        kind: Kind::Compare { delete_in_step: 5 },
        default: Default::Flag(false),
        doc: "1 gives a compute dispatch no region learned from an earlier stop, as before docs/shader-draw-form.md §12.4 step 56, to compare against; the wide entry still reports the address its loads were not given and the lines still say it. 0 gives up to four such held commits a program, counted Hatch::RegionLearnedFromStop.",
    },
    Switch {
        name: "ANACONDA_QUEUE_PAGE_MAPPINGS_REFUSED",
        kind: Kind::Compare { delete_in_step: 5 },
        default: Default::Flag(false),
        doc: "1 maps nothing at the queue's page mappings (queue slot 31) and refuses every call, as before docs/shader-draw-form.md §12.4 step 60b, to compare against: answered E_NOTIMPL, counted Hatch::PageMappingNotServed once a call. 0 maps and unmaps the title GPU ranges as views of the registered pool's pages, counted Hatch::PageMappingCpuVisible, Hatch::PageMappingRemade and Hatch::PageMappingSplit.",
    },
    Switch {
        name: "ANACONDA_QUEUE_TILE_MAPPINGS",
        kind: Kind::Compare { delete_in_step: 9 },
        default: Default::Flag(false),
        doc: "1 asks for the queue's page mappings (queue slot 31) as tile mappings of reserved buffers onto the pool's heap (docs/shader-draw-form.md §12.4 step 67.3): the tile probe runs once at start, each home on a device of its own made before the title's, and prints one [graphics] line (a home that removes its device is a driver reset on hardware, so turn it on only in runs agreed to in advance); until the tile path is built, each call is still served as views of the pool, counted Hatch::PageMappingNotTiled. 0 (the default) is the step 60b path, unchanged, and runs no probe. Stays off by default: no stage of the pool plan turns it on, and a tile design needs its own safety case agreed with the owner first. Deleted with the views path's switch in design step 9.",
    },
    Switch {
        name: "ANACONDA_VRAM_TWINS",
        kind: Kind::Compare { delete_in_step: 9 },
        default: Default::Flag(false),
        doc: "1 keeps a card-memory twin of each write-watched title commit that only draws read (docs/shader-draw-form.md §12.4 step 67, stage 67.5; docs/design.md §2.2, §2.5): draws bind the twin, and before each execute the pages the CPU wrote since the last one, found by GetWriteWatch, are copied in on the GPU. Title reserves are made with MEM_WRITE_WATCH once a start-up probe passes; an integrated adapter makes no twin. A region the GPU writes, one the OS does not watch, or one over the VRAM budget keeps the in-place path, counted Hatch::TwinGpuWritten, Hatch::TwinNotWatched and Hatch::TwinSpilled; a failed copy-in, Hatch::TwinCopyFailed; a reserve refused with the flag is made without it, Hatch::TwinReserveUnwatched; the title's ReadFile is served so that each read's pages are copied in from its issue until a copy job sees it end (stage 67.5b), which the OS's watch misses for a read pending at a reset; more reads in flight than the host tracks let every twin go for the run, Hatch::TwinUnseenReads, and more ended reads than one job lists copy every twin whole once, Hatch::TwinReadsCollapsed; an OVERLAPPED that cannot be read when polled is taken as ended, Hatch::TwinOverlappedUnreadable. 0 (the default): every region is opened in place in system RAM, to compare against. Default on at stage 67.7, deleted in design step 9.",
    },
    Switch {
        name: "ANACONDA_VRAM_MIB",
        kind: Kind::Performance,
        default: Default::Count(10240),
        doc: "The most MiB of title memory the card-memory twins of ANACONDA_VRAM_TWINS and the upload homes of ANACONDA_UPLOAD_HOMES may hold together (docs/shader-draw-form.md §12.4 steps 67.5 and 67.6; docs/design.md §2.5), so a run can test a smaller card or leave room for other work. The card's own budget, less 1 GiB, still holds under any value. A region past it keeps system RAM, counted Hatch::TwinSpilled or Hatch::UploadHomeSpilled. 0 sets no cap but the card's budget. Frames are the same under any value.",
    },
    Switch {
        name: "ANACONDA_POOL_TOUCH_CENSUS",
        kind: Kind::Debug,
        default: Default::Flag(false),
        doc: "1 adds a [measure] pool touch line after each frame's memory line of a title run (docs/shader-draw-form.md §12.4 step 67.9; docs/design.md §2.1, §2.5): for every view of the title's physical pages it asks the working set which 4 KiB pages are present, trims the view with VirtualUnlock (contents kept in the page file), and asks again; the line gives the distinct pool pages live, touched since the last line in all and through the pool range, the CPU slots and the GPU ranges, the pages the host wrote with no view, the pages the trim left and the pages untouched for 1, 2, 4 and 8 lines (a page the trim left is never cold), the 4 KiB frames present after the trim by kind of view (summed per view, so aliases count more than once), the system's available RAM before and after the sample, and a lower bound on the title's own private commit (its XMemVirtualAlloc and XMemAlloc allocations, live) against the rest of the process's. A page out of the working set is not proof its RAM is free, as a driver can lock its frames outside the working set: the available-RAM figures are the check. A VirtualUnlock that succeeds unlocked pages a driver locked; it is counted Hatch::PoolCensusUnlocked, and a busy line or a refused view Hatch::PoolCensusSkipped. The trim costs soft faults and the sample runs on the thread that writes the line, so frame times are not comparable with it on; what is drawn is the same. It makes no GPU call. While ANACONDA_POOL_VRAM is on it samples nothing (its trims would read to the pool's own trim as pages coming back): the line says so, counted Hatch::PoolCensusSkipped. 0 (the default): nothing is sampled, trimmed or kept. Deleted in step 67.13 of the pool plan, or with the plan.",
    },
    Switch {
        name: "ANACONDA_RAM_MIB",
        kind: Kind::Hatch { delete_in_step: 9 },
        default: Default::Count(0),
        doc: "The most MiB of system RAM the host process may hold resident (its private working set, plus its shared working set held to its shared commit, so the page pool's aliased views count each page once; ResidentSplit::resident), in a title run (docs/shader-draw-form.md §12.4 step 67.8; docs/design.md §2.1, §2.5), so a run never takes the machine's memory. Checked every 250 ms on a thread of its own, off the title's threads. Over it, the kept draw text and untaken compute entries are dropped, to be made again if asked for, counted Hatch::RamCapShed, and one [measure] line says so; a run still over it at the next check is ended with its full report, counted Hatch::RamCapStopped, its outcome naming the cap, resident memory and commit and the biggest holders. Commit is not capped: the title commits its memory at start, long before it is used. After a shed the cap re-arms only once resident memory is an eighth under it, so memory hovering at the cap stops the run rather than shedding without end. A check the system gives no split for is skipped, counted Hatch::RamCapUnread. What is committed between two checks can pass the cap. Needs a system that reports the resident and commit split (Windows 10 22H2 with the September 2023 update or later); elsewhere a set cap refuses the run. 0, the default, sets no cap. Deleted in design step 9, when residency gives system RAM a budget. A shed can change what is drawn: a dropped text whose rebuild fails is counted lost.",
    },
    Switch {
        name: "ANACONDA_UPLOAD_HOMES",
        kind: Kind::Compare { delete_in_step: 9 },
        default: Default::Flag(false),
        doc: "1 homes title GPU memory in card memory the CPU writes straight into, GPU upload heaps (docs/shader-draw-form.md §12.4 step 67.6; docs/design.md §2.1, §2.5): an XMemVirtualAlloc that reserves and commits at no address, GPU-visible and declared PAGE_WRITECOMBINE, gets the heap's mapped pointer and no system RAM. A start-up probe runs once on the title's device and prints one [graphics] line; an integrated adapter homes nothing. A wanted home the device cannot make (no upload heaps, probe failed) keeps system RAM, counted Hatch::UploadHomeNotAvailable; one past the card's budget or ANACONDA_VRAM_MIB, or refused, Hatch::UploadHomeSpilled; one not declared write-combined, Hatch::UploadHomeNotDeclared; a decommit of a home is zeroed and kept, Hatch::UploadHomeDecommitKept. 0 (the default): every region keeps its system RAM home, to compare against. Deleted in design step 9, with residency.",
    },
    Switch {
        name: "ANACONDA_POOL_VRAM",
        kind: Kind::Performance,
        default: Default::Flag(false),
        doc: "1 keeps the title's physical page pool in card memory by chunk, system RAM only its spill (docs/shader-draw-form.md §12.4 step 67, stages 67.10 to 67.12; docs/design.md §2.1, §2.2, §2.5). Truth is keyed by the pool page, not the address: a page number names a 64 KiB piece of one page-file section, a section's pages group into 2 MiB chunks, and every view of a page names its chunk; the [measure] sections line ends with the views keyed, the views across a chunk and those of no known section, the distinct chunks the GPU used and wrote, and the chunk twins. Stage 67.11: where the device makes GPU upload heaps, a chunk the GPU reads gets a twin in a GPU upload heap within the card's budget and ANACONDA_VRAM_MIB, which every alias binds in place of a heap opened over it; pages are copied in at the first use from a read-only host view of the section, and kept current by page protection: a CPU write to a fed page faults once into a vectored handler that marks it, and a copy job before each execute's lists copies the marked pages in. The memory line says pool in VRAM. Stage 67.12: a thread of its own (pool-trim), woken every 64 copy jobs or after a second (step 67.16), takes the pages of twinned chunks the CPU left clean for 8 samples (about 128 MiB a sample at most since step 67.16) out of the working set with VirtualUnlock in every alias and the host view, contents kept, so their RAM can go; a page used again comes back by a fault with its bytes, and one that came back twice is kept until 64 quiet samples (step 67.16). The memory line says pool trimmed from RAM, and the sections line the pages that came back and those kept. A refused trim or query leaves its pages counted as not trimmed (Hatch::PoolTrimRefused); a trim that unlocks locked pages stops trimming for the run (Hatch::PoolTrimUnlocked). A chunk keeps the per-view path in system RAM when the GPU writes it (Hatch::TwinGpuWritten), a GPU-used view crosses two chunks (Hatch::PoolChunkCrossed), its twin does not fit or is refused (Hatch::TwinSpilled), a protection is refused (Hatch::PoolProtectRefused), it is dirty in 16 of the last 64 copy jobs (Hatch::PoolTwinHot) or the copy job is not sent (Hatch::TwinCopyFailed); a GPU-visible view of no known section is counted Hatch::PoolChunkNoSection. The path is off for the run with no card memory the CPU writes and ANACONDA_POOL_TWIN_COPY=0 (stage 67.15 fills twins in plain VRAM by GPU copies otherwise), an integrated adapter, heaps opened at commit or no handler (Hatch::PoolVramUnavailable), more file reads in flight than tracked (Hatch::TwinUnseenReads), or a file read refused with ERROR_NOACCESS (Hatch::PoolReadRefused). It never uses tile mappings. 0 (the default): the pool's views are not keyed, as before. Default on in step 67.13 once a PC run passes the gate of stage 67.12; the per-view path for pool views is deleted in design step 9.",
    },
    Switch {
        name: "ANACONDA_NVAPI_CPU_VIDMEM",
        kind: Kind::Compare { delete_in_step: 9 },
        default: Default::Flag(true),
        doc: "1 (the default): where the title's device makes no GPU upload heaps, upload homes (ANACONDA_UPLOAD_HOMES) and pool chunk twins (ANACONDA_POOL_VRAM) are made in the vendor's CPU-visible video memory, upload-type heaps made through its driver library (nvapi64.dll from the system folder, loaded at run time, release 465 or later), mapped as GPU upload heaps are (docs/shader-draw-form.md §12.4 step 67.14; docs/design.md §2.1, §2.5). One [graphics] line at start says which card memory the CPU writes, the vendor's free and total bytes or why none. On this path the GPU reads that memory and never writes it: a dispatch into a home is refused, said once per program, counted Hatch::CardMemoryReadOnly once per run once the homes' probe passed; pool twins are only ever read. Each heap must fit the vendor's free CPU-visible bytes less the twins' 1 GiB reserve, besides the card's budget and ANACONDA_VRAM_MIB, else it is spilled as before; the homes' probe also checks that a 16 MiB heap takes free CPU-visible bytes, and a [measure] vendor video memory line at the run's end sets free bytes at start and end beside the bytes homes and chunk twins hold. An adapter of another vendor (its library is never loaded for one), no library, an older driver, or free bytes under the reserve and one 64 KiB home leaves no card memory the CPU writes, as before. Ignored where the device makes GPU upload heaps. 0: as before step 67.14, no vendor library is loaded, to compare against. Only this off switch, the comparison path, is deleted in design step 9; the vendor path stays for systems that offer no GPU upload heaps.",
    },
    Switch {
        name: "ANACONDA_POOL_TWIN_COPY",
        kind: Kind::Compare { delete_in_step: 9 },
        default: Default::Flag(true),
        doc: "1 (the default): where ANACONDA_POOL_VRAM is on and the device has no card memory the CPU writes (no GPU upload heaps and no vendor CPU-visible video memory), pool chunk twins are plain VRAM filled by GPU copies (docs/shader-draw-form.md §12.4 step 67.15; docs/design.md §2.1, §2.2, §2.5): for each run of pages a feed or a copy job takes, the CPU copies the bytes from the chunk's read-only host view into a 32 MiB staging upload buffer used as a ring, and a copy list on the direct queue, ahead of every list that binds the twin, copies them into the twin. No heap is opened over pool memory, so the trim of stage 67.12 gives RAM back as on the other paths. The watch, faults, jobs, hot rule, pins and trim are unchanged; the start line says which path runs, and the [measure] sections line ends with the staging waits (a full ring waits on a fence for the GPU, never a spin) and their time. The path needs the draw replayer; without it, or when the staging ring is refused, the pool keeps the per-view path, counted Hatch::PoolVramUnavailable once. Ignored where card memory the CPU writes exists, and on an integrated adapter. 0: as before step 67.15, the pool keeps the per-view path there, counted Hatch::PoolVramUnavailable, to compare against. Only this off switch, the comparison path, is deleted in design step 9.",
    },
    Switch {
        name: "ANACONDA_POOL_AGE_TRIM",
        kind: Kind::Compare { delete_in_step: 9 },
        default: Default::Flag(true),
        doc: "1 (the default): where ANACONDA_POOL_VRAM is on and its watch runs, the pool-trim thread also trims by age the pages of pool chunks with no twin and no heap opened over any of their views (docs/shader-draw-form.md §12.4 step 67.16; docs/design.md §2.1, §2.5): such pages are not protected, so nothing says whether the CPU uses them; a page present for 8 samples is taken out of the working set with VirtualUnlock in every view, contents kept, comes back by a fault with its bytes when used, and is kept after coming back twice, until 64 quiet samples let it be tried again (twinned pages' kept pages decay the same way). A heap about to open over a pool view takes its chunks out of the age trim first, under the watch's lock, so no trim runs on pages a heap makes resident. The thread samples at least once a second, also with no copy job, lists at most 128 MiB of pages to trim and 128 MiB of out pages to check a sample (the next sample checks on from where one stopped), walks the watch in batches of 64 chunks under its lock, and trims or checks at most 32 spans (OS calls) per hold of the lock, or one page's views. A page with no twin written by the host after a sample listed it is not trimmed. The [measure] sections line ends with the age trim's chunks, pages out, trimmed, came back and kept, the chunks under opened heaps, the longest hold of the watch's lock by the trim and the longest total of one sample's holds, the heaps opened over pool views the watch was never told of, the pool views the watch was never told, the process's hard faults (read on the trim thread) and the system's available RAM; the counters line counts made dispatches' writes in all buffers. No work is skipped: no hatch; the trim's refusals and stop are the 67.12 hatches. Ignored when ANACONDA_POOL_VRAM is off or its watch does not run. 0: the trim as before step 67.16, to compare frames and RAM against: only twinned pages are trimmed, the thread wakes on copy jobs only, at most 64 MiB of pages a sample, every out page checked each sample, and a page kept after coming back twice is kept for the run; still new at 0 are the lock let go between batches and between pieces of a chunk (the same pages trimmed, in more holds) and the new counts on the measure lines. Only this off switch, the comparison path, is deleted in design step 9.",
    },
    Switch {
        name: "ANACONDA_RELEASE_WAITS_FOR_GPU",
        kind: Kind::Compare { delete_in_step: 5 },
        default: Default::Flag(false),
        doc: "1: the old rule for the title's frees of GPU-visible memory, as before docs/shader-draw-form.md §12.4 step 62, to compare against: every free waits for all writes held for the GPU's work, and a free that touches a held region waits for the GPU's last list. 0 (the default): a free waits only for the held writes into its pages, and a free of regions never opened, or closed again, takes the replay lock without a wait for the GPU. Nothing is skipped: no hatch.",
    },
    Switch {
        name: "ANACONDA_GPU_STEP_LIMIT",
        kind: Kind::Compare { delete_in_step: 5 },
        default: Default::Count(1),
        doc: "The steps a GPU entry's wave or lane runs before it stops at the step limit (docs/shader-draw-form.md §12.4 step 61). 1 (the default): each kind's built-in limit, proposed and not measured. 0: no limit, as before step 61, to compare against. Any other number: that many steps for every kind, to find an honest program's largest count without a rebuild. A piece with a lane stopped there launches no more of its lanes; each stage of a piece with such lanes counts Hatch::GpuStepLimitHit. Every pipeline is compiled again when the value changes, as the limit is in the entry's text.",
    },
    Switch {
        name: "ANACONDA_COMPUTE_ENTRIES_MIB",
        kind: Kind::Performance,
        default: Default::Count(96),
        doc: "The most MiB of made compute entries the host has not taken that are kept (docs/shader-draw-form.md §12.4 step 66); past it the oldest are dropped and lowered again if a dispatch needs them, counted Hatch::ComputeEntryRebuilt. The newest entry is always kept, so one larger than the bound is too. 0 means the default. Both settings draw the same frames.",
    },
    Switch {
        name: "ANACONDA_DRAW_TEXT_MIB",
        kind: Kind::Performance,
        default: Default::Count(192),
        doc: "The most MiB of draw entry text the host keeps before it is compiled (docs/shader-draw-form.md §12.4 step 66); past it the oldest texts are dropped and lowered again from a copy of the title's code kept for them (counted apart, outside this bound) if a draw needs them, counted Hatch::DrawTextRebuilt, or Hatch::DrawTextLost when that lowering fails. The newest text is always kept. 0 means the default. Both settings draw the same frames.",
    },
    Switch {
        name: "ANACONDA_PIPELINES_KEPT",
        kind: Kind::Performance,
        default: Default::Count(8192),
        doc: "The most host graphics pipeline states kept made (docs/shader-draw-form.md §12.4 step 67.13): at each execute's settle, past it the least recently drawn are let go, never one drawn in the execute that ended, and made again from their kept compiled code when a draw asks, counted Hatch::PipelineRemade (an execute that drew more than the cap, Hatch::PipelinesOverKept; a remake whose code is not read back refuses that draw only, Hatch::PipelineNotRemade) and on the counters line (host pipelines dropped and made again, with the time). A list the GPU has not run keeps its own reference, so a state is freed only after its last use. Compute, mesh waves and wide compute states are counted, not capped. 0 means the default. Both settings draw the same frames.",
    },
    Switch {
        name: "ANACONDA_COMPILED_CODE_MIB",
        kind: Kind::Performance,
        default: Default::Count(128),
        doc: "The most MiB of compiled draw entry code kept in memory (docs/shader-draw-form.md §12.4 step 67.13); past it the least recently used goes to a spill file of the run in the system's temporary folder, nameless once open so no run ending leaves it, and is read back when a pipeline is made from it, counted Hatch::CompiledCodeReread and on the counters line. Once the file is refused all code stays in memory for the run, counted Hatch::CompiledCodeSpillFailed. 0 means the default. Both settings draw the same frames.",
    },
    Switch {
        name: "ANACONDA_COMPILE_TEXT_MIB",
        kind: Kind::Performance,
        default: Default::Count(256),
        doc: "The most MiB of compute entry text compiling on the workers (docs/shader-draw-form.md §12.4 step 67.13): over it a new compute program's entry is not taken and its dispatch is refused as compiling, as one compiling is, until texts are let go, counted Hatch::ComputeCompileDeferred and on the counters line (compute compiles deferred). A program marked urgent for a mesh draw is always taken. 0 means the default. Both settings draw the same frames once compiled; the order programs compile in can differ.",
    },
    Switch {
        name: "ANACONDA_MESH_FAULT_GUARD",
        kind: Kind::Compare { delete_in_step: 5 },
        default: Default::Flag(true),
        doc: "1 (the default) refuses a mesh draw whose bound targets are the one signature every device loss followed (docs/shader-draw-form.md §12.4 step 64), counted Hatch::MeshDrawFaultGuarded. 0 makes it, as before step 64, to compare against and to read the device's own fault lines: expect the device to be lost. Deleted with the guard in the step that fixes the fault.",
    },
    Switch {
        name: "ANACONDA_LIST_UNMARKED",
        kind: Kind::Hatch { delete_in_step: 3 },
        default: Default::Text(""),
        doc: "Comma-separated list method slots (e.g. 24,70): an unserved call at one of them does not mark its list, so the draws recorded after it are replayed as if it did nothing, each such call counted Hatch::ListCallUnmarked (docs/shader-draw-form.md §9.7, first-draw PR M). Slot 146 (barriers) is never let pass. Empty: every unserved list call marks its list. Deleted when those methods are served.",
    },
    Switch {
        name: "ANACONDA_BCPACK_STORES",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "tools/bcpack-fit: the player's texture stores it reads, read only: a folder (searched recursively) or one store file. Its reports stay on the player's machine, never in git.",
    },
    Switch {
        name: "ANACONDA_BC1_WINDOW_GUESS",
        kind: Kind::Hatch { delete_in_step: 8 },
        default: Default::Flag(false),
        doc: "1: BCPack BC1 textures decode with the measured preset window (crates/bcpack/data/measured/bc1_window.json, clean BCPack tables plan step 4) instead of the reference one. It is a best guess: 76 of its 255 slots are picked from in-file evidence and some are wrong, so blocks that read them may differ from the console's. Each BC1 chunk so decoded counts Hatch::Bc1WindowGuess. 0: the reference window. Deleted when the measured window is exact or dropped.",
    },
    Switch {
        name: "ANACONDA_REQUIRE_GPU",
        kind: Kind::Setup,
        default: Default::Flag(false),
        doc: "1: a test that needs a D3D12 device (WARP counts) fails instead of skipping when none can be made.",
    },
    Switch {
        name: "ANACONDA_DXC_DIR",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "Folder holding dxcompiler.dll and dxil.dll (absolute). Empty: the host's own folder, then the newest Windows SDK bin\\<version>\\x64 that has it. Entries at least ANACONDA_DXC_LEAST_BYTES long compile with it (docs/shader-draw-form.md §12.4 step 30); without it they compile with FXC.",
    },
    Switch {
        name: "ANACONDA_DXC_LEAST_BYTES",
        kind: Kind::Performance,
        default: Default::Count(1),
        doc: "A host entry whose HLSL is at least this many bytes, or whose shape tables are more than FXC's immediate constant buffer takes (docs/shader-draw-form.md §12.4 steps 31, 37 and 42), compiles with DXC at -O0 (shader model 6.0) instead of FXC, which takes far longer and does not finish on very large entries. 1 (default): every entry. 0: none, every entry to FXC. 524288: the step 37 threshold, to compare the two compilers' frames.",
    },
    Switch {
        name: "ANACONDA_COMPILE_WORKERS",
        kind: Kind::Performance,
        default: Default::Count(0),
        doc: "Host shader compile workers (docs/shader-draw-form.md §12.4 step 39). 0: half the cores, at most 4. Any other number: that many, at most the number of cores. Each worker compiles an entry and makes a compute pipeline state in the driver; more workers make more pipelines at once but take more cores and memory beside the title's threads. Every count must give the same frames.",
    },
    Switch {
        name: "ANACONDA_REQUIRE_DXC",
        kind: Kind::Setup,
        default: Default::Flag(false),
        doc: "1: a test that needs dxcompiler.dll fails instead of skipping when it is not found.",
    },
    Switch {
        name: "ANACONDA_AGILITY_SDK",
        kind: Kind::Compare { delete_in_step: 9 },
        default: Default::Flag(true),
        doc: "1 (the default): the host's D3D12 devices run on the D3D12 Agility SDK runtime (docs/shader-draw-form.md §12.4 step 67.0a) when its files are found (ANACONDA_AGILITY_SDK_DIR); when they are not, or the runtime refuses them, the OS's own D3D12 runs and Hatch::InboxRuntime is counted. 0 keeps the OS's own D3D12 runtime, as before step 67.0a, to compare against. Deleted in design step 9, when residency relies on GPU upload heaps.",
    },
    Switch {
        name: "ANACONDA_AGILITY_SDK_DIR",
        kind: Kind::Setup,
        default: Default::Text(""),
        doc: "Folder holding the Agility SDK's D3D12Core.dll and d3d12SDKLayers.dll (absolute), as tools/agility-sdk/fetch.py writes it. Empty: D3D12 in the host's own folder, then agility-sdk in ANACONDA_WORK.",
    },
    Switch {
        name: "ANACONDA_REQUIRE_AGILITY_SDK",
        kind: Kind::Setup,
        default: Default::Flag(false),
        doc: "1: a test that needs the Agility SDK runtime fails instead of skipping when the host did not use it.",
    },
];

/// A parsed switch value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Flag(bool),
    Count(u64),
    Text(String),
    Choice(&'static str),
}

impl Value {
    fn default_of(default: Default) -> Value {
        match default {
            Default::Flag(b) => Value::Flag(b),
            Default::Count(n) => Value::Count(n),
            Default::Text(t) => Value::Text(t.to_string()),
            Default::Choice(words) => Value::Choice(words[0]),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Flag(b) => write!(f, "{}", u8::from(*b)),
            Value::Count(n) => write!(f, "{n}"),
            Value::Text(t) => write!(f, "{t:?}"),
            Value::Choice(w) => write!(f, "{w}"),
        }
    }
}

/// Why the environment was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwitchError {
    /// An `ANACONDA_*` variable that is not in the registry.
    Unknown(String),
    /// A registered switch with a value it cannot take.
    BadValue {
        name: &'static str,
        value: String,
        expected: String,
    },
}

impl fmt::Display for SwitchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SwitchError::Unknown(name) => write!(
                f,
                "{name} is not a registered switch (see crates/switch/src/lib.rs); unset it"
            ),
            SwitchError::BadValue {
                name,
                value,
                expected,
            } => write!(f, "{name}={value:?}: expected {expected}"),
        }
    }
}

impl std::error::Error for SwitchError {}

/// The switch values of one run, read once at start.
#[derive(Clone, Debug)]
pub struct Switches {
    registry: &'static [Switch],
    values: BTreeMap<&'static str, Value>,
}

impl Switches {
    /// Reads and checks the process environment against [`REGISTRY`].
    pub fn from_env() -> Result<Self, SwitchError> {
        let vars = std::env::vars_os()
            .filter_map(|(k, v)| Some((k.into_string().ok()?, v.to_string_lossy().into_owned())));
        Self::from_vars(REGISTRY, vars)
    }

    /// Every switch at its default.
    pub fn defaults() -> Self {
        Self::from_vars(REGISTRY, std::iter::empty()).expect("defaults always parse")
    }

    /// Checks `vars` against `registry`. Variables without [`PREFIX`] are
    /// ignored; an empty value counts as unset.
    pub fn from_vars(
        registry: &'static [Switch],
        vars: impl IntoIterator<Item = (String, String)>,
    ) -> Result<Self, SwitchError> {
        let mut values: BTreeMap<&'static str, Value> = registry
            .iter()
            .map(|s| (s.name, Value::default_of(s.default)))
            .collect();
        for (name, raw) in vars {
            if !name.starts_with(PREFIX) {
                continue;
            }
            let switch = registry
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| SwitchError::Unknown(name.clone()))?;
            if raw.is_empty() {
                continue;
            }
            values.insert(switch.name, parse(switch, &raw)?);
        }
        Ok(Switches { registry, values })
    }

    fn value(&self, name: &str) -> &Value {
        self.values
            .get(name)
            .unwrap_or_else(|| panic!("{name} is read but not registered in anaconda-switch"))
    }

    /// The value of a [`Default::Flag`] switch.
    ///
    /// Panics when `name` is not a registered flag: that is a bug in the
    /// caller, which the `census` test also catches.
    pub fn flag(&self, name: &str) -> bool {
        match self.value(name) {
            Value::Flag(b) => *b,
            other => panic!("{name} is not a flag switch (it holds {other})"),
        }
    }

    /// The value of a [`Default::Count`] switch. Panics like [`Self::flag`].
    pub fn count(&self, name: &str) -> u64 {
        match self.value(name) {
            Value::Count(n) => *n,
            other => panic!("{name} is not a count switch (it holds {other})"),
        }
    }

    /// The value of a [`Default::Text`] switch, `None` when unset or empty.
    /// Panics like [`Self::flag`].
    pub fn text(&self, name: &str) -> Option<&str> {
        match self.value(name) {
            Value::Text(t) if t.is_empty() => None,
            Value::Text(t) => Some(t),
            other => panic!("{name} is not a text switch (it holds {other})"),
        }
    }

    /// The value of a [`Default::Choice`] switch. Panics like [`Self::flag`].
    pub fn choice(&self, name: &str) -> &'static str {
        match self.value(name) {
            Value::Choice(w) => w,
            other => panic!("{name} is not a choice switch (it holds {other})"),
        }
    }

    /// Switches set away from their default, in registry order.
    pub fn non_default(&self) -> Vec<(&'static Switch, &Value)> {
        self.registry
            .iter()
            .filter_map(|s| {
                let v = &self.values[s.name];
                (*v != Value::default_of(s.default)).then_some((s, v))
            })
            .collect()
    }

    /// The lines printed at start: every non-default switch, with escape
    /// hatches and compare paths marked so they cannot go unnoticed.
    pub fn banner(&self) -> String {
        let changed = self.non_default();
        if changed.is_empty() {
            return "[switch] all switches at their defaults\n".to_string();
        }
        let mut out = format!("[switch] {} switch(es) away from default:\n", changed.len());
        for (s, v) in changed {
            let note = match s.kind {
                Kind::Hatch { delete_in_step } => {
                    format!("  ESCAPE HATCH, deleted in step {delete_in_step}")
                }
                Kind::Compare { delete_in_step } => {
                    format!("  old path for comparing, deleted in step {delete_in_step}")
                }
                _ => String::new(),
            };
            out.push_str(&format!("[switch]   {}={v}{note}\n", s.name));
        }
        out
    }
}

/// Folder for the run's log and its other work files: the local work
/// folder (`ANACONDA_WORK`) when set, else the folder of the program
/// itself, as `program` (the running executable's path) says.
pub fn log_dir(switches: &Switches, program: &Path) -> PathBuf {
    match switches.text("ANACONDA_WORK") {
        Some(work) => PathBuf::from(work),
        None => program.parent().unwrap_or(Path::new(".")).to_path_buf(),
    }
}

/// The whole numbers a [`Default::Text`] switch `name` lists in `text`,
/// comma-separated, spaces and empty items ignored; or why not, naming
/// the switch and the item that is no number.
pub fn numbers(name: &str, text: &str) -> Result<BTreeSet<usize>, String> {
    text.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| format!("{name}: {s:?} is not a whole number"))
        })
        .collect()
}

fn parse(switch: &'static Switch, raw: &str) -> Result<Value, SwitchError> {
    let bad = |expected: String| SwitchError::BadValue {
        name: switch.name,
        value: raw.to_string(),
        expected,
    };
    match switch.default {
        Default::Flag(_) => match raw {
            "0" => Ok(Value::Flag(false)),
            "1" => Ok(Value::Flag(true)),
            _ => Err(bad("0 or 1".into())),
        },
        Default::Count(_) => raw
            .parse()
            .map(Value::Count)
            .map_err(|_| bad("a whole number".into())),
        Default::Text(_) => Ok(Value::Text(raw.to_string())),
        Default::Choice(words) => words
            .iter()
            .find(|w| **w == raw)
            .map(|w| Value::Choice(w))
            .ok_or_else(|| bad(format!("one of {}", words.join(", ")))),
    }
}

/// Checks the registry's own rules. Returns one line per problem.
pub fn registry_problems(registry: &[Switch]) -> Vec<String> {
    let mut problems = Vec::new();
    for (i, s) in registry.iter().enumerate() {
        if !s.name.starts_with(PREFIX) || s.name.len() == PREFIX.len() {
            problems.push(format!("{}: name must start with {PREFIX}", s.name));
        }
        if registry[..i].iter().any(|o| o.name == s.name) {
            problems.push(format!("{}: registered twice", s.name));
        }
        if s.doc.trim().is_empty() {
            problems.push(format!("{}: needs a doc line", s.name));
        }
        if let Kind::Compare { delete_in_step } | Kind::Hatch { delete_in_step } = s.kind {
            if delete_in_step == 0 || delete_in_step > LAST_STEP {
                problems.push(format!(
                    "{}: delete_in_step must be a build step from 1 to {LAST_STEP}",
                    s.name
                ));
            }
        }
        if let Default::Choice(words) = s.default {
            if words.is_empty() {
                problems.push(format!("{}: a choice needs at least one word", s.name));
            }
        }
    }
    problems
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_REGISTRY: &[Switch] = &[
        Switch {
            name: "ANACONDA_T_FLAG",
            kind: Kind::Debug,
            default: Default::Flag(false),
            doc: "a flag",
        },
        Switch {
            name: "ANACONDA_T_COUNT",
            kind: Kind::Performance,
            default: Default::Count(24),
            doc: "a count",
        },
        Switch {
            name: "ANACONDA_T_MODE",
            kind: Kind::Debug,
            default: Default::Choice(&["log", "trap"]),
            doc: "a choice",
        },
        Switch {
            name: "ANACONDA_T_HATCH",
            kind: Kind::Hatch { delete_in_step: 3 },
            default: Default::Flag(false),
            doc: "a hatch",
        },
    ];

    fn vars(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn a_number_list_parses_and_names_a_bad_item() {
        let listed = numbers("ANACONDA_T_LIST", " 3, 12,,3 ").unwrap();
        assert_eq!(listed.into_iter().collect::<Vec<_>>(), [3, 12]);
        assert!(numbers("ANACONDA_T_LIST", "").unwrap().is_empty());
        let e = numbers("ANACONDA_T_LIST", "3,x1").unwrap_err();
        assert!(e.contains("ANACONDA_T_LIST") && e.contains("\"x1\""), "{e}");
        assert!(numbers("ANACONDA_T_LIST", "-1").is_err());
    }

    #[test]
    fn the_log_goes_to_the_work_folder_or_beside_the_program() {
        let program = Path::new("/opt/anaconda/bin/anaconda-host");
        let switches = |pairs: &[(&str, &str)]| Switches::from_vars(REGISTRY, vars(pairs)).unwrap();
        assert_eq!(
            log_dir(&switches(&[]), program),
            Path::new("/opt/anaconda/bin")
        );
        assert_eq!(
            log_dir(&switches(&[("ANACONDA_WORK", "/work")]), program),
            Path::new("/work")
        );
        assert_eq!(log_dir(&switches(&[]), Path::new("")), Path::new("."));
    }

    #[test]
    fn real_registry_follows_its_rules() {
        assert_eq!(registry_problems(REGISTRY), Vec::<String>::new());
    }

    #[test]
    fn defaults_when_nothing_is_set() {
        let s = Switches::from_vars(TEST_REGISTRY, vars(&[("PATH", "/bin")])).unwrap();
        assert!(!s.flag("ANACONDA_T_FLAG"));
        assert_eq!(s.count("ANACONDA_T_COUNT"), 24);
        assert_eq!(s.choice("ANACONDA_T_MODE"), "log");
        assert!(s.non_default().is_empty());
        assert!(s.banner().contains("all switches at their defaults"));
    }

    #[test]
    fn values_are_parsed_and_listed() {
        let s = Switches::from_vars(
            TEST_REGISTRY,
            vars(&[("ANACONDA_T_COUNT", "8"), ("ANACONDA_T_MODE", "trap")]),
        )
        .unwrap();
        assert_eq!(s.count("ANACONDA_T_COUNT"), 8);
        assert_eq!(s.choice("ANACONDA_T_MODE"), "trap");
        let names: Vec<_> = s.non_default().iter().map(|(sw, _)| sw.name).collect();
        assert_eq!(names, ["ANACONDA_T_COUNT", "ANACONDA_T_MODE"]);
    }

    #[test]
    fn setting_a_switch_to_its_default_is_not_listed() {
        let s = Switches::from_vars(TEST_REGISTRY, vars(&[("ANACONDA_T_COUNT", "24")])).unwrap();
        assert!(s.non_default().is_empty());
    }

    #[test]
    fn empty_value_counts_as_unset() {
        let s = Switches::from_vars(TEST_REGISTRY, vars(&[("ANACONDA_T_COUNT", "")])).unwrap();
        assert_eq!(s.count("ANACONDA_T_COUNT"), 24);
    }

    #[test]
    fn unknown_switch_is_refused() {
        let e = Switches::from_vars(TEST_REGISTRY, vars(&[("ANACONDA_T_FLAGG", "1")])).unwrap_err();
        assert_eq!(e, SwitchError::Unknown("ANACONDA_T_FLAGG".into()));
        assert!(e.to_string().contains("not a registered switch"));
    }

    #[test]
    fn bad_values_are_refused_with_context() {
        for (name, raw) in [
            ("ANACONDA_T_FLAG", "yes"),
            ("ANACONDA_T_COUNT", "-1"),
            ("ANACONDA_T_MODE", "LOG"),
        ] {
            let e = Switches::from_vars(TEST_REGISTRY, vars(&[(name, raw)])).unwrap_err();
            assert!(
                matches!(&e, SwitchError::BadValue { name: n, value, .. } if *n == name && value == raw),
                "{e}"
            );
        }
    }

    #[test]
    fn hatches_are_marked_in_the_banner() {
        let s = Switches::from_vars(TEST_REGISTRY, vars(&[("ANACONDA_T_HATCH", "1")])).unwrap();
        let banner = s.banner();
        assert!(banner.contains("ANACONDA_T_HATCH=1"), "{banner}");
        assert!(
            banner.contains("ESCAPE HATCH, deleted in step 3"),
            "{banner}"
        );
    }

    #[test]
    #[should_panic(expected = "not registered")]
    fn reading_an_unregistered_switch_panics() {
        Switches::from_vars(TEST_REGISTRY, vars(&[]))
            .unwrap()
            .flag("ANACONDA_NOPE");
    }

    #[test]
    #[should_panic(expected = "not a count switch")]
    fn reading_with_the_wrong_type_panics() {
        Switches::from_vars(TEST_REGISTRY, vars(&[]))
            .unwrap()
            .count("ANACONDA_T_FLAG");
    }

    #[test]
    fn registry_rules_catch_each_problem() {
        const BAD: &[Switch] = &[
            Switch {
                name: "OTHER_X",
                kind: Kind::Debug,
                default: Default::Flag(false),
                doc: "x",
            },
            Switch {
                name: "ANACONDA_A",
                kind: Kind::Compare { delete_in_step: 0 },
                default: Default::Flag(false),
                doc: " ",
            },
            Switch {
                name: "ANACONDA_A",
                kind: Kind::Hatch {
                    delete_in_step: LAST_STEP + 1,
                },
                default: Default::Choice(&[]),
                doc: "x",
            },
        ];
        let p = registry_problems(BAD);
        assert_eq!(p.len(), 6, "{p:#?}");
    }
}
