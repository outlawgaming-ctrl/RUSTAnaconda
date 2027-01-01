//! Runs a title's executable (§5 step 1): loads it with the host functions
//! `anaconda-api` serves, every other import a loud stub, applies the patch
//! plan made for this machine, and runs its entry point on a title thread.
//! What the run ends with and the stub report are what step 2 onwards are
//! chosen from.

use anaconda_loader::Executable;
use anaconda_measure::memory::{
    biggest, cap_step, cap_stop_text, host_resident_split, host_rss, rust_heap, size_text, CapStep,
    Holder, MemoryLine, VideoMemory, TITLE_HEAPS_OPENED,
};
use anaconda_measure::{Hatch, HatchTally};
use anaconda_memory::HostCounters;
use anaconda_native::{load, Outcome, Patching, Placement};
use anaconda_scan::isa::HostIsa;
use anaconda_scan::{plan, scan, Caps};
use anaconda_stub::{Policy, Sink, StubLog};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// A time limit on a run: after the duration, the run is reported to the
/// function as it stands and the process ends.
pub type Limit = (Duration, Box<dyn FnOnce(Ended) + Send>);

/// What a title run ended with.
pub struct Ended {
    /// How the entry point's run ended, in one line.
    pub outcome: String,
    /// The stub report, by frequency.
    pub stubs: String,
    /// The escape hatches the run counted, one `name count` per line.
    pub hatches: String,
    /// What the replay cost and holds, as one measure line
    /// ([`counters_text`]).
    pub counters: String,
    /// The memory held at the end, as one `[measure] memory` line
    /// ([`memory_line`]) and the `[measure] sections` and `[measure] title
    /// calls` lines after it ([`memory_text`]).
    pub memory: String,
}

/// The periodic `[measure] memory` lines of a run
/// (docs/shader-draw-form.md §12.4 step 66).
pub struct MemoryLines {
    /// Frames between two lines; 0 for none but the one at the end.
    pub every: u64,
    /// Where a line is written.
    pub write: Box<dyn Fn(&str) + Send + Sync>,
    /// The most bytes the host may commit, private and shared
    /// ([`RAM_CAP_SWITCH`], §12.4 step 67.8); 0 for no cap.
    pub cap_bytes: u64,
    /// Where the run's report goes when it is stopped at the cap.
    pub on_cap: Box<dyn FnOnce(Ended) + Send>,
}

/// The switch capping the host's commit in a title run.
pub const RAM_CAP_SWITCH: &str = "ANACONDA_RAM_MIB";

/// How often the host's commit is read against [`RAM_CAP_SWITCH`]: one
/// system call a check, on a thread of its own, as a load can commit
/// gigabytes between two frames.
const RAM_CAP_CHECK: Duration = Duration::from_millis(250);

/// The RAM cap's biggest holders named when it stops a run.
const RAM_CAP_HOLDERS: usize = 4;

/// Set by the first thread to stop the run (time limit or RAM cap), so
/// only one reports. A global, as the process ends with it.
static ENDING: AtomicBool = AtomicBool::new(false);

/// Whether this caller is the first to end the run, and so reports it.
fn first_to_end() -> bool {
    !ENDING.swap(true, Ordering::SeqCst)
}

/// What the host GPU's replay has cost and holds so far, read when the
/// run is reported; `None` with no host GPU.
type HostCounts = Arc<dyn Fn() -> Option<HostCounters> + Send + Sync>;

/// The OS's budget for the host GPU's adapter and what the process uses
/// of it (design §2.5, step 67.0), read when a memory line is written;
/// `None` with no host GPU.
type VramCounts = Arc<dyn Fn() -> Option<VideoMemory> + Send + Sync>;

/// The end-of-run line on the vendor's CPU-visible video memory, given the
/// run's host counters, its newline first (docs/shader-draw-form.md §12.4
/// step 67.14); empty off that path.
type VidmemEnd = Arc<dyn Fn(Option<HostCounters>) -> String + Send + Sync>;

/// Loads and runs the executable at `path`, its stubs under `policy`
/// writing their first calls to `sink`, placed as `placement` says, its
/// package drive served from `game_dir` when given, its GPU memory opened
/// and its draw pipelines made as `gpu` says, its memory written as
/// `memory` says, and ended at `limit` if it is still going.
#[allow(clippy::too_many_arguments)]
pub fn run(
    path: &Path,
    policy: Policy,
    placement: Placement,
    sink: Sink,
    game_dir: Option<&Path>,
    gpu: anaconda_d3d12::Options,
    memory: MemoryLines,
    limit: Option<Limit>,
) -> Result<Ended, String> {
    if memory.cap_bytes != 0 && host_resident_split().is_none() {
        return Err(format!(
            "{RAM_CAP_SWITCH} needs a system that reports the process's commit split \
             (Windows 10 22H2 with the September 2023 update or later); unset it to run here"
        ));
    }
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let stubs = Arc::new(StubLog::with_sink(policy, sink));
    let hatches = Arc::new(HatchTally::new());
    // In a block: the file, its scan and its plan are some 115 MiB, and
    // nothing reads them once the image is laid out (§12.4 step 78).
    let mut loaded = {
        let file = std::fs::read(path).map_err(|e| at(&e))?;
        let exe = Executable::parse(&file).map_err(|e| at(&e))?;
        let host = HostIsa::detect();
        let scanned = scan(&exe, &Caps::default()).map_err(|e| at(&e))?;
        let plan = plan::build(&exe, &scanned, &host).map_err(|e| at(&e))?;
        let table = anaconda_api::table(exe.imports.iter().chain(&exe.delay_imports));
        let patching = Patching {
            plan: &plan,
            host: &host,
        };
        load(
            &exe,
            &table,
            placement,
            &patching,
            Arc::clone(&stubs),
            Arc::clone(&hatches),
        )
        .map_err(|e| at(&e))?
    };
    if let Some(dir) = game_dir {
        loaded.set_game_dir(dir);
    }
    #[cfg(not(windows))]
    let _ = gpu;
    #[cfg(not(windows))]
    let (host_counts, vram): (HostCounts, VramCounts) = (Arc::new(|| None), Arc::new(|| None));
    #[cfg(not(windows))]
    let vidmem_end: VidmemEnd = Arc::new(|_| String::new());
    // The runtime the title's device runs on; a wanted SDK not used is
    // counted in the run's tally (step 67.0a).
    #[cfg(windows)]
    anaconda_d3d12::runtime::selected().count(&hatches);
    #[cfg(windows)]
    let (host_counts, vram, vidmem_end): (HostCounts, VramCounts, VidmemEnd) =
        match title_gpu(gpu, &hatches) {
            Ok((gpu, adapter, vidmem_end)) => {
                loaded.set_gpu(Arc::clone(&gpu));
                let tally = Arc::clone(&hatches);
                let seen = std::sync::Mutex::new(anaconda_memory::HostCaches::default());
                (
                    Arc::new(move || {
                        let counts = gpu.counters();
                        if let Some(keys) = counts.and_then(|c| c.key_bytes) {
                            let mut seen = seen
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            count_cache_hatches(&tally, keys.host, &mut seen);
                        }
                        counts
                    }),
                    Arc::new(move || adapter.video_memory()),
                    vidmem_end,
                )
            }
            Err(e) => {
                eprintln!("no GPU for the title's memory, its GPU commits are counted: {e}");
                (
                    Arc::new(|| None),
                    Arc::new(|| None),
                    Arc::new(|_| String::new()),
                )
            }
        };
    let (lines_counts, lines_vram) = (Arc::clone(&host_counts), Arc::clone(&vram));
    let MemoryLines {
        every,
        write,
        cap_bytes,
        on_cap,
    } = memory;
    let write: Arc<dyn Fn(&str) + Send + Sync> = Arc::from(write);
    if cap_bytes != 0 {
        let (stubs, hatches) = (Arc::clone(&stubs), Arc::clone(&hatches));
        let (host_counts, vram) = (Arc::clone(&host_counts), Arc::clone(&vram));
        let write = Arc::clone(&write);
        std::thread::Builder::new()
            .name("ram cap".into())
            .spawn(move || {
                ram_cap(
                    cap_bytes,
                    &stubs,
                    &hatches,
                    &host_counts,
                    &vram,
                    &*write,
                    on_cap,
                )
            })
            .map_err(|e| format!("{RAM_CAP_SWITCH}: its thread: {e}"))?;
    }
    let line_write = Arc::clone(&write);
    anaconda_api::memory_line_every(
        every,
        Box::new(move |frame| line_write(&memory_text(Some(frame), lines_counts(), lines_vram()))),
    );
    if let Some((after, report)) = limit {
        let (stubs, hatches) = (Arc::clone(&stubs), Arc::clone(&hatches));
        let (host_counts, vram) = (Arc::clone(&host_counts), Arc::clone(&vram));
        let vidmem_end = Arc::clone(&vidmem_end);
        std::thread::spawn(move || {
            std::thread::sleep(after);
            if !first_to_end() {
                return;
            }
            let host = host_counts();
            let counters = counters_text(&hatches, host);
            let memory = memory_text(None, host, vram()) + &vidmem_end(host);
            let reason = format!(
                "still going after {} s (ANACONDA_RUN_SECONDS)",
                after.as_secs()
            );
            report(stopped(reason, &stubs, &hatches, counters, memory));
            // The title's threads cannot be stopped one by one: the process ends.
            std::process::exit(1);
        });
    }
    // SAFETY: the title is x86-64 Win64 code; this is what the host is for.
    let outcome = unsafe { loaded.run() }.map_err(|e| at(&e))?;
    // A stop ends the run while the title's other threads still run in its
    // image; freeing it would fault them before the report. The process
    // ends after the report, as at the time limit.
    std::mem::forget(loaded);
    if !first_to_end() {
        // The time limit or the RAM cap is reporting and ends the process.
        loop {
            std::thread::park();
        }
    }
    let host = host_counts();
    Ok(Ended {
        outcome: outcome_text(&outcome),
        stubs: stubs.report_text(),
        hatches: hatch_text(&hatches),
        counters: counters_text(&hatches, host),
        memory: memory_text(None, host, vram()) + &vidmem_end(host),
    })
}

/// Where the title's GPU-visible commits go: the fastest hardware adapter,
/// each region opened, draw pipelines made and lists recorded, as `options`
/// says. With lists recorded, the context (its queue, submit thread and
/// fence watch) lives for the run, owned by the heaps' replayer, which
/// resolves the descriptions `ANACONDA_DRAW_RESOLVE` lists and nothing
/// else (docs/shader-draw-form.md §9.9 step 11, first-draw PR K). The
/// adapter comes back too, for the memory line's budget: a clone of the
/// context would stop a removed device being made again.
#[cfg(windows)]
fn title_gpu(
    options: anaconda_d3d12::Options,
    hatches: &HatchTally,
) -> Result<
    (
        Arc<dyn anaconda_memory::GpuMemory>,
        anaconda_d3d12::Adapter,
        VidmemEnd,
    ),
    String,
> {
    use anaconda_d3d12::gpu::replay::Unproven;
    use anaconda_d3d12::gpu::title_memory::TitleHeaps;
    use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
    // DRED's settings are the process's and must precede the device they
    // are wanted on; without them the run goes on, saying so.
    anaconda_d3d12::enable_dred_if_asked(&options);
    // The title's device makes every pipeline, so the debug layer must be
    // asked for here for `ANACONDA_D3D12_DEBUG` to reach a refusal's line.
    let adapter = Adapter::enumerate(AdapterKind::Hardware, options.debug)?;
    if options.queue_tile_mappings {
        // Before the title's device is made, on devices of the probe's own
        // and synthetic pages: the gate of §12.4 step 67.3 on this card. A
        // device made while the title's lives would be the title's.
        let found = anaconda_d3d12::gpu::tiles::probe(&adapter);
        eprintln!(
            "[graphics] {}",
            anaconda_d3d12::gpu::tiles::probe_line(&found)
        );
    }
    let gpu = Arc::new(GpuContext::new(&adapter)?);
    if options.queue_tile_mappings {
        if let Some(removal) = gpu
            .health()
            .check("the title's device, after the tile probe")
        {
            return Err(format!(
                "the title's device is one the tile probe left removed: {removal}"
            ));
        }
    }
    let twins = options.vram_twins && vram_twins(&gpu);
    let device = gpu.device().clone();
    let heaps = TitleHeaps::with_opening(device, options.title_memory);
    // One probe serves the homes and the pool's later stages.
    let card = (options.upload_homes || options.pool_vram)
        .then(|| upload_homes(&gpu, options.nvapi_cpu_vidmem, hatches))
        .flatten();
    let vidmem_end = vidmem_end(&gpu, card.flatten());
    let heaps = match card.filter(|_| options.upload_homes) {
        Some(card) => heaps.with_upload_homes(card, Some(adapter.clone())),
        None => heaps,
    };
    // Twins in plain VRAM by GPU copies, where no card memory the CPU
    // writes exists; never on an integrated adapter (`card` is `None`).
    let pool_copy = options.pool_twin_copy && card.is_some();
    if options.pool_vram {
        // The copies need the replayer's queue; a copier refused at its
        // making says so itself.
        let copying = pool_copy && options.draw_replay;
        eprintln!("[graphics] {}", pool_vram_line(card, copying));
    }
    // The pool last of the card's holders: it shares their one cap.
    let heaps = heaps
        .with_vram_twins(twins)
        .with_twin_cap(options.vram_cap_bytes)
        .with_pool_vram(
            options.pool_vram,
            card.flatten(),
            pool_copy,
            Some(adapter.clone()),
        )
        .with_pool_age_trim(options.pool_age_trim)
        .with_unknown_stales_arguments(options.unknown_stales_arguments)
        .with_release_waits_for_gpu(options.release_waits_for_gpu);
    let heaps = if options.draw_pipelines {
        heaps.with_draw_pipelines()
    } else {
        heaps
    };
    let heaps: Arc<dyn anaconda_memory::GpuMemory> = Arc::new(
        match (options.draw_replay, options.draw_resolve.is_empty()) {
            (true, false) => {
                let heaps = heaps.with_compiles_aside().with_draw_resolve(
                    gpu,
                    Arc::new(anaconda_api::Described),
                    options.draw_resolve,
                )?;
                if let Some(resolver) = heaps.resolver().filter(|_| options.placeholder_fill) {
                    resolver.fill_placeholders();
                }
                if let Some(resolver) = heaps.resolver().filter(|_| options.unheld_slot_refused) {
                    resolver.refuse_unheld_slots();
                }
                if let Some(resolver) = heaps.resolver().filter(|_| !options.mesh_fault_guard) {
                    resolver.unguard_mesh_faults();
                }
                if let Some(resolver) = heaps.resolver().filter(|_| options.mesh_tiers) {
                    resolver.mesh_tiers();
                }
                if let Some(resolver) = heaps
                    .resolver()
                    .filter(|_| options.learned_regions_not_given)
                {
                    resolver.give_no_learned_regions();
                }
                if let Some(resolver) = heaps.resolver().filter(|_| options.wide_entry_not_first) {
                    resolver.wide_entry_not_first();
                }
                if let Some(resolver) = heaps.resolver().filter(|_| options.heap_records_not_given)
                {
                    resolver.give_no_heap_record_regions();
                }
                if let Some(resolver) = heaps.resolver().filter(|_| options.draw_probe != 0) {
                    resolver.probe_draws(options.draw_probe);
                }
                heaps
            }
            (true, true) => heaps.with_draw_replay(gpu, Box::new(Unproven))?,
            (false, _) => heaps,
        },
    );
    Ok((heaps, adapter, vidmem_end))
}

/// The end-of-run line on the vendor's memory when homes and chunk twins
/// are made in it (`path`), its free bytes read now as the start's: the
/// probe proved one heap landed, this says whether the run's did.
#[cfg(windows)]
fn vidmem_end(
    gpu: &anaconda_d3d12::GpuContext,
    path: Option<anaconda_d3d12::card_memory::CardPath>,
) -> VidmemEnd {
    use anaconda_d3d12::card_memory::{end_line, CardPath};
    if path != Some(CardPath::VendorVidmem) {
        return Arc::new(|_| String::new());
    }
    let device = gpu.device().clone();
    let free = move || {
        anaconda_d3d12::nvapi::loaded()
            .map_err(String::from)
            .and_then(|n| n.vidmem(&device))
    };
    let start = free();
    Arc::new(move |host: Option<HostCounters>| {
        let held = host.map_or(0, |h| {
            h.homes.map_or(0, |h| h.home_bytes) + h.pool.map_or(0, |p| p.twin_bytes)
        });
        format!("\n{}", end_line(&start, &free(), held))
    })
}

/// Whether `gpu` keeps card-memory twins of title memory
/// (`ANACONDA_VRAM_TWINS`, docs/shader-draw-form.md §12.4 step 67.5): not
/// on an integrated adapter, where system memory is the card's, and only
/// once the twin probe passes, before the title runs. One `[graphics]`
/// line says which.
#[cfg(windows)]
fn vram_twins(gpu: &anaconda_d3d12::GpuContext) -> bool {
    use anaconda_d3d12::gpu::twins::{probe, probe_line};
    if gpu.integrated() == Some(true) {
        eprintln!("[graphics] VRAM twins: not used: the adapter shares system memory");
        return false;
    }
    let found = probe(gpu);
    eprintln!("[graphics] {}", probe_line(&found));
    found.is_ok()
}

/// How `gpu`'s upload homes and pool twins are made
/// (`ANACONDA_UPLOAD_HOMES`, `ANACONDA_POOL_VRAM`, docs/shader-draw-form.md
/// §12.4 steps 67.6, 67.14): the card memory the CPU writes, the vendor's
/// only when `vendor_on` (`ANACONDA_NVAPI_CPU_VIDMEM`), then the homes'
/// probe on it, run once before the title; `Some(None)` when there is none
/// or the probe failed; `None` on an integrated adapter, where system
/// memory is the card's, so nothing is asked, homed or counted. A
/// `[graphics]` line says each; the vendor's memory, which takes no GPU
/// write, is counted in `hatches` once its probe passed.
#[cfg(windows)]
fn upload_homes(
    gpu: &anaconda_d3d12::GpuContext,
    vendor_on: bool,
    hatches: &HatchTally,
) -> Option<Option<anaconda_d3d12::card_memory::CardPath>> {
    use anaconda_d3d12::gpu::homes::{probe, probe_line};
    if gpu.integrated() == Some(true) {
        eprintln!("[graphics] upload homes: not used: the adapter shares system memory");
        return None;
    }
    let card = gpu.card_memory(vendor_on);
    eprintln!("[graphics] {card}");
    let found = probe(gpu, &card);
    eprintln!("[graphics] {}", probe_line(&found));
    if let Ok(path) = found {
        path.count(hatches);
    }
    Some(found.ok())
}

/// What `ANACONDA_POOL_VRAM` does in this run (docs/shader-draw-form.md
/// §12.4 steps 67.10, 67.11, 67.14, 67.15), given how the device makes
/// card memory the CPU writes (`Some(None)` for no way, `None` on an
/// integrated adapter) and whether, with none, the twins are plain VRAM
/// filled by GPU copies (`copy`: `ANACONDA_POOL_TWIN_COPY` and the draw
/// replay both on).
#[cfg_attr(not(windows), allow(dead_code))]
fn pool_vram_line(
    card: Option<Option<anaconda_d3d12::card_memory::CardPath>>,
    copy: bool,
) -> String {
    use anaconda_d3d12::card_memory::CardPath;
    let twins_in = match card {
        Some(Some(CardPath::GpuUpload)) => "GPU upload heaps",
        Some(Some(CardPath::VendorVidmem)) => "NVIDIA CPU-visible video memory",
        Some(None) if copy => {
            return format!(
                "pool in VRAM: chunks the GPU reads get twins in plain VRAM filled by GPU \
                 copies through a {} MiB staging ring (no card memory the CPU writes), \
                 watched by page protection",
                anaconda_memory::pool::POOL_STAGING_BYTES >> 20
            )
        }
        Some(None) => {
            return "pool in VRAM: not used: no card memory the CPU writes, and \
                    ANACONDA_POOL_TWIN_COPY=0 or no draw replay; pool views are keyed and \
                    counted only"
                .to_string()
        }
        None => {
            return "pool in VRAM: not used: the adapter shares system memory; \
                    pool views are keyed and counted only"
                .to_string()
        }
    };
    format!(
        "pool in VRAM: chunks the GPU reads get twins in {twins_in}, watched by page protection"
    )
}

fn outcome_text(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Exited(code) => format!("the title exited with {code:#x}"),
        Outcome::Trapped(u) => format!("the run trapped: {u}"),
        Outcome::Stopped(reason) => format!("the run stopped: {reason}"),
    }
}

/// Checks the host's resident memory against `cap` bytes every [`RAM_CAP_CHECK`]
/// (§12.4 step 67.8): over it, drops what can be made again and writes one
/// line; still over it at the next check, reports the run to `on_cap` and
/// ends the process. Returns only when another thread is ending the run.
fn ram_cap(
    cap: u64,
    stubs: &StubLog,
    hatches: &HatchTally,
    host_counts: &HostCounts,
    vram: &VramCounts,
    write: &(dyn Fn(&str) + Send + Sync),
    on_cap: Box<dyn FnOnce(Ended) + Send>,
) {
    let mut shed_last = false;
    loop {
        std::thread::sleep(RAM_CAP_CHECK);
        // Read at the start, so it is known here: a None now is a passing
        // refusal of the call, counted and checked again next time.
        let Some(split) = host_resident_split() else {
            hatches.add(Hatch::RamCapUnread);
            continue;
        };
        match cap_step(cap, split.resident(), shed_last) {
            CapStep::Under => shed_last = false,
            CapStep::Near => {}
            CapStep::Shed => {
                let text = anaconda_memory::shed_text();
                let entries = anaconda_api::shed_compute_entries();
                hatches.add(Hatch::RamCapShed);
                write(&format!(
                    "[measure] {RAM_CAP_SWITCH}: host resident memory {} (commit: private {}, shared {}) over the cap {}: dropped {} of draw text and {} of compute entries",
                    size_text(split.resident()),
                    size_text(split.private_commit),
                    size_text(split.shared_commit),
                    size_text(cap),
                    size_text(text as u64),
                    size_text(entries as u64)
                ));
                shed_last = true;
            }
            CapStep::Stop => {
                if !first_to_end() {
                    return;
                }
                hatches.add(Hatch::RamCapStopped);
                let host = host_counts();
                let line = memory_line(None, host, vram());
                let ram: Vec<_> = line
                    .holders
                    .iter()
                    .copied()
                    .filter(|(name, _)| holds_ram(name))
                    .chain([("Rust heap", Holder::Bytes(line.heap))])
                    .collect();
                let reason = cap_stop_text(cap, split, line.heap, &biggest(&ram, RAM_CAP_HOLDERS));
                let counters = counters_text(hatches, host);
                let memory = memory_text(None, host, vram());
                on_cap(stopped(reason, stubs, hatches, counters, memory));
                // As at the time limit: the process ends.
                std::process::exit(1);
            }
        }
    }
}

/// Whether the memory line's holder `name` keeps system RAM the cap's stop
/// names among the biggest: not the commit split it is ranked against, the
/// running total of committed resources ever made, or the card's memory.
/// The committed resources live are Rust heap, so they rank (step 67.13).
/// The title's page views
/// are the title's own memory, which the host cannot shed, and rank by the
/// pages they cover, each once however many views alias it: at most the
/// commit of their sections, which is charged when a section is made.
fn holds_ram(name: &str) -> bool {
    const NOT_RAM: [&str; 7] = [
        "private ",
        "shared ",
        "committed made",
        "VRAM ",
        "game memory in VRAM",
        "pool in VRAM",
        "pool trimmed from RAM",
    ];
    !NOT_RAM.iter().any(|prefix| name.starts_with(prefix))
}

/// A run's report when it was stopped for `reason`, as it stands, with
/// its measure line `counters` and memory line `memory`.
fn stopped(
    reason: String,
    stubs: &StubLog,
    hatches: &HatchTally,
    counters: String,
    memory: String,
) -> Ended {
    Ended {
        outcome: format!("the run stopped: {reason}"),
        stubs: stubs.report_text(),
        hatches: hatch_text(hatches),
        counters,
        memory,
    }
}

/// The `[measure] memory` line at `frame` (`None` at the end of a run),
/// then the `[measure] sections` line of what the run did with each 2 MiB
/// section of GPU-visible memory (step 67.1), then the `[measure] title
/// calls` line of the host's time inside the title's own calls (step 69):
/// all read running totals only. While `ANACONDA_POOL_TOUCH_CENSUS` is on,
/// the `[measure] pool touch` line follows at a frame's line (step 67.9),
/// sampled after the memory line is read, so its trim lowers the next
/// line's resident figures, not this one's.
fn memory_text(
    frame: Option<u64>,
    host: Option<HostCounters>,
    vram: Option<VideoMemory>,
) -> String {
    let memory = memory_line(frame, host, vram);
    let sections = anaconda_memory::sections::run_sections().line(frame);
    // The twins' copies end the sections line, only while they are on.
    let twins = host
        .and_then(|h| h.twins)
        .map_or(String::new(), |t| t.to_string());
    // The upload homes follow, only while they are on.
    let homes = host
        .and_then(|h| h.homes)
        .map_or(String::new(), |h| h.to_string());
    // The pool's chunks follow, only while its views are keyed.
    let pool = host
        .and_then(|h| h.pool)
        .map_or(String::new(), |p| p.to_string());
    // What the pool's trim left of RAM, as the system says, while its
    // trim samples (step 67.16). The views are the memory line's, as each
    // read walks the physical table under its lock; the hard faults the
    // trim thread's, as their read walks the system's process list.
    let views = memory
        .holders
        .iter()
        .find(|(name, _)| *name == TITLE_PAGE_VIEWS)
        .map_or(Holder::Busy, |&(_, views)| views);
    let pool_ram = host
        .and_then(|h| h.pool)
        .filter(|p| p.trim_samples > 0)
        .map_or(String::new(), |p| {
            pool_ram_text(
                views,
                p.age.aliases,
                p.hard_faults,
                anaconda_api::available_ram(),
            )
        });
    // The pool touch census's line, only while it is on and only at a
    // frame's line: none at the end of a run or a stop (step 67.9).
    // Refused while the pool is keyed: its trim would upset the pool's.
    let pool_on = host.and_then(|h| h.pool).is_some();
    let touch = frame
        .and_then(|_| {
            anaconda_api::pool_touch_line(pool_on, || {
                host_resident_split().map(|s| s.private_commit)
            })
        })
        .map_or(String::new(), |line| format!("\n{line}"));
    let calls = anaconda_api::title_times();
    format!("{memory}\n{sections}{twins}{homes}{pool}{pool_ram}\n[measure] {calls}{touch}")
}

/// The end of the sections line on what the pool's trim left of RAM
/// (step 67.16): the title's page views mapped (`views`) and those the
/// pool's watch was never told of (it knows `told`), whose pages stay
/// resident through them whatever the trim does; the process's hard
/// faults; and the system's available RAM, which only a trim that freed
/// RAM raises.
fn pool_ram_text(
    views: Holder,
    told: u64,
    hard_faults: Option<u64>,
    available: Option<u64>,
) -> String {
    let views = match views {
        Holder::Views { count, .. } => format!(
            "pool views mapped {count}, never told to the watch {}",
            count.saturating_sub(told)
        ),
        _ => "pool views mapped busy".to_string(),
    };
    let hard_faults = hard_faults.map_or("not read".to_string(), |n| n.to_string());
    let available = available.map_or("not read".to_string(), size_text);
    format!(", {views}, hard faults {hard_faults}, available RAM {available}")
}

/// The memory line's name of the title's page views.
const TITLE_PAGE_VIEWS: &str = "title page views";

/// The `[measure] memory` line at `frame` (`None` at the end of a run):
/// resident memory, the Rust heap and each large holder of host memory,
/// with the host GPU's figures from `host` and its adapter's card memory
/// budget and usage from `vram` (none without one). Every figure is a
/// running total or read with no wait, so the line can be taken on the
/// title thread.
fn memory_line(
    frame: Option<u64>,
    host: Option<HostCounters>,
    vram: Option<VideoMemory>,
) -> MemoryLine {
    let bytes = |n: usize| Holder::Bytes(n as u64);
    let resources = anaconda_api::resource_counts();
    let mut holders = Vec::new();
    // Shared resident memory is mostly the title's page-file sections, also
    // mapped images (DLL and driver code); private the host's own: heap,
    // driver, compiler.
    if let Some(split) = host_resident_split() {
        holders.extend([
            ("private resident", Holder::Bytes(split.private_resident)),
            ("shared resident", Holder::Bytes(split.shared_resident)),
            ("private commit", Holder::Bytes(split.private_commit)),
            ("shared commit", Holder::Bytes(split.shared_commit)),
        ]);
    }
    holders.extend([
        (TITLE_PAGE_VIEWS, anaconda_api::page_views()),
        ("title heaps opened", TITLE_HEAPS_OPENED.holder()),
        ("committed resources", Holder::Bytes(resources.live)),
        ("committed made", Holder::Bytes(resources.made)),
        (
            "committed waiting to free",
            Holder::Bytes(resources.waiting),
        ),
    ]);
    let text = anaconda_api::draw_text_counts();
    holders.extend([
        ("draw text", bytes(text.live)),
        ("draw texts dropped", Holder::Count(text.evicted)),
        ("lowered again", Holder::Count(text.rebuilt)),
        ("lost", Holder::Count(text.lost)),
        (
            "draw code",
            Holder::Objects {
                count: text.code_kept,
                bytes: text.code_bytes as u64,
            },
        ),
        (
            "compute entries left",
            anaconda_api::compute_entries_bytes().map_or(Holder::Busy, bytes),
        ),
    ]);
    holders.extend(
        anaconda_api::objects_kept()
            .into_iter()
            .map(|(kind, count, bytes)| (kind, Holder::Objects { count, bytes })),
    );
    if let Some(host) = host {
        let keys = host.key_bytes;
        holders.extend([
            (
                "host compute text compiling",
                keys.map_or(Holder::Busy, |k| bytes(k.compiled)),
            ),
            (
                "host keys aside",
                keys.map_or(Holder::Busy, |k| bytes(k.aside)),
            ),
            ("host text queued", bytes(host.compile.queued_text_bytes)),
        ]);
        // The host's own caches under their bounds (step 67.13).
        let caches = keys.map(|k| k.host);
        holders.extend([
            (
                "host pipelines",
                caches.map_or(Holder::Busy, |c| Holder::Count(c.pipelines as u64)),
            ),
            (
                "host compute states",
                caches.map_or(Holder::Busy, |c| Holder::Count(c.compute_states as u64)),
            ),
            (
                "host compiled code",
                caches.map_or(Holder::Busy, |c| Holder::Objects {
                    count: c.code_entries as u64,
                    bytes: c.code_bytes as u64,
                }),
            ),
        ]);
        // The pool's chunk twins, while the pool is keyed (step 67.11).
        let pool = host.pool;
        if host.twins.is_some() || host.homes.is_some() || pool.is_some() {
            // Title memory in card memory; a twin's region keeps its system
            // RAM copy too, a home's does not.
            let twins = host.twins.map_or(0, |t| t.twin_bytes);
            let homes = host.homes.map_or(0, |h| h.home_bytes);
            let chunks = pool.map_or(0, |p| p.twin_bytes);
            holders.push(("game memory in VRAM", Holder::Bytes(twins + homes + chunks)));
        }
        if let Some(pool) = pool {
            // The RAM the trim gave back, each page once however many
            // views alias it (step 67.12).
            holders.extend([
                (
                    "pool in VRAM",
                    Holder::Objects {
                        count: pool.twin_chunks,
                        bytes: pool.twin_bytes,
                    },
                ),
                ("pool trimmed from RAM", Holder::Bytes(pool.trimmed_bytes)),
            ]);
        }
        if let Some(twins) = host.twins {
            holders.push(("VRAM twins", Holder::Bytes(twins.twin_bytes)));
        }
        if let Some(homes) = host.homes {
            holders.push(("VRAM homes", Holder::Bytes(homes.home_bytes)));
        }
    }
    if let Some(vram) = vram {
        holders.extend([
            ("VRAM budget", Holder::Bytes(vram.local.budget)),
            ("VRAM usage", Holder::Bytes(vram.local.usage)),
        ]);
    }
    MemoryLine {
        frame,
        resident: host_rss(),
        heap: rust_heap() as u64,
        holders,
    }
}

/// The measure line on what the replay cost and holds (docs/shader-draw-form.md
/// §12.4): dispatches made and indirect flushes from their hatches, the
/// host GPU's counts (`host`, none without one), the compute entries
/// the host has not taken with their HLSL, program, shape table and code
/// bytes and how many were dropped for the bound and lowered again, and
/// the writable views and GPU-written buffers
/// the queue holds (`busy` while a thread holds them). Each is a running
/// total: the line walks no large map.
fn counters_text(hatches: &HatchTally, host: Option<HostCounters>) -> String {
    let anaconda_api::ComputeEntriesLeft {
        entries,
        hlsl,
        program,
        tables,
        code,
        evicted,
        rebuilt,
    } = anaconda_api::compute_entries_left();
    let targets = anaconda_api::write_target_counts()
        .map_or("write targets busy".to_string(), |counts| {
            counts.to_string()
        });
    format!(
        "[measure] replay: dispatches made {}, indirect flushes {}, {}, compute entries left {entries} holding {hlsl} HLSL bytes, {program} program bytes, {tables} shape table bytes and {code} code bytes, {evicted} dropped for the bound and {rebuilt} lowered again, {targets}",
        hatches.get(Hatch::ComputeLaunchAssumed),
        hatches.get(Hatch::IndirectFlush),
        host.map_or("no host GPU counts".to_string(), |c| c.to_string())
    )
}

/// Counts as hatches what the host's own caches did since `seen`, then
/// keeps `now` as seen (docs/shader-draw-form.md §12.4 step 67.13): the
/// caches are on the replay side, which reaches no tally, and keep running
/// totals, taken here whenever the host's counts are read.
#[cfg(any(windows, test))]
fn count_cache_hatches(
    hatches: &HatchTally,
    now: anaconda_memory::HostCaches,
    seen: &mut anaconda_memory::HostCaches,
) {
    let totals = [
        (
            Hatch::PipelineRemade,
            now.pipelines_remade.count,
            seen.pipelines_remade.count,
        ),
        (
            Hatch::PipelineNotRemade,
            now.remake_failed,
            seen.remake_failed,
        ),
        (Hatch::PipelinesOverKept, now.over_kept, seen.over_kept),
        (Hatch::CompiledCodeReread, now.code_reread, seen.code_reread),
        (
            Hatch::CompiledCodeSpillFailed,
            now.code_spill_failed,
            seen.code_spill_failed,
        ),
        (
            Hatch::ComputeCompileDeferred,
            now.compute_deferred,
            seen.compute_deferred,
        ),
    ];
    for (hatch, now, before) in totals {
        hatches.add_many(hatch, now.saturating_sub(before));
    }
    *seen = now;
}

fn hatch_text(hatches: &HatchTally) -> String {
    Hatch::ALL
        .into_iter()
        .filter(|&h| hatches.get(h) != 0)
        .map(|h| format!("{h:?} {}\n", hatches.get(h)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_d3d12::card_memory::CardPath;
    use anaconda_memory::HostCaches;

    #[test]
    fn the_pool_line_names_the_card_memory_or_why_not() {
        assert_eq!(
            pool_vram_line(Some(Some(CardPath::GpuUpload)), true),
            "pool in VRAM: chunks the GPU reads get twins in GPU upload heaps, watched by page \
             protection"
        );
        assert_eq!(
            pool_vram_line(Some(Some(CardPath::VendorVidmem)), true),
            "pool in VRAM: chunks the GPU reads get twins in NVIDIA CPU-visible video memory, \
             watched by page protection"
        );
        assert_eq!(
            pool_vram_line(Some(None), true),
            "pool in VRAM: chunks the GPU reads get twins in plain VRAM filled by GPU copies \
             through a 32 MiB staging ring (no card memory the CPU writes), watched by page \
             protection"
        );
        assert_eq!(
            pool_vram_line(Some(None), false),
            "pool in VRAM: not used: no card memory the CPU writes, and \
             ANACONDA_POOL_TWIN_COPY=0 or no draw replay; pool views are keyed and counted only"
        );
        assert!(pool_vram_line(None, false).contains("the adapter shares system memory"));
        assert!(pool_vram_line(None, true).contains("the adapter shares system memory"));
    }

    #[test]
    fn host_cache_totals_are_counted_as_hatches_once_as_they_grow() {
        let hatches = HatchTally::new();
        let mut seen = HostCaches::default();
        let mut now = HostCaches {
            over_kept: 2,
            code_reread: 3,
            compute_deferred: 1,
            ..HostCaches::default()
        };
        now.pipelines_remade.add(Duration::from_millis(1));
        count_cache_hatches(&hatches, now, &mut seen);
        now.code_reread = 5;
        count_cache_hatches(&hatches, now, &mut seen);
        count_cache_hatches(&hatches, now, &mut seen);
        assert_eq!(hatches.get(Hatch::PipelineRemade), 1);
        assert_eq!(hatches.get(Hatch::PipelinesOverKept), 2);
        assert_eq!(hatches.get(Hatch::CompiledCodeReread), 5);
        assert_eq!(hatches.get(Hatch::ComputeCompileDeferred), 1);
        assert_eq!(hatches.get(Hatch::CompiledCodeSpillFailed), 0);
        assert_eq!(hatches.get(Hatch::PipelineNotRemade), 0);
    }
    use anaconda_stub::Unimplemented;

    #[test]
    fn outcomes_read_as_one_line() {
        assert_eq!(
            outcome_text(&Outcome::Exited(3)),
            "the title exited with 0x3"
        );
        let trapped = outcome_text(&Outcome::Trapped(Unimplemented {
            name: "xmem.dll!XMemAlloc".into(),
            caller: 0x1400_0100,
        }));
        assert!(trapped.contains("xmem.dll!XMemAlloc"), "{trapped}");
    }

    #[test]
    fn only_counted_hatches_are_listed() {
        let t = HatchTally::new();
        assert_eq!(hatch_text(&t), "");
        t.add(Hatch::StubReturned);
        t.add(Hatch::StubReturned);
        assert_eq!(hatch_text(&t), "StubReturned 2\n");
    }

    #[test]
    fn a_run_at_its_limit_reports_what_it_counted() {
        let stubs = StubLog::with_sink(Policy::Log, Box::new(|_| ()));
        let hatches = HatchTally::new();
        hatches.add(Hatch::GraphicsNotServed);
        let ended = stopped(
            "still going after 300 s (ANACONDA_RUN_SECONDS)".into(),
            &stubs,
            &hatches,
            "c".into(),
            "m".into(),
        );
        assert!(
            ended.outcome.contains("still going after 300 s"),
            "{}",
            ended.outcome
        );
        assert_eq!(ended.hatches, "GraphicsNotServed 1\n");
        assert_eq!(ended.counters, "c");
        assert_eq!(ended.memory, "m");
    }

    #[test]
    fn the_memory_line_names_the_host_gpu_holders_only_with_one() {
        let line = memory_line(Some(600), None, None).to_string();
        assert!(
            line.starts_with("[measure] memory: frame 600, host ")
                && line.contains(", committed resources ")
                && line.contains(", committed made ")
                && line.contains(", committed waiting to free ")
                && line.contains(", draw text ")
                && line.contains(", draw texts dropped ")
                && line.contains(", compute entries left ")
                && !line.contains("host text")
                && !line.contains("host keys")
                && !line.contains("VRAM"),
            "{line}"
        );
        let line = memory_line(None, Some(HostCounters::default()), None).to_string();
        assert!(
            line.starts_with("[measure] memory: end, ")
                && line.contains(", host compute text compiling busy, host keys aside busy, ")
                && line.contains(", host text queued 0 KiB, ")
                && line.ends_with(
                    ", host pipelines busy, host compute states busy, host compiled code busy"
                ),
            "{line}"
        );
    }

    #[test]
    fn the_sections_and_title_calls_lines_follow_the_memory_line() {
        let text = memory_text(Some(600), None, None);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{text}");
        assert!(
            lines[0].starts_with("[measure] memory: frame 600, "),
            "{text}"
        );
        assert!(
            lines[1]
                .starts_with("[measure] sections (CPU access seen at Map/Unmap only): frame 600, "),
            "{text}"
        );
        assert!(
            lines[2].starts_with("[measure] title calls: graphics creates "),
            "{text}"
        );
    }

    #[test]
    fn the_twins_end_the_sections_line_and_join_the_memory_line_only_when_on() {
        let off = memory_text(None, Some(HostCounters::default()), None);
        assert!(!off.contains("twins"), "{off}");
        let twins = anaconda_memory::twins::TwinsSeen {
            twins: 2,
            twin_bytes: 3 << 20,
            ..Default::default()
        };
        let on = HostCounters {
            twins: Some(twins),
            ..HostCounters::default()
        };
        let text = memory_text(None, Some(on), None);
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines[0].ends_with(", game memory in VRAM 3.0 MiB, VRAM twins 3.0 MiB"),
            "{text}"
        );
        assert!(lines[1].ends_with(&twins.to_string()), "{text}");
        assert!(lines[1].contains(", twins 2 of 0x300000 bytes"), "{text}");
    }

    #[test]
    fn the_pool_ends_the_sections_line_and_joins_the_memory_line_only_while_keyed() {
        let off = memory_text(None, Some(HostCounters::default()), None);
        assert!(!off.contains("pool"), "{off}");
        let pool = anaconda_memory::pool::PoolSeen {
            keyed: 3,
            used_chunks: 1,
            used_bytes: 2 << 20,
            twin_chunks: 1,
            twin_bytes: 2 << 20,
            trimmed_bytes: 1 << 20,
            ..Default::default()
        };
        let on = HostCounters {
            pool: Some(pool),
            ..HostCounters::default()
        };
        let text = memory_text(None, Some(on), None);
        let lines: Vec<&str> = text.lines().collect();
        // Its chunk twins join the memory line as card memory.
        assert!(
            lines[0].ends_with(
                ", game memory in VRAM 2.0 MiB, pool in VRAM 1 kept in 2.0 MiB, \
                 pool trimmed from RAM 1.0 MiB"
            ),
            "{text}"
        );
        assert!(lines[1].ends_with(&pool.to_string()), "{text}");
        assert!(lines[1].contains(", pool views keyed 3 "), "{text}");
    }

    #[test]
    fn the_pool_ram_text_names_the_views_never_told_hard_faults_and_available_ram() {
        let views = Holder::Views {
            count: 5,
            covered: 0,
            mapped: 0,
        };
        assert_eq!(
            pool_ram_text(views, 3, Some(7), Some(2 << 20)),
            ", pool views mapped 5, never told to the watch 2, hard faults 7, available RAM 2.0 MiB"
        );
        assert_eq!(
            pool_ram_text(Holder::Busy, 3, None, None),
            ", pool views mapped busy, hard faults not read, available RAM not read"
        );
        // A view freed between the two reads leaves no negative count.
        assert!(pool_ram_text(views, 6, None, None).contains("never told to the watch 0"));
        // Only once the trim sampled.
        let sampled = anaconda_memory::pool::PoolSeen {
            trim_samples: 1,
            ..Default::default()
        };
        let on = HostCounters {
            pool: Some(sampled),
            ..HostCounters::default()
        };
        assert!(memory_text(None, Some(on), None).contains(", pool views mapped "));
    }

    #[test]
    fn the_homes_end_the_sections_line_and_join_the_memory_line_only_when_on() {
        let off = memory_text(None, Some(HostCounters::default()), None);
        assert!(!off.contains("homes"), "{off}");
        let homes = anaconda_memory::homes::HomesSeen {
            homes: 1,
            home_bytes: 2 << 20,
            ..Default::default()
        };
        let on = HostCounters {
            homes: Some(homes),
            ..HostCounters::default()
        };
        let text = memory_text(None, Some(on), None);
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines[0].ends_with(", game memory in VRAM 2.0 MiB, VRAM homes 2.0 MiB"),
            "{text}"
        );
        assert!(lines[1].ends_with(&homes.to_string()), "{text}");
    }

    #[test]
    fn the_memory_line_gives_the_card_memory_budget_and_usage_when_read() {
        use anaconda_measure::memory::{Segment, BYTES_PER_MIB};
        let vram = VideoMemory {
            local: Segment {
                budget: 8 * BYTES_PER_MIB,
                usage: 3 * BYTES_PER_MIB,
            },
            non_local: Segment::default(),
        };
        let line = memory_line(Some(600), None, Some(vram)).to_string();
        assert!(
            line.ends_with(", VRAM budget 8.0 MiB, VRAM usage 3.0 MiB"),
            "{line}"
        );
    }

    #[test]
    fn the_replay_measure_line_says_its_counts() {
        let hatches = HatchTally::new();
        for _ in 0..3 {
            hatches.add(Hatch::ComputeLaunchAssumed);
        }
        hatches.add(Hatch::IndirectFlush);
        let host = HostCounters {
            list_splits: Some(2),
            ..HostCounters::default()
        };
        let line = counters_text(&hatches, Some(host));
        assert!(
            line.starts_with(
                "[measure] replay: dispatches made 3, indirect flushes 1, list splits 2, "
            ) && line.contains(", compute entries left "),
            "{line}"
        );
        assert!(
            line.contains(" HLSL bytes, ")
                && line.contains(" program bytes, ")
                && line.contains(" shape table bytes and ")
                && line.contains(" lowered again, writable views ")
                && line.ends_with(" bytes"),
            "{line}"
        );
        let line = counters_text(&HatchTally::new(), None);
        assert!(line.contains("flushes 0, no host GPU counts, "), "{line}");
    }

    #[test]
    fn game_memory_in_vram_adds_the_twins_and_the_homes() {
        let host = HostCounters {
            twins: Some(anaconda_memory::twins::TwinsSeen {
                twin_bytes: 3 << 20,
                ..Default::default()
            }),
            homes: Some(anaconda_memory::homes::HomesSeen {
                home_bytes: 2 << 20,
                ..Default::default()
            }),
            ..HostCounters::default()
        };
        let line = memory_line(None, Some(host), None).to_string();
        assert!(
            line.ends_with(", game memory in VRAM 5.0 MiB, VRAM twins 3.0 MiB, VRAM homes 2.0 MiB"),
            "{line}"
        );
    }

    #[test]
    fn the_ram_cap_ranks_only_the_hosts_own_ram() {
        let line = memory_line(None, Some(HostCounters::default()), None);
        let ram: Vec<&str> = line
            .holders
            .iter()
            .map(|(name, _)| *name)
            .filter(|name| holds_ram(name))
            .collect();
        assert!(ram.contains(&"draw text"), "{ram:?}");
        assert!(ram.contains(&"title page views"), "{ram:?}");
        assert!(ram.contains(&"committed resources"), "{ram:?}");
        assert!(ram.contains(&"host compiled code"), "{ram:?}");
        for name in [
            "private commit",
            "shared resident",
            "committed made",
            "VRAM twins",
            "game memory in VRAM",
            "pool in VRAM",
            "pool trimmed from RAM",
        ] {
            assert!(!holds_ram(name), "{name}");
        }
    }

    /// Off a system that reports the commit split, a set cap refuses the
    /// run before anything is read or loaded.
    #[cfg(not(windows))]
    #[test]
    fn a_ram_cap_that_cannot_be_read_refuses_the_run() {
        let e = run(
            Path::new("/no/such/title.exe"),
            Policy::Log,
            Placement::Preferred,
            Box::new(|_| ()),
            None,
            anaconda_d3d12::Options::from_switches(&anaconda_switch::Switches::defaults()).unwrap(),
            MemoryLines {
                every: 0,
                write: Box::new(|_| ()),
                cap_bytes: 1 << 20,
                on_cap: Box::new(|_| ()),
            },
            None,
        )
        .err()
        .unwrap();
        assert!(e.starts_with("ANACONDA_RAM_MIB needs a system"), "{e}");
    }

    #[test]
    fn an_unreadable_file_names_its_path() {
        let e = run(
            Path::new("/no/such/title.exe"),
            Policy::Log,
            Placement::Preferred,
            Box::new(|_| ()),
            None,
            anaconda_d3d12::Options::from_switches(&anaconda_switch::Switches::defaults()).unwrap(),
            MemoryLines {
                every: 0,
                write: Box::new(|_| ()),
                cap_bytes: 0,
                on_cap: Box::new(|_| ()),
            },
            None,
        )
        .err()
        .unwrap();
        assert!(e.starts_with("/no/such/title.exe: "), "{e}");
    }
}
