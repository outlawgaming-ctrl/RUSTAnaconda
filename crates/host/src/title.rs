//! Runs a title's executable (§5 step 1): loads it with the host functions
//! `anaconda-api` serves, every other import a loud stub, applies the patch
//! plan made for this machine, and runs its entry point on a title thread.
//! What the run ends with and the stub report are what step 2 onwards are
//! chosen from.

use anaconda_loader::Executable;
use anaconda_measure::memory::{
    host_resident_split, host_rss, rust_heap, Holder, MemoryLine, VideoMemory, TITLE_HEAPS_OPENED,
    TITLE_PAGE_VIEWS,
};
use anaconda_measure::{Hatch, HatchTally};
use anaconda_memory::HostCounters;
use anaconda_native::{load, Outcome, Patching, Placement};
use anaconda_scan::isa::HostIsa;
use anaconda_scan::{plan, scan, Caps};
use anaconda_stub::{Policy, Sink, StubLog};
use std::path::Path;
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
    /// ([`memory_line`]) and the `[measure] sections` line after it
    /// ([`memory_text`]).
    pub memory: String,
}

/// The periodic `[measure] memory` lines of a run
/// (docs/shader-draw-form.md §12.4 step 66).
pub struct MemoryLines {
    /// Frames between two lines; 0 for none but the one at the end.
    pub every: u64,
    /// Where a line is written.
    pub write: Box<dyn Fn(&str) + Send + Sync>,
}

/// What the host GPU's replay has cost and holds so far, read when the
/// run is reported; `None` with no host GPU.
type HostCounts = Arc<dyn Fn() -> Option<HostCounters> + Send + Sync>;

/// The OS's budget for the host GPU's adapter and what the process uses
/// of it (design §2.5, step 67.0), read when a memory line is written;
/// `None` with no host GPU.
type VramCounts = Arc<dyn Fn() -> Option<VideoMemory> + Send + Sync>;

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
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let file = std::fs::read(path).map_err(|e| at(&e))?;
    let exe = Executable::parse(&file).map_err(|e| at(&e))?;
    let host = HostIsa::detect();
    let scanned = scan(&exe, &Caps::default()).map_err(|e| at(&e))?;
    let plan = plan::build(&exe, &scanned, &host).map_err(|e| at(&e))?;
    let table = anaconda_api::table(exe.imports.iter().chain(&exe.delay_imports));
    let stubs = Arc::new(StubLog::with_sink(policy, sink));
    let hatches = Arc::new(HatchTally::new());
    let patching = Patching {
        plan: &plan,
        host: &host,
    };
    let mut loaded = load(
        &exe,
        &table,
        placement,
        &patching,
        Arc::clone(&stubs),
        Arc::clone(&hatches),
    )
    .map_err(|e| at(&e))?;
    if let Some(dir) = game_dir {
        loaded.set_game_dir(dir);
    }
    #[cfg(not(windows))]
    let _ = gpu;
    #[cfg(not(windows))]
    let (host_counts, vram): (HostCounts, VramCounts) = (Arc::new(|| None), Arc::new(|| None));
    // The runtime the title's device runs on; a wanted SDK not used is
    // counted in the run's tally (step 67.0a).
    #[cfg(windows)]
    anaconda_d3d12::runtime::selected().count(&hatches);
    #[cfg(windows)]
    let (host_counts, vram): (HostCounts, VramCounts) = match title_gpu(gpu) {
        Ok((gpu, adapter)) => {
            loaded.set_gpu(Arc::clone(&gpu));
            (
                Arc::new(move || gpu.counters()),
                Arc::new(move || adapter.video_memory()),
            )
        }
        Err(e) => {
            eprintln!("no GPU for the title's memory, its GPU commits are counted: {e}");
            (Arc::new(|| None), Arc::new(|| None))
        }
    };
    let (lines_counts, lines_vram) = (Arc::clone(&host_counts), Arc::clone(&vram));
    let MemoryLines { every, write } = memory;
    anaconda_api::memory_line_every(
        every,
        Box::new(move |frame| write(&memory_text(Some(frame), lines_counts(), lines_vram()))),
    );
    if let Some((after, report)) = limit {
        let (stubs, hatches) = (Arc::clone(&stubs), Arc::clone(&hatches));
        let (host_counts, vram) = (Arc::clone(&host_counts), Arc::clone(&vram));
        std::thread::spawn(move || {
            std::thread::sleep(after);
            let host = host_counts();
            let counters = counters_text(&hatches, host);
            let memory = memory_text(None, host, vram());
            report(at_limit(after, &stubs, &hatches, counters, memory));
            // The title's threads cannot be stopped one by one: the process ends.
            std::process::exit(1);
        });
    }
    // SAFETY: the title is x86-64 Win64 code; this is what the host is for.
    let outcome = unsafe { loaded.run() }.map_err(|e| at(&e))?;
    // A stop ends the run while the title's other threads still run in its
    // image (run 41); freeing it would fault them before the report. The
    // process ends after the report, as at the time limit.
    std::mem::forget(loaded);
    let host = host_counts();
    Ok(Ended {
        outcome: outcome_text(&outcome),
        stubs: stubs.report_text(),
        hatches: hatch_text(&hatches),
        counters: counters_text(&hatches, host),
        memory: memory_text(None, host, vram()),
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
) -> Result<(Arc<dyn anaconda_memory::GpuMemory>, anaconda_d3d12::Adapter), String> {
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
    let heaps = match options.upload_homes.then(|| upload_homes(&gpu)).flatten() {
        Some(available) => heaps.with_upload_homes(available, Some(adapter.clone())),
        None => heaps,
    };
    let heaps = heaps
        .with_vram_twins(twins)
        .with_twin_cap(options.vram_cap_bytes)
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
    Ok((heaps, adapter))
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

/// Whether `gpu`'s upload homes are available (`ANACONDA_UPLOAD_HOMES`,
/// docs/shader-draw-form.md §12.4 step 67.6): the homes' probe, run once
/// before the title; `None` on an integrated adapter, where system memory
/// is the card's, so nothing is homed or counted. One `[graphics]` line
/// says which.
#[cfg(windows)]
fn upload_homes(gpu: &anaconda_d3d12::GpuContext) -> Option<bool> {
    use anaconda_d3d12::gpu::homes::{probe, probe_line};
    if gpu.integrated() == Some(true) {
        eprintln!("[graphics] upload homes: not used: the adapter shares system memory");
        return None;
    }
    let found = probe(gpu);
    eprintln!("[graphics] {}", probe_line(&found));
    Some(found.is_ok())
}

fn outcome_text(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Exited(code) => format!("the title exited with {code:#x}"),
        Outcome::Trapped(u) => format!("the run trapped: {u}"),
        Outcome::Stopped(reason) => format!("the run stopped: {reason}"),
    }
}

/// A run's report at its time limit, `after`, as it stands, with its
/// measure line `counters` and memory line `memory`.
fn at_limit(
    after: Duration,
    stubs: &StubLog,
    hatches: &HatchTally,
    counters: String,
    memory: String,
) -> Ended {
    Ended {
        outcome: format!(
            "the run stopped: still going after {} s (ANACONDA_RUN_SECONDS)",
            after.as_secs()
        ),
        stubs: stubs.report_text(),
        hatches: hatch_text(hatches),
        counters,
        memory,
    }
}

/// The `[measure] memory` line at `frame` (`None` at the end of a run),
/// then the `[measure] sections` line of what the run did with each 2 MiB
/// section of GPU-visible memory (step 67.1): both read running totals
/// only.
fn memory_text(
    frame: Option<u64>,
    host: Option<HostCounters>,
    vram: Option<VideoMemory>,
) -> String {
    let sections = anaconda_memory::sections::run_sections().line(frame);
    // The twins' copies end the sections line, only while they are on.
    let twins = host
        .and_then(|h| h.twins)
        .map_or(String::new(), |t| t.to_string());
    // The upload homes follow, only while they are on.
    let homes = host
        .and_then(|h| h.homes)
        .map_or(String::new(), |h| h.to_string());
    format!(
        "{}\n{sections}{twins}{homes}",
        memory_line(frame, host, vram)
    )
}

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
        ("title page views", TITLE_PAGE_VIEWS.holder()),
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
        let ended = at_limit(
            Duration::from_secs(300),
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
                && line.ends_with(", host text queued 0 KiB"),
            "{line}"
        );
    }

    #[test]
    fn the_sections_line_follows_the_memory_line() {
        let text = memory_text(Some(600), None, None);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "{text}");
        assert!(
            lines[0].starts_with("[measure] memory: frame 600, "),
            "{text}"
        );
        assert!(
            lines[1]
                .starts_with("[measure] sections (CPU access seen at Map/Unmap only): frame 600, "),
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
        assert!(lines[0].ends_with(", VRAM twins 3.0 MiB"), "{text}");
        assert!(lines[1].ends_with(&twins.to_string()), "{text}");
        assert!(lines[1].contains(", twins 2 of 0x300000 bytes"), "{text}");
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
        assert!(lines[0].ends_with(", VRAM homes 2.0 MiB"), "{text}");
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
            },
            None,
        )
        .err()
        .unwrap();
        assert!(e.starts_with("/no/such/title.exe: "), "{e}");
    }
}
