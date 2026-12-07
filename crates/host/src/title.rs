//! Runs a title's executable (§5 step 1): loads it with the host functions
//! `anaconda-api` serves, every other import a loud stub, applies the patch
//! plan made for this machine, and runs its entry point on a title thread.
//! What the run ends with and the stub report are what step 2 onwards are
//! chosen from.

use anaconda_loader::Executable;
use anaconda_measure::{Hatch, HatchTally};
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
}

/// Loads and runs the executable at `path`, its stubs under `policy`
/// writing their first calls to `sink`, placed as `placement` says, its
/// package drive served from `game_dir` when given, its GPU memory opened
/// and its draw pipelines made as `gpu` says, and ended at `limit` if it is
/// still going.
pub fn run(
    path: &Path,
    policy: Policy,
    placement: Placement,
    sink: Sink,
    game_dir: Option<&Path>,
    gpu: anaconda_d3d12::Options,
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
    #[cfg(windows)]
    match title_gpu(gpu) {
        Ok(gpu) => loaded.set_gpu(gpu),
        Err(e) => eprintln!("no GPU for the title's memory, its GPU commits are counted: {e}"),
    }
    if let Some((after, report)) = limit {
        let (stubs, hatches) = (Arc::clone(&stubs), Arc::clone(&hatches));
        std::thread::spawn(move || {
            std::thread::sleep(after);
            report(at_limit(after, &stubs, &hatches));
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
    Ok(Ended {
        outcome: outcome_text(&outcome),
        stubs: stubs.report_text(),
        hatches: hatch_text(&hatches),
    })
}

/// Where the title's GPU-visible commits go: the fastest hardware adapter,
/// each region opened, draw pipelines made and lists recorded, as `options`
/// says. With lists recorded, the context (its queue, submit thread and
/// fence watch) lives for the run, owned by the heaps' replayer, which
/// resolves the descriptions `ANACONDA_DRAW_RESOLVE` lists and nothing
/// else (docs/shader-draw-form.md §9.9 step 11, first-draw PR K).
#[cfg(windows)]
fn title_gpu(
    options: anaconda_d3d12::Options,
) -> Result<Arc<dyn anaconda_memory::GpuMemory>, String> {
    use anaconda_d3d12::gpu::replay::Unproven;
    use anaconda_d3d12::gpu::title_memory::TitleHeaps;
    use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
    let gpu = Arc::new(GpuContext::new(&Adapter::enumerate(
        AdapterKind::Hardware,
        false,
    )?)?);
    let device = gpu.device().clone();
    let heaps = TitleHeaps::with_opening(device, options.title_memory);
    let heaps = if options.draw_pipelines {
        heaps.with_draw_pipelines()
    } else {
        heaps
    };
    Ok(Arc::new(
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
                if let Some(resolver) = heaps.resolver().filter(|_| options.draw_probe != 0) {
                    resolver.probe_draws(options.draw_probe);
                }
                heaps
            }
            (true, true) => heaps.with_draw_replay(gpu, Box::new(Unproven))?,
            (false, _) => heaps,
        },
    ))
}

fn outcome_text(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Exited(code) => format!("the title exited with {code:#x}"),
        Outcome::Trapped(u) => format!("the run trapped: {u}"),
        Outcome::Stopped(reason) => format!("the run stopped: {reason}"),
    }
}

/// A run's report at its time limit, `after`, as it stands.
fn at_limit(after: Duration, stubs: &StubLog, hatches: &HatchTally) -> Ended {
    Ended {
        outcome: format!(
            "the run stopped: still going after {} s (ANACONDA_RUN_SECONDS)",
            after.as_secs()
        ),
        stubs: stubs.report_text(),
        hatches: hatch_text(hatches),
    }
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
        let ended = at_limit(Duration::from_secs(300), &stubs, &hatches);
        assert!(
            ended.outcome.contains("still going after 300 s"),
            "{}",
            ended.outcome
        );
        assert_eq!(ended.hatches, "GraphicsNotServed 1\n");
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
            None,
        )
        .err()
        .unwrap();
        assert!(e.starts_with("/no/such/title.exe: "), "{e}");
    }
}
