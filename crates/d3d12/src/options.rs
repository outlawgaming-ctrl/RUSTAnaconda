//! What the run's switches ask of the GPU: which presenter, how presents
//! meet the vertical blank, whether the debug layer runs, and when the
//! title's memory is opened for the GPU. Parsed once, at start, and passed
//! to whoever builds the presenter or the title's GPU memory.

use anaconda_switch::Switches;
use std::collections::BTreeSet;

/// Switch choosing the presenter.
pub const PRESENTER_SWITCH: &str = "ANACONDA_PRESENTER";
/// Switch choosing vertical-blank waits or tearing.
pub const SYNC_SWITCH: &str = "ANACONDA_D3D12_SYNC";
/// Switch turning on the debug layer and DRED.
pub const DEBUG_SWITCH: &str = "ANACONDA_D3D12_DEBUG";
/// Switch turning on DRED alone, without the debug layer.
pub const DRED_SWITCH: &str = "ANACONDA_D3D12_DRED";
/// Switch choosing when the title's GPU-visible commits are opened.
pub const TITLE_MEMORY_SWITCH: &str = "ANACONDA_TITLE_MEMORY_OPEN";
/// Switch making host draw pipelines as the title makes graphics pipelines.
pub const DRAW_PIPELINES_SWITCH: &str = "ANACONDA_DRAW_PIPELINES";
/// Switch recording the title's command lists for replay.
pub const DRAW_REPLAY_SWITCH: &str = "ANACONDA_DRAW_REPLAY";
/// Switch naming the descriptions replay resolves.
pub const DRAW_RESOLVE_SWITCH: &str = "ANACONDA_DRAW_RESOLVE";
/// Switch filling placeholder targets with magenta before their first draw.
pub const PLACEHOLDER_FILL_SWITCH: &str = "ANACONDA_PLACEHOLDER_FILL";
/// Switch refusing a compute dispatch whose named slot holds a buffer in
/// no held commit, as before docs/shader-draw-form.md §12.4 step 48.
pub const UNHELD_SLOT_REFUSED_SWITCH: &str = "ANACONDA_UNHELD_SLOT_REFUSED";
/// Switch giving a compute dispatch no region for a view heap record's
/// buffer, as before docs/shader-draw-form.md §12.4 step 52.
pub const HEAP_RECORDS_NOT_GIVEN_SWITCH: &str = "ANACONDA_HEAP_RECORDS_NOT_GIVEN";
/// Switch naming how many made draws are probed.
pub const DRAW_PROBE_SWITCH: &str = "ANACONDA_DRAW_PROBE";
/// Switch selecting the old rule for indirect arguments past work whose
/// writes are not known.
pub const UNKNOWN_STALES_ARGUMENTS_SWITCH: &str = "ANACONDA_UNKNOWN_STALES_ARGUMENTS";
/// Switch making every free of title memory wait for the GPU, as before
/// docs/shader-draw-form.md §12.4 step 62.
pub const RELEASE_WAITS_FOR_GPU_SWITCH: &str = "ANACONDA_RELEASE_WAITS_FOR_GPU";
/// Switch turning on the compile queue's two mesh tiers of
/// docs/shader-draw-form.md §12.4 step 51; off (the default), they are
/// stored as urgent.
pub const MESH_TIERS_SWITCH: &str = "ANACONDA_MESH_TIERS";
/// Switch leaving a wide compute entry's job in its program's tier, as
/// before docs/shader-draw-form.md §12.4 step 56.
pub const WIDE_ENTRY_NOT_FIRST_SWITCH: &str = "ANACONDA_WIDE_ENTRY_NOT_FIRST";
/// Switch giving a compute dispatch or a draw no commit learned from an
/// earlier stop, as before docs/shader-draw-form.md §12.4 step 56.
pub const LEARNED_REGIONS_NOT_GIVEN_SWITCH: &str = "ANACONDA_LEARNED_REGIONS_NOT_GIVEN";
/// Switch refusing a mesh draw whose targets are the signature every
/// device loss followed (docs/shader-draw-form.md §12.4 step 64); on by
/// default.
pub const MESH_FAULT_GUARD_SWITCH: &str = "ANACONDA_MESH_FAULT_GUARD";
/// Switch asking for the queue's page mappings as tile mappings
/// (docs/shader-draw-form.md §12.4 step 67.3); here it runs the device's
/// tile probe once at start.
pub const QUEUE_TILE_MAPPINGS_SWITCH: &str = "ANACONDA_QUEUE_TILE_MAPPINGS";
/// Switch asking for card-memory twins of title memory that only draws and
/// dispatches' tables of learned commits read (docs/shader-draw-form.md §12.4
/// steps 67.5 and 123).
pub const VRAM_TWINS_SWITCH: &str = "ANACONDA_VRAM_TWINS";
/// Switch naming the most MiB of title memory the card-memory twins may
/// hold (docs/shader-draw-form.md §12.4 step 67.5).
pub const VRAM_MIB_SWITCH: &str = "ANACONDA_VRAM_MIB";
/// Switch homing title memory in GPU upload heaps
/// (docs/shader-draw-form.md §12.4 step 67.6).
pub const UPLOAD_HOMES_SWITCH: &str = "ANACONDA_UPLOAD_HOMES";
/// Switch keeping the title's physical pool in card memory by chunk
/// (docs/shader-draw-form.md §12.4 step 67.10).
pub const POOL_VRAM_SWITCH: &str = "ANACONDA_POOL_VRAM";
/// Switch letting the homes and the pool's twins use the vendor's
/// CPU-visible video memory where the device makes no GPU upload heaps
/// (docs/shader-draw-form.md §12.4 step 67.14).
pub const NVAPI_CPU_VIDMEM_SWITCH: &str = "ANACONDA_NVAPI_CPU_VIDMEM";
/// Switch filling the pool's twins in plain VRAM by GPU copies where the
/// device has no card memory the CPU writes (docs/shader-draw-form.md
/// §12.4 step 67.15).
pub const POOL_TWIN_COPY_SWITCH: &str = "ANACONDA_POOL_TWIN_COPY";
/// Switch trimming by age the pages of pool chunks with no twin
/// (docs/shader-draw-form.md §12.4 step 67.16).
pub const POOL_AGE_TRIM_SWITCH: &str = "ANACONDA_POOL_AGE_TRIM";
/// Bytes in one MiB, for [`VRAM_MIB_SWITCH`].
const BYTES_PER_MIB: u64 = 1 << 20;

/// How frames reach the window, from [`PRESENTER_SWITCH`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresenterChoice {
    /// The D3D12 presenter; the CPU one only when it cannot be made.
    D3d12,
    /// The CPU presenter, on purpose: counted as a fallback all the same.
    Cpu,
}

impl PresenterChoice {
    /// The choice a switch word names.
    pub fn from_word(word: &str) -> Option<PresenterChoice> {
        match word {
            "d3d12" => Some(PresenterChoice::D3d12),
            "cpu" => Some(PresenterChoice::Cpu),
            _ => None,
        }
    }
}

/// How a D3D12 present meets the display, from [`SYNC_SWITCH`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncMode {
    /// Each present waits for a vertical blank: no tearing.
    Vsync,
    /// Presents are shown at once, tearing, where the display allows it
    /// (flip model, `DXGI_FEATURE_PRESENT_ALLOW_TEARING`); otherwise they
    /// wait as [`SyncMode::Vsync`] does, counted as a hatch.
    Tearing,
}

impl SyncMode {
    /// The mode a switch word names.
    pub fn from_word(word: &str) -> Option<SyncMode> {
        match word {
            "vsync" => Some(SyncMode::Vsync),
            "tearing" => Some(SyncMode::Tearing),
            _ => None,
        }
    }
}

/// When a title commit is opened for the GPU (§2.1, §2.5), from
/// [`TITLE_MEMORY_SWITCH`]. Opening one makes all of it resident.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Opening {
    /// On the GPU's first use of it, so pools the GPU never touches stay
    /// out of the working set.
    #[default]
    FirstUse,
    /// As the title commits it: the old path, kept to compare against
    /// until step 3 deletes it.
    AtCommit,
}

impl Opening {
    /// The opening a switch word names.
    pub fn from_word(word: &str) -> Option<Opening> {
        match word {
            "first-use" => Some(Opening::FirstUse),
            "commit" => Some(Opening::AtCommit),
            _ => None,
        }
    }
}

/// Everything the switches say about the GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub presenter: PresenterChoice,
    pub sync: SyncMode,
    /// The D3D12 debug layer and DRED, from [`DEBUG_SWITCH`].
    pub debug: bool,
    /// DRED without the debug layer, from [`DRED_SWITCH`]
    /// (docs/shader-draw-form.md §12.4 step 63).
    pub dred: bool,
    /// When the title's GPU-visible commits are opened.
    pub title_memory: Opening,
    /// Whether host draw pipelines are made, from [`DRAW_PIPELINES_SWITCH`].
    pub draw_pipelines: bool,
    /// Whether the title's command lists are recorded for replay, from
    /// [`DRAW_REPLAY_SWITCH`].
    pub draw_replay: bool,
    /// The description numbers replay resolves, from
    /// [`DRAW_RESOLVE_SWITCH`]; empty, replay resolves nothing.
    pub draw_resolve: BTreeSet<usize>,
    /// Whether placeholder targets are filled before their first draw,
    /// from [`PLACEHOLDER_FILL_SWITCH`].
    pub placeholder_fill: bool,
    /// Whether a compute dispatch whose named slot holds a buffer in no
    /// held commit is refused, not passed over, from
    /// [`UNHELD_SLOT_REFUSED_SWITCH`].
    pub unheld_slot_refused: bool,
    /// Whether a compute dispatch is given no region for the buffer a view
    /// heap record at a root constant's index names, from
    /// [`HEAP_RECORDS_NOT_GIVEN_SWITCH`].
    pub heap_records_not_given: bool,
    /// How many made draws are probed, from [`DRAW_PROBE_SWITCH`]; 0, none.
    pub draw_probe: u64,
    /// Whether replay refuses an indirect argument a writable view reaches
    /// once work whose writes are not known ran over its buffer, from
    /// [`UNKNOWN_STALES_ARGUMENTS_SWITCH`] (docs/shader-draw-form.md §12.4
    /// step 47).
    pub unknown_stales_arguments: bool,
    /// Whether every free of title memory that touches a held region waits
    /// for the GPU and every held write, from
    /// [`RELEASE_WAITS_FOR_GPU_SWITCH`] (docs/shader-draw-form.md §12.4
    /// step 62).
    pub release_waits_for_gpu: bool,
    /// Whether the compile queue keeps its two mesh tiers of
    /// docs/shader-draw-form.md §12.4 step 51 above urgent, from
    /// [`MESH_TIERS_SWITCH`]; off, they are stored as urgent, the old order
    /// as the compare switch it replaced gave it.
    pub mesh_tiers: bool,
    /// Whether a wide compute entry's job stays in its program's tier, not
    /// first in the compile queue, from [`WIDE_ENTRY_NOT_FIRST_SWITCH`]
    /// (docs/shader-draw-form.md §12.4 step 56).
    pub wide_entry_not_first: bool,
    /// Whether a compute dispatch or a draw is given no commit learned from
    /// an earlier stop, from [`LEARNED_REGIONS_NOT_GIVEN_SWITCH`]
    /// (docs/shader-draw-form.md §12.4 steps 56 and 134).
    pub learned_regions_not_given: bool,
    /// Whether a mesh draw whose targets are the signature every device
    /// loss followed is refused, from [`MESH_FAULT_GUARD_SWITCH`]
    /// (docs/shader-draw-form.md §12.4 step 64).
    pub mesh_fault_guard: bool,
    /// Whether the queue's page mappings are asked for as tile mappings,
    /// from [`QUEUE_TILE_MAPPINGS_SWITCH`] (docs/shader-draw-form.md §12.4
    /// step 67.3): the tile probe runs at start, on devices of its own made
    /// before the title's. A removal there is still a driver reset on
    /// hardware, so it stays off unless a run is agreed to.
    pub queue_tile_mappings: bool,
    /// Whether title memory that only draws and dispatches' tables of
    /// learned commits read gets a card-memory twin, from
    /// [`VRAM_TWINS_SWITCH`] (docs/shader-draw-form.md §12.4 step
    /// 67.5): the title's device runs the twin probe at start.
    pub vram_twins: bool,
    /// The most bytes of title memory the twins may hold on the card, from
    /// [`VRAM_MIB_SWITCH`] (docs/shader-draw-form.md §12.4 step 67.5); 0
    /// for no cap but the card's budget. The upload homes share it.
    pub vram_cap_bytes: u64,
    /// Whether write-combined title memory the host places is homed in GPU
    /// upload heaps, from [`UPLOAD_HOMES_SWITCH`] (docs/shader-draw-form.md
    /// §12.4 step 67.6): the title's device runs the homes' probe at start.
    pub upload_homes: bool,
    /// Whether the title's physical pool is kept in card memory by chunk,
    /// from [`POOL_VRAM_SWITCH`] (docs/shader-draw-form.md §12.4 step
    /// 67.10): in that step its views are only keyed and counted.
    pub pool_vram: bool,
    /// Whether the vendor's CPU-visible video memory may stand in for GPU
    /// upload heaps, from [`NVAPI_CPU_VIDMEM_SWITCH`]
    /// (docs/shader-draw-form.md §12.4 step 67.14).
    pub nvapi_cpu_vidmem: bool,
    /// Whether the pool's twins may be plain VRAM filled by GPU copies
    /// where no card memory the CPU writes exists, from
    /// [`POOL_TWIN_COPY_SWITCH`] (docs/shader-draw-form.md §12.4 step
    /// 67.15).
    pub pool_twin_copy: bool,
    /// Whether the pool's trim also trims by age the pages of chunks with
    /// no twin, from [`POOL_AGE_TRIM_SWITCH`] (docs/shader-draw-form.md
    /// §12.4 step 67.16).
    pub pool_age_trim: bool,
}

impl Options {
    /// The options the run's switches ask for.
    pub fn from_switches(switches: &Switches) -> Result<Options, String> {
        let word = switches.choice(PRESENTER_SWITCH);
        let presenter = PresenterChoice::from_word(word)
            .ok_or_else(|| format!("{PRESENTER_SWITCH}={word} names no presenter"))?;
        let word = switches.choice(SYNC_SWITCH);
        let sync = SyncMode::from_word(word)
            .ok_or_else(|| format!("{SYNC_SWITCH}={word} names no sync mode"))?;
        let word = switches.choice(TITLE_MEMORY_SWITCH);
        let title_memory = Opening::from_word(word)
            .ok_or_else(|| format!("{TITLE_MEMORY_SWITCH}={word} names no opening"))?;
        Ok(Options {
            presenter,
            sync,
            debug: switches.flag(DEBUG_SWITCH),
            dred: switches.flag(DRED_SWITCH),
            title_memory,
            draw_pipelines: switches.flag(DRAW_PIPELINES_SWITCH),
            draw_replay: switches.flag(DRAW_REPLAY_SWITCH),
            draw_resolve: resolved(switches)?,
            placeholder_fill: switches.flag(PLACEHOLDER_FILL_SWITCH),
            unheld_slot_refused: switches.flag(UNHELD_SLOT_REFUSED_SWITCH),
            heap_records_not_given: switches.flag(HEAP_RECORDS_NOT_GIVEN_SWITCH),
            draw_probe: switches.count(DRAW_PROBE_SWITCH),
            unknown_stales_arguments: switches.flag(UNKNOWN_STALES_ARGUMENTS_SWITCH),
            release_waits_for_gpu: switches.flag(RELEASE_WAITS_FOR_GPU_SWITCH),
            mesh_tiers: switches.flag(MESH_TIERS_SWITCH),
            wide_entry_not_first: switches.flag(WIDE_ENTRY_NOT_FIRST_SWITCH),
            learned_regions_not_given: switches.flag(LEARNED_REGIONS_NOT_GIVEN_SWITCH),
            mesh_fault_guard: switches.flag(MESH_FAULT_GUARD_SWITCH),
            queue_tile_mappings: switches.flag(QUEUE_TILE_MAPPINGS_SWITCH),
            vram_twins: switches.flag(VRAM_TWINS_SWITCH),
            vram_cap_bytes: switches
                .count(VRAM_MIB_SWITCH)
                .saturating_mul(BYTES_PER_MIB),
            upload_homes: switches.flag(UPLOAD_HOMES_SWITCH),
            pool_vram: switches.flag(POOL_VRAM_SWITCH),
            nvapi_cpu_vidmem: switches.flag(NVAPI_CPU_VIDMEM_SWITCH),
            pool_twin_copy: switches.flag(POOL_TWIN_COPY_SWITCH),
            pool_age_trim: switches.flag(POOL_AGE_TRIM_SWITCH),
        })
    }
}

/// The description numbers [`DRAW_RESOLVE_SWITCH`] lists, which only a run
/// that records its lists can resolve.
fn resolved(switches: &Switches) -> Result<BTreeSet<usize>, String> {
    let Some(text) = switches.text(DRAW_RESOLVE_SWITCH) else {
        return Ok(BTreeSet::new());
    };
    if !switches.flag(DRAW_REPLAY_SWITCH) {
        return Err(format!(
            "{DRAW_RESOLVE_SWITCH} needs {DRAW_REPLAY_SWITCH}=1: only recorded lists are resolved"
        ));
    }
    let mut listed = BTreeSet::new();
    for item in text.split(',') {
        let number = |n: &str| {
            n.trim().parse::<usize>().map_err(|_| {
                format!("{DRAW_RESOLVE_SWITCH}={text}: {item:?} is no description number or range")
            })
        };
        match item.split_once('-') {
            Some((first, last)) => listed.extend(number(first)?..=number(last)?),
            None => {
                listed.insert(number(item)?);
            }
        }
    }
    Ok(listed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_switch::{Default as SwitchDefault, Kind, REGISTRY};

    fn words(name: &str) -> &'static [&'static str] {
        let switch = REGISTRY
            .iter()
            .find(|s| s.name == name)
            .expect("registered");
        let SwitchDefault::Choice(words) = switch.default else {
            panic!("{name} is a choice");
        };
        words
    }

    fn switches(pairs: &[(&str, &str)]) -> Switches {
        Switches::from_vars(
            REGISTRY,
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())),
        )
        .unwrap()
    }

    #[test]
    fn every_registered_word_has_a_meaning() {
        for word in words(PRESENTER_SWITCH) {
            assert!(PresenterChoice::from_word(word).is_some(), "{word}");
        }
        for word in words(SYNC_SWITCH) {
            assert!(SyncMode::from_word(word).is_some(), "{word}");
        }
        for word in words(TITLE_MEMORY_SWITCH) {
            assert!(Opening::from_word(word).is_some(), "{word}");
        }
        assert_eq!(Opening::from_word("First-use"), None);
        assert_eq!(SyncMode::from_word("Tearing"), None);
        assert_eq!(PresenterChoice::from_word(""), None);
    }

    #[test]
    fn defaults_are_d3d12_with_vsync_no_debug_layer_first_use_opening_and_no_draws() {
        assert_eq!(
            Options::from_switches(&Switches::defaults()),
            Ok(Options {
                presenter: PresenterChoice::D3d12,
                sync: SyncMode::Vsync,
                debug: false,
                dred: false,
                title_memory: Opening::FirstUse,
                draw_pipelines: false,
                draw_replay: false,
                draw_resolve: BTreeSet::new(),
                placeholder_fill: false,
                unheld_slot_refused: false,
                heap_records_not_given: false,
                draw_probe: 0,
                unknown_stales_arguments: false,
                release_waits_for_gpu: false,
                mesh_tiers: false,
                wide_entry_not_first: false,
                learned_regions_not_given: false,
                mesh_fault_guard: true,
                queue_tile_mappings: false,
                vram_twins: false,
                vram_cap_bytes: 10240 * BYTES_PER_MIB,
                upload_homes: false,
                pool_vram: false,
                nvapi_cpu_vidmem: true,
                pool_twin_copy: true,
                pool_age_trim: true,
            })
        );
    }

    #[test]
    fn each_switch_reaches_its_option() {
        let s = switches(&[
            (PRESENTER_SWITCH, "cpu"),
            (SYNC_SWITCH, "tearing"),
            (DEBUG_SWITCH, "1"),
            (DRED_SWITCH, "1"),
            (TITLE_MEMORY_SWITCH, "commit"),
            (DRAW_PIPELINES_SWITCH, "1"),
            (DRAW_REPLAY_SWITCH, "1"),
            (DRAW_RESOLVE_SWITCH, "3, 50450"),
            (PLACEHOLDER_FILL_SWITCH, "1"),
            (UNHELD_SLOT_REFUSED_SWITCH, "1"),
            (HEAP_RECORDS_NOT_GIVEN_SWITCH, "1"),
            (DRAW_PROBE_SWITCH, "8"),
            (UNKNOWN_STALES_ARGUMENTS_SWITCH, "1"),
            (RELEASE_WAITS_FOR_GPU_SWITCH, "1"),
            (MESH_TIERS_SWITCH, "1"),
            (WIDE_ENTRY_NOT_FIRST_SWITCH, "1"),
            (LEARNED_REGIONS_NOT_GIVEN_SWITCH, "1"),
            (MESH_FAULT_GUARD_SWITCH, "0"),
            (QUEUE_TILE_MAPPINGS_SWITCH, "1"),
            (VRAM_TWINS_SWITCH, "1"),
            (VRAM_MIB_SWITCH, "6144"),
            (UPLOAD_HOMES_SWITCH, "1"),
            (POOL_VRAM_SWITCH, "1"),
            (NVAPI_CPU_VIDMEM_SWITCH, "0"),
            (POOL_TWIN_COPY_SWITCH, "0"),
            (POOL_AGE_TRIM_SWITCH, "0"),
        ]);
        assert_eq!(
            Options::from_switches(&s),
            Ok(Options {
                presenter: PresenterChoice::Cpu,
                sync: SyncMode::Tearing,
                debug: true,
                dred: true,
                title_memory: Opening::AtCommit,
                draw_pipelines: true,
                draw_replay: true,
                draw_resolve: BTreeSet::from([3, 50450]),
                placeholder_fill: true,
                unheld_slot_refused: true,
                heap_records_not_given: true,
                draw_probe: 8,
                unknown_stales_arguments: true,
                release_waits_for_gpu: true,
                mesh_tiers: true,
                wide_entry_not_first: true,
                learned_regions_not_given: true,
                mesh_fault_guard: false,
                queue_tile_mappings: true,
                vram_twins: true,
                vram_cap_bytes: 6144 * BYTES_PER_MIB,
                upload_homes: true,
                pool_vram: true,
                nvapi_cpu_vidmem: false,
                pool_twin_copy: false,
                pool_age_trim: false,
            })
        );
    }

    #[test]
    fn resolved_descriptions_need_recorded_lists_and_whole_numbers() {
        let resolve = |pairs: &[(&str, &str)]| Options::from_switches(&switches(pairs));
        let recorded = (DRAW_REPLAY_SWITCH, "1");
        assert_eq!(
            resolve(&[recorded, (DRAW_RESOLVE_SWITCH, "3")]).map(|o| o.draw_resolve),
            Ok(BTreeSet::from([3]))
        );
        assert_eq!(
            resolve(&[recorded, (DRAW_RESOLVE_SWITCH, "3, 10-12")]).map(|o| o.draw_resolve),
            Ok(BTreeSet::from([3, 10, 11, 12]))
        );
        assert!(resolve(&[recorded, (DRAW_RESOLVE_SWITCH, "5-x")]).is_err());
        let unrecorded = resolve(&[(DRAW_RESOLVE_SWITCH, "3")]).unwrap_err();
        assert!(
            unrecorded.contains("needs ANACONDA_DRAW_REPLAY=1"),
            "{unrecorded}"
        );
        for bad in ["three", "3,", "-3", "3;4"] {
            let refused = resolve(&[recorded, (DRAW_RESOLVE_SWITCH, bad)]).unwrap_err();
            assert!(
                refused.contains("is no description number"),
                "{bad}: {refused}"
            );
        }
        assert_eq!(
            resolve(&[recorded]).map(|o| o.draw_resolve),
            Ok(BTreeSet::new())
        );
    }

    #[test]
    fn the_cpu_presenter_is_an_old_path_with_a_deletion_step() {
        // It changes what is drawn (another blit) and turns on a counted
        // hatch, so the start banner must flag it and name its step.
        let s = switches(&[(PRESENTER_SWITCH, "cpu")]);
        let banner = s.banner();
        assert!(
            banner.contains("ANACONDA_PRESENTER=cpu  old path for comparing, deleted in step 3"),
            "{banner}"
        );
        let switch = REGISTRY.iter().find(|s| s.name == PRESENTER_SWITCH);
        assert!(matches!(
            switch.map(|s| s.kind),
            Some(Kind::Compare { delete_in_step: 3 })
        ));
    }

    #[test]
    fn draw_probe_is_a_debug_count_off_when_empty_or_zero() {
        let probe = |value: &str| {
            Switches::from_vars(
                REGISTRY,
                [(DRAW_PROBE_SWITCH.to_string(), value.to_string())],
            )
            .map(|s| s.count(DRAW_PROBE_SWITCH))
        };
        assert_eq!(probe(""), Ok(0));
        assert_eq!(probe("0"), Ok(0));
        assert_eq!(probe("8"), Ok(8));
        assert!(probe("eight").is_err());
        assert!(probe("-1").is_err());
        let switch = REGISTRY.iter().find(|s| s.name == DRAW_PROBE_SWITCH);
        assert!(matches!(
            switch.map(|s| (s.kind, s.default)),
            Some((Kind::Debug, SwitchDefault::Count(0)))
        ));
    }

    #[test]
    fn draw_replay_is_a_hatch_with_a_deletion_step() {
        let s = switches(&[(DRAW_REPLAY_SWITCH, "1")]);
        let banner = s.banner();
        assert!(
            banner.contains("ANACONDA_DRAW_REPLAY=1  ESCAPE HATCH, deleted in step 3"),
            "{banner}"
        );
    }

    #[test]
    fn draw_resolve_is_a_hatch_with_a_deletion_step_and_needs_replay() {
        let s = switches(&[(DRAW_REPLAY_SWITCH, "1"), (DRAW_RESOLVE_SWITCH, "3")]);
        let banner = s.banner();
        assert!(
            banner.contains("ANACONDA_DRAW_RESOLVE=\"3\"  ESCAPE HATCH, deleted in step 4"),
            "{banner}"
        );
        let switch = REGISTRY.iter().find(|s| s.name == DRAW_RESOLVE_SWITCH);
        assert!(matches!(
            switch.map(|s| (s.kind, s.default)),
            Some((Kind::Hatch { delete_in_step: 4 }, SwitchDefault::Text("")))
        ));
        let alone = switches(&[(DRAW_RESOLVE_SWITCH, "3")]);
        let refused = Options::from_switches(&alone).unwrap_err();
        assert!(
            refused.contains("needs ANACONDA_DRAW_REPLAY=1"),
            "{refused}"
        );
    }

    #[test]
    fn opening_title_memory_at_commit_is_an_old_path_with_a_deletion_step() {
        assert_eq!(Opening::default(), Opening::FirstUse);
        let s = switches(&[(TITLE_MEMORY_SWITCH, "commit")]);
        let banner = s.banner();
        assert!(
            banner.contains(
                "ANACONDA_TITLE_MEMORY_OPEN=commit  old path for comparing, deleted in step 3"
            ),
            "{banner}"
        );
        let switch = REGISTRY.iter().find(|s| s.name == TITLE_MEMORY_SWITCH);
        assert!(matches!(
            switch.map(|s| s.kind),
            Some(Kind::Compare { delete_in_step: 3 })
        ));
    }

    #[test]
    fn mesh_tiers_are_a_performance_choice_off_by_default() {
        let default = Options::from_switches(&Switches::defaults());
        assert_eq!(default.map(|o| o.mesh_tiers), Ok(false));
        let s = switches(&[(MESH_TIERS_SWITCH, "1")]);
        assert_eq!(Options::from_switches(&s).map(|o| o.mesh_tiers), Ok(true));
        let banner = s.banner();
        assert!(
            banner.contains("[switch]   ANACONDA_MESH_TIERS=1\n"),
            "{banner}"
        );
        let switch = REGISTRY.iter().find(|s| s.name == MESH_TIERS_SWITCH);
        assert_eq!(switch.map(|s| s.kind), Some(Kind::Performance));
    }

    #[test]
    fn refusing_unheld_slots_is_an_old_path_off_by_default_with_a_deletion_step() {
        let default = Options::from_switches(&Switches::defaults());
        assert_eq!(default.map(|o| o.unheld_slot_refused), Ok(false));
        let s = switches(&[(UNHELD_SLOT_REFUSED_SWITCH, "1")]);
        let banner = s.banner();
        assert!(
            banner.contains(
                "ANACONDA_UNHELD_SLOT_REFUSED=1  old path for comparing, deleted in step 5"
            ),
            "{banner}"
        );
        let switch = REGISTRY
            .iter()
            .find(|s| s.name == UNHELD_SLOT_REFUSED_SWITCH);
        assert!(matches!(
            switch.map(|s| s.kind),
            Some(Kind::Compare { delete_in_step: 5 })
        ));
    }

    #[test]
    fn the_mesh_fault_guard_is_on_by_default_and_its_off_value_has_a_deletion_step() {
        let default = Options::from_switches(&Switches::defaults());
        assert_eq!(default.map(|o| o.mesh_fault_guard), Ok(true));
        let s = switches(&[(MESH_FAULT_GUARD_SWITCH, "0")]);
        assert_eq!(
            Options::from_switches(&s).map(|o| o.mesh_fault_guard),
            Ok(false)
        );
        let banner = s.banner();
        assert!(
            banner
                .contains("ANACONDA_MESH_FAULT_GUARD=0  old path for comparing, deleted in step 5"),
            "{banner}"
        );
        let switch = REGISTRY.iter().find(|s| s.name == MESH_FAULT_GUARD_SWITCH);
        assert!(matches!(
            switch.map(|s| s.kind),
            Some(Kind::Compare { delete_in_step: 5 })
        ));
    }

    #[test]
    fn a_wide_entry_not_first_is_an_old_path_off_by_default_with_a_deletion_step() {
        let default = Options::from_switches(&Switches::defaults());
        assert_eq!(default.map(|o| o.wide_entry_not_first), Ok(false));
        let banner = switches(&[(WIDE_ENTRY_NOT_FIRST_SWITCH, "1")]).banner();
        assert!(
            banner.contains(
                "ANACONDA_WIDE_ENTRY_NOT_FIRST=1  old path for comparing, deleted in step 5"
            ),
            "{banner}"
        );
        let switch = REGISTRY
            .iter()
            .find(|s| s.name == WIDE_ENTRY_NOT_FIRST_SWITCH);
        assert!(matches!(
            switch.map(|s| s.kind),
            Some(Kind::Compare { delete_in_step: 5 })
        ));
    }

    #[test]
    fn giving_no_learned_regions_is_an_old_path_off_by_default_with_a_deletion_step() {
        let default = Options::from_switches(&Switches::defaults());
        assert_eq!(default.map(|o| o.learned_regions_not_given), Ok(false));
        let banner = switches(&[(LEARNED_REGIONS_NOT_GIVEN_SWITCH, "1")]).banner();
        assert!(
            banner.contains(
                "ANACONDA_LEARNED_REGIONS_NOT_GIVEN=1  old path for comparing, deleted in step 5"
            ),
            "{banner}"
        );
        let switch = REGISTRY
            .iter()
            .find(|s| s.name == LEARNED_REGIONS_NOT_GIVEN_SWITCH);
        assert!(matches!(
            switch.map(|s| s.kind),
            Some(Kind::Compare { delete_in_step: 5 })
        ));
    }

    #[test]
    fn giving_no_heap_record_regions_is_an_old_path_off_by_default_with_a_deletion_step() {
        let default = Options::from_switches(&Switches::defaults());
        assert_eq!(default.map(|o| o.heap_records_not_given), Ok(false));
        let banner = switches(&[(HEAP_RECORDS_NOT_GIVEN_SWITCH, "1")]).banner();
        assert!(
            banner.contains(
                "ANACONDA_HEAP_RECORDS_NOT_GIVEN=1  old path for comparing, deleted in step 5"
            ),
            "{banner}"
        );
        let switch = REGISTRY
            .iter()
            .find(|s| s.name == HEAP_RECORDS_NOT_GIVEN_SWITCH);
        assert!(matches!(
            switch.map(|s| s.kind),
            Some(Kind::Compare { delete_in_step: 5 })
        ));
    }
}
