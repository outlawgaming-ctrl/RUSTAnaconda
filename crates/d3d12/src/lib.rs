//! `anaconda-d3d12`: the host's GPU, D3D12 (port plan C8, `docs/design.md`
//! §5 step 3).
//!
//! - A `GpuContext` holds one device on an adapter enumerated once and
//!   passed around (no statics), at the lowest feature level the work
//!   needs. `ANACONDA_D3D12_DEBUG=1` turns on the debug layer and DRED;
//!   `ANACONDA_D3D12_DRED=1` turns on DRED alone, without Graphics Tools.
//! - Each queue has one submitter thread; its timeline fence is waited on
//!   with `SetEventOnCompletion` and a blocking wait, never a spin, and a
//!   watch thread per fence logs a submission the GPU has not finished
//!   after a second ([`watch`]).
//! - The `D3D12Presenter` implements [`anaconda_window::Presenter`]: a
//!   flip-model swapchain (`FLIP_DISCARD`), non-sRGB, frame latency 2
//!   through its waitable object, tearing as a mode of its own
//!   (`ANACONDA_D3D12_SYNC`), resize and device removal handled by making
//!   things again (the removal recorded with its reason). CPU frames go
//!   through a persistent upload ring ([`upload_ring`]) and a letterboxed
//!   GPU blit ([`placement`]); nothing is read back.
//! - [`attach`] hands the presenter to the window, or leaves frames on the
//!   CPU presenter, counted as `PresentFallback`.
//!
//! Everything that can be decided without a GPU (switch parsing, the line
//! a device says about its memory, the compile workers' queue order and which entries are urgent, the order
//! work held for the GPU is let go, a slow open made with its lock let go,
//! the commits a heap record's walk skips after a failed open,
//! the resolve lines said once, which compiler an entry goes to and where
//! DXC is found, where the Agility SDK is found and the line naming the
//! D3D12 runtime, ring sub-allocation, frame slots, fence event bookkeeping,
//! letterbox placement, the hang watch, present results) is in modules
//! built and unit tested on every platform. The D3D12 code builds on
//! Windows only; its tests run on WARP, headless.

pub mod card_memory;
pub mod compile_queue;
pub mod completions;
pub mod device_memory;
pub mod fence_event;
pub mod fence_ring;
pub mod host_heap;
pub mod nvapi;
pub mod open_slot;
pub mod options;
pub mod placement;
pub mod refused_opens;
pub mod removal;
pub mod runtime;
pub mod said;
pub mod shader_cache;
pub mod shader_compiler;
pub mod upload_ring;
pub mod urgent;
pub mod watch;

#[cfg(windows)]
pub mod gpu;

#[cfg(windows)]
pub use gpu::context::{enable_dred, enable_dred_if_asked, Adapter, AdapterKind, GpuContext};
#[cfg(windows)]
pub use gpu::offscreen::Offscreen;
#[cfg(windows)]
pub use gpu::presenter::{make_presenter, D3D12Presenter};
pub use options::{Opening, Options, PresenterChoice, SyncMode};

use anaconda_measure::{Hatch, HatchTally};
use anaconda_window::Link;
use std::sync::Arc;

/// Has the window present through the presenter `options` choose, and
/// blocks until it answers. The D3D12 presenter is made on the window's
/// thread on the fastest hardware adapter; when that fails (no adapter, no
/// device, not Windows) frames stay on the CPU presenter, counted as
/// [`Hatch::PresentFallback`] in `hatches` (the window's tally) and
/// returned as the error. [`PresenterChoice::Cpu`] leaves them there on
/// purpose, counted all the same: the CPU copies every frame either way.
/// The D3D12 runtime not being the Agility SDK that was wanted is counted
/// there too, as [`Hatch::InboxRuntime`].
pub fn attach(link: &Link, options: Options, hatches: Arc<HatchTally>) -> Result<(), String> {
    match options.presenter {
        PresenterChoice::Cpu => {
            hatches.add(Hatch::PresentFallback);
            Ok(())
        }
        PresenterChoice::D3d12 => attach_d3d12(link, options, hatches),
    }
}

#[cfg(windows)]
fn attach_d3d12(link: &Link, options: Options, hatches: Arc<HatchTally>) -> Result<(), String> {
    runtime::selected().count(&hatches);
    enable_dred_if_asked(&options);
    match Adapter::enumerate(AdapterKind::Hardware, options.debug) {
        // A failed hand-over is counted by the link.
        Ok(adapter) => link.attach(make_presenter(adapter, options, hatches)),
        Err(e) => {
            hatches.add(Hatch::PresentFallback);
            Err(e)
        }
    }
}

#[cfg(not(windows))]
fn attach_d3d12(_link: &Link, _options: Options, hatches: Arc<HatchTally>) -> Result<(), String> {
    hatches.add(Hatch::PresentFallback);
    Err("the D3D12 presenter needs Windows".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(presenter: PresenterChoice) -> Options {
        Options {
            presenter,
            sync: SyncMode::Vsync,
            debug: false,
            dred: false,
            title_memory: Opening::FirstUse,
            draw_pipelines: false,
            draw_replay: false,
            draw_resolve: Default::default(),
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
            vram_cap_bytes: 0,
            upload_homes: false,
            pool_vram: false,
            nvapi_cpu_vidmem: true,
            pool_twin_copy: true,
            pool_age_trim: true,
        }
    }

    #[test]
    fn the_cpu_presenter_chosen_is_counted_as_a_fallback() {
        let hatches = Arc::new(HatchTally::new());
        let link = Link::new(hatches.clone());
        assert_eq!(
            attach(&link, options(PresenterChoice::Cpu), hatches.clone()),
            Ok(())
        );
        assert_eq!(hatches.get(Hatch::PresentFallback), 1);
    }

    #[cfg(not(windows))]
    #[test]
    fn without_windows_d3d12_falls_back_counted() {
        let hatches = Arc::new(HatchTally::new());
        let link = Link::new(hatches.clone());
        let e = attach(&link, options(PresenterChoice::D3d12), hatches.clone()).unwrap_err();
        assert!(e.contains("Windows"), "{e}");
        assert_eq!(hatches.get(Hatch::PresentFallback), 1);
    }
}
