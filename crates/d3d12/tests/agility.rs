//! The Agility SDK runtime on WARP (docs/design.md §2.1, step 67.0a): with
//! the SDK chosen, a device runs on its version or a newer one, and the
//! GPU upload heap query gets an answer. Skips when the SDK was not used
//! (fetch it with `tools/agility-sdk/fetch.py`), or fails with
//! `ANACONDA_REQUIRE_AGILITY_SDK=1`. One test: its process makes one
//! device, so it needs no turn at WARP.

#![cfg(windows)]

use anaconda_d3d12::device_memory::UploadHeaps;
use anaconda_d3d12::runtime::{selected, Selection, SDK_VERSION};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::{need_check, require, require_gpu, switches_for_tests};

#[test]
fn a_warp_device_runs_on_the_agility_sdk_when_it_is_chosen() {
    let used = match selected() {
        Selection::Agility { .. } => Ok(()),
        other => Err(other.to_string()),
    };
    require!(need_check(
        &switches_for_tests(),
        "ANACONDA_REQUIRE_AGILITY_SDK",
        "the Agility SDK not used",
        used,
    ));
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let memory = gpu.memory();
    assert!(
        memory.runtime.is_some_and(|version| version >= SDK_VERSION),
        "{memory}"
    );
    assert_ne!(memory.upload_heaps, UploadHeaps::NotReported, "{memory}");
}
