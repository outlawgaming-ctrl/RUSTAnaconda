//! The choice of card memory the CPU writes on a real device
//! (docs/shader-draw-form.md §12.4 step 67.14), on WARP: with the vendor's
//! library not allowed it is GPU upload heaps or none, naming the switch;
//! allowed, the choice never panics, whatever library the machine has
//! (WARP is never the vendor's adapter, so the library is never asked),
//! and says its line.

#![cfg(windows)]

use anaconda_d3d12::card_memory::CardMemory;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;

fn warp() -> Result<GpuContext, String> {
    GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)
}

#[test]
fn the_choice_is_upload_heaps_or_says_why_none_and_never_panics() {
    let gpu = require_gpu!(warp());
    match gpu.card_memory(false) {
        CardMemory::GpuUpload => assert!(gpu.gpu_upload_heaps()),
        CardMemory::None(why) => assert!(why.ends_with("ANACONDA_NVAPI_CPU_VIDMEM=0"), "{why}"),
        other => panic!("the vendor's memory with its switch off: {other:?}"),
    }
    let allowed = gpu.card_memory(true);
    eprintln!("[graphics] {allowed}");
    assert_eq!(
        allowed == CardMemory::GpuUpload,
        gpu.gpu_upload_heaps(),
        "{allowed}"
    );
}
