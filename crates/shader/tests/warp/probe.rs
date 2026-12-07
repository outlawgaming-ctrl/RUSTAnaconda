//! Temporary: why WARP refuses a typed store's selects that the
//! interpreter runs. Removed before merge.

use super::{compile, root_signature, run_writing, turn};
use crate::corpus;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_measure::HatchTally;
use anaconda_shader::{lower_compute, memory_image, Region, PROFILE};
use anaconda_wave::Wave64;

#[test]
fn probe_typed_store_selects() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    let program = corpus::writing_programs()
        .into_iter()
        .find(|p| p.len() == 26 && p[6] == 0x1103_cfac && p[17] == 0xe01c_1000)
        .unwrap();
    let lowered = lower_compute(&program, corpus::STEP_LIMIT);
    let world = corpus::writable_worlds().remove(0);
    let memory = corpus::memory();
    let image = memory_image(&memory);
    let region = Region::of(&memory);
    let before = lowered.layout.store(&world);
    let launch = lowered
        .layout
        .launch(&Wave64::new(), [region, Region::NONE], None, None);
    let no_region = memory_image(&Default::default());
    let h = &lowered.hlsl;
    let mut out = String::new();
    let merge_start = h.find("void memory_merge(").unwrap();
    let merge_open = merge_start + h[merge_start..].find("\n{\n").unwrap() + 3;
    let merge_close = merge_open + h[merge_open..].find("\n}\n").unwrap();
    let with_merge = |body: &str| format!("{}{}{}", &h[..merge_open], body, &h[merge_close..]);
    for (name, text) in [
        ("as is", h.clone()),
        ("no typed_write", h.replace("typed_write(places, values, masks);", "")),
        ("merge = store", with_merge("memory_store(place, value);")),
        ("merge = nothing", with_merge("")),
        ("merge = or only", with_merge("uint old;\nif (place.y == PLACE_FIRST)\n{\nmemory.InterlockedOr(place.x * DWORD_BYTES, value & mask, old);\n}")),
    ] {
        let got = match compile(&text, PROFILE) {
            Err(e) => format!("compile: {}", e.lines().next().unwrap_or("")),
            Ok(code) => {
                let [states, written, ..] = run_writing(
                    &gpu, &root, &code, &before, &image, &no_region, &launch, 1, 1,
                );
                let tally = HatchTally::new();
                let changed: Vec<_> = written
                    .iter()
                    .zip(&image)
                    .enumerate()
                    .filter(|(_, (w, i))| w != i)
                    .map(|(n, (w, i))| format!("{n}:{i:#x}->{w:#x}"))
                    .take(12)
                    .collect();
                format!(
                    "{:?}; memory {} dwords, changed {changed:?}",
                    lowered.outcome(&states, &tally),
                    written.len()
                )
            }
        };
        out += &format!("PROBE {name}: {got}\n");
    }
    panic!("{out}");
}
