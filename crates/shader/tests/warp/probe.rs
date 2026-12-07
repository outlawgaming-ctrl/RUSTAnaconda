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
    let start = h.find("    uint why = !nonzero(exec) ? 0u : descriptor != 0u ? descriptor : facts == 0u ? 2u : count > 4u").unwrap();
    let end = start + h[start..].find('\n').unwrap();
    let mut out = String::new();
    for (name, diag) in [
        ("control", h[start..end].trim().to_string()),
        ("why 0", "uint why = 0u;".to_string()),
        (
            "word3 low fac",
            "uint why = (word3 & 0xfffu) == 0xfacu ? 0u : 1u;".to_string(),
        ),
        (
            "word3 whole",
            "uint why = word3 == 0x1103cfacu ? 0u : 1u;".to_string(),
        ),
        (
            "ld3 whole",
            "uint why = ld(3u) == 0x1103cfacu ? 0u : 1u;".to_string(),
        ),
        ("count 4", "uint why = count == 4u ? 0u : 1u;".to_string()),
        (
            "facts 112",
            "uint why = facts == 112u ? 0u : 1u;".to_string(),
        ),
        ("in_order", "uint why = in_order ? 0u : 1u;".to_string()),
        (
            "exec nonzero",
            "uint why = nonzero(exec) ? 0u : 1u;".to_string(),
        ),
        (
            "descriptor 0",
            "uint why = descriptor == 0u ? 0u : 1u;".to_string(),
        ),
    ] {
        let text = format!("{}    {diag}{}", &h[..start], &h[end..]);
        let got = match compile(&text, PROFILE) {
            Err(e) => format!("compile: {}", e.lines().next().unwrap_or("")),
            Ok(code) => {
                let [states, ..] = run_writing(
                    &gpu, &root, &code, &before, &image, &no_region, &launch, 1, 1,
                );
                let tally = HatchTally::new();
                format!("{:?}", lowered.outcome(&states, &tally))
            }
        };
        out += &format!("PROBE {name}: {got}\n");
    }
    panic!("{out}");
}
