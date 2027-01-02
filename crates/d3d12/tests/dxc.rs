//! DXC through the host's own loader (docs/shader-draw-form.md §12.4
//! step 30), on WARP: the module is not loaded before its first use (the
//! host has no import of it), a small compute entry compiles to a signed
//! container that WARP makes a pipeline of over the compute root
//! signature, and an entry with an error gives the compiler's message.
//!
//! One test in this binary, so it has its process to itself under
//! `cargo test` as under nextest: the first assertion is about the
//! process.

#![cfg(windows)]

use anaconda_d3d12::gpu::draw::{compute_pipeline, compute_root_signature};
use anaconda_d3d12::gpu::dxc;
use anaconda_d3d12::shader_compiler::{is_signed, DXCOMPILER};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::{require_dxc, require_gpu};
use anaconda_shader::COMPUTE_REGIONS_FIRST;
use windows::core::HSTRING;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;

/// A compute entry over the compute root signature's first register.
const SMALL: &str = "RWByteAddressBuffer waves : register(u0);
[numthreads(1, 1, 1)] void main() { waves.Store(0, 1u); }";

/// An entry that names a variable it never declares.
const WRONG: &str = "[numthreads(1, 1, 1)] void main() { undeclared_name = 1; }";

/// An entry whose `?:` chooses by a vector, which HLSL 2021 refuses: there
/// `?:` is a branch. The host compiles for 2018, where it reads both sides
/// as FXC does (docs/shader-draw-form.md §12.4 step 137).
const BY_VECTOR: &str = "RWByteAddressBuffer waves : register(u0);
[numthreads(1, 1, 1)] void main(uint3 at : SV_GroupID)
{
uint2 given = at.xy == at.yz ? at.xy : uint2(1u, 2u);
waves.Store2(0, given);
}";

#[test]
fn dxc_is_loaded_at_first_use_and_its_entry_becomes_a_warp_compute_pipeline() {
    // SAFETY: only asks whether a module is loaded.
    let before = unsafe { GetModuleHandleW(&HSTRING::from(DXCOMPILER)) };
    assert!(
        before.is_err(),
        "{DXCOMPILER} is loaded before the host loads it: an import of it would stop the host starting without it"
    );
    let dxc = require_dxc!(dxc::loaded());
    eprintln!("DXC from {}", dxc.folder().display());
    let code = dxc.compile(SMALL, "main", "cs_6_0").unwrap();
    assert_eq!(is_signed(&code), Ok(true));
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = compute_root_signature(gpu.device(), COMPUTE_REGIONS_FIRST, false).unwrap();
    compute_pipeline(gpu.device(), &root, &code).unwrap();
    dxc.compile(BY_VECTOR, "main", "cs_6_0").unwrap();
    let e = dxc.compile(WRONG, "main", "cs_6_0").unwrap_err();
    assert!(e.contains("undeclared_name"), "{e}");
}
