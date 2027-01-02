//! The buffer writes of pixels (docs/shader-draw-form.md §12.4 step 138): each
//! leaves its wave and the memory as the interpreter does.

use super::*;
use crate::corpus::pixel_store::check_pixel_stores;
use anaconda_d3d12::gpu::draw::{mesh_root_signature, MESH_STOPS_ROOT};
use anaconda_shader::{COMPUTE_STOPS, WRITTEN_REGISTER};
use anaconda_wave::QUAD_LANES;

/// Runs the cases of waves of `wave` that hold `held` lanes. What a draw gives
/// at [`WRITTEN_REGISTER`] a mesh pass's root signature, which has the regions
/// at the registers a wide lane reads, gives as its `stops`.
fn stores_in(wave: Wave, held: usize) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = mesh_root_signature(gpu.device()).unwrap();
    let mut compiled = Compiled::default();
    let at = |register| format!("stores_to : register(u{register});");
    check_pixel_stores(wave, held, |lowered, before, image, launch| {
        let hlsl = lowered.hlsl();
        assert_eq!(hlsl.matches(&at(WRITTEN_REGISTER)).count(), 1);
        let hlsl = hlsl.replace(&at(WRITTEN_REGISTER), &at(COMPUTE_STOPS));
        let code = compiled.code(&hlsl, PROFILE).unwrap();
        run_storing(&gpu, &root, &code, before, image, launch)
    });
}

/// Runs `code` on the one wave whose state is `before`, with `image` as the
/// memory it stores to and [`STALE`] dwords in each region it reads, and gives
/// the state and the memory back.
fn run_storing(
    gpu: &GpuContext,
    root: &ID3D12RootSignature,
    code: &ID3DBlob,
    before: &[u32],
    image: &[u32],
    launch: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let device = gpu.device();
    let written = [before, image].map(|dwords| Counter::filled(device, dwords));
    let [launch, stale] = [launch, &vec![STALE; image.len()]].map(|d| uploaded(device, d));
    // SAFETY: every buffer bound lives until `run_in_place` returns.
    let bind = |list: &ID3D12GraphicsCommandList| unsafe {
        for (root, buffer) in [WAVES, MESH_STOPS_ROOT].into_iter().zip(&written) {
            list.SetComputeRootUnorderedAccessView(root, buffer.buffer.GetGPUVirtualAddress());
        }
        list.SetComputeRootShaderResourceView(LAUNCH, launch.GetGPUVirtualAddress());
        for root in MESH_MEMORY {
            list.SetComputeRootShaderResourceView(root, stale.GetGPUVirtualAddress());
        }
    };
    let ran = run_in_place(gpu, root, blob_bytes(code), &written, 1, bind);
    let [states, memory]: [Vec<u32>; 2] = ran.try_into().unwrap();
    (states, memory)
}

#[test]
fn every_buffer_write_of_a_pixel_leaves_its_wave_and_the_memory_as_the_interpreter_does() {
    stores_in(Wave::Wave64, 1);
}

#[test]
fn every_buffer_write_of_a_pixels_quad_leaves_its_wave_and_the_memory_as_the_interpreter_does() {
    stores_in(Wave::Wave64, QUAD_LANES);
}

#[test]
fn every_buffer_write_of_a_pixel_of_a_wave_of_32_lanes_leaves_it_as_the_interpreter_does() {
    stores_in(Wave::Wave32, 1);
}

#[test]
fn every_buffer_write_of_a_quad_of_waves_of_32_lanes_leaves_them_as_the_interpreter_does() {
    stores_in(Wave::Wave32, QUAD_LANES);
}
