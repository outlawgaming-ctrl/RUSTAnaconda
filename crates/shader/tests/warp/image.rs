//! A compute program's image access on WARP (docs/shader-draw-form.md
//! §11.10): the corpus's loads, stores, samples and gathers each leave the
//! wave and the texture as the interpreter leaves the wave and its image.

use super::draw::{texture_of, Readback};
use super::{image_root_signature, run, run_writing, turn, Compiled};
use crate::corpus::image::{check_images, every_step, ACCESSES};
use crate::corpus::STEP_LIMIT;
use anaconda_d3d12::gpu::blit::{blob_bytes, shader_visible_heap};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_shader::{lower_compute, Region, PROFILE};
use anaconda_wave::fetch::{unorm8, UNORM8_MAX};
use anaconda_wave::image::Image;
use anaconda_wave::{Wave64, LANES};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
};

/// A texture of `image`'s texels: in the title's format, as the run binds
/// one, if `titles`, or else in floats, whose bits are the interpreter's;
/// for the program to store to if `written`, or else to read.
fn bound(gpu: &GpuContext, image: &Image, titles: bool, written: bool) -> ID3D12Resource {
    let size = (image.width, image.height);
    let how = if written {
        (
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
    } else {
        (
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )
    };
    if !titles {
        let floats = image.texels.as_flattened();
        return texture_of(gpu, floats, size, DXGI_FORMAT_R32G32B32A32_FLOAT, how);
    }
    let step = |channel: u32| (f32::from_bits(channel) * UNORM8_MAX).round() as u8;
    let packed: Vec<u32> = image
        .texels
        .iter()
        .map(|texel| u32::from_le_bytes(texel.map(step)))
        .collect();
    texture_of(gpu, &packed, size, DXGI_FORMAT_R8G8B8A8_UNORM, how)
}

/// The images' table of a compute root signature: `texture` as the view
/// its program declares, and a null view in the read one's place when it
/// stores.
fn table(gpu: &GpuContext, texture: &ID3D12Resource, written: bool) -> ID3D12DescriptorHeap {
    let device = gpu.device();
    let heap = shader_visible_heap(device, 2).unwrap();
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    let no_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    // SAFETY: the texture and heap are live, and the heap has two places.
    unsafe {
        let first = heap.GetCPUDescriptorHandleForHeapStart();
        let size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let second = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: first.ptr + size as usize,
        };
        if written {
            device.CreateShaderResourceView(None, Some(&no_srv), first);
            device.CreateUnorderedAccessView(texture, None, None, second);
        } else {
            device.CreateShaderResourceView(texture, None, first);
        }
    }
    heap
}

#[test]
fn every_image_access_leaves_each_wave_and_the_image_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let roots = [false, true].map(|stores| image_root_signature(&gpu, stores));
    let mut compiled = Compiled::default();
    check_images(|lowered, before, memory, launch, waves, image| {
        let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
        let written = lowered.image_written();
        // A store in the title's format, so the host's conversion is
        // checked; a read in floats, so its bits are (the conversion is
        // the test below's).
        let texture = bound(&gpu, image, written, written);
        let heap = table(&gpu, &texture, written);
        if lowered.layout.lanes() == 1 {
            let root = &roots[0];
            let states = run(
                &gpu,
                root,
                &code,
                before,
                memory,
                None,
                launch,
                waves,
                Some(&heap),
            );
            return (states, image.texels.to_vec());
        }
        let [states, _, _]: [Vec<u32>; 3] = run_writing(
            &gpu,
            (&roots[usize::from(written)], lowered.memory_regions()),
            blob_bytes(&code),
            before,
            &[memory],
            lowered.shape_image(),
            launch,
            waves,
            1,
            Some(&heap),
        )
        .try_into()
        .unwrap();
        if !written {
            return (states, image.texels.to_vec());
        }
        let left = Readback::of_state(&gpu, &texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let texels = left
            .into_iter()
            .map(|[packed]: [u32; 1]| packed.to_le_bytes().map(unorm8));
        (states, texels.collect())
    });
}

/// How far a loaded channel may be from the interpreter's, in units in the
/// last place. D3D asks for none (§3.2.3.5), but a software adapter may
/// scale by a rounded 1/255 (lavapipe does); every load counts as
/// approximate.
const LOADED_ULP: u32 = 1;

#[test]
fn a_load_gives_each_step_of_the_titles_format_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (image, waves) = every_step();
    let program = ACCESSES[0].program();
    let lowered = lower_compute(&program, STEP_LIMIT);
    let code = Compiled::default().code(&lowered.hlsl(), PROFILE).unwrap();
    let texture = bound(&gpu, &image, true, false);
    let before: Vec<u32> = waves
        .iter()
        .flat_map(|wave| lowered.layout.store(wave))
        .collect();
    let memory = &waves[0].memory;
    let launch = lowered.layout.launch(
        &Wave64::new(),
        [Region::of(memory), Region::NONE],
        None,
        Some(image.t),
    );
    let [states, _, _]: [Vec<u32>; 3] = run_writing(
        &gpu,
        (&image_root_signature(&gpu, false), lowered.memory_regions()),
        blob_bytes(&code),
        &before,
        &[&memory.dwords],
        lowered.shape_image(),
        &launch,
        waves.len(),
        1,
        Some(&table(&gpu, &texture, false)),
    )
    .try_into()
    .unwrap();
    let states = states.chunks_exact(lowered.layout.wave_dwords());
    for ((mut wave, state), texels) in waves
        .into_iter()
        .zip(states)
        .zip(image.texels.chunks(LANES))
    {
        lowered.layout.load(state, &mut wave);
        for (lane, texel) in texels.iter().enumerate() {
            for (c, want) in texel.iter().enumerate() {
                let got = wave.vgpr(4 + c as u8, lane);
                assert!(got.abs_diff(*want) <= LOADED_ULP, "{got:#x}, not {want:#x}");
            }
        }
    }
}
