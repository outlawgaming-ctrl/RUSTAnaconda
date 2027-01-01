//! A program's image accesses on WARP (docs/shader-draw-form.md §11.10):
//! the corpus's loads, stores, samples and gathers, and its program of
//! several images, each leave the wave and the textures as the interpreter
//! leaves the wave and its images.

use super::draw::{texture_of, texture_of_levels, Readback};
use super::{image_root_signature, run, run_writing, turn, Compiled};
use crate::corpus::image::{check_images, every_step, every_store, Access, ACCESSES};
use crate::corpus::{interpreted, STEP_LIMIT};
use anaconda_d3d12::gpu::blit::{blob_bytes, shader_visible_heap};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_rdna::Wave;
use anaconda_shader::{give_images, lower_compute, Region, IMAGES_READ, IMAGES_STORED, PROFILE};
use anaconda_wave::fetch::{unorm8, UNORM8_MAX};
use anaconda_wave::image::{Image, Texture, CHANNELS, STORED_FORMATS};
use anaconda_wave::{Wave64, LANES};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// A texture of `image`'s texels: in the title's format, as the run binds
/// one, if `titles`, or else in floats, whose bits are the interpreter's;
/// for the program to store to if `written`, or else to read.
pub(super) fn bound(
    gpu: &GpuContext,
    image: &Image,
    titles: bool,
    written: bool,
) -> ID3D12Resource {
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

/// A texture in floats of each level `image`'s T# names, `image`'s texels,
/// and those before them, which each hold a number `image` does not, for a
/// program to read.
fn of_levels(gpu: &GpuContext, image: &Image) -> ID3D12Resource {
    let t = Texture::of(image.t);
    let format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mut named = &image.texels[..];
    let levels: Vec<Vec<_>> = (0..=t.last_level)
        .map(|level| {
            let of = Texture {
                base_level: level,
                ..t
            };
            let (width, height) = of.level_size();
            let size = (width * height) as usize;
            if level < t.base_level {
                return vec![[(level as f32 + 2.0).to_bits(); CHANNELS]; size];
            }
            let (texels, after) = named.split_at(size);
            named = after;
            texels.to_vec()
        })
        .collect();
    let levels: Vec<_> = levels.iter().map(|level| level.as_flattened()).collect();
    let how = (
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );
    texture_of_levels(gpu, &levels, (t.width, t.height), format, how)
}

/// The images' table of a root signature: the textures a program reads, in
/// order and every level of each, then those it stores to, and null views in
/// every other place.
pub(super) fn table(
    gpu: &GpuContext,
    read: &[Option<&ID3D12Resource>],
    stored: &[Option<&ID3D12Resource>],
) -> ID3D12DescriptorHeap {
    let read = read.iter().map(|texture| texture.map(|t| (t, 0)));
    table_of_levels(gpu, &read.collect::<Vec<_>>(), stored)
}

/// As [`table`], each texture read through a view from the level it is given
/// with to its last, as the host views one.
fn table_of_levels(
    gpu: &GpuContext,
    read: &[Option<(&ID3D12Resource, u32)>],
    stored: &[Option<&ID3D12Resource>],
) -> ID3D12DescriptorHeap {
    let device = gpu.device();
    let heap = shader_visible_heap(device, (IMAGES_READ + IMAGES_STORED) as u32).unwrap();
    let no_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    // SAFETY: the textures and heap are live, and the heap has every place.
    unsafe {
        let first = heap.GetCPUDescriptorHandleForHeapStart();
        let size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let place = |n: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: first.ptr + n * size as usize,
        };
        for n in 0..IMAGES_READ {
            let (texture, level) = read.get(n).copied().flatten().unzip();
            let format = texture.map(|texture| texture.GetDesc().Format);
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format.unwrap_or(DXGI_FORMAT_R8G8B8A8_UNORM),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: level.unwrap_or(0),
                        MipLevels: u32::MAX,
                        ..Default::default()
                    },
                },
            };
            device.CreateShaderResourceView(texture, Some(&view), place(n));
        }
        for n in 0..IMAGES_STORED {
            let texture = stored.get(n).copied().flatten();
            let null = texture.is_none().then_some(std::ptr::from_ref(&no_uav));
            device.CreateUnorderedAccessView(texture, None, null, place(IMAGES_READ + n));
        }
    }
    heap
}

#[test]
fn every_image_access_leaves_each_wave_and_the_image_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64);
}

#[test]
fn every_image_access_leaves_each_wave_of_32_lanes_and_the_image_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32);
}

/// Every image access leaves each wave of size `wave`, and the image, as
/// the interpreter does.
fn every_image_access_leaves_waves_of(wave: Wave) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let roots = [false, true].map(|stores| image_root_signature(&gpu, stores));
    let mut compiled = Compiled::default();
    check_images(wave, |lowered, before, memory, launch, waves, images| {
        let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
        // A store in the title's format, so the host's conversion is
        // checked; a read in floats, so its bits are (the conversion is
        // the test below's).
        let uses = lowered.images();
        let textures = uses.iter().zip(images).map(|(named, image)| {
            image.map(|image| match Texture::of(image.t).last_level {
                0 => bound(&gpu, image, named.stored, named.stored),
                _ => of_levels(&gpu, image),
            })
        });
        let textures: Vec<Option<ID3D12Resource>> = textures.collect();
        let views: Vec<Option<&ID3D12Resource>> = textures.iter().map(Option::as_ref).collect();
        let (read, stored) = views.split_at(uses.iter().filter(|named| !named.stored).count());
        let levels = images
            .iter()
            .map(|image| image.map(|image| Texture::of(image.t).base_level));
        let read = read
            .iter()
            .zip(levels)
            .map(|(texture, level)| texture.zip(level));
        let heap = table_of_levels(&gpu, &read.collect::<Vec<_>>(), stored);
        if lowered.layout.lanes() < wave.lanes() {
            let root = &roots[0];
            let states = run(
                &gpu,
                root,
                &code,
                before,
                &[memory],
                launch,
                waves,
                Some(&heap),
            );
            return (states, Vec::new());
        }
        let [states, _, _]: [Vec<u32>; 3] = run_writing(
            &gpu,
            (
                &roots[usize::from(!stored.is_empty())],
                lowered.memory_regions(),
            ),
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
        let left = stored.iter().flatten().map(|texture| {
            let left = Readback::of_state(&gpu, texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let texels = left.into_iter();
            texels
                .map(|[packed]: [u32; 1]| packed.to_le_bytes().map(unorm8))
                .collect()
        });
        (states, left.collect())
    });
}

/// How far a loaded channel may be from the interpreter's, in units in the
/// last place. D3D asks for none (§3.2.3.5), but a software adapter may
/// scale by a rounded 1/255 (lavapipe does); every load counts as
/// approximate.
const LOADED_ULP: u32 = 1;

/// Runs `access` as a compute program on `waves`, `image` bound as
/// `texture`, and gives the waves as they end.
fn run_on(
    gpu: &GpuContext,
    access: &Access,
    waves: &[Wave64],
    image: &Image,
    texture: &ID3D12Resource,
) -> Vec<Wave64> {
    let lowered = lower_compute(&access.program(), STEP_LIMIT);
    let code = Compiled::default().code(&lowered.hlsl(), PROFILE).unwrap();
    let before: Vec<u32> = waves
        .iter()
        .flat_map(|wave| lowered.layout.store(wave))
        .collect();
    let memory = &waves[0].memory;
    let regions = [Region::of(memory), Region::NONE];
    let mut launch = lowered.layout.launch(&Wave64::new(), regions, None);
    give_images(&mut launch, 1, &[Some(image.t)], &[]);
    let stores = lowered.images()[0].stored;
    let texture = [Some(texture)];
    let heap = match stores {
        true => table(gpu, &[], &texture),
        false => table(gpu, &texture, &[]),
    };
    let [states, _, _]: [Vec<u32>; 3] = run_writing(
        gpu,
        (&image_root_signature(gpu, stores), lowered.memory_regions()),
        blob_bytes(&code),
        &before,
        &[&memory.dwords],
        lowered.shape_image(),
        &launch,
        waves.len(),
        1,
        Some(&heap),
    )
    .try_into()
    .unwrap();
    let states = states.chunks_exact(lowered.layout.wave_dwords());
    let ended = waves.iter().zip(states).map(|(wave, state)| {
        let mut wave = wave.clone();
        lowered.layout.load(state, &mut wave);
        wave
    });
    ended.collect()
}

#[test]
fn a_load_gives_each_step_of_the_titles_format_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (image, waves) = every_step();
    let texture = bound(&gpu, &image, true, false);
    let ended = run_on(&gpu, &ACCESSES[0], &waves, &image, &texture);
    for (wave, texels) in ended.iter().zip(image.texels.chunks(LANES)) {
        for (lane, texel) in texels.iter().enumerate() {
            for (c, want) in texel.iter().enumerate() {
                let got = wave.vgpr(4 + c as u8, lane);
                assert!(got.abs_diff(*want) <= LOADED_ULP, "{got:#x}, not {want:#x}");
            }
        }
    }
}

/// The DXGI format of each of [`STORED_FORMATS`], in order.
const STORED_AS: [DXGI_FORMAT; STORED_FORMATS.len()] = [
    DXGI_FORMAT_R8_UNORM,
    DXGI_FORMAT_R16_UNORM,
    DXGI_FORMAT_R16_FLOAT,
    DXGI_FORMAT_R8G8_UNORM,
    DXGI_FORMAT_R32_FLOAT,
    DXGI_FORMAT_R16G16_UNORM,
    DXGI_FORMAT_R16G16_FLOAT,
    DXGI_FORMAT_R11G11B10_FLOAT,
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R32G32_FLOAT,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_FORMAT_R32G32B32A32_FLOAT,
];

#[test]
fn a_store_leaves_each_format_what_the_interpreter_does_and_a_load_gives_it_back() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let [load, store] = [&ACCESSES[0], &ACCESSES[2]];
    for ((number, channels), format) in STORED_FORMATS.into_iter().zip(STORED_AS) {
        let (image, waves) = every_store(number, channels.len());
        // Of simultaneous access, so each run finds it in the common state
        // and no barrier is needed between them.
        let how = (
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let size = (image.width, image.height);
        // The first dword of each row; the others are 0 too.
        let zeros = vec![0; size.1 as usize];
        let texture = texture_of(&gpu, &zeros, size, format, how);
        run_on(&gpu, store, &waves, &image, &texture);
        let loaded = run_on(&gpu, load, &waves, &image, &texture);

        let mut kept = image;
        for wave in &waves {
            let mut wave = wave.clone();
            wave.images = vec![kept];
            interpreted(&mut wave, &store.program(), None).unwrap();
            kept = wave.images.remove(0);
        }
        for (wave, got) in waves.iter().zip(&loaded) {
            let mut wave = wave.clone();
            wave.images = vec![kept.clone()];
            interpreted(&mut wave, &load.program(), None).unwrap();
            for lane in 0..LANES {
                for reg in 4..8 {
                    let [got, want] = [got, &wave].map(|wave| wave.vgpr(reg, lane));
                    // D3D does not say which NaN a small float keeps.
                    let same = if want == f32::NAN.to_bits() {
                        f32::from_bits(got).is_nan()
                    } else {
                        got.abs_diff(want) <= LOADED_ULP
                    };
                    assert!(
                        same,
                        "format {number}, lane {lane}, v{reg}: {got:#x}, not {want:#x}"
                    );
                }
            }
        }
    }
}
