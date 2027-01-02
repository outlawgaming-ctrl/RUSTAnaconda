//! A program's image accesses on WARP (docs/shader-draw-form.md §11.10):
//! the corpus's loads, stores, samples and gathers, and its program of
//! several images, each leave the wave and the textures as the interpreter
//! leaves the wave and its images.

use super::draw::{texture_of, texture_of_levels, Readback};
use super::{image_root_signature, run, run_writing, turn, Compiled};
use crate::corpus::image::address::{check_addresses, check_halves};
use crate::corpus::image::integer::check_integers;
use crate::corpus::image::null::check_nulls;
use crate::corpus::image::pixel::check_pixel_writes;
use crate::corpus::image::{
    check_compares, check_cubes, check_images, check_shapes, every_step, every_store, Access, Run,
    ACCESSES,
};
use crate::corpus::{interpreted, STEP_LIMIT};
use anaconda_d3d12::gpu::blit::{blob_bytes, shader_visible_heap, texture_desc};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_rdna::Wave;
use anaconda_shader::{
    give_images, images_read, lower_compute, Region, IMAGES_READ, IMAGES_STORED, PROFILE,
};
use anaconda_wave::fetch::{unorm8, UNORM8_MAX};
use anaconda_wave::image::{
    null_shape, Image, Shape, Texture, CHANNELS, FORMAT_8_8_8_8_UINT, STORED_FORMATS,
};
use anaconda_wave::{Wave64, LANES};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// What each channel of a texel holds of a level or a layer before the first
/// an image's T# names. No image here has one of such channels alone.
const BEFORE: u8 = 0x55;

/// A texel of `t`'s image that is of none it names.
fn before(t: &Texture) -> [u32; CHANNELS] {
    match t.integers() {
        true => [BEFORE.into(), 0, 0, 0],
        false => [unorm8(BEFORE); CHANNELS],
    }
}

/// The texels of the layers of `t`'s level `level` before its first.
fn layers_before(t: &Texture, level: u32) -> Vec<[u32; CHANNELS]> {
    let [width, height, _] = Texture {
        base_level: level,
        ..*t
    }
    .level_size();
    vec![before(t); (t.base_layer * width * height) as usize]
}

/// A format that holds the bits of `t`'s `texels` as the interpreter has
/// them, and those bits: four floats, or the one whole number of 32 bits, or
/// four.
fn held(t: &Texture, texels: &[[u32; CHANNELS]]) -> (DXGI_FORMAT, Vec<u32>) {
    let whole = texels.as_flattened();
    match t.integers() {
        true if t.format == FORMAT_8_8_8_8_UINT => (DXGI_FORMAT_R32G32B32A32_UINT, whole.to_vec()),
        true => (
            DXGI_FORMAT_R32_UINT,
            texels.iter().map(|texel| texel[0]).collect(),
        ),
        false => (DXGI_FORMAT_R32G32B32A32_FLOAT, whole.to_vec()),
    }
}

/// The texture `t`'s image is in, but for its levels.
fn desc_of(t: &Texture, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: match t.shape().unwrap() {
            Shape::Line => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            Shape::Plane | Shape::Layers => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Shape::Volume => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        },
        DepthOrArraySize: t.depth as u16,
        ..texture_desc(t.width, t.height, format, flags)
    }
}

/// A texture of `image`'s texels: in the title's format, as the run binds
/// one, if `titles` and they are floats, or else in the interpreter's bits
/// ([`held`]);
/// for the program to store to if `written`, or else to read.
pub(super) fn bound(
    gpu: &GpuContext,
    image: &Image,
    titles: bool,
    written: bool,
) -> ID3D12Resource {
    let t = Texture::of(image.t);
    let mut texels = layers_before(&t, 0);
    texels.extend_from_slice(&image.texels);
    let (flags, state) = if written {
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
    if !titles || t.integers() {
        let (format, texels) = held(&t, &texels);
        return texture_of_levels(gpu, &[&texels], desc_of(&t, format, flags), state);
    }
    let step = |channel: u32| (f32::from_bits(channel) * UNORM8_MAX).round() as u8;
    let packed: Vec<u32> = texels
        .iter()
        .map(|texel| u32::from_le_bytes(texel.map(step)))
        .collect();
    let desc = desc_of(&t, DXGI_FORMAT_R8G8B8A8_UNORM, flags);
    texture_of_levels(gpu, &[&packed], desc, state)
}

/// A texture ([`held`]) of each level `image`'s T# names, `image`'s texels,
/// and those before them, which hold a texel `image` does not ([`BEFORE`]),
/// for a program to read.
fn of_levels(gpu: &GpuContext, image: &Image) -> ID3D12Resource {
    let t = Texture::of(image.t);
    let (format, _) = held(&t, &[]);
    let mut named = &image.texels[..];
    let levels: Vec<Vec<_>> = (0..=t.last_level)
        .map(|level| {
            let of = Texture {
                base_level: level,
                ..t
            };
            let size = of.level_size().iter().product::<u32>() as usize;
            let mut whole = layers_before(&t, level);
            if level < t.base_level {
                whole.resize(whole.len() + size, before(&t));
                return held(&t, &whole).1;
            }
            let (texels, after) = named.split_at(size);
            named = after;
            whole.extend_from_slice(texels);
            held(&t, &whole).1
        })
        .collect();
    let levels: Vec<_> = levels.iter().map(Vec::as_slice).collect();
    let desc = desc_of(&t, format, D3D12_RESOURCE_FLAG_NONE);
    let state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    texture_of_levels(gpu, &levels, desc, state)
}

/// The images' table of a root signature: the textures a program reads, in
/// order and every level of each, then those it stores to, and null views in
/// every other place.
pub(super) fn table(
    gpu: &GpuContext,
    read: &[Option<&ID3D12Resource>],
    stored: &[Option<&ID3D12Resource>],
) -> ID3D12DescriptorHeap {
    let [read, stored] = [read, stored].map(|textures| {
        let whole = |texture: &Option<&ID3D12Resource>| Viewed {
            texture: texture.cloned(),
            ..Viewed::NONE
        };
        textures.iter().map(whole).collect::<Vec<_>>()
    });
    table_of_views(gpu, &read, &stored)
}

/// What a view in the images' table is of: every level and layer of
/// `texture` from these on, as the host views one, or no texture.
#[derive(Clone)]
struct Viewed {
    texture: Option<ID3D12Resource>,
    shape: Shape,
    level: u32,
    layer: u32,
}

impl Viewed {
    const NONE: Viewed = Viewed {
        texture: None,
        shape: Shape::Plane,
        level: 0,
        layer: 0,
    };

    /// The texture's format, and how many layers of it are viewed.
    fn of(&self) -> (DXGI_FORMAT, u32) {
        let Some(texture) = &self.texture else {
            return (DXGI_FORMAT_R8G8B8A8_UNORM, 1);
        };
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        (desc.Format, u32::from(desc.DepthOrArraySize) - self.layer)
    }

    fn to_read(&self) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
        let (format, layers) = self.of();
        let (dimension, of) = match self.shape {
            Shape::Line => (
                D3D12_SRV_DIMENSION_TEXTURE1D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_SRV {
                        MostDetailedMip: self.level,
                        MipLevels: u32::MAX,
                        ..Default::default()
                    },
                },
            ),
            Shape::Plane => (
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: self.level,
                        MipLevels: u32::MAX,
                        ..Default::default()
                    },
                },
            ),
            Shape::Volume => (
                D3D12_SRV_DIMENSION_TEXTURE3D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_SRV {
                        MostDetailedMip: self.level,
                        MipLevels: u32::MAX,
                        ..Default::default()
                    },
                },
            ),
            Shape::Layers => (
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: self.level,
                        MipLevels: u32::MAX,
                        FirstArraySlice: self.layer,
                        ArraySize: layers,
                        ..Default::default()
                    },
                },
            ),
        };
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: dimension,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: of,
        }
    }

    fn to_store(&self) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
        let (format, layers) = self.of();
        let (dimension, of) = match self.shape {
            Shape::Line => (
                D3D12_UAV_DIMENSION_TEXTURE1D,
                D3D12_UNORDERED_ACCESS_VIEW_DESC_0::default(),
            ),
            Shape::Plane => (
                D3D12_UAV_DIMENSION_TEXTURE2D,
                D3D12_UNORDERED_ACCESS_VIEW_DESC_0::default(),
            ),
            Shape::Volume => (
                D3D12_UAV_DIMENSION_TEXTURE3D,
                D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_UAV {
                        WSize: u32::MAX,
                        ..Default::default()
                    },
                },
            ),
            Shape::Layers => (
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                        FirstArraySlice: self.layer,
                        ArraySize: layers,
                        ..Default::default()
                    },
                },
            ),
        };
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: dimension,
            Anonymous: of,
        }
    }
}

/// As [`table`], of these views.
fn table_of_views(gpu: &GpuContext, read: &[Viewed], stored: &[Viewed]) -> ID3D12DescriptorHeap {
    let device = gpu.device();
    let heap = shader_visible_heap(device, (IMAGES_READ + IMAGES_STORED) as u32).unwrap();
    // SAFETY: the textures and heap are live, and the heap has every place.
    unsafe {
        let first = heap.GetCPUDescriptorHandleForHeapStart();
        let size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let place = |n: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: first.ptr + n * size as usize,
        };
        for n in 0..IMAGES_READ {
            let viewed = read.get(n).unwrap_or(&Viewed::NONE);
            let view = viewed.to_read();
            device.CreateShaderResourceView(viewed.texture.as_ref(), Some(&view), place(n));
        }
        for n in 0..IMAGES_STORED {
            let viewed = stored.get(n).unwrap_or(&Viewed::NONE);
            let (texture, view) = (viewed.texture.as_ref(), viewed.to_store());
            device.CreateUnorderedAccessView(texture, None, Some(&view), place(IMAGES_READ + n));
        }
    }
    heap
}

#[test]
fn every_image_access_leaves_each_wave_and_the_image_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64, check_images);
}

#[test]
fn every_image_access_leaves_each_wave_of_32_lanes_and_the_image_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32, check_images);
}

#[test]
fn every_access_of_another_shape_leaves_each_wave_and_the_image_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64, check_shapes);
}

#[test]
fn every_access_of_another_shape_leaves_each_wave_of_32_lanes_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32, check_shapes);
}

#[test]
fn every_read_of_a_cube_leaves_each_wave_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64, check_cubes);
}

#[test]
fn every_read_of_a_cube_leaves_each_wave_of_32_lanes_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32, check_cubes);
}

#[test]
fn every_access_of_another_address_leaves_each_wave_and_the_image_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64, check_addresses);
}

#[test]
fn every_access_of_another_address_leaves_each_wave_of_32_lanes_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32, check_addresses);
}

#[test]
fn every_access_of_16_bit_results_leaves_each_wave_and_the_image_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64, check_halves);
}

#[test]
fn every_access_of_16_bit_results_leaves_each_wave_of_32_lanes_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32, check_halves);
}

#[test]
fn every_depth_compare_leaves_each_wave_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64, check_compares);
}

#[test]
fn every_depth_compare_leaves_each_wave_of_32_lanes_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32, check_compares);
}

#[test]
fn every_access_of_whole_numbers_leaves_each_wave_and_the_image_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64, check_integers);
}

#[test]
fn every_access_of_whole_numbers_leaves_each_wave_of_32_lanes_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32, check_integers);
}

#[test]
fn every_access_through_a_null_view_leaves_each_wave_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64, check_nulls);
}

#[test]
fn every_access_through_a_null_view_leaves_each_wave_of_32_lanes_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32, check_nulls);
}

#[test]
fn every_image_write_of_a_pixel_leaves_its_wave_and_the_image_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave64, check_pixel_writes);
}

#[test]
fn every_image_write_of_a_pixel_of_waves_of_32_lanes_leaves_them_as_the_interpreter_does() {
    every_image_access_leaves_waves_of(Wave::Wave32, check_pixel_writes);
}

/// Every image access `check` runs leaves each wave of size `wave`, and the
/// image, as the interpreter does.
fn every_image_access_leaves_waves_of(wave: Wave, check: impl FnOnce(Wave, &mut Run)) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let roots = [false, true].map(|stores| image_root_signature(&gpu, stores));
    let mut compiled = Compiled::default();
    check(wave, &mut |lowered,
                      before,
                      memory,
                      launch,
                      waves,
                      images| {
        let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
        // A store in the title's format, so the host's conversion is
        // checked; a read in floats, so its bits are (the conversion is
        // the test below's).
        let uses = lowered.images();
        let textures = uses.iter().zip(images).map(|(named, image)| {
            // A null view is bound as the host's own.
            let image = image.filter(|image| null_shape(image.t).is_none())?;
            Some(match Texture::of(image.t).last_level {
                0 => bound(&gpu, image, named.stored, named.stored),
                _ => of_levels(&gpu, image),
            })
        });
        let views = uses.iter().zip(images).zip(textures);
        let views = views.map(|((named, image), texture)| {
            let t = image.map(|image| Texture::of(image.t));
            Viewed {
                texture,
                shape: named.shape,
                level: t.as_ref().map_or(0, |t| t.base_level),
                layer: t.map_or(0, |t| t.base_layer),
            }
        });
        let views: Vec<Viewed> = views.collect();
        let (read, stored) = views.split_at(images_read(uses));
        let heap = table_of_views(&gpu, read, stored);
        let (root, memory) = (&roots[usize::from(!stored.is_empty())], &[memory]);
        let states = if lowered.layout.lanes() < wave.lanes() {
            let heap = Some(&heap);
            run(&gpu, root, &code, before, memory, launch, waves, heap)
        } else {
            let [states, _, _]: [Vec<u32>; 3] = run_writing(
                &gpu,
                (root, lowered.memory_regions()),
                blob_bytes(&code),
                before,
                memory,
                lowered.shape_image(),
                launch,
                waves,
                1,
                Some(&heap),
            )
            .try_into()
            .unwrap();
            states
        };
        let images = images.iter().skip(read.len());
        let left = stored.iter().zip(images).filter_map(|(viewed, image)| {
            let Some(texture) = &viewed.texture else {
                // Nothing was there to store to.
                return image.map(|image| image.texels.to_vec());
            };
            let image = image.expect("a texture of it");
            let left = Readback::of_state(&gpu, texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let texels = left.into_iter();
            let t = Texture::of(image.t);
            let texels = texels.map(|[packed]: [u32; 1]| match t.integers() {
                true => [packed, 0, 0, 0],
                false => packed.to_le_bytes().map(unorm8),
            });
            let mut before: Vec<_> = texels.collect();
            let named = before.split_off(before.len() - image.texels.len());
            assert_eq!(before, layers_before(&t, 0));
            Some(named)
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
    DXGI_FORMAT_R8_UINT,
    DXGI_FORMAT_R16_UINT,
    DXGI_FORMAT_R32_UINT,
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
