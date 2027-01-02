//! Host graphics pipelines from the draw form's vertex and pixel entries
//! (docs/shader-draw-form.md §5, §8 step 6): FXC (DXC for an entry of
//! `ANACONDA_DXC_LEAST_BYTES` or more, §12.4 step 30), the entries' root
//! signature, and the pipeline over them; for a mesh pipeline, also the
//! compute pipeline of its waves over the wave form's root signature
//! (§12.4 step 4).

use super::blit::{blob_bytes, blob_text, uploaded};
use super::dxc;
use super::replay::{Pipeline, WavesPipeline};
use crate::compile_queue::{
    next_ready, reply, state_at_once, try_again, workers, Class, CompileQueue, JobOver,
    OncePerText, Stage, TextSlot, Tier, Urgent, WorkerTimes,
};
use crate::host_heap::{
    mib_bound, CodeStore, PipelinesKept, COMPILED_CODE_MIB_DEFAULT, COMPILED_CODE_SWITCH,
    PIPELINES_KEPT_DEFAULT, PIPELINES_KEPT_SWITCH,
};
use crate::shader_compiler::{dxc_profile, uses_dxc};
use anaconda_memory::list::replay::{MadeDispatch, Unresolved};
use anaconda_memory::list::resolve::DrawFacts;
use anaconda_memory::{
    CallingCreates, CompileCounts, ComputeLowering, Descriptions, DrawPipeline, HostCaches,
    KeyBytes, PipelineCounts, ShaderText, StageTime, TextId,
};
use anaconda_pipeline::launch::StageMap;
use anaconda_pipeline::{Carried, StencilOps, TargetBlend};
use anaconda_shader::container::compute_entry_wide;
use anaconda_shader::{
    declared_parameters, fxc_takes, shape_table_entries, tables_in_buffers, GroupForm, ImageUse,
    COMPUTE_LEARNED, COMPUTE_REGIONS, COMPUTE_REGIONS_FIRST, COMPUTE_STOPS, DRAWS_LEARNED, ENTRY,
    GEOMETRY_PROFILE, GEOMETRY_STOPS, IMAGES_READ, IMAGES_STORED, IMAGE_REGISTER,
    INTEGER_IMAGES_READ, INTEGER_IMAGE_REGISTER, MEMORY1_REGISTER, PIXEL_PROFILE, PIXEL_STOPS,
    PROFILE, READ_MEMORY_REGISTERS, SHAPE_ARGS_REGISTER, SHAPE_ROWS_REGISTER, VERTEX_PROFILE,
    VERTEX_STOPS, WAVES_REGISTER, WRITABLE_IMAGE_REGISTER, WRITABLE_INTEGER_IMAGE_REGISTER,
    WRITABLE_MEMORY1_REGISTER, WRITABLE_MEMORY2_REGISTER, WRITABLE_MEMORY_REGISTER,
    WRITABLE_MEMORY_REGISTERS, WRITTEN_REGISTER,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{c_void, CString};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows::core::{Interface, PCSTR};
use windows::Win32::Graphics::Direct3D::Fxc::{
    D3DCompile, D3DCreateBlob, D3DCOMPILE_OPTIMIZATION_LEVEL3,
};
use windows::Win32::Graphics::Direct3D::{
    ID3DBlob, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
    D3D_FEATURE_LEVEL_12_0, D3D_FEATURE_LEVEL_12_1,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
    DXGI_FORMAT_X24_TYPELESS_G8_UINT, DXGI_SAMPLE_DESC,
};

/// The root parameters of [`root_signature`], by index.
pub const MEMORY_ROOT: u32 = 0;
pub const LAUNCH_ROOT: u32 = 1;
pub const VERTEX_STOPS_ROOT: u32 = 2;
pub const PIXEL_STOPS_ROOT: u32 = 3;
/// The geometry entry's `stops` (design/rect-list.md §5,
/// docs/shader-draw-form.md §11.5).
pub const GEOMETRY_STOPS_ROOT: u32 = 4;
/// The images the pixel entry names, a table laid out as
/// [`COMPUTE_IMAGE_ROOT`]'s: the [`IMAGES_READ`] it may read, then, of a
/// signature that stores, the [`IMAGES_STORED`]; bound only for a draw whose
/// pixel entry names one.
pub const IMAGE_ROOT: u32 = 5;
/// `memory1` ([`MEMORY1_REGISTER`]), the draw's second region of title
/// memory: a descriptor table's, read where the first region gives
/// nothing.
pub const MEMORY1_ROOT: u32 = 6;
/// A mesh draw's `waves` ([`WAVES_REGISTER`]), the states its compute
/// pass left, read by its assembly entry; a draw that is not a mesh draw
/// binds `memory` there, as no entry of it reads the register.
pub const WAVES_ROOT: u32 = 7;
/// The images the vertex entry reads, as [`IMAGE_ROOT`]'s are the pixel
/// entry's.
pub const VERTEX_IMAGE_ROOT: u32 = 8;
/// The root parameter of each region a draw's entries read, in region
/// order ([`READ_MEMORY_REGISTERS`]), of a wide [`root_signature`]:
/// [`MEMORY_ROOT`], [`MEMORY1_ROOT`], then one each after all the others;
/// every other signature has the first two alone.
pub const DRAW_MEMORY_ROOTS: [u32; COMPUTE_REGIONS] = [
    MEMORY_ROOT,
    MEMORY1_ROOT,
    VERTEX_IMAGE_ROOT + 1,
    VERTEX_IMAGE_ROOT + 2,
    VERTEX_IMAGE_ROOT + 3,
    VERTEX_IMAGE_ROOT + 4,
    VERTEX_IMAGE_ROOT + 5,
    VERTEX_IMAGE_ROOT + 6,
];

/// The region of title memory a draw's vertices may write
/// ([`WRITTEN_REGISTER`]), after those of [`DRAW_MEMORY_ROOTS`] in a wide
/// [`root_signature`]. The vertex entry's `stops` stand in for a draw that
/// is given none, as a root UAV cannot be null: no store reaches them.
pub const WRITTEN_ROOT: u32 = DRAW_MEMORY_ROOTS[COMPUTE_REGIONS - 1] + 1;
/// The commits draws' stops named, as a wide [`root_signature`]'s entries
/// that learn read them (docs/shader-draw-form.md §12.4 step 134): the table
/// of their views, then the list the waves search for the one to read
/// (`anaconda_shader::learned_list`). Bound only for a draw one of whose
/// entries learns.
pub const DRAW_LEARNED_ROOTS: [u32; 2] = [WRITTEN_ROOT + 1, WRITTEN_ROOT + 2];

/// The root parameters of [`compute_root_signature`], by index: the
/// wave form's bindings (`anaconda_shader::Lowered::hlsl`).
/// `waves` (u0), the wave states.
pub const COMPUTE_WAVES_ROOT: u32 = 0;
/// `memory` (t0).
pub const COMPUTE_MEMORY_ROOT: u32 = 1;
/// `launch` (t1).
pub const COMPUTE_LAUNCH_ROOT: u32 = 2;
/// The images' table: the [`IMAGES_READ`] a program may read, then, of a
/// signature that stores, the [`IMAGES_STORED`] it may store to
/// ([`WRITABLE_IMAGE_REGISTER`]). A program touches one only while the
/// launch block says it is given; a program that names none binds no table.
pub const COMPUTE_IMAGE_ROOT: u32 = 3;
/// `memory1` (t3).
pub const COMPUTE_MEMORY1_ROOT: u32 = 4;
/// A compute program's `memory`, written in place
/// ([`WRITABLE_MEMORY_REGISTER`], `anaconda_shader::lower_compute`); an
/// entry with read-only memory reads [`COMPUTE_MEMORY_ROOT`] instead and
/// leaves this unbound.
pub const COMPUTE_WRITABLE_MEMORY_ROOT: u32 = 5;
/// A compute program's `memory1` ([`WRITABLE_MEMORY1_REGISTER`]).
pub const COMPUTE_WRITABLE_MEMORY1_ROOT: u32 = 6;
/// The `stops` of a compute program's entry ([`COMPUTE_STOPS`],
/// `anaconda_shader::Lowered::compute_waves`).
pub const COMPUTE_STOPS_ROOT: u32 = 7;
/// A compute program's `memory2` ([`WRITABLE_MEMORY2_REGISTER`]), its
/// third region; after `stops`, so the parameters before it did not move.
pub const COMPUTE_WRITABLE_MEMORY2_ROOT: u32 = 8;
/// `shape_rows` ([`SHAPE_ROWS_REGISTER`]) of a compute entry whose shape
/// tables are read from a buffer; appended, so no index before it moved.
/// Unbound for every other entry, which declares no such register.
pub const COMPUTE_SHAPE_ROWS_ROOT: u32 = 9;
/// `shape_args` ([`SHAPE_ARGS_REGISTER`]) of such an entry.
pub const COMPUTE_SHAPE_ARGS_ROOT: u32 = 10;
/// The root parameter of each of a compute program's regions, in region
/// order ([`WRITABLE_MEMORY_REGISTERS`]): [`COMPUTE_WRITABLE_MEMORY_ROOT`],
/// [`COMPUTE_WRITABLE_MEMORY1_ROOT`], [`COMPUTE_WRITABLE_MEMORY2_ROOT`],
/// then each after the third in turn after [`COMPUTE_SHAPE_ARGS_ROOT`],
/// appended, so no index before them moved.
pub const COMPUTE_WRITABLE_MEMORY_ROOTS: [u32; COMPUTE_REGIONS] = {
    let mut roots = [0; COMPUTE_REGIONS];
    let mut n = 0;
    while n < COMPUTE_REGIONS {
        roots[n] = match n {
            0 => COMPUTE_WRITABLE_MEMORY_ROOT,
            1 => COMPUTE_WRITABLE_MEMORY1_ROOT,
            2 => COMPUTE_WRITABLE_MEMORY2_ROOT,
            n => COMPUTE_SHAPE_ARGS_ROOT + (n - 2) as u32,
        };
        n += 1;
    }
    roots
};

/// The table of a wide compute entry's learned commits
/// (docs/shader-draw-form.md §12.4 step 123), after its last region. Its
/// root signature declares it whatever the entry was compiled by.
pub const COMPUTE_LEARNED_ROOT: u32 = COMPUTE_WRITABLE_MEMORY_ROOTS[COMPUTE_REGIONS - 1] + 1;
/// The register space of that table's views, and of a draw's, from register 0
/// on: the entry's other bindings are in space 0.
const LEARNED_SPACE: u32 = 1;
/// The register space of the list a draw's waves search, at register 0.
const LEARNED_LIST_SPACE: u32 = 2;

// Each region's root as `compute_root_signature` lists its parameters:
// the first three among the others, then 11 on, appended.
const _: () = {
    let pinned: [u32; COMPUTE_REGIONS] = [5, 6, 8, 11, 12, 13, 14, 15];
    let mut n = 0;
    while n < COMPUTE_REGIONS {
        assert!(COMPUTE_WRITABLE_MEMORY_ROOTS[n] == pinned[n]);
        n += 1;
    }
};

/// The root parameter of each region a mesh draw's waves read, in region
/// order ([`READ_MEMORY_REGISTERS`]), of [`mesh_root_signature`]:
/// [`COMPUTE_MEMORY_ROOT`], [`COMPUTE_MEMORY1_ROOT`], then one each after
/// those.
pub const MESH_MEMORY_ROOTS: [u32; COMPUTE_REGIONS] = [
    COMPUTE_MEMORY_ROOT,
    COMPUTE_MEMORY1_ROOT,
    COMPUTE_MEMORY1_ROOT + 1,
    COMPUTE_MEMORY1_ROOT + 2,
    COMPUTE_MEMORY1_ROOT + 3,
    COMPUTE_MEMORY1_ROOT + 4,
    COMPUTE_MEMORY1_ROOT + 5,
    COMPUTE_MEMORY1_ROOT + 6,
];
/// What [`mesh_root_signature`]'s entry binds only where it learns: the draw's
/// learned commits, as [`DRAW_LEARNED_ROOTS`].
pub const MESH_LEARNED_ROOTS: [u32; 2] = {
    let last = MESH_MEMORY_ROOTS[COMPUTE_REGIONS - 1];
    [last + 1, last + 2]
};
/// And the `stops` of the draw's assembly entry ([`COMPUTE_STOPS`]), where a
/// wave that stops reports the address it was not given.
pub const MESH_STOPS_ROOT: u32 = MESH_LEARNED_ROOTS[1] + 1;

/// The lowest feature level the entries run at: a vertex entry writes its
/// `stops` buffer, and UAVs outside the pixel and compute stages need
/// 11_1 (docs/shader-draw-form.md §5).
const LEAST_LEVEL: D3D_FEATURE_LEVEL = D3D_FEATURE_LEVEL_11_1;

/// Compiles the `entry` of `hlsl` for `profile` with FXC; the error holds
/// the compiler's messages. Kept in `ANACONDA_SHADER_CACHE_DIR` when set
/// ([`crate::shader_cache`]).
pub fn compile(hlsl: &str, entry: &str, profile: &str) -> Result<ID3DBlob, String> {
    let parts: [&[u8]; 4] = [
        b"fxc d3dcompiler_47 O3",
        entry.as_bytes(),
        profile.as_bytes(),
        hlsl.as_bytes(),
    ];
    let code = crate::shader_cache::cached(&parts, || {
        compile_fxc(hlsl, entry, profile).map(|blob| super::blit::blob_bytes(&blob).to_vec())
    })?;
    // SAFETY: the blob is made for `code.len()` bytes and filled before use.
    let blob = unsafe { D3DCreateBlob(code.len()) }
        .map_err(|e| format!("cannot make a blob for compiled code: {e}"))?;
    // SAFETY: the blob holds `code.len()` writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), blob.GetBufferPointer().cast(), code.len())
    };
    Ok(blob)
}

/// [`compile`] with FXC itself.
fn compile_fxc(hlsl: &str, entry: &str, profile: &str) -> Result<ID3DBlob, String> {
    let (entry, profile) = CString::new(entry)
        .ok()
        .zip(CString::new(profile).ok())
        .ok_or("an entry or profile with a NUL in it")?;
    let mut code = None;
    let mut errors = None;
    // SAFETY: the source and names outlive the call; out pointers are to
    // locals.
    let compiled = unsafe {
        D3DCompile(
            hlsl.as_ptr() as *const c_void,
            hlsl.len(),
            PCSTR(c"lowered".as_ptr().cast()),
            None,
            None,
            PCSTR(entry.as_ptr().cast()),
            PCSTR(profile.as_ptr().cast()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    compiled.map_err(|e| {
        let detail = errors.map(|b| blob_text(&b)).unwrap_or_default();
        format!("{e} {detail}")
    })?;
    code.ok_or_else(|| "D3DCompile gave no code".into())
}

/// The highest feature level `device` supports.
pub fn highest_level(device: &ID3D12Device) -> Result<D3D_FEATURE_LEVEL, String> {
    let levels = [
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_12_0,
        D3D_FEATURE_LEVEL_12_1,
    ];
    let mut data = D3D12_FEATURE_DATA_FEATURE_LEVELS {
        NumFeatureLevels: levels.len() as u32,
        pFeatureLevelsRequested: levels.as_ptr(),
        MaxSupportedFeatureLevel: D3D_FEATURE_LEVEL_11_0,
    };
    // SAFETY: `data` and the levels it points to outlive the call.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FEATURE_LEVELS,
            &mut data as *mut _ as *mut c_void,
            std::mem::size_of_val(&data) as u32,
        )
    }
    .map_err(|e| format!("cannot read the feature levels: {e}"))?;
    Ok(data.MaxSupportedFeatureLevel)
}

/// Whether `device` runs shader model 6.0, which DXC's containers need;
/// a runtime that cannot say runs none.
fn shader_model_6(device: &ID3D12Device) -> bool {
    let mut data = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_0,
    };
    // SAFETY: `data` outlives the call.
    let read = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL,
            &mut data as *mut _ as *mut c_void,
            std::mem::size_of_val(&data) as u32,
        )
    };
    read.is_ok() && data.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_0.0
}

/// The root signature of the draw entries: `memory` (t0), one region's
/// dwords raw, so it can be a buffer placed over title memory, and
/// `launch` (t1), whose tail holds that region's header; SRVs in the root
/// for every stage; and each stage's `stops`, a UAV in the root seen by
/// that stage alone, the geometry entry's bound only for a pipeline with a
/// geometry entry: a rectangle list, or a triangle list whose pixel
/// interpolates; the pixel entry's images, a table ([`IMAGE_ROOT`]) of SRVs
/// and, only when that entry `stores` to one, of UAVs after them, as
/// [`compute_root_signature`] has them; `memory1` ([`MEMORY1_ROOT`]), a second region's
/// dwords raw, as `memory`; a mesh draw's `waves` ([`WAVES_ROOT`]),
/// for the vertex stage; and the vertex entry's images
/// ([`VERTEX_IMAGE_ROOT`]): 16 of the 64 dwords a root signature holds.
/// A `wide` one, of a pipeline given a list of regions
/// (`anaconda_memory::DrawPipeline::wide`, docs/shader-draw-form.md §12.4
/// step 93), then has each later region's buffer, `memory2` to `memory7`
/// (t71 to t76, [`DRAW_MEMORY_ROOTS`]), for every stage, and for the vertex
/// stage the one of them it may write, a UAV (u1, [`WRITTEN_ROOT`]), and the
/// commits draws' stops named, for every stage ([`DRAW_LEARNED_ROOTS`]): 33
/// dwords.
pub fn root_signature(
    device: &ID3D12Device,
    wide: bool,
    stores: bool,
) -> Result<ID3D12RootSignature, String> {
    let parameter = |kind, register, visibility| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: visibility,
    };
    let (srv, uav) = (D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV);
    let images = &[image_ranges(), writable_image_ranges()];
    let learned = [learned_views(DRAWS_LEARNED)];
    // In the order of MEMORY_ROOT, LAUNCH_ROOT, VERTEX_STOPS_ROOT,
    // PIXEL_STOPS_ROOT, GEOMETRY_STOPS_ROOT, IMAGE_ROOT, MEMORY1_ROOT,
    // WAVES_ROOT and VERTEX_IMAGE_ROOT.
    let mut parameters = vec![
        parameter(srv, 0, D3D12_SHADER_VISIBILITY_ALL),
        parameter(srv, 1, D3D12_SHADER_VISIBILITY_ALL),
        parameter(uav, VERTEX_STOPS.into(), D3D12_SHADER_VISIBILITY_VERTEX),
        parameter(uav, PIXEL_STOPS.into(), D3D12_SHADER_VISIBILITY_PIXEL),
        parameter(uav, GEOMETRY_STOPS.into(), D3D12_SHADER_VISIBILITY_GEOMETRY),
        image_table(
            images[..1 + usize::from(stores)].as_flattened(),
            D3D12_SHADER_VISIBILITY_PIXEL,
        ),
        parameter(srv, MEMORY1_REGISTER.into(), D3D12_SHADER_VISIBILITY_ALL),
        parameter(srv, WAVES_REGISTER.into(), D3D12_SHADER_VISIBILITY_VERTEX),
        image_table(&images[0], D3D12_SHADER_VISIBILITY_VERTEX),
    ];
    if wide {
        for (n, &register) in READ_MEMORY_REGISTERS.iter().enumerate().skip(2) {
            assert_eq!(parameters.len(), DRAW_MEMORY_ROOTS[n] as usize);
            parameters.push(descriptor_parameter(srv, register));
        }
        assert_eq!(parameters.len(), WRITTEN_ROOT as usize);
        let (written, vertex) = (WRITTEN_REGISTER.into(), D3D12_SHADER_VISIBILITY_VERTEX);
        parameters.push(parameter(uav, written, vertex));
        assert_eq!(parameters.len(), DRAW_LEARNED_ROOTS[0] as usize);
        parameters.extend(learned_parameters(&learned));
    }
    root_signature_of(device, &parameters, "draw root signature")
}

/// The root signature of the wave form's compute entries
/// (`anaconda_shader::Lowered::hlsl`) but a mesh pass's
/// ([`mesh_root_signature`]): `waves` (u0, [`COMPUTE_WAVES_ROOT`]),
/// `memory` (t0) and `launch` (t1), the images' table
/// ([`COMPUTE_IMAGE_ROOT`]) and `memory1` (t3),
/// then a compute program's writable `memory` and `memory1` (u1, u2),
/// `stops` (u3) and writable `memory2` (u4), a compute entry's
/// `shape_rows` and `shape_args` (t5, t6) when its shape tables are read
/// from a buffer, each seen by every stage, as a compute root signature's
/// are: 21 of the 64 dwords a root signature holds. For a compute entry
/// given more than three of its `regions` (a wide one,
/// `anaconda_shader::lower_compute_wide`), then each later region's
/// writable buffer, `memory3` to `memory7` (u5 to u9,
/// [`COMPUTE_WRITABLE_MEMORY_ROOTS`]), and with all eight the table of its
/// learned commits ([`COMPUTE_LEARNED_ROOT`]), of which only those a
/// dispatch is given are views: 32 dwords.
///
/// The table holds the images an entry reads, and after them, only when
/// it `stores`, those it stores to: binding tier 2 wants every
/// unordered-access view a signature declares bound, and an entry that
/// names no image binds no table.
///
/// Panics when `regions` is not [`COMPUTE_REGIONS_FIRST`] to
/// [`COMPUTE_REGIONS`].
pub fn compute_root_signature(
    device: &ID3D12Device,
    regions: usize,
    stores: bool,
) -> Result<ID3D12RootSignature, String> {
    assert!(
        (COMPUTE_REGIONS_FIRST..=COMPUTE_REGIONS).contains(&regions),
        "a compute entry of {regions} regions"
    );
    let parameter = descriptor_parameter;
    let (srv, uav) = (D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV);
    let ranges = [image_ranges(), writable_image_ranges()];
    // Then in the order of COMPUTE_WRITABLE_MEMORY_ROOT,
    // COMPUTE_WRITABLE_MEMORY1_ROOT, COMPUTE_STOPS_ROOT,
    // COMPUTE_WRITABLE_MEMORY2_ROOT, COMPUTE_SHAPE_ROWS_ROOT and
    // COMPUTE_SHAPE_ARGS_ROOT, then the later regions' a wide entry is
    // given (COMPUTE_WRITABLE_MEMORY_ROOTS).
    let mut parameters = wave_parameters(ranges[..1 + usize::from(stores)].as_flattened());
    parameters.extend([
        parameter(uav, WRITABLE_MEMORY_REGISTER),
        parameter(uav, WRITABLE_MEMORY1_REGISTER),
        parameter(uav, COMPUTE_STOPS),
        parameter(uav, WRITABLE_MEMORY2_REGISTER),
        parameter(srv, SHAPE_ROWS_REGISTER),
        parameter(srv, SHAPE_ARGS_REGISTER),
    ]);
    let later = WRITABLE_MEMORY_REGISTERS.iter().enumerate().take(regions);
    for (n, &register) in later.skip(COMPUTE_REGIONS_FIRST) {
        assert_eq!(parameters.len(), COMPUTE_WRITABLE_MEMORY_ROOTS[n] as usize);
        parameters.push(parameter(uav, register));
    }
    let learned = [learned_views(COMPUTE_LEARNED)];
    if regions == COMPUTE_REGIONS {
        assert_eq!(parameters.len(), COMPUTE_LEARNED_ROOT as usize);
        parameters.push(image_table(&learned, D3D12_SHADER_VISIBILITY_ALL));
    }
    root_signature_of(device, &parameters, "compute root signature")
}

/// The root signature of a mesh pass's compute entry
/// (`anaconda_shader::Lowered::mesh_waves` of
/// `anaconda_shader::lower_mesh`): the first five parameters of
/// [`compute_root_signature`], then the buffer of each region after the
/// second, `memory2` to `memory7` (t71 to t76, after the images',
/// [`MESH_MEMORY_ROOTS`]), all read only (docs/shader-draw-form.md §12.4
/// step 86), and what an entry that learns reads and writes besides
/// ([`MESH_LEARNED_ROOTS`], [`MESH_STOPS_ROOT`], step 134): 26 of the 64 dwords
/// a root signature holds.
pub fn mesh_root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature, String> {
    let images = image_ranges();
    let learned = [learned_views(DRAWS_LEARNED)];
    let mut parameters = wave_parameters(&images);
    for (n, &register) in READ_MEMORY_REGISTERS.iter().enumerate().skip(2) {
        assert_eq!(parameters.len(), MESH_MEMORY_ROOTS[n] as usize);
        parameters.push(descriptor_parameter(
            D3D12_ROOT_PARAMETER_TYPE_SRV,
            register,
        ));
    }
    assert_eq!(parameters.len(), MESH_LEARNED_ROOTS[0] as usize);
    parameters.extend(learned_parameters(&learned));
    assert_eq!(parameters.len(), MESH_STOPS_ROOT as usize);
    parameters.push(descriptor_parameter(
        D3D12_ROOT_PARAMETER_TYPE_UAV,
        COMPUTE_STOPS,
    ));
    root_signature_of(device, &parameters, "mesh waves root signature")
}

/// The views, `most` of them, of a table of learned commits.
fn learned_views(most: usize) -> D3D12_DESCRIPTOR_RANGE {
    D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: most as u32,
        BaseShaderRegister: 0,
        RegisterSpace: LEARNED_SPACE,
        OffsetInDescriptorsFromTableStart: 0,
    }
}

/// The parameters of the commits draws' stops named, in the order of
/// [`DRAW_LEARNED_ROOTS`], seen by every stage; `views` are the table's and
/// must outlive their use.
fn learned_parameters(views: &[D3D12_DESCRIPTOR_RANGE]) -> [D3D12_ROOT_PARAMETER; 2] {
    let list = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: LEARNED_LIST_SPACE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    [image_table(views, D3D12_SHADER_VISIBILITY_ALL), list]
}

/// The parameters every root signature of the wave form starts with, in
/// the order of [`COMPUTE_WAVES_ROOT`], [`COMPUTE_MEMORY_ROOT`],
/// [`COMPUTE_LAUNCH_ROOT`], [`COMPUTE_IMAGE_ROOT`] and
/// [`COMPUTE_MEMORY1_ROOT`]; `images` are the ranges of the images' table
/// and must outlive their use.
fn wave_parameters(images: &[D3D12_DESCRIPTOR_RANGE]) -> Vec<D3D12_ROOT_PARAMETER> {
    let (srv, uav) = (D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV);
    vec![
        descriptor_parameter(uav, 0),
        descriptor_parameter(srv, 0),
        descriptor_parameter(srv, 1),
        image_table(images, D3D12_SHADER_VISIBILITY_ALL),
        descriptor_parameter(srv, MEMORY1_REGISTER),
    ]
}

/// A root descriptor of `kind` at `register`, seen by every stage.
fn descriptor_parameter(kind: D3D12_ROOT_PARAMETER_TYPE, register: u8) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: register.into(),
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// The root signature of `parameters` alone; errors name it as `what`.
fn root_signature_of(
    device: &ID3D12Device,
    parameters: &[D3D12_ROOT_PARAMETER],
    what: &str,
) -> Result<ID3D12RootSignature, String> {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: parameters.len() as u32,
        pParameters: parameters.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    created_root_signature(device, &desc, what)
}

/// The compute pipeline of the compiled `cs` entry over `root`.
pub fn compute_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    cs: &[u8],
) -> Result<ID3D12PipelineState, String> {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // A borrowed pointer: not released when desc drops.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        CS: D3D12_SHADER_BYTECODE {
            // The bytes live until the pipeline is made.
            pShaderBytecode: cs.as_ptr().cast(),
            BytecodeLength: cs.len(),
        },
        ..Default::default()
    };
    // SAFETY: desc and the code it points to outlive the call.
    unsafe { device.CreateComputePipelineState(&desc) }
        .map_err(|e| refused(device, "compute pipeline", &e))
}

/// The SRVs from [`IMAGE_REGISTER`] on of the images an entry reads, and the
/// first of the same descriptors again from [`INTEGER_IMAGE_REGISTER`] on,
/// where it reads one as an image of whole numbers.
fn image_ranges() -> [D3D12_DESCRIPTOR_RANGE; 2] {
    [
        (IMAGE_REGISTER, IMAGES_READ),
        (INTEGER_IMAGE_REGISTER, INTEGER_IMAGES_READ),
    ]
    .map(|(register, images)| D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: images as u32,
        BaseShaderRegister: register.into(),
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    })
}

/// The UAVs from [`WRITABLE_IMAGE_REGISTER`] on of the images a compute or
/// pixel entry stores to, and the same descriptors again from
/// [`WRITABLE_INTEGER_IMAGE_REGISTER`] on: those after [`image_ranges`]' in
/// the table.
fn writable_image_ranges() -> [D3D12_DESCRIPTOR_RANGE; 2] {
    [WRITABLE_IMAGE_REGISTER, WRITABLE_INTEGER_IMAGE_REGISTER].map(|register| {
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: IMAGES_STORED as u32,
            BaseShaderRegister: register.into(),
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: IMAGES_READ as u32,
        }
    })
}

/// A table parameter of `ranges`, which must outlive the parameter's use,
/// seen by `stages`.
fn image_table(
    ranges: &[D3D12_DESCRIPTOR_RANGE],
    stages: D3D12_SHADER_VISIBILITY,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                NumDescriptorRanges: ranges.len() as u32,
                pDescriptorRanges: ranges.as_ptr(),
            },
        },
        ShaderVisibility: stages,
    }
}

/// The root signature `desc` describes, serialized and created on
/// `device`; errors name it as `what`.
pub fn created_root_signature(
    device: &ID3D12Device,
    desc: &D3D12_ROOT_SIGNATURE_DESC,
    what: &str,
) -> Result<ID3D12RootSignature, String> {
    let mut blob = None;
    let mut errors = None;
    // SAFETY: desc and what it points to outlive the call.
    unsafe {
        D3D12SerializeRootSignature(
            desc,
            D3D_ROOT_SIGNATURE_VERSION_1,
            &mut blob,
            Some(&mut errors),
        )
    }
    .map_err(|e| {
        let detail = errors.map(|b| blob_text(&b)).unwrap_or_default();
        format!("cannot serialize the {what}: {e} {detail}")
    })?;
    let blob = blob.ok_or("no root signature blob")?;
    // SAFETY: the blob holds a serialized root signature.
    unsafe { device.CreateRootSignature(0, blob_bytes(&blob)) }
        .map_err(|e| format!("cannot create the {what}: {e}"))
}

/// The console's D16_UNORM_S8_UINT (DirectXTex's
/// `XBOX_DXGI_FORMAT_D16_UNORM_S8_UINT`), which the PC has no format for.
pub const XBOX_D16_UNORM_S8_UINT: u32 = 118;
/// Its views: R16_UNORM_X8_TYPELESS and X16_TYPELESS_G8_UINT.
const XBOX_R16_UNORM_X8_TYPELESS: u32 = 119;
const XBOX_X16_TYPELESS_G8_UINT: u32 = 120;

/// The host format of the title's DXGI `format`: the console's 16-bit
/// depth with stencil and its views as the PC's 24-bit ones, the rest as
/// they are. Only host calls take it; every check compares title formats.
pub fn host_format(format: u32) -> u32 {
    match format {
        XBOX_D16_UNORM_S8_UINT => DXGI_FORMAT_D24_UNORM_S8_UINT.0 as u32,
        XBOX_R16_UNORM_X8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS.0 as u32,
        XBOX_X16_TYPELESS_G8_UINT => DXGI_FORMAT_X24_TYPELESS_G8_UINT.0 as u32,
        other => other,
    }
}

/// `bias`, in units of the title's depth format, in units of the host's
/// (`host_format`): a 16-bit depth's unit is 2^8 of a 24-bit one's.
fn host_depth_bias(bias: i32, depth: DXGI_FORMAT) -> i32 {
    if depth.0 as u32 == XBOX_D16_UNORM_S8_UINT {
        bias.saturating_mul(1 << 8)
    } else {
        bias
    }
}

/// What a pipeline draws to and how.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Targets {
    /// Each render target's format, in order.
    pub formats: Vec<DXGI_FORMAT>,
    /// The depth target's title format; `DXGI_FORMAT_UNKNOWN` for none.
    pub depth: DXGI_FORMAT,
    pub topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    /// Samples a pixel.
    pub samples: u32,
}

/// The pipeline of the compiled `vs`, `gs` (a rectangle list's geometry
/// entry, or an interpolating triangle list's setup entry, if any) and `ps` entries over `root`
/// (no pixel shader with `ps` `None`: depth and stencil only), drawing to `targets` with
/// the title's blend, rasteriser and depth-stencil `state`
/// (docs/shader-draw-form.md §9.9 step 9).
pub fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &[u8],
    gs: Option<&[u8]>,
    ps: Option<&[u8]>,
    targets: &Targets,
    state: &Carried,
) -> Result<ID3D12PipelineState, String> {
    if targets.formats.len() > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize {
        return Err(format!("{} render targets", targets.formats.len()));
    }
    let bytecode = |b: &[u8]| D3D12_SHADER_BYTECODE {
        // The bytes live until the pipeline is made.
        pShaderBytecode: b.as_ptr().cast(),
        BytecodeLength: b.len(),
    };
    let (blend, r, d) = (&state.blend, &state.rasterizer, &state.depth_stencil);
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // A borrowed pointer: not released when desc drops.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: bytecode(vs),
        GS: gs.map(bytecode).unwrap_or_default(),
        PS: ps.map(bytecode).unwrap_or_default(),
        BlendState: D3D12_BLEND_DESC {
            AlphaToCoverageEnable: blend.alpha_to_coverage.into(),
            IndependentBlendEnable: blend.independent.into(),
            RenderTarget: blend.targets.map(target_blend),
        },
        SampleMask: state.sample_mask,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE(r.fill_mode as i32),
            CullMode: D3D12_CULL_MODE(r.cull_mode as i32),
            FrontCounterClockwise: r.front_counter_clockwise.into(),
            DepthBias: host_depth_bias(r.depth_bias, targets.depth),
            DepthBiasClamp: f32::from_bits(r.depth_bias_clamp),
            SlopeScaledDepthBias: f32::from_bits(r.slope_scaled_depth_bias),
            DepthClipEnable: r.depth_clip.into(),
            MultisampleEnable: r.multisample.into(),
            AntialiasedLineEnable: r.antialiased_line.into(),
            ForcedSampleCount: r.forced_sample_count,
            ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE(r.conservative as i32),
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: d.depth.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK(d.depth_write_mask as i32),
            DepthFunc: D3D12_COMPARISON_FUNC(d.depth_function as i32),
            StencilEnable: d.stencil.into(),
            StencilReadMask: d.stencil_read_mask,
            StencilWriteMask: d.stencil_write_mask,
            FrontFace: stencil_ops(&d.front),
            BackFace: stencil_ops(&d.back),
        },
        PrimitiveTopologyType: targets.topology,
        NumRenderTargets: targets.formats.len() as u32,
        DSVFormat: DXGI_FORMAT(host_format(targets.depth.0 as u32) as i32),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: targets.samples.max(1),
            Quality: 0,
        },
        ..Default::default()
    };
    desc.RTVFormats[..targets.formats.len()].copy_from_slice(&targets.formats);
    if d.depth_bounds_test {
        return bounds_tested(device, root, &desc);
    }
    // SAFETY: desc and the blobs it points to outlive the call.
    unsafe { device.CreateGraphicsPipelineState(&desc) }
        .map_err(|e| refused(device, "pipeline", &e))
}

/// Debug-layer messages read back after a refused creation, at most.
const DEBUG_MESSAGES_READ: u64 = 8;

/// Why `device` refused to create `what`: the driver's code, then, when the
/// debug layer runs (the device has an info queue only then), the error
/// messages among its last few, which name the parameter the code does not.
/// Other threads' messages can be among them.
fn refused(device: &ID3D12Device, what: &str, e: &windows::core::Error) -> String {
    let reasons = device
        .cast::<ID3D12InfoQueue>()
        .map(|queue| debug_errors(&queue))
        .unwrap_or_default();
    match reasons.as_slice() {
        [] => format!("cannot create the {what}: {e}"),
        _ => format!(
            "cannot create the {what}: {e}; debug layer: {}",
            reasons.join(" | ")
        ),
    }
}

/// The error and corruption messages among the debug layer's last
/// [`DEBUG_MESSAGES_READ`] stored ones.
fn debug_errors(queue: &ID3D12InfoQueue) -> Vec<String> {
    // SAFETY: queue is live.
    let count = unsafe { queue.GetNumStoredMessages() };
    debug_errors_from(queue, count.saturating_sub(DEBUG_MESSAGES_READ))
}

/// The error and corruption messages the debug layer stored from message
/// `first` on (from [`ID3D12InfoQueue::GetNumStoredMessages`] before the
/// work they are about). Other threads' messages can be among them.
pub(crate) fn debug_errors_from(queue: &ID3D12InfoQueue, first: u64) -> Vec<String> {
    // SAFETY: queue is live.
    let count = unsafe { queue.GetNumStoredMessages() };
    (first..count)
        .filter_map(|index| {
            let mut bytes = 0usize;
            // SAFETY: a null message asks only for its length.
            unsafe { queue.GetMessage(index, None, &mut bytes) }.ok()?;
            // u64 words, so the message header in front is aligned.
            let mut buffer = vec![0u64; bytes.div_ceil(8)];
            let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
            // SAFETY: the buffer holds the `bytes` the first call asked for.
            unsafe { queue.GetMessage(index, Some(message), &mut bytes) }.ok()?;
            // SAFETY: the call filled the header, and its description
            // points into the same buffer, which outlives these reads.
            let message = unsafe { &*message };
            if message.Severity.0 > D3D12_MESSAGE_SEVERITY_ERROR.0 {
                return None;
            }
            // SAFETY: the description is the message's own bytes, as long
            // as it says.
            let text = unsafe {
                std::slice::from_raw_parts(message.pDescription, message.DescriptionByteLength)
            };
            Some(
                String::from_utf8_lossy(text)
                    .trim_end_matches('\0')
                    .to_string(),
            )
        })
        .collect()
}

/// One subobject of a pipeline state stream, aligned as D3D12 reads them.
#[repr(C, align(8))]
struct Subobject<T> {
    kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    inner: T,
}

fn subobject<T>(kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, inner: T) -> Subobject<T> {
    Subobject { kind, inner }
}

/// The pipeline of `desc` with the depth bounds test on, which only a
/// pipeline state stream can ask for: the same state, its depth-stencil
/// state as `D3D12_DEPTH_STENCIL_DESC1`. A device without the test makes
/// none, and the pipeline's draws are refused as not made.
fn bounds_tested(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
) -> Result<ID3D12PipelineState, String> {
    #[repr(C)]
    struct Stream {
        root: Subobject<*mut c_void>,
        vs: Subobject<D3D12_SHADER_BYTECODE>,
        gs: Subobject<D3D12_SHADER_BYTECODE>,
        ps: Subobject<D3D12_SHADER_BYTECODE>,
        blend: Subobject<D3D12_BLEND_DESC>,
        sample_mask: Subobject<u32>,
        rasterizer: Subobject<D3D12_RASTERIZER_DESC>,
        depth_stencil: Subobject<D3D12_DEPTH_STENCIL_DESC1>,
        topology: Subobject<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Subobject<D3D12_RT_FORMAT_ARRAY>,
        depth: Subobject<DXGI_FORMAT>,
        samples: Subobject<DXGI_SAMPLE_DESC>,
    }
    let d = &desc.DepthStencilState;
    let mut stream = Stream {
        root: subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root.as_raw(),
        ),
        vs: subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, desc.VS),
        gs: subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, desc.GS),
        ps: subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, desc.PS),
        blend: subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, desc.BlendState),
        sample_mask: subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
            desc.SampleMask,
        ),
        rasterizer: subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            desc.RasterizerState,
        ),
        depth_stencil: subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: d.DepthEnable,
                DepthWriteMask: d.DepthWriteMask,
                DepthFunc: d.DepthFunc,
                StencilEnable: d.StencilEnable,
                StencilReadMask: d.StencilReadMask,
                StencilWriteMask: d.StencilWriteMask,
                FrontFace: d.FrontFace,
                BackFace: d.BackFace,
                DepthBoundsTestEnable: true.into(),
            },
        ),
        topology: subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            desc.PrimitiveTopologyType,
        ),
        targets: subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_RT_FORMAT_ARRAY {
                RTFormats: desc.RTVFormats,
                NumRenderTargets: desc.NumRenderTargets,
            },
        ),
        depth: subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            desc.DSVFormat,
        ),
        samples: subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            desc.SampleDesc,
        ),
    };
    let streamed: ID3D12Device2 = device
        .cast()
        .map_err(|e| format!("cannot create the depth-bounds pipeline: {e}"))?;
    let stream_desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: std::mem::size_of::<Stream>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
    };
    // SAFETY: the stream, the root signature and the blobs `desc` points
    // to outlive the call.
    unsafe { streamed.CreatePipelineState(&stream_desc) }
        .map_err(|e| refused(device, "depth-bounds pipeline", &e))
}

/// One render target's blend state as D3D12 takes it.
fn target_blend(t: TargetBlend) -> D3D12_RENDER_TARGET_BLEND_DESC {
    D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: t.blend.into(),
        LogicOpEnable: t.logic_op_enable.into(),
        SrcBlend: D3D12_BLEND(t.source as i32),
        DestBlend: D3D12_BLEND(t.destination as i32),
        BlendOp: D3D12_BLEND_OP(t.operation as i32),
        SrcBlendAlpha: D3D12_BLEND(t.source_alpha as i32),
        DestBlendAlpha: D3D12_BLEND(t.destination_alpha as i32),
        BlendOpAlpha: D3D12_BLEND_OP(t.operation_alpha as i32),
        LogicOp: D3D12_LOGIC_OP(t.logic_op as i32),
        RenderTargetWriteMask: t.write_mask,
    }
}

/// One face's stencil operations as D3D12 takes them.
fn stencil_ops(ops: &StencilOps) -> D3D12_DEPTH_STENCILOP_DESC {
    D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP(ops.fail as i32),
        StencilDepthFailOp: D3D12_STENCIL_OP(ops.depth_fail as i32),
        StencilPassOp: D3D12_STENCIL_OP(ops.pass as i32),
        StencilFunc: D3D12_COMPARISON_FUNC(ops.function as i32),
    }
}

/// An entry's compiled code, or the compiler's refusal.
type Code = Result<Vec<u8>, String>;

/// A draw entry's compiled code as [`DrawPipelines`] keeps it: shared, not
/// copied, by every pipeline made from it (docs/shader-draw-form.md §12.4
/// step 67.13). Empty in `compiled` once moved to the [`CodeStore`]: no
/// compile gives empty code.
type Blob = Result<Arc<[u8]>, String>;

/// A compiled entry's key: its text and profile.
type EntryKey = (TextId, &'static str);

/// An entry being compiled aside (and, for a mesh pipeline's waves, made
/// a compute state), or a graphics state being made aside, with whether
/// its job is over and its urgent mark, or done.
enum Compile<T = Code> {
    Aside(Receiver<T>, JobOver, Urgent),
    Done(T),
}

impl<T> Compile<T> {
    /// Its job's urgent mark while it is aside.
    fn urgent(&self) -> Option<&Urgent> {
        match self {
            Compile::Aside(_, _, urgent) => Some(urgent),
            Compile::Done(_) => None,
        }
    }
}

impl<U: Clone> Compile<Result<U, String>> {
    /// What the job came to, kept once taken: with `wait`, made now by
    /// `in_line` if the job is not over (not in line behind the workers'
    /// other jobs; the worker's answer is dropped); else None while it
    /// runs, with whether its job is over added to `waiting`.
    fn answer(
        &mut self,
        wait: bool,
        waiting: &mut Vec<JobOver>,
        in_line: impl FnOnce() -> Result<U, String>,
    ) -> Option<Result<U, String>> {
        if let Compile::Aside(done, over, _) = self {
            let answer = match wait {
                true => done.try_recv().unwrap_or_else(|_| in_line()),
                false => match done.try_recv() {
                    Ok(answer) => answer,
                    Err(TryRecvError::Empty) => {
                        waiting.push(over.clone());
                        return None;
                    }
                    Err(TryRecvError::Disconnected) => Err("the compile worker stopped".into()),
                },
            };
            *self = Compile::Done(answer);
        }
        match self {
            Compile::Done(answer) => Some(answer.clone()),
            Compile::Aside(..) => unreachable!("done above"),
        }
    }
}

/// What a description's pipeline came to: its number here or why it has
/// none, or the key it is made from once its entries are compiled aside,
/// with whether each job it waits on is over: its entries', then its
/// state's when a worker makes that too. It is tried again only once one of
/// its own jobs is over, so its draws are refused without copying or
/// hashing its entries' text at every other job's finish.
enum Described {
    Made(Result<usize, String>),
    Aside(Box<(PipelineKey, Texts)>, Vec<JobOver>),
}

/// The wanted descriptions [`DrawPipelines::finish_wanted`] looks at, at
/// most, in one call: a bounded scan at each execute.
const WANTED_LOOKED_AT: usize = 8;

/// The refusal a [`Descriptions::make`] callback gives for a pipeline
/// whose entries are still compiling aside, or its state being made there:
/// never a compiler's message.
const COMPILING: &str = "\0compiling aside";

/// What a draw pipeline is made from: the vertex, geometry and pixel
/// entries' HLSL (no pixel entry for a pipeline with no pixel shader), the
/// target formats, the depth format, topology and samples, the title's
/// state, a mesh pipeline's compute entry's HLSL, and of its root signature,
/// whether it is the wide one (`anaconda_memory::DrawPipeline::wide`) and
/// whether its pixel entry stores to an image, which the texts decide. Each
/// text by its id:
/// the key holds no text (docs/shader-draw-form.md §12.4 step 66).
type PipelineKey = (
    TextId,
    Option<TextId>,
    Option<TextId>,
    Vec<u32>,
    [u32; 3],
    Carried,
    Option<TextId>,
    [bool; 2],
);

/// The texts of a [`PipelineKey`], held beside it while its entries
/// compile: vertex, geometry, pixel and waves.
type Texts = [Option<Arc<ShaderText>>; 4];

/// The refusal of an entry whose text is gone before it was compiled: a
/// text is released only once its entry is compiled, so this is a bug or
/// a text dropped for the bound whose lowering again failed
/// (`Hatch::DrawTextLost`).
const TEXT_DROPPED: &str = "the entry's text was dropped before it was compiled, or dropped for \
     the bound and not lowered again";

/// What a refusal's facts say for the parameters of an entry whose text
/// was already released, its entry compiled for another pipeline.
const TEXT_RELEASED: &str = "text released";

/// Where an entry's text is read when it must be compiled.
#[derive(Clone, Copy)]
enum Source<'a> {
    /// A draw entry's, shared and released once compiled.
    Shared(&'a Arc<ShaderText>),
    /// A compute entry's, the caller's own.
    Here(&'a str),
}

impl Source<'_> {
    /// The text's id.
    fn id(self) -> TextId {
        match self {
            Source::Shared(text) => text.id(),
            Source::Here(text) => TextId::of(text),
        }
    }

    /// What `read` makes of the text; `None` once it was released.
    fn read<R>(self, read: impl FnOnce(&str) -> R) -> Option<R> {
        match self {
            Source::Shared(text) => text.text().map(|text| read(&text)),
            Source::Here(text) => Some(read(text)),
        }
    }
}

/// A made pipeline: the graphics pipeline, and a mesh pipeline's compute
/// pipeline of its waves.
type Made = (ID3D12PipelineState, Option<ID3D12PipelineState>);

/// What making a pipeline's graphics state came to: it, with the waves'
/// that was made before, and the driver's time; or the driver's refusal.
type StateMade = Result<(Made, Duration), String>;

/// The root signatures of one number of regions: of an entry that stores to
/// no image, then of one that does ([`compute_root_signature`],
/// [`root_signature`]).
type Roots = [ID3D12RootSignature; 2];

/// The draw pipelines a run has made, each made once: the entries compiled
/// once each, over one of four root signatures.
pub struct DrawPipelines {
    device: ID3D12Device,
    /// The root signatures of a pipeline whose entries read two regions, or
    /// why the device makes no draw pipelines.
    roots: Result<Roots, String>,
    /// Those of a pipeline given a list of regions ([`root_signature`]).
    wide_roots: Result<Roots, String>,
    /// The compute root signature of mesh pipelines' waves, or why the
    /// device makes no mesh pipelines.
    mesh_root: Result<ID3D12RootSignature, String>,
    /// The compute root signatures of compute entries of three regions, or
    /// why the device makes none.
    compute_roots: Result<Roots, String>,
    /// The compute root signatures of wide compute entries
    /// ([`COMPUTE_REGIONS`] regions), or why the device has none.
    compute_roots_wide: Result<Roots, String>,
    /// Each entry compiled, or the compiler's refusal, so a refused entry
    /// many pipelines share is compiled once; or being compiled aside.
    /// With each, whether DXC compiles it.
    compiled: HashMap<EntryKey, (Compile<Blob>, bool)>,
    /// The compiled code of `compiled`'s entries, under
    /// `ANACONDA_COMPILED_CODE_MIB` in memory, the rest spilled
    /// (docs/shader-draw-form.md §12.4 step 67.13).
    code: CodeStore<EntryKey>,
    /// The draw entries compiling aside, with their texts, in the order
    /// [`next_execute`](DrawPipelines::next_execute) looks at them: one
    /// over whose pipeline is never asked for again has its code moved to
    /// `code` and its text released all the same.
    aside_draws: VecDeque<(EntryKey, Arc<ShaderText>)>,
    /// Each mesh pipeline's waves entry, by its text: its compute state,
    /// or why it has none; or being compiled and made on a worker
    /// ([`waves`](DrawPipelines::waves), §12.4 step 55).
    waves: HashMap<TextId, Compile<ComputeState>>,
    /// Each graphics state a worker makes or was refused
    /// ([`finish_entries`](DrawPipelines::finish_entries), §12.4 step 105),
    /// so the descriptions of one key wait for one job and are given its
    /// one refusal; one made goes to `pipelines`.
    states: HashMap<PipelineKey, Compile<StateMade>>,
    /// Whether [`described`](DrawPipelines::described) compiles new entries
    /// aside and refuses their draws until done, instead of waiting.
    aside: bool,
    made: HashMap<PipelineKey, usize>,
    /// Each pipeline by number, `None` once let go past
    /// `ANACONDA_PIPELINES_KEPT`, with the key it is made again from.
    pipelines: Vec<(Option<Made>, PipelineKey)>,
    /// When each pipeline kept was last asked for: which to let go.
    kept: PipelinesKept,
    /// The executes seen ([`finish_wanted`](DrawPipelines::finish_wanted)).
    execute: u64,
    /// What the host's own caches did (step 67.13).
    caches: HostCaches,
    /// Each api description number asked for, and the number of its
    /// pipeline here or why it was not made, so a refused one is asked
    /// for and logged once.
    described: HashMap<usize, Described>,
    /// What each description asked for says of its draws, kept when it
    /// was first asked for.
    facts: HashMap<usize, DrawFacts>,
    /// Each compute program asked for ([`compute`](DrawPipelines::compute)):
    /// its pipeline, or why it has none, or its entry compiling aside.
    computes: HashMap<usize, Computed>,
    /// The pipeline state of each compute entry's text, shared by the
    /// programs whose entries are the same.
    compute_states: Arc<OncePerText<ComputeState>>,
    /// Each compute program a dispatch of which wanted more regions than
    /// its entry has, with its wide entry ([`widen`](DrawPipelines::widen),
    /// §12.4 step 46). Keyed by program, not by text.
    // shortcut: two programs of one text each compile their own wide entry; share them through OncePerText once a run shows such a pair widened.
    wide: HashMap<usize, Wide>,
    /// The compute programs marked urgent ([`urgent_compute`](DrawPipelines::urgent_compute))
    /// and the tier each was raised to, so a wide entry started after the
    /// mark gets that tier too.
    urgent_programs: HashMap<usize, Tier>,
    /// Whether a wide entry's job stays in its program's tier, not
    /// [`Tier::Wide`] (`ANACONDA_WIDE_ENTRY_NOT_FIRST`, §12.4 step 56).
    wide_not_first: bool,
    /// The wide entries found made, each from when its program was
    /// widened to the first dispatch that found it made (step 56).
    wide_made: StageTime,
    /// Whether the two mesh tiers are stored as [`Tier::Urgent`]: true
    /// (the default) unless [`mesh_tiers`](DrawPipelines::mesh_tiers)
    /// turned them on (`ANACONDA_MESH_TIERS`, §12.4 step 51).
    tiers_as_urgent: bool,
    /// Each description raised to [`Tier::MeshRefused`] and not made or
    /// refused yet, with when it was first raised (step 51).
    wanted_at: HashMap<usize, Instant>,
    /// The descriptions of `wanted_at` in the order
    /// [`finish_wanted`](DrawPipelines::finish_wanted) looks at them,
    /// rotating (§12.4 step 59).
    wanted_order: VecDeque<usize>,
    /// Descriptions ever raised to [`Tier::MeshRefused`] while aside.
    wanted: usize,
    /// The waits of those made, from their first refusal.
    wanted_made: StageTime,
    /// Compute programs and descriptions whose compile an urgent mark
    /// started, not a dispatch or draw.
    started_by_mark: u64,
    /// Urgent marks that flagged an entry still compiling aside.
    flagged: u64,
    /// The bytes the keys of `made` and of the descriptions aside hold
    /// (their formats: the texts are shared and counted by
    /// [`anaconda_memory::shader_text_bytes`]), kept as they change.
    key_bytes: KeyBytes,
    /// Programs and descriptions logged with no host pipeline.
    not_made: u64,
    /// The graphics pipeline states made, on the calling thread (the
    /// replay thread in a run) or on a compile worker
    /// ([`finish`](DrawPipelines::finish)).
    draw_driver: StageTime,
    /// Each create on the calling thread: the graphics states made there,
    /// and a waves state made in line (§12.4 step 53). After a slow one no
    /// new state is made there unless it is waited for (§12.4 step 105).
    calling_creates: CallingCreates,
}

/// The targets of a pipeline key's `formats` and depth format, topology
/// and samples, as D3D12 takes them.
fn targets_of(formats: &[u32], [depth, topology, samples]: [u32; 3]) -> Targets {
    Targets {
        formats: formats.iter().map(|&f| DXGI_FORMAT(f as i32)).collect(),
        depth: DXGI_FORMAT(depth as i32),
        topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE(topology as i32),
        samples,
    }
}

/// The value of the MiB switch `name`, in bytes, `default` MiB for 0 or
/// when the switches do not read (the host refused them at its start).
fn switch_bound(name: &str, default: u64) -> usize {
    let mib = anaconda_switch::Switches::from_env().map_or(0, |s| s.count(name));
    mib_bound(mib, default)
}

/// The host graphics pipeline states kept (`ANACONDA_PIPELINES_KEPT`).
fn pipelines_kept() -> usize {
    let asked = anaconda_switch::Switches::from_env().map_or(0, |s| s.count(PIPELINES_KEPT_SWITCH));
    let kept = if asked == 0 {
        PIPELINES_KEPT_DEFAULT
    } else {
        asked
    };
    usize::try_from(kept).unwrap_or(usize::MAX)
}

/// The bytes `key` holds beyond its fixed size: its formats.
fn key_bytes(key: &PipelineKey) -> usize {
    std::mem::size_of_val(&key.3[..])
}

/// What a compute program's dispatches need besides its pipeline (compute
/// replay plan C4): `anaconda_memory::ComputeProgram` without its HLSL.
pub struct ComputeFacts {
    /// Which root arguments fill the launch SGPRs; the group's numbers go
    /// in the SGPRs from `s[launch.user_sgprs]`.
    pub launch: StageMap,
    /// The descriptor table slots its launch rows name, root parameter and
    /// slot, once each: where a dispatch's buffers are read from.
    pub table_slots: Vec<(u8, u16)>,
    /// The images it reads, then those it stores to, the same in its wide
    /// entry (`anaconda_memory::ComputeProgram::images`).
    pub images: Vec<ImageUse>,
    /// The program's dwords, surveyed for [`ComputeFacts::non_buffer_slots`].
    pub program: Vec<u32>,
    /// The survey's slots once made: none until a dispatch needs it.
    pub surveyed: OnceLock<Vec<(u8, u16)>>,
    /// Dwords of one wave's state.
    pub wave_dwords: usize,
    /// The waves of a group, each with its own state (§12.4 step 35).
    pub waves_a_group: usize,
    /// What each slot of the entry's `stops` buffer counts, as a draw's
    /// vertex names are kept; the second list is empty.
    pub stop_names: Arc<[Vec<String>; 2]>,
    /// The slots of the `stops` buffer that count a load not given, the
    /// same in its wide entry (`anaconda_shader::not_given_stop_slots`,
    /// docs/shader-draw-form.md §12.4 step 56).
    pub not_given_stops: Arc<[usize]>,
    /// The program's shape tables on the GPU, when its entry reads them
    /// from buffers (§12.4 step 36). Kept per program, not per text: two
    /// programs of one text share a pipeline state, each with its tables.
    pub tables: Option<ShapeTableBuffer>,
    /// Whether the owner named it for evidence
    /// (`anaconda_memory::ComputeProgram::dumped`, §12.4 step 41).
    pub dumped: bool,
    /// What its entry assumes (`anaconda_memory::ComputeProgram::assumes`),
    /// the same in its wide entry.
    pub assumes: MadeDispatch,
    /// The form of a group its entry was made for
    /// (`anaconda_memory::ComputeProgram::group`): its wide entry is made
    /// for the same (§12.4 step 46).
    pub group: GroupForm,
    /// The step limit its entry was lowered with
    /// (`anaconda_memory::ComputeProgram::step_limit`): its wide entry is
    /// lowered with the same (§12.4 step 61).
    pub step_limit: u32,
    /// Its entry's length and whether DXC compiles it: its wide entry's
    /// rank in the compile queue.
    /// The wide text is about 3.6 KB longer, so a default entry just
    /// under `ANACONDA_DXC_LEAST_BYTES` gets a wide one DXC compiles that
    /// is queued and counted as an FXC job of the default length.
    pub rank: (usize, bool),
}

/// A compute program's shape tables on the GPU
/// (`anaconda_shader::Lowered::shape_image`): one buffer, the rows then
/// the arguments, and the counts of each.
#[derive(Clone)]
pub struct ShapeTableBuffer {
    buffer: ID3D12Resource,
    /// The rows, then the arguments.
    counts: [usize; 2],
}

impl ShapeTableBuffer {
    /// The image `image`, whose first `rows` rows of two dwords are
    /// `shape_rows` and the rest `shape_args`, uploaded once to `device`.
    // shortcut: an upload heap, read by the GPU from system memory at every step; move to a default heap with one copy if a program made in both forms dispatches slower.
    pub fn new(device: &ID3D12Device, image: &[u32], rows: usize) -> Result<Self, String> {
        let args = image
            .len()
            .checked_sub(SHAPE_ROW_DWORDS * rows)
            .ok_or_else(|| format!("an image of {} dwords for {rows} rows", image.len()))?;
        Ok(ShapeTableBuffer {
            buffer: uploaded(device, image)?,
            counts: [rows, args],
        })
    }

    /// The rows and arguments the buffer holds.
    pub fn counts(&self) -> [usize; 2] {
        self.counts
    }

    /// Binds the tables at [`COMPUTE_SHAPE_ROWS_ROOT`] and
    /// [`COMPUTE_SHAPE_ARGS_ROOT`] of the compute root signature, set on
    /// `list` before. An entry with no arguments declares no `shape_args`:
    /// the rows are bound there too, inside the buffer.
    ///
    /// # Safety
    ///
    /// `list` is open, and the buffer is kept until the GPU has run it.
    pub unsafe fn bind(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: a live buffer, by the caller's promise.
        let rows = unsafe { self.buffer.GetGPUVirtualAddress() };
        let [row_count, args] = self.counts;
        let args_at = if args == 0 {
            rows
        } else {
            rows + (SHAPE_ROW_DWORDS * row_count * std::mem::size_of::<u32>()) as u64
        };
        // SAFETY: as above.
        unsafe {
            list.SetComputeRootShaderResourceView(COMPUTE_SHAPE_ROWS_ROOT, rows);
            list.SetComputeRootShaderResourceView(COMPUTE_SHAPE_ARGS_ROOT, args_at);
        }
    }
}

/// The dwords of a `shape_rows` row: its shape and its first argument.
const SHAPE_ROW_DWORDS: usize = 2;

impl ComputeFacts {
    /// Its entry's one of `roots`.
    fn root(&self, roots: &Roots) -> ID3D12RootSignature {
        let stores = self.images.iter().any(|image| image.stored);
        roots[usize::from(stores)].clone()
    }

    /// The rows and arguments of the program's shape tables in buffers,
    /// both 0 for none.
    fn table_counts(&self) -> [usize; 2] {
        self.tables
            .as_ref()
            .map_or([0, 0], ShapeTableBuffer::counts)
    }

    /// The slots of `table_slots` the program never reads a buffer
    /// descriptor from (`anaconda_shader::container::non_buffer_slots`),
    /// passed over whatever they hold: surveyed at the first call, kept
    /// for the rest.
    pub fn non_buffer_slots(&self) -> &[(u8, u16)] {
        self.surveyed.get_or_init(|| {
            anaconda_shader::container::non_buffer_slots(
                &self.program,
                self.group.wave,
                &self.launch,
                &self.table_slots,
            )
        })
    }
}

/// A compute program's pipeline state and what its dispatches need
/// besides.
type ComputeMade = (ID3D12PipelineState, Arc<ComputeFacts>);

/// What a compute program's job gives ([`compute_made`]): its entry's
/// pipeline state, which another program's job may still be making, and
/// what its dispatches need besides.
type ComputeLowered = (TextSlot<ComputeState>, Arc<ComputeFacts>);

/// What a compute program's host pipeline came to.
enum Computed {
    /// Made, or not (logged once).
    Made(Result<ComputeMade, ()>),
    /// Being lowered, compiled and made on a worker, in one job
    /// ([`compute_made`]), with the job's mark.
    Aside(Receiver<Result<ComputeLowered, String>>, Urgent),
    /// Lowered, its state being made by the job of another program whose
    /// entry has the same text.
    Twin(ComputeLowered),
}

/// A compute entry's pipeline state, or why it has none.
type ComputeState = Result<ID3D12PipelineState, String>;

/// A wide entry's pipeline state with whether DXC compiled it, so that it
/// reads learned commits ([`Pipeline::reads_learned`]), or why it has none.
type WideState = Result<(ID3D12PipelineState, bool), String>;

/// A compute program's wide entry ([`DrawPipelines::widen`]).
enum Wide {
    /// Being lowered, compiled and made on a worker, with its job's mark
    /// and when it was asked for.
    Compiling(Receiver<WideState>, Urgent, Instant),
    /// What it was made into, or none (logged once).
    Made(Option<(ID3D12PipelineState, bool)>),
}

impl DrawPipelines {
    /// None yet, on `device`.
    pub fn new(device: ID3D12Device) -> DrawPipelines {
        let roots_of = |wide| -> Result<Roots, String> {
            let root = |stores| root_signature(&device, wide, stores);
            Ok([root(false)?, root(true)?])
        };
        let roots = highest_level(&device).and_then(|level| {
            if level.0 < LEAST_LEVEL.0 {
                return Err(format!(
                    "the device's highest feature level is {:#x}; the draw entries need {:#x}",
                    level.0, LEAST_LEVEL.0
                ));
            }
            roots_of(false)
        });
        let wide_roots = match &roots {
            Ok(_) => roots_of(true),
            Err(e) => Err(e.clone()),
        };
        let mesh_root = match &roots {
            Ok(_) => mesh_root_signature(&device),
            Err(e) => Err(e.clone()),
        };
        let compute_roots_of = |regions| -> Result<Roots, String> {
            roots.as_ref().map_err(Clone::clone)?;
            let root = |stores| compute_root_signature(&device, regions, stores);
            Ok([root(false)?, root(true)?])
        };
        let compute_roots = compute_roots_of(COMPUTE_REGIONS_FIRST);
        let compute_roots_wide = compute_roots_of(COMPUTE_REGIONS);
        // Said once here: `widen` refuses every dispatch that wants it.
        if let (Ok(_), Err(e)) = (&compute_roots, &compute_roots_wide) {
            eprintln!(
                "[graphics] the {COMPUTE_REGIONS}-region compute root signature: {e}; no program gets a wide entry"
            );
        }
        if !shader_model_6(&device) {
            eprintln!(
                "[graphics] the device has no shader model 6.0: entries compiled by DXC (ANACONDA_DXC_LEAST_BYTES) will get no pipeline"
            );
        }
        DrawPipelines {
            device,
            roots,
            wide_roots,
            mesh_root,
            compute_roots,
            compute_roots_wide,
            compiled: HashMap::new(),
            code: CodeStore::new(switch_bound(
                COMPILED_CODE_SWITCH,
                COMPILED_CODE_MIB_DEFAULT,
            )),
            aside_draws: VecDeque::new(),
            waves: HashMap::new(),
            states: HashMap::new(),
            aside: false,
            made: HashMap::new(),
            pipelines: Vec::new(),
            kept: PipelinesKept::new(pipelines_kept()),
            execute: 0,
            caches: HostCaches::default(),
            described: HashMap::new(),
            facts: HashMap::new(),
            computes: HashMap::new(),
            compute_states: Arc::default(),
            wide: HashMap::new(),
            urgent_programs: HashMap::new(),
            wide_not_first: false,
            wide_made: StageTime::default(),
            tiers_as_urgent: true,
            wanted_at: HashMap::new(),
            wanted_order: VecDeque::new(),
            wanted: 0,
            wanted_made: StageTime::default(),
            started_by_mark: 0,
            flagged: 0,
            key_bytes: KeyBytes::default(),
            not_made: 0,
            draw_driver: StageTime::default(),
            calling_creates: CallingCreates::default(),
        }
    }

    /// What the pipelines came to so far, for the run's measure line,
    /// with how many of `indirect_stale`, the compute programs refused for
    /// stale indirect arguments, and of `mesh_stale`, the mesh pipeline
    /// descriptions drawn from stale arguments, were never asked for here:
    /// no entry of theirs is queued or made. Walks those sets. The count
    /// of marks is the replay's, left 0.
    pub fn counts(
        &self,
        indirect_stale: &HashSet<usize>,
        mesh_stale: &HashSet<usize>,
    ) -> PipelineCounts {
        let never_asked = |program: &&usize| !self.computes.contains_key(program);
        let never_described = |description: &&usize| !self.described.contains_key(description);
        let now = Instant::now();
        PipelineCounts {
            not_made: self.not_made,
            draw_driver: self.draw_driver,
            calling_creates: self.calling_creates,
            never_queued_programs: indirect_stale.iter().filter(never_asked).count(),
            never_queued_descriptions: mesh_stale.iter().filter(never_described).count(),
            marked: 0,
            flagged: self.flagged,
            started_by_mark: self.started_by_mark,
            widened: self.wide.len(),
            wide_made: self.wide_made,
            wanted: self.wanted,
            wanted_made: self.wanted_made,
            wanted_waiting: self.wanted_at.len(),
            wanted_longest_waiting: self
                .wanted_at
                .values()
                .map(|at| now.saturating_duration_since(*at))
                .max()
                .unwrap_or_default(),
        }
    }

    /// Keeps the two mesh tiers of docs/shader-draw-form.md §12.4 step 51
    /// above [`Tier::Urgent`] from now (`ANACONDA_MESH_TIERS`). Until
    /// then both are stored as `Urgent`; the wanted mesh pipeline
    /// counters and lines count either way, and the queue's wanted count
    /// reads 0 while no job is stored in a mesh tier.
    pub fn mesh_tiers(&mut self) {
        self.tiers_as_urgent = false;
    }

    /// Leaves a wide entry's job in its program's tier, not
    /// [`Tier::Wide`], as before docs/shader-draw-form.md §12.4 step 56
    /// (`ANACONDA_WIDE_ENTRY_NOT_FIRST`), to compare against.
    pub fn wide_entry_not_first(&mut self) {
        self.wide_not_first = true;
    }

    /// `tier` as stored in a job's mark: a mesh tier as urgent unless the
    /// mesh tiers are on.
    fn stored(&self, tier: Tier) -> Tier {
        if self.tiers_as_urgent {
            tier.as_urgent()
        } else {
            tier
        }
    }

    /// Starts compute program `program`'s pipeline if it is new, as its
    /// first dispatch would ([`compute`](DrawPipelines::compute)), and
    /// raises its entry to `tier` while it compiles aside: a mesh draw
    /// waits on it (§12.4 steps 39 and 51). What it comes to is not this
    /// call's: a refusal here is no dispatch's. Nothing without
    /// [`compile_aside`](DrawPipelines::compile_aside), where it would
    /// compile on the calling thread.
    pub fn urgent_compute(&mut self, program: usize, tier: Tier, descriptions: &dyn Descriptions) {
        if !self.aside {
            return;
        }
        let tier = self.stored(tier);
        let new = !self.computes.contains_key(&program);
        let kept = self.urgent_programs.entry(program).or_insert(tier);
        *kept = (*kept).min(tier);
        let _ = self.compute(program, descriptions);
        if let Some(Computed::Aside(_, urgent)) = self.computes.get(&program) {
            urgent.raise(tier);
            self.flagged += 1;
            self.started_by_mark += u64::from(new);
        }
        // A wide entry compiling: the mesh draw may wait on it too.
        if let Some(Wide::Compiling(_, urgent, _)) = self.wide.get(&program) {
            urgent.raise(tier);
            self.flagged += 1;
        }
    }

    /// Starts description `description`'s pipeline if it is new, as its
    /// first draw would ([`described`](DrawPipelines::described)), and
    /// raises each of its entries still compiling aside to `tier`: a draw
    /// or mesh draw of it waits on them (§12.4 steps 39, 51 and 70). Raised to
    /// [`Tier::MeshRefused`] while aside, it is wanted: logged now, and
    /// again when made ([`note_made`](DrawPipelines::note_made)). As
    /// [`urgent_compute`](DrawPipelines::urgent_compute): the result is
    /// not kept, and nothing without compiling aside.
    pub fn urgent_described(
        &mut self,
        description: usize,
        tier: Tier,
        descriptions: &dyn Descriptions,
    ) {
        if !self.aside {
            return;
        }
        let stored = self.stored(tier);
        let new = !self.described.contains_key(&description);
        let _ = self.described(description, descriptions);
        let Some(Described::Aside(aside, _)) = self.described.get(&description) else {
            return;
        };
        let (vertex, geometry, pixel, _, _, _, waves, _) = &aside.0;
        let entries = [
            (Some(vertex), VERTEX_PROFILE),
            (geometry.as_ref(), GEOMETRY_PROFILE),
            (pixel.as_ref(), PIXEL_PROFILE),
        ];
        let marks = entries
            .into_iter()
            .map(|(id, profile)| {
                let compile = id.and_then(|&id| self.compiled.get(&(id, profile)));
                compile.and_then(|(compile, _)| compile.urgent())
            })
            .chain([waves
                .as_ref()
                .and_then(|id| self.waves.get(id))
                .and_then(Compile::urgent)]);
        let mut compiling = 0;
        for urgent in marks.flatten() {
            urgent.raise(stored);
            compiling += 1;
        }
        self.flagged += u64::from(compiling > 0);
        self.started_by_mark += u64::from(new);
        if tier == Tier::MeshRefused && !self.wanted_at.contains_key(&description) {
            self.wanted_at.insert(description, Instant::now());
            self.wanted_order.push_back(description);
            self.wanted += 1;
            eprintln!(
                "[graphics] description {description}: a mesh dispatch is refused while it compiles: {compiling} entries still compiling go first ({} wanted so far)",
                self.wanted
            );
        }
    }

    /// Tries at most one wanted mesh pipeline again, one a job of which is
    /// over, through [`described`](DrawPipelines::described), so it is made
    /// (or refused) with no dispatch asking for it: a dispatch refused
    /// before it reaches its pipeline never asks (§12.4 step 59). A state
    /// a worker makes (§12.4 step 105) is queued by one call, and a later
    /// one takes its answer. Looks at up to [`WANTED_LOOKED_AT`] wanted
    /// descriptions a call, rotating. Called once an execute; returns the
    /// description tried.
    pub fn finish_wanted(&mut self, descriptions: &dyn Descriptions) -> Option<usize> {
        self.next_execute();
        let (wanted_at, described) = (&self.wanted_at, &self.described);
        let ready = |d| matches!(described.get(&d), Some(Described::Aside(_, waiting)) if try_again(waiting));
        let next = next_ready(
            &mut self.wanted_order,
            WANTED_LOOKED_AT,
            |d| wanted_at.contains_key(&d),
            ready,
        )?;
        let _ = self.described(next, descriptions);
        // Another of its entries still compiles, or its state is being
        // made: it stays wanted.
        if self.wanted_at.contains_key(&next) {
            self.wanted_order.push_back(next);
        }
        Some(next)
    }

    /// Ends the execute that just settled and starts the next: lets go of
    /// the pipelines past `ANACONDA_PIPELINES_KEPT` least recently asked
    /// for, never one the ended execute drew, and takes the answers of a
    /// few draw jobs that are over, so their texts go and their code is
    /// bounded (docs/shader-draw-form.md §12.4 step 67.13). A list
    /// the GPU has not run holds its own reference to a state let go here.
    fn next_execute(&mut self) {
        let (dropped, over) = self.kept.over(self.execute);
        self.execute += 1;
        for n in dropped {
            self.pipelines[n].0 = None;
            self.caches.pipelines_dropped += 1;
        }
        self.caches.over_kept += u64::from(over);
        self.sweep_draws();
    }

    /// Takes the answers of up to [`WANTED_LOOKED_AT`] draw entries
    /// compiling aside that are over: code to the [`CodeStore`], text
    /// released, as [`finish`](DrawPipelines::finish) would.
    fn sweep_draws(&mut self) {
        for _ in 0..WANTED_LOOKED_AT.min(self.aside_draws.len()) {
            let Some((entry, text)) = self.aside_draws.pop_front() else {
                break;
            };
            let Some((compile @ Compile::Aside(..), _)) = self.compiled.get_mut(&entry) else {
                continue;
            };
            match compile.answer(false, &mut Vec::new(), || unreachable!("not waited for")) {
                None => self.aside_draws.push_back((entry, text)),
                Some(answer) => {
                    if let Ok(code) = answer {
                        *compile = Compile::Done(Ok(Arc::from([])));
                        self.code.insert(entry, code);
                    }
                    text.release();
                }
            }
        }
    }

    /// Logs that compute program `program` has no host pipeline, for
    /// `why`, and counts it.
    fn not_made(&mut self, program: usize, why: &str) {
        self.not_made += 1;
        eprintln!("[graphics] compute program {program}: no host pipeline: {why}");
    }

    /// The bytes their keys hold now, and what the host's caches came to.
    pub fn key_bytes(&self) -> KeyBytes {
        let code = self.code.counts();
        let made = |c: &Computed| matches!(c, Computed::Made(Ok(_)));
        let waves = |c: &Compile<ComputeState>| matches!(c, Compile::Done(Ok(_)));
        let wide = |w: &Wide| matches!(w, Wide::Made(Some(_)));
        KeyBytes {
            host: HostCaches {
                pipelines: self.kept.len(),
                // Walks the compute maps: one per program, a few thousand.
                compute_states: self.computes.values().filter(|c| made(c)).count()
                    + self.waves.values().filter(|c| waves(c)).count()
                    + self.wide.values().filter(|w| wide(w)).count(),
                code_entries: code.entries,
                code_bytes: code.bytes,
                code_spilled: code.spilled,
                code_reread: code.reread,
                code_spill_failed: code.spill_failed,
                ..self.caches
            },
            ..self.key_bytes
        }
    }

    /// These pipelines, with [`described`](DrawPipelines::described)
    /// compiling new entries on worker threads, and making there the states
    /// the driver may take long over ([`state_at_once`]): their draws are
    /// refused as [`Unresolved::PipelineCompiling`] until both are done, so
    /// a frame does not wait seconds for them (run 187: 135 s of 240).
    pub fn compile_aside(&mut self) {
        self.aside = true;
    }

    /// The host pipeline of the api's description numbered `description`
    /// (docs/shader-draw-form.md §9.6), made at its first use from what
    /// `descriptions` holds of it, and whether this call made it: the draw
    /// then waited for its compile. A pipeline made before, at creation
    /// under `ANACONDA_DRAW_PIPELINES`, is only found. A failure is logged
    /// the first time and refused as [`Unresolved::PipelineNotMade`].
    pub fn described(
        &mut self,
        description: usize,
        descriptions: &dyn Descriptions,
    ) -> Result<Pipeline, Unresolved> {
        let made_before = self.pipelines.len();
        let made = match self.described.get_mut(&description) {
            Some(Described::Made(made)) => made.clone(),
            Some(Described::Aside(_, waiting)) => {
                if !try_again(waiting) {
                    return Err(Unresolved::PipelineCompiling);
                }
                let Some(Described::Aside(aside, _)) = self.described.remove(&description) else {
                    unreachable!("matched above");
                };
                let (key, texts) = &*aside;
                self.key_bytes.aside -= key_bytes(key);
                let mut waiting = Vec::new();
                match self.finish(key, texts, Some(description), false, &mut waiting) {
                    Ok(None) => {
                        self.key_bytes.aside += key_bytes(key);
                        self.described
                            .insert(description, Described::Aside(aside, waiting));
                        return Err(Unresolved::PipelineCompiling);
                    }
                    made => {
                        let made = made.map(|n| n.expect("not None"));
                        self.note_made(description, &made);
                        made
                    }
                }
            }
            None => {
                let mut facts = None;
                let mut aside = None;
                let wait = !self.aside;
                let made = descriptions.make(description, &mut |p| {
                    facts = Some(DrawFacts::of(p));
                    let (key, texts) = key(p);
                    // An entry over meanwhile is tried at the next draw.
                    let mut waiting = Vec::new();
                    match self.finish(&key, &texts, Some(description), wait, &mut waiting)? {
                        Some(n) => Ok(n),
                        None => {
                            aside = Some(((key, texts), waiting));
                            Err(COMPILING.into())
                        }
                    }
                });
                if let Some(facts) = facts {
                    self.facts.insert(description, facts);
                }
                if let (Some((aside, waiting)), Err(COMPILING)) =
                    (aside, made.as_ref().map_err(String::as_str))
                {
                    self.key_bytes.aside += key_bytes(&aside.0);
                    self.described
                        .insert(description, Described::Aside(Box::new(aside), waiting));
                    return Err(Unresolved::PipelineCompiling);
                }
                self.note_made(description, &made);
                made
            }
        };
        let n = made.map_err(|_| Unresolved::PipelineNotMade)?;
        // `descriptions` is outside code: a number `make` never gave is
        // refused, not indexed.
        let let_go = self
            .pipelines
            .get(n)
            .ok_or(Unresolved::PipelineNotMade)?
            .0
            .is_none();
        if let_go {
            match self.remade(n) {
                Ok(made) => self.pipelines[n].0 = Some(made),
                // Tried again at its next draw, as a failed read back of
                // its code may pass then; the description is not refused.
                Err(e) => {
                    self.caches.remake_failed += 1;
                    if self.caches.remake_failed == 1 {
                        eprintln!("[graphics] host pipeline {n} not made again: {e}");
                    }
                    return Err(Unresolved::PipelineNotMade);
                }
            }
        }
        self.kept.asked(n, self.execute);
        let (made, key) = &self.pipelines[n];
        let (state, waves) = made.clone().expect("made above");
        let (root, wide) = self.root_of(key).map_err(|_| Unresolved::PipelineNotMade)?;
        // A pipeline with waves was made over the mesh root signature.
        let waves = match waves {
            None => None,
            Some(state) => Some(WavesPipeline {
                state,
                root: self
                    .mesh_root
                    .clone()
                    .map_err(|_| Unresolved::PipelineNotMade)?,
            }),
        };
        Ok(Pipeline {
            state,
            root,
            wide,
            // `make` gives a new pipeline the next number.
            waited: n >= made_before || let_go,
            waves,
            tables: None,
            reads_learned: false,
        })
    }

    /// The host compute pipeline of compute program `program` (compute
    /// replay plan C4), over the compute root signature, and what its
    /// dispatches need; made at its first use by what `descriptions` gives
    /// ([`compute_made`]), aside when
    /// [`compile_aside`](DrawPipelines::compile_aside) was called. Refused
    /// as [`Unresolved::PipelineCompiling`] while it is made aside and as
    /// [`Unresolved::PipelineNotMade`] when there is no entry or it is not
    /// made, logged once.
    pub fn compute(
        &mut self,
        program: usize,
        descriptions: &dyn Descriptions,
    ) -> Result<(Pipeline, Arc<ComputeFacts>), Unresolved> {
        let roots = self
            .compute_roots
            .clone()
            .map_err(|_| Unresolved::PipelineNotMade)?;
        // `waited`: this dispatch is the first that finds it made.
        let found = |made: &Result<ComputeMade, ()>, waited| match made {
            Ok((state, facts)) => Ok((
                compute_pipeline_of(state, facts.root(&roots), waited, facts),
                Arc::clone(facts),
            )),
            Err(()) => Err(Unresolved::PipelineNotMade),
        };
        let lowered = match self.computes.get(&program) {
            Some(Computed::Made(made)) => return found(made, false),
            Some(Computed::Twin(lowered)) => Ok(lowered.clone()),
            Some(Computed::Aside(done, _)) => match done.try_recv() {
                Ok(lowered) => lowered,
                Err(TryRecvError::Empty) => return Err(Unresolved::PipelineCompiling),
                Err(TryRecvError::Disconnected) => Err(WORKER_STOPPED.into()),
            },
            None => match descriptions.compute(program) {
                Err(why) => Err(why),
                Ok(lowering) => {
                    let rank = rank_unlowered(lowering.code_bytes);
                    let (device, roots) = (self.device.clone(), roots.clone());
                    let states = Arc::clone(&self.compute_states);
                    let make = move |worker: Option<&Worker>| {
                        compute_made((&device, &roots), &states, program, lowering, worker)
                    };
                    if self.aside {
                        let job = move |worker: &Worker| make(Some(worker));
                        let (done, _, urgent) = queue_job(rank, false, Class::Compute, job);
                        self.computes.insert(program, Computed::Aside(done, urgent));
                        return Err(Unresolved::PipelineCompiling);
                    }
                    make(None)
                }
            },
        };
        let made = lowered.and_then(|(slot, facts)| match slot.get() {
            Some(Some(state)) => Ok(Some((state.clone()?, facts))),
            Some(None) => Err(WORKER_STOPPED.into()),
            None => {
                self.computes.insert(program, Computed::Twin((slot, facts)));
                Ok(None)
            }
        });
        let Some(made) = made.transpose() else {
            return Err(Unresolved::PipelineCompiling);
        };
        let made = made.map_err(|e| self.not_made(program, &e));
        let answer = found(&made, true);
        self.computes.insert(program, Computed::Made(made));
        answer
    }

    /// The pipeline of compute program `program`'s wide entry, given
    /// [`COMPUTE_REGIONS`] regions, over the wide compute root signature
    /// (docs/shader-draw-form.md §12.4 step 46): for a dispatch refused
    /// past the regions of the entry [`compute`](DrawPipelines::compute)
    /// gives. Its first call starts it: lowered from `facts`' dwords
    /// ([`compute_entry_wide`]), compiled and made on a compile worker,
    /// first in the queue ([`Tier::Wide`], §12.4 step 56) unless
    /// [`wide_entry_not_first`](DrawPipelines::wide_entry_not_first), else
    /// urgent if the program was marked, and refused as
    /// [`Unresolved::PipelineCompiling`] meanwhile; without
    /// [`compile_aside`](DrawPipelines::compile_aside), made now. Refused
    /// as [`Unresolved::PipelineNotMade`] when it is not made, logged
    /// once.
    pub fn widen(&mut self, program: usize, facts: &ComputeFacts) -> Result<Pipeline, Unresolved> {
        let roots = self
            .compute_roots_wide
            .as_ref()
            .map_err(|_| Unresolved::PipelineNotMade)?;
        let root = facts.root(roots);
        let new = !self.wide.contains_key(&program);
        if new {
            eprintln!(
                "[graphics] compute program {program}: a dispatch wants more than {COMPUTE_REGIONS_FIRST} regions; making its {COMPUTE_REGIONS}-region entry"
            );
            let (dwords, group, step_limit, counts) = (
                facts.program.clone(),
                facts.group,
                facts.step_limit,
                facts.table_counts(),
            );
            let asked = Instant::now();
            let lowered = move |worker: Option<&Worker>| {
                if let Some(worker) = worker {
                    worker.enter(Stage::Lower);
                }
                let started = Instant::now();
                let text = compute_entry_wide(&dwords, group, step_limit);
                eprintln!(
                    "[graphics] compute program {program}: {COMPUTE_REGIONS}-region entry lowered in {} ms",
                    started.elapsed().as_millis()
                );
                text
            };
            let wide = if self.aside {
                let (device, root) = (self.device.clone(), root.clone());
                // When the worker took the job and lowered its text, for the
                // line its state's closure says on the same worker.
                let took = Arc::new(OnceLock::new());
                let lowered_at = took.clone();
                let state = move |code: Code, hlsl: &str, worker: &Worker| {
                    let compiled = Instant::now();
                    let bytes = code.as_ref().map_or(0, Vec::len);
                    let text = (hlsl, counts);
                    let state = wide_state(&device, &root, program, code, text, Some(worker));
                    let (taken, lowered) =
                        lowered_at.get().copied().unwrap_or((compiled, compiled));
                    eprintln!(
                        "[graphics] compute program {program}: {}",
                        wide_entry_line(
                            state.is_ok(),
                            [asked, taken, lowered, compiled, Instant::now()],
                            if goes_to_dxc(hlsl, PROFILE) {
                                "DXC"
                            } else {
                                "FXC"
                            },
                            bytes
                        )
                    );
                    state
                };
                let text = move |worker: &Worker| {
                    let taken = Instant::now();
                    let text = lowered(Some(worker)).map(Arc::from);
                    let _ = took.set((taken, Instant::now()));
                    text
                };
                let (done, _, urgent) =
                    aside_made(text, facts.rank, false, PROFILE, Class::Compute, state);
                if !self.wide_not_first {
                    urgent.raise(Tier::Wide);
                }
                if let Some(&tier) = self.urgent_programs.get(&program) {
                    urgent.raise(tier);
                    self.flagged += 1;
                }
                Wide::Compiling(done, urgent, asked)
            } else {
                let state = lowered(None).and_then(|hlsl| {
                    let code = self.code(Source::Here(&hlsl), PROFILE, true, &mut Vec::new());
                    let code = code.expect("waited for").map(|code| code.to_vec());
                    wide_state(&self.device, &root, program, code, (&hlsl, counts), None)
                });
                self.wide_made(program, state, asked)
            };
            self.wide.insert(program, wide);
        }
        match self.wide_if_made(program, facts) {
            // Made now, in line: this dispatch waited for it.
            Some(pipeline) => Ok(Pipeline {
                waited: new && !self.aside,
                ..pipeline
            }),
            None => match self.wide.get(&program) {
                Some(Wide::Compiling(..)) => Err(Unresolved::PipelineCompiling),
                _ => Err(Unresolved::PipelineNotMade),
            },
        }
    }

    /// The pipeline of compute program `program`'s wide entry once made
    /// ([`widen`](DrawPipelines::widen)), with `facts`' shape tables, which
    /// do not depend on the regions; None before, while it compiles or if
    /// it was not made. Never starts it.
    pub fn wide_if_made(&mut self, program: usize, facts: &ComputeFacts) -> Option<Pipeline> {
        // Asked of every dispatch: a program never widened returns before
        // any root is cloned.
        if let Wide::Compiling(done, _, asked) = self.wide.get(&program)? {
            let asked = *asked;
            let state = match done.try_recv() {
                Ok(state) => state,
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => Err(WORKER_STOPPED.into()),
            };
            let made = self.wide_made(program, state, asked);
            self.wide.insert(program, made);
        }
        match self.wide.get(&program)? {
            Wide::Made(Some((state, reads_learned))) => {
                let root = facts.root(self.compute_roots_wide.as_ref().ok()?);
                Some(Pipeline {
                    reads_learned: *reads_learned,
                    ..compute_pipeline_of(state, root, false, facts)
                })
            }
            _ => None,
        }
    }

    /// What compute program `program`'s wide entry comes to from its
    /// pipeline `state`, a refusal logged; one made counted with its wait
    /// since it was `asked` for.
    fn wide_made(&mut self, program: usize, state: WideState, asked: Instant) -> Wide {
        if state.is_ok() {
            self.wide_made.add(asked.elapsed());
        }
        Wide::Made(
            state
                .map_err(|e| {
                    self.not_made(program, &format!("its {COMPUTE_REGIONS}-region entry: {e}"))
                })
                .ok(),
        )
    }

    /// What description `description`'s pipeline says of its draws, once
    /// [`described`](DrawPipelines::described) was asked for it.
    pub fn facts(&self, description: usize) -> Option<&DrawFacts> {
        self.facts.get(&description)
    }

    /// Keeps what description `description` came to, logging a refusal,
    /// and for a wanted one how long it waited since its first refusal
    /// (§12.4 step 51).
    fn note_made(&mut self, description: usize, made: &Result<usize, String>) {
        if let Err(e) = made {
            self.not_made += 1;
            eprintln!("[graphics] description {description}: no host pipeline: {e}");
        }
        if let Some(at) = self.wanted_at.remove(&description) {
            let waited = at.elapsed();
            match made {
                Ok(_) => {
                    self.wanted_made.add(waited);
                    eprintln!(
                        "[graphics] description {description}: wanted mesh pipeline made {} ms after its first refusal",
                        waited.as_millis()
                    );
                }
                // Why is the line above: the refusal's facts are long.
                Err(_) => eprintln!(
                    "[graphics] description {description}: wanted mesh pipeline not made after {} ms",
                    waited.as_millis()
                ),
            }
        }
        self.described
            .insert(description, Described::Made(made.clone()));
    }

    /// `pipeline`'s number, made now if it is new, waiting for its
    /// entries' compiles.
    pub fn make(&mut self, pipeline: &DrawPipeline<'_>) -> Result<usize, String> {
        let (key, texts) = key(pipeline);
        let made = self.finish(&key, &texts, None, true, &mut Vec::new())?;
        Ok(made.expect("waited for"))
    }

    /// The number of the pipeline `key` makes, made now if it is new; None
    /// while an entry is compiling aside or the state is being made there,
    /// which `wait` false starts and does not wait for, with whether each
    /// such job is over added to `waiting`. The made line names
    /// `description`, the one a draw asked for, `None` for a pipeline made
    /// at creation. Once the pipeline is made or refused for good, each of
    /// `texts` whose entry is compiled is released
    /// (docs/shader-draw-form.md §12.4 step 66): a later pipeline that
    /// shares it finds its entry by id.
    fn finish(
        &mut self,
        key: &PipelineKey,
        texts: &Texts,
        description: Option<usize>,
        wait: bool,
        waiting: &mut Vec<JobOver>,
    ) -> Result<Option<usize>, String> {
        let made = self.finish_entries(key, texts, description, wait, waiting);
        if !matches!(made, Ok(None)) {
            self.release_compiled(key, texts);
        }
        made
    }

    /// Releases each of `texts`, the texts of `key`, whose entry is
    /// compiled: one still compiling aside, or never started, keeps its
    /// text for the compile.
    fn release_compiled(&self, key: &PipelineKey, texts: &Texts) {
        let (vertex, geometry, pixel, _, _, _, waves, _) = key;
        let done = |id: Option<&TextId>, profile| {
            id.and_then(|&id| self.compiled.get(&(id, profile)))
                .is_some_and(|(compile, _)| matches!(compile, Compile::Done(_)))
        };
        let compiled = [
            done(Some(vertex), VERTEX_PROFILE),
            done(geometry.as_ref(), GEOMETRY_PROFILE),
            done(pixel.as_ref(), PIXEL_PROFILE),
            waves
                .and_then(|id| self.waves.get(&id))
                .is_some_and(|compile| matches!(compile, Compile::Done(_))),
        ];
        for (text, compiled) in texts.iter().zip(compiled) {
            if let (Some(text), true) = (text, compiled) {
                text.release();
            }
        }
    }

    /// The root signature of the pipeline `key` makes, and whether it is
    /// the wide one; or why the device has none.
    fn root_of(&self, key: &PipelineKey) -> Result<(ID3D12RootSignature, bool), String> {
        let &(.., [wide, stores]) = key;
        let roots = if wide { &self.wide_roots } else { &self.roots };
        let roots = roots.as_ref().map_err(Clone::clone)?;
        Ok((roots[usize::from(stores)].clone(), wide))
    }

    /// [`finish`](DrawPipelines::finish) before its texts are released. Once
    /// the entries are compiled, the state is made here with `wait` or when
    /// [`state_at_once`] says so, else on a compile worker (§12.4 step 105).
    fn finish_entries(
        &mut self,
        key: &PipelineKey,
        texts: &Texts,
        description: Option<usize>,
        wait: bool,
        waiting: &mut Vec<JobOver>,
    ) -> Result<Option<usize>, String> {
        let (root, _) = self.root_of(key)?;
        if let Some(&n) = self.made.get(key) {
            return Ok(Some(n));
        }
        // On a worker, asked for by this description or another of its key.
        if let (false, Some(state)) = (wait, self.states.get_mut(key)) {
            let answer = state.answer(false, waiting, || unreachable!("not waited for"));
            let Some(made) = answer else {
                return Ok(None);
            };
            let place = " on a compile worker";
            return self.state_made(key, texts, description, Duration::ZERO, made, place);
        }
        let (vertex, geometry, pixel, _, _, _, waves, [wide, _]) = key;
        let [vertex_text, geometry_text, pixel_text, waves_text] = texts;
        fn source(text: &Option<Arc<ShaderText>>) -> Source<'_> {
            Source::Shared(text.as_ref().expect("a text for each id of the key"))
        }
        let mesh_root = match waves {
            Some(_) => Some(self.mesh_root.as_ref().map_err(Clone::clone)?.clone()),
            None => None,
        };
        let started = Instant::now();
        // Each entry is started before any is waited for, so they compile
        // side by side.
        let vs = self.code(source(vertex_text), VERTEX_PROFILE, wait, waiting);
        let gs = geometry
            .as_ref()
            .map(|_| self.code(source(geometry_text), GEOMETRY_PROFILE, wait, waiting));
        let ps = pixel
            .as_ref()
            .map(|_| self.code(source(pixel_text), PIXEL_PROFILE, wait, waiting));
        let cs = match (waves, &mesh_root) {
            (Some(_), Some(root)) => {
                let text = waves_text
                    .as_deref()
                    .expect("a text for each id of the key");
                Some(self.waves(text, root, wait, waiting))
            }
            _ => None,
        };
        let Some(vs) = vs else {
            return Ok(None);
        };
        let ps = match ps {
            Some(None) => return Ok(None),
            Some(Some(ps)) => Some(ps),
            None => None,
        };
        let gs = match gs {
            Some(None) => return Ok(None),
            Some(Some(gs)) => Some(gs?),
            None => None,
        };
        let cs = match cs {
            Some(None) => return Ok(None),
            Some(Some(cs)) => Some(cs?),
            None => None,
        };
        // The vertex entry's refusal first, then the pixel's, as before.
        let (vs, ps) = (vs?, ps.transpose()?);
        let compiled = started.elapsed();
        let code = [Some(&vs), gs.as_ref(), ps.as_ref()];
        let bytes = code.into_iter().flatten().map(|code| code.len()).sum();
        let wide_pixel = *wide && pixel.is_some();
        let here = wait || state_at_once(wide_pixel, bytes, &self.calling_creates);
        let entries = [
            (Some(vertex), VERTEX_PROFILE),
            (geometry.as_ref(), GEOMETRY_PROFILE),
            (pixel.as_ref(), PIXEL_PROFILE),
        ];
        let dxc = entries.into_iter().any(|(id, profile)| {
            id.and_then(|&id| self.compiled.get(&(id, profile)))
                .is_some_and(|&(_, dxc)| dxc)
        });
        let whose = description.map_or("a pipeline made at creation".to_string(), |d| {
            format!("description {d}")
        });
        let asked = Instant::now();
        // The waves' state is made already, aside unless `wait`.
        let make = {
            let (device, key, texts) = (self.device.clone(), key.clone(), texts.clone());
            move |worker: Option<&Worker>| -> (StateMade, Duration) {
                // The driver may take minutes over unoptimized DXIL: a line
                // at the start shows a stall there, not after.
                eprintln!(
                    "[graphics] {whose}: making its graphics state from {bytes} bytes, {} ms after it was asked for",
                    asked.elapsed().as_millis()
                );
                let code = (&vs[..], gs.as_deref(), ps.as_deref());
                let (state, took) = graphics_state(&device, &root, code, &key, &texts, worker);
                // A refusal's time too: a slow one counts as a slow create.
                (state.map(|state| ((state, cs), took)), took)
            }
        };
        if here {
            let (made, took) = make(None);
            self.calling_creates.add(took);
            return self.state_made(key, texts, description, compiled, made, "");
        }
        let job = move |worker: &Worker| make(Some(worker)).0;
        let (done, over, urgent) = queue_job((bytes, dxc), false, Class::Draw, job);
        // Its description may have been raised already, for its entries, and
        // is raised once: at `Rest` it would wait behind all compute entries.
        urgent.raise(Tier::DrawRefused);
        waiting.push(over.clone());
        let state = Compile::Aside(done, over, urgent);
        self.states.insert(key.clone(), state);
        Ok(None)
    }

    /// The new number of the pipeline `key`, kept now that its state came to
    /// `made`, or the driver's refusal, which stays in `states` if a worker
    /// gave it. For the made line, `compiled` is the time this call waited
    /// for the entries and `place` says where the state was made.
    fn state_made(
        &mut self,
        key: &PipelineKey,
        texts: &Texts,
        description: Option<usize>,
        compiled: Duration,
        made: StateMade,
        place: &str,
    ) -> Result<Option<usize>, String> {
        let (made, driver) = made?;
        self.states.remove(key);
        let n = self.pipelines.len();
        self.draw_driver.add(driver);
        let [vertex, _, pixel, _] = texts;
        // A draw waits for both unless a worker makes them: a run tells a
        // compile stall from GPU time.
        let asked = description.map_or("made at creation".to_string(), |d| {
            format!("for description {d}")
        });
        eprintln!(
            "[graphics] host pipeline {n}: compiled in {} ms ({} + {} chars), made in {} ms{place}, {asked}",
            compiled.as_millis(),
            vertex.as_ref().map_or(0, |t| t.len()),
            pixel.as_ref().map_or(0, |t| t.len()),
            driver.as_millis()
        );
        self.pipelines.push((Some(made), key.clone()));
        self.kept.asked(n, self.execute);
        self.made.insert(key.clone(), n);
        // The key is kept twice: in `made` and beside its pipeline.
        self.key_bytes.made += 2 * key_bytes(key);
        Ok(Some(n))
    }

    /// The text of `source` compiled for `profile`: compiled now if it is
    /// new and `wait`, else started on a worker, which shares the text;
    /// None while it compiles aside and not `wait`, with whether its job is
    /// over added to `waiting`. Kept by the text's id, so the map holds no
    /// text.
    fn code(
        &mut self,
        source: Source<'_>,
        profile: &'static str,
        wait: bool,
        waiting: &mut Vec<JobOver>,
    ) -> Option<Blob> {
        let entry = (source.id(), profile);
        let new = !self.compiled.contains_key(&entry);
        let (compile, _) = self.compiled.entry(entry).or_insert_with(|| {
            let made = match (wait, source) {
                (true, _) => source.read(|hlsl| {
                    let dxc = goes_to_dxc(hlsl, profile);
                    (
                        Compile::Done(compiled(hlsl, profile, None).map(Arc::from)),
                        dxc,
                    )
                }),
                // The job holds the text's handle, not its text, and reads
                // it when a worker takes it: a text dropped for the bound
                // meanwhile is not kept alive by the queue, and is lowered
                // again on the worker (step 67.13). A text not held now is
                // not lowered here only to rank it.
                // shortcut: such a text ranks as FXC's and its pipeline's DXC line is missed; rank on the worker if a run shows many.
                (false, Source::Shared(text)) => {
                    let dxc = text.held().is_some_and(|hlsl| goes_to_dxc(&hlsl, profile));
                    let rank = (text.len(), dxc);
                    let text = Arc::clone(text);
                    let read =
                        move |_: &Worker| text.text().ok_or_else(|| TEXT_DROPPED.to_string());
                    let then = |code: Code, _: &str, _: &Worker| code.map(Arc::from);
                    let (done, over, urgent) =
                        aside_made(read, rank, false, profile, Class::Draw, then);
                    Some((Compile::Aside(done, over, urgent), dxc))
                }
                (false, Source::Here(hlsl)) => {
                    let dxc = goes_to_dxc(hlsl, profile);
                    let then = |code: Code, _: &Worker| code.map(Arc::from);
                    let (done, over, urgent) = aside(hlsl.into(), profile, Class::Draw, then);
                    Some((Compile::Aside(done, over, urgent), dxc))
                }
            };
            made.unwrap_or_else(|| (Compile::Done(Err(TEXT_DROPPED.into())), false))
        });
        if let (true, Compile::Aside(..), Source::Shared(text)) = (new, &*compile, source) {
            self.aside_draws.push_back((entry, Arc::clone(text)));
        }
        if matches!(compile, Compile::Done(Ok(code)) if code.is_empty()) {
            return Some(self.kept_code(&entry));
        }
        let answer = compile.answer(wait, waiting, || {
            source
                .read(|hlsl| compiled(hlsl, profile, None).map(Arc::from))
                .unwrap_or_else(|| Err(TEXT_DROPPED.into()))
        })?;
        if let Ok(code) = &answer {
            *compile = Compile::Done(Ok(Arc::from([])));
            self.code.insert(entry, code.clone());
        }
        Some(answer)
    }

    /// The compiled code of `entry` from the [`CodeStore`], read back from
    /// its spill file if it went there.
    fn kept_code(&mut self, entry: &EntryKey) -> Blob {
        self.code
            .get(entry)
            .unwrap_or_else(|| Err("the entry's compiled code was not kept".into()))
    }

    /// Pipeline `n`, let go past `ANACONDA_PIPELINES_KEPT`, made again from
    /// its key and its entries' kept code on the calling thread, timed
    /// (docs/shader-draw-form.md §12.4 step 67.13). A mesh pipeline's
    /// waves state is kept by its text and found there.
    fn remade(&mut self, n: usize) -> Result<Made, String> {
        let key = self.pipelines[n].1.clone();
        let (vertex, geometry, pixel, formats, sizes, state, waves, _) = &key;
        let (root, _) = self.root_of(&key)?;
        let vs = self.kept_code(&(*vertex, VERTEX_PROFILE))?;
        let gs = geometry
            .map(|id| self.kept_code(&(id, GEOMETRY_PROFILE)))
            .transpose()?;
        let ps = pixel
            .map(|id| self.kept_code(&(id, PIXEL_PROFILE)))
            .transpose()?;
        let cs = match waves {
            None => None,
            Some(id) => match self.waves.get(id) {
                Some(Compile::Done(Ok(state))) => Some(state.clone()),
                _ => return Err("its waves state is not made".into()),
            },
        };
        let targets = targets_of(formats, *sizes);
        let started = Instant::now();
        let made = self::pipeline(
            &self.device,
            &root,
            &vs,
            gs.as_deref(),
            ps.as_deref(),
            &targets,
            state,
        );
        let took = started.elapsed();
        self.calling_creates.add(took);
        self.caches.pipelines_remade.add(took);
        Ok((made?, cs))
    }

    /// The compute state of a mesh pipeline's waves entry `hlsl` over
    /// `root`: compiled and made now if it is new and `wait`, else both on
    /// a compile worker, as a compute program's are, so the calling thread
    /// never waits for the driver over it (§12.4 step 55); None while that
    /// job runs and not `wait`, with whether it is over added to
    /// `waiting`. A create on the calling thread is counted in
    /// `calling_creates`, timed without the compile; a compile refusal
    /// counts none. The state is kept by text even when the graphics
    /// create of the description that asked for it is refused: another
    /// description may share the text, and the worker's time is spent.
    fn waves(
        &mut self,
        text: &ShaderText,
        root: &ID3D12RootSignature,
        wait: bool,
        waiting: &mut Vec<JobOver>,
    ) -> Option<ComputeState> {
        let mut took = None;
        let device = &self.device;
        let mut in_line = |hlsl: Option<Arc<str>>| {
            let hlsl = hlsl.ok_or_else(|| TEXT_DROPPED.to_string())?;
            let facts = (shape_table_entries(&hlsl), hlsl.len());
            let code = compiled(&hlsl, PROFILE, None);
            let created = code.is_ok();
            let creating = Instant::now();
            let state = waves_state(device, root, code, facts, None);
            took = created.then(|| creating.elapsed());
            state
        };
        let compile = self
            .waves
            .entry(text.id())
            .or_insert_with(|| match (wait, text.text()) {
                (false, Some(hlsl)) => {
                    let facts = (shape_table_entries(&hlsl), hlsl.len());
                    let (device, root) = (device.clone(), root.clone());
                    let state = move |code, worker: &Worker| {
                        waves_state(&device, &root, code, facts, Some(worker))
                    };
                    let (done, over, urgent) = aside(hlsl, PROFILE, Class::Draw, state);
                    Compile::Aside(done, over, urgent)
                }
                (_, hlsl) => Compile::Done(in_line(hlsl)),
            });
        let state = compile.answer(wait, waiting, || in_line(text.text()));
        if let Some(took) = took {
            self.calling_creates.add(took);
        }
        state
    }
}

/// The graphics state of pipeline `key` over `root`, from the code of its
/// vertex, geometry and pixel entries, or the driver's refusal with what it
/// refused, for which `texts` are read ([`refusal_facts`]); and the driver's
/// time, without that read. On a `worker`, the time is its
/// [`Stage::Driver`].
fn graphics_state(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    (vs, gs, ps): (&[u8], Option<&[u8]>, Option<&[u8]>),
    key: &PipelineKey,
    texts: &Texts,
    worker: Option<&Worker>,
) -> (Result<ID3D12PipelineState, String>, Duration) {
    if let Some(worker) = worker {
        worker.enter(Stage::Driver);
    }
    let (_, _, _, formats, sizes, state, _, _) = key;
    let targets = targets_of(formats, *sizes);
    let started = Instant::now();
    let made = pipeline(device, root, vs, gs, ps, &targets, state);
    let took = started.elapsed();
    let made = made.map_err(|e| {
        let bytes = [Some(vs), gs, ps].map(|code| code.map_or(0, <[u8]>::len));
        let facts = refusal_facts(texts, state, &targets, bytes, took);
        format!("{e}; {facts}")
    });
    (made, took)
}

/// The compute state of a mesh pipeline's waves `code` over `root`,
/// logged with its time and size and its `text`'s static shape table
/// entries and chars: whether the pipelines that lose the device hold the
/// largest constant tables (docs/shader-draw-form.md §12.4 step 64). On a
/// `worker`, the driver's time is its [`Stage::Driver`]. An error is
/// returned, not logged.
fn waves_state(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    code: Code,
    (entries, chars): (usize, usize),
    worker: Option<&Worker>,
) -> ComputeState {
    let cs = code?;
    if let Some(worker) = worker {
        worker.enter(Stage::Driver);
    }
    let started = Instant::now();
    let state = compute_pipeline(device, root, &cs)
        .map_err(|e| format!("the waves: {e} (code of {} bytes)", cs.len()))?;
    let place = if worker.is_some() {
        "on a compile worker"
    } else {
        "in line"
    };
    eprintln!(
        "[graphics] mesh waves: compute state made in {} ms from {} bytes, {place}, text of {chars} chars with {entries} static table entries",
        started.elapsed().as_millis(),
        cs.len()
    );
    Ok(state)
}

/// Why a job's answer never came.
const WORKER_STOPPED: &str = "the compile worker stopped";

/// Compute program `program`'s pipeline state over its one of `roots` and
/// what its dispatches need, or why it has none: its entry made by `lowering`, its
/// shape tables uploaded, then compiled and its state made, unless
/// `states` has that of an entry with the same text or another job is
/// making it, which then fills the slot given. All of it in one job of a
/// compile `worker`, so the replay thread waits for none of it and no text
/// is held between two jobs (docs/shader-draw-form.md §12.4 step 76); on
/// the calling thread with no worker.
fn compute_made(
    (device, roots): (&ID3D12Device, &Roots),
    states: &OncePerText<ComputeState>,
    program: usize,
    lowering: ComputeLowering,
    worker: Option<&Worker>,
) -> Result<ComputeLowered, String> {
    if let Some(worker) = worker {
        worker.enter(Stage::Lower);
    }
    let entry = (lowering.lower)()?;
    let hlsl = entry.hlsl;
    let tables = (!entry.shape_image.is_empty())
        .then(|| ShapeTableBuffer::new(device, &entry.shape_image, entry.shape_rows))
        .transpose()
        .map_err(|e| format!("the shape tables' buffer: {e}"))?;
    let large = goes_to_dxc(&hlsl, PROFILE);
    let facts = ComputeFacts {
        launch: entry.launch,
        table_slots: entry.table_slots,
        images: entry.images,
        program: entry.program,
        surveyed: OnceLock::new(),
        wave_dwords: entry.wave_dwords,
        waves_a_group: entry.waves_a_group,
        stop_names: Arc::new([entry.stop_names, Vec::new()]),
        not_given_stops: entry.not_given_stops.into(),
        tables,
        dumped: entry.dumped,
        assumes: entry.assumes,
        group: entry.group,
        step_limit: entry.step_limit,
        rank: (hlsl.len(), large),
    };
    let (state, first) = states.slot(TextId::of(&hlsl), || {
        let code = compiled(&hlsl, PROFILE, worker);
        let tables = tables_note(&hlsl, facts.table_counts());
        compute_state(
            device,
            &facts.root(roots),
            program,
            code,
            large,
            &tables,
            worker,
        )
    });
    if !first {
        eprintln!("[graphics] compute program {program}: same entry as another program's");
    }
    Ok((state, Arc::new(facts)))
}

/// `code`'s compute pipeline state over `root`, for compute program
/// `program`, timed and logged; run on a compile worker for an entry
/// compiled aside, so the replay thread never waits for the driver. For a
/// `large` entry, one DXC compiled, a line says when the driver starts:
/// it may take minutes over unoptimized DXIL. The made line names the
/// code's size for every entry, so a run pairs driver time with bytes at
/// all sizes. On a `worker`, the driver's time is its
/// [`Stage::Driver`]. An error is returned, not logged; a refused
/// pipeline's error ends with the code's size and `tables`
/// ([`tables_note`]), the evidence of what the driver refused.
fn compute_state(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    program: usize,
    code: Code,
    large: bool,
    tables: &str,
    worker: Option<&Worker>,
) -> ComputeState {
    let cs = code?;
    if large {
        eprintln!(
            "[graphics] compute program {program}: making the host pipeline from {} bytes",
            cs.len()
        );
    }
    if let Some(worker) = worker {
        worker.enter(Stage::Driver);
    }
    let started = Instant::now();
    let state = compute_pipeline(device, root, &cs)
        .map_err(|e| format!("{e} (code of {} bytes; {tables})", cs.len()))?;
    eprintln!(
        "[graphics] compute program {program}: host pipeline made in {} ms from {} bytes",
        started.elapsed().as_millis(),
        cs.len()
    );
    Ok(state)
}

/// Compute program `program`'s wide entry of this text and its tables'
/// counts ([`ComputeFacts::table_counts`]), made into a pipeline state from
/// its `code` as [`compute_state`] makes one.
fn wide_state(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    program: usize,
    code: Code,
    (hlsl, counts): (&str, [usize; 2]),
    worker: Option<&Worker>,
) -> WideState {
    let (large, tables) = (goes_to_dxc(hlsl, PROFILE), tables_note(hlsl, counts));
    compute_state(device, root, program, code, large, &tables, worker).map(|state| (state, large))
}

/// What a wide compute entry's job came to, for its worker's line
/// (docs/shader-draw-form.md §12.4 step 56): made or not, then the time
/// between each two of when it was asked for, taken by the worker,
/// lowered, compiled and made (`at`), and the compiler and its code's
/// bytes.
fn wide_entry_line(made: bool, at: [Instant; 5], compiler: &str, bytes: usize) -> String {
    let [asked, taken, lowered, compiled, done] = at;
    let ms = |from: Instant, to: Instant| to.saturating_duration_since(from).as_millis();
    format!(
        "{COMPUTE_REGIONS}-region entry {}: waited {} ms, lowered {} ms, compiled {} ms ({compiler}, {bytes} bytes), driver {} ms",
        if made { "made" } else { "not made" },
        ms(asked, taken),
        ms(taken, lowered),
        ms(lowered, compiled),
        ms(compiled, done)
    )
}

/// What a compute entry's tables are, for the line of a refused pipeline:
/// the rows and arguments of its shape tables in buffers (`tables`, both
/// 0 for none, [`ShapeTableBuffer::counts`]), and the entries its first
/// line counts ([`shape_table_entries`]) less those, which a driver may
/// hold as constant arrays: the static shape tables or the instructions'
/// own.
fn tables_note(hlsl: &str, [rows, args]: [usize; 2]) -> String {
    let left = shape_table_entries(hlsl).saturating_sub(rows + args);
    format!("tables: {rows} rows and {args} args in buffers, {left} static entries")
}

/// The pipeline a dispatch is made with: compute pipeline `state` over
/// `root`, whether this dispatch waited for it to be made, and the shape
/// tables of `facts`' program.
fn compute_pipeline_of(
    state: &ID3D12PipelineState,
    root: ID3D12RootSignature,
    waited: bool,
    facts: &ComputeFacts,
) -> Pipeline {
    Pipeline {
        state: state.clone(),
        root,
        wide: false,
        waited,
        waves: None,
        tables: facts.tables.clone(),
        reads_learned: false,
    }
}

/// What a graphics pipeline `key` the driver refused was, for its line
/// (§12.4 step 53): `targets`, the carried state, the vertex, geometry and
/// pixel code's bytes (`bytes`, 0 for none), the parameters the vertex and
/// geometry entries declare in `Vertex` and the pixel in `Linked`, in order
/// (the host matches the stages register for register; an interpolating
/// pixel's has none), and the create's time `took`. Made only for a refusal.
fn refusal_facts(
    texts: &Texts,
    state: &Carried,
    targets: &Targets,
    bytes: [usize; 3],
    took: Duration,
) -> String {
    let [vertex, geometry, pixel, _] = texts;
    let [vs, gs, ps] = bytes;
    // A text another pipeline's compile released says so, rather than
    // reading as no parameters.
    let declared = |text: &Arc<ShaderText>, name| {
        text.text().map_or(TEXT_RELEASED.to_string(), |text| {
            format!("{:?}", declared_parameters(&text, name))
        })
    };
    let none = || "None".to_string();
    let vertex_out = vertex.as_ref().map_or_else(none, |v| declared(v, "Vertex"));
    let pixel_in = pixel
        .as_ref()
        .map_or_else(none, |pixel| declared(pixel, "Linked"));
    let geometry = geometry.as_ref().map_or(String::new(), |geometry| {
        format!(", geometry Vertex {}", declared(geometry, "Vertex"))
    });
    format!(
        "refused in {} ms; code bytes vertex {vs} geometry {gs} pixel {ps}; parameters: vertex \
         Vertex {vertex_out}{geometry}, pixel Linked {pixel_in}; {targets:?}; {state:?}",
        took.as_millis()
    )
}

/// What `p` makes a pipeline from, and its texts: each hashed the first
/// time any pipeline asks for it, where the host copied it before.
fn key(p: &DrawPipeline<'_>) -> (PipelineKey, Texts) {
    let waves = p.mesh.map(|mesh| mesh.waves);
    let key = (
        p.vertex.id(),
        p.geometry.map(|g| g.id()),
        p.pixel.map(|p| p.id()),
        p.targets.to_vec(),
        [p.depth, p.topology, p.samples],
        *p.state,
        waves.map(|w| w.id()),
        [p.wide(), p.images[1].iter().any(|image| image.stored)],
    );
    let texts = [Some(p.vertex), p.geometry, p.pixel, waves].map(|t| t.map(Arc::clone));
    (key, texts)
}

/// `hlsl` compiled for `profile` now, dumped and logged: by DXC for its
/// stage's 6.0 profile when the text is at least
/// `ANACONDA_DXC_LEAST_BYTES` long or its tables are more than FXC
/// takes, and DXC is available, else by FXC. The choice is by the text
/// alone (its length and first line), so the same every run, for the
/// workers and the in-line path alike. Without DXC a large entry goes to
/// FXC, which may never finish; a line says so at its start. An entry
/// whose shape tables are in buffers ([`tables_in_buffers`], §12.4 step
/// 36) is refused instead ("does not compile: its tables in buffers need
/// DXC"), as FXC would accept it and maybe never finish. With the
/// threshold 0 every other entry goes to FXC, with no such line. An FXC
/// entry of [`FXC_START_LOGGED_BYTES`] or more gets a line at its start,
/// as a DXC one does, so one FXC never finishes shows. On a `worker`, the
/// compile's time is its [`Stage::Fxc`] or [`Stage::Dxc`].
fn compiled(hlsl: &str, profile: &'static str, worker: Option<&Worker>) -> Code {
    let enter = |stage| {
        if let Some(worker) = worker {
            worker.enter(stage);
        }
    };
    dump(hlsl, profile);
    let refused = |why: &str| {
        Err(format!(
            "the {profile} entry does not compile: its tables in buffers need DXC{why}"
        ))
    };
    if let Some(target) = dxc_target(hlsl, profile) {
        match dxc::loaded() {
            Ok(dxc) => {
                enter(Stage::Dxc);
                let started = Instant::now();
                let code = dxc.compile(hlsl, ENTRY, target);
                eprintln!(
                    "[graphics] {target} compiled by DXC in {} ms ({} chars, {} bytes)",
                    started.elapsed().as_millis(),
                    hlsl.len(),
                    code.as_ref().map_or(0, Vec::len)
                );
                return code.map_err(|e| format!("the {target} entry does not compile: {e}"));
            }
            Err(why) if tables_in_buffers(hlsl) => return refused(&format!(", not available ({why})")),
            Err(why) => eprintln!(
                "[graphics] {profile} entry of {} chars: DXC not available ({why}), compiling with FXC",
                hlsl.len()
            ),
        }
    }
    if tables_in_buffers(hlsl) {
        return refused("");
    }
    enter(Stage::Fxc);
    if hlsl.len() >= FXC_START_LOGGED_BYTES {
        eprintln!(
            "[graphics] {profile} entry of {} chars: FXC starts",
            hlsl.len()
        );
    }
    let started = Instant::now();
    let code = compile(hlsl, ENTRY, profile);
    eprintln!(
        "[graphics] {profile} compiled in {} ms ({} chars)",
        started.elapsed().as_millis(),
        hlsl.len()
    );
    code.map(|b| blob_bytes(&b).to_vec())
        .map_err(|e| format!("the {profile} entry does not compile: {e}"))
}

/// The least length of an entry FXC compiles that gets a line at its
/// start: FXC was not measured on entries this large below the DXC
/// threshold, and one may never finish.
const FXC_START_LOGGED_BYTES: usize = 64 * 1024;

/// A compile worker's job: an entry's compile, what follows it, and
/// sending the answer, told the worker it runs on, which reports its
/// stages. A job that panics drops its reply unanswered.
type Job = Box<dyn FnOnce(&Worker) + Send>;

/// The compile worker a job runs on, as its job sees it: it reports the
/// stage it enters to the workers' times, under the queue's lock.
struct Worker<'a> {
    queue: &'a Mutex<Queued>,
    /// Its number in [`Queued::times`].
    number: usize,
}

impl Worker<'_> {
    /// The worker enters `stage` now.
    fn enter(&self, stage: Stage) {
        lock_queued(self.queue)
            .times
            .enter(self.number, stage, Instant::now());
    }
}

/// The compile workers' queued jobs, taken in the order of
/// [`CompileQueue`], with how many workers live to take them, and the
/// signal that wakes a worker when one is queued.
type Jobs = (Mutex<Queued>, Condvar);

/// The queued jobs and the live workers, under one lock: a job is queued
/// only while a worker lives to take it.
struct Queued {
    jobs: CompileQueue<Job>,
    workers: usize,
    /// The workers' time by stage.
    times: WorkerTimes,
}

/// The 6.0 profile DXC compiles `hlsl` for, when it goes to DXC by its
/// length or its shape tables; the same choice for the queue and the
/// compile.
fn dxc_target(hlsl: &str, profile: &str) -> Option<&'static str> {
    dxc_profile(profile).filter(|_| uses_dxc(hlsl.len(), fxc_takes(hlsl), dxc::least_bytes()))
}

/// Whether DXC compiles `hlsl` for `profile`: its target, and DXC loaded
/// (once, at the first large entry); without DXC, FXC compiles it.
fn goes_to_dxc(hlsl: &str, profile: &str) -> bool {
    dxc_target(hlsl, profile).is_some() && dxc::loaded().is_ok()
}

/// What the job of a compute program of `code_bytes` is ranked by while
/// its text is not made: its code's length for the text's, and whether DXC
/// compiles a text that long. The text is far longer and its shape tables
/// may be past FXC's, so under an `ANACONDA_DXC_LEAST_BYTES` above 1, set
/// to compare the compilers, an entry DXC compiles may be ranked and
/// counted as an FXC one.
fn rank_unlowered(code_bytes: usize) -> (usize, bool) {
    let dxc = uses_dxc(code_bytes, true, dxc::least_bytes()) && dxc::loaded().is_ok();
    (code_bytes, dxc)
}

/// Starts compiling `hlsl` for `profile` on a worker, which then runs
/// `then` on the code; its answer comes on the receiver, and the job is
/// over once it can be received or the worker stopped. Workers take
/// compute entries (`class`) first, then the shortest queued entry, so a
/// small entry does not wait behind every large one queued before it; an
/// entry DXC compiles ranks as the shortest. An entry marked urgent with
/// the returned [`Urgent`] goes before all of those.
fn aside<T: Send + 'static>(
    hlsl: Arc<str>,
    profile: &'static str,
    class: Class,
    then: impl FnOnce(Code, &Worker) -> T + Send + 'static,
) -> (Receiver<T>, JobOver, Urgent) {
    // The rank matches the compile.
    let rank = (hlsl.len(), goes_to_dxc(&hlsl, profile));
    let then = move |code, _: &str, worker: &Worker| then(code, worker);
    aside_made(move |_| Ok(hlsl), rank, true, profile, class, then)
}

/// As [`aside`], for an entry whose text the worker makes first with
/// `text`, ranked in the queue by `rank`, a text's length and whether DXC
/// compiles it: a wide compute entry, lowered off the replay thread
/// (docs/shader-draw-form.md §12.4 step 46). `then` is also given the
/// text, empty when `text` failed; that failure is the code's error.
fn aside_made<T: Send + 'static>(
    text: impl FnOnce(&Worker) -> Result<Arc<str>, String> + Send + 'static,
    rank: (usize, bool),
    held: bool,
    profile: &'static str,
    class: Class,
    then: impl FnOnce(Code, &str, &Worker) -> T + Send + 'static,
) -> (Receiver<T>, JobOver, Urgent) {
    queue_job(rank, held, class, move |worker| {
        let (code, hlsl) = match text(worker) {
            Ok(hlsl) => (compiled(&hlsl, profile, Some(worker)), hlsl),
            Err(e) => (Err(e), Arc::from("")),
        };
        then(code, &hlsl, worker)
    })
}

/// Queues `job` for the compile workers, starting them at the first one:
/// its answer comes on the receiver, as [`aside`] says. Ranked within its
/// `class` by the `length` given, its text's, its program's code's
/// ([`rank_unlowered`]) or, for a graphics state, its entries' compiled
/// code's, the shortest first, one DXC compiles (`dxc`) as the shortest;
/// the length counts as text held while it is queued when `held`.
fn queue_job<T: Send + 'static>(
    (length, dxc): (usize, bool),
    held: bool,
    class: Class,
    job: impl FnOnce(&Worker) -> T + Send + 'static,
) -> (Receiver<T>, JobOver, Urgent) {
    let jobs = JOBS.get_or_init(|| {
        let queued = Queued {
            jobs: CompileQueue::new(),
            workers: 0,
            times: WorkerTimes::default(),
        };
        let jobs = Arc::new((Mutex::new(queued), Condvar::new()));
        let cores = std::thread::available_parallelism().map_or(CORES_NOT_KNOWN, |n| n.get());
        let asked = anaconda_switch::Switches::from_env()
            .map_or(0, |switches| switches.count(COMPILE_WORKERS_SWITCH));
        let count = workers(cores, asked);
        eprintln!(
            "[graphics] {count} compile workers ({cores} cores, {COMPILE_WORKERS_SWITCH} {asked})"
        );
        for i in 0..count {
            // Counted before it starts, so its exit never counts below 0.
            let number = {
                let mut queue = lock_queued(&jobs.0);
                queue.workers += 1;
                queue.times.join(Instant::now())
            };
            let worker = jobs.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("compile {i}"))
                .spawn(move || compile_worker(&worker, number));
            if let Err(e) = spawned {
                let mut queue = lock_queued(&jobs.0);
                queue.workers -= 1;
                queue.times.leave(number, Instant::now());
                eprintln!("[graphics] cannot start a compile worker: {e}");
            }
        }
        jobs
    });
    let (done, answer, over) = reply();
    let urgent = Urgent::default();
    // The pipelines may be gone: nothing waits then.
    let job: Job = Box::new(move |worker| done.send(job(worker)));
    let (queue, queued) = &**jobs;
    // With no worker live (none started, or all stopped) `done` is
    // dropped: the job is over and the receiver says the worker stopped.
    let mut queue = lock_queued(queue);
    if queue.workers > 0 {
        let now = Instant::now();
        match held {
            true => queue
                .jobs
                .push(class, length, dxc, urgent.clone(), job, now),
            false => queue
                .jobs
                .push_unheld(class, length, dxc, urgent.clone(), job, now),
        }
        queued.notify_one();
    }
    (answer, over, urgent)
}

/// The compile workers' queue, made with the workers at the first entry
/// compiled aside.
static JOBS: OnceLock<Arc<Jobs>> = OnceLock::new();

/// The entries queued for the compile workers by class and compiler, the
/// longest one waited or has waited to be taken, and the workers' time by
/// stage; none before the first. The pipelines' counts are left `None`
/// for the caller, which holds them.
pub fn compile_queue_counts() -> CompileCounts {
    let Some(jobs) = JOBS.get() else {
        return CompileCounts::default();
    };
    let queue = lock_queued(&jobs.0);
    let now = Instant::now();
    let times = queue.times.snapshot(now);
    CompileCounts {
        queued: queue.jobs.counts(),
        queued_urgent: queue.jobs.urgent(),
        queued_wanted: queue.jobs.wanted(),
        queued_wide: queue.jobs.wide(),
        longest_wait: queue.jobs.longest_wait(now),
        queued_text_bytes: queue.jobs.text_bytes(),
        stages: times.stages,
        busy: times.busy,
        longest_busy: times.longest_busy,
        pipelines: None,
    }
}

/// The compile queue's state, also after a worker panicked holding its
/// lock: the queue and count are only changed whole under it.
fn lock_queued(queue: &Mutex<Queued>) -> std::sync::MutexGuard<'_, Queued> {
    queue
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A compile worker: takes the first queued entry ([`CompileQueue::pop`]),
/// blocking while none is queued, and runs its job:
/// compiles it and sends its answer. When it stops (a panic in the
/// compiler) and was the last, the queued jobs are dropped, so they are
/// over and their receivers say the worker stopped rather than wait for
/// ever.
fn compile_worker(jobs: &Jobs, number: usize) {
    struct Leaving<'a>(&'a Mutex<Queued>, usize);
    impl Drop for Leaving<'_> {
        fn drop(&mut self) {
            let mut queue = lock_queued(self.0);
            queue.workers -= 1;
            queue.times.leave(self.1, Instant::now());
            if queue.workers == 0 {
                let now = Instant::now();
                while queue.jobs.pop(now).is_some() {}
            }
        }
    }
    let (queue, queued) = jobs;
    let _leaving = Leaving(queue, number);
    let worker = Worker { queue, number };
    loop {
        let job = {
            let mut queue = lock_queued(queue);
            // The last job's stage ends: waiting is idle.
            queue.times.enter(number, Stage::Idle, Instant::now());
            loop {
                if let Some(job) = queue.jobs.pop(Instant::now()) {
                    break job;
                }
                queue = queued
                    .wait(queue)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        job(&worker);
    }
}

/// The cores taken when the system does not say: the rule then starts 2
/// workers, as before the switch.
const CORES_NOT_KNOWN: usize = 4;

/// The switch that sets how many compile workers start
/// ([`workers`]); 0 keeps the rule.
const COMPILE_WORKERS_SWITCH: &str = "ANACONDA_COMPILE_WORKERS";

/// Writes `hlsl` to the `ANACONDA_HLSL_DUMP` folder, if one is set, and
/// logs where; a failure is logged and nothing else changes.
fn dump(hlsl: &str, profile: &str) {
    let Some(dir) = anaconda_switch::Switches::from_env()
        .ok()
        .and_then(|s| s.text("ANACONDA_HLSL_DUMP").map(str::to_string))
    else {
        return;
    };
    // FNV-1a: a stable name for the same text across runs.
    let hash = hlsl.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    let path = std::path::Path::new(&dir).join(format!("{profile}-{hash:016x}.hlsl"));
    match std::fs::write(&path, hlsl) {
        Ok(()) => eprintln!("[graphics] HLSL written to {}", path.display()),
        Err(e) => eprintln!("[graphics] cannot write {}: {e}", path.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_queue::STATE_AT_ONCE_BYTES;
    use crate::gpu::timeline::tests::warp;
    use anaconda_harness::require_gpu;
    use anaconda_memory::SLOW_CALLING_CREATE;
    use anaconda_pipeline::OPAQUE;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

    /// What this proves (§12.4 step 105): once a create on the calling
    /// thread was slow, the state of a small plain pipeline whose entries
    /// are compiled is a compile worker's job, taken before the compute
    /// entries. One waited for, as at creation, is made in line all the
    /// same, and a later ask finds that one. With no slow create, a plain
    /// state is a worker's when the code of its entries, the setup geometry
    /// one too, is past the bound added up. The time of a create in line is
    /// counted, as the slow ones are told by it: the driver's alone, not
    /// that of reading the texts for a refusal. On WARP.
    #[test]
    fn a_plain_state_is_a_workers_after_a_slow_create_or_past_the_bound() {
        const VERTEX: &str = "float4 main(uint n : SV_VertexID) : SV_Position { return n; }";
        let gpu = require_gpu!(warp());
        let mut draws = DrawPipelines::new(gpu.device().clone());
        let text = |hlsl| Some(Arc::new(ShaderText::new(hlsl)));
        let texts: Texts = [
            text(VERTEX),
            text("a setup geometry entry, in one key alone"),
            text("float4 main() : SV_Target { return 1; }"),
            None,
        ];
        let [vertex, geometry, pixel, _] =
            texts.each_ref().map(|text| text.as_ref().map(|t| t.id()));
        let key = |topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE| -> PipelineKey {
            let targets = vec![DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32];
            let sizes = [0, topology.0 as u32, 1];
            (
                vertex.unwrap(),
                None,
                pixel,
                targets,
                sizes,
                OPAQUE,
                None,
                [false; 2],
            )
        };
        let [triangles, points, mut lines] = [
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
        ]
        .map(key);
        let finish = |draws: &mut DrawPipelines, key: &PipelineKey, wait| {
            draws.finish(key, &texts, None, wait, &mut Vec::new())
        };
        assert_eq!(finish(&mut draws, &triangles, true), Ok(Some(0)));
        assert!(draws.calling_creates.longest > Duration::ZERO);
        assert!(draws.draw_driver.total > Duration::ZERO);
        draws.calling_creates.slow = 1;
        assert_eq!(finish(&mut draws, &points, false), Ok(None), "aside");
        let tier = draws.states[&points].urgent().map(Urgent::tier);
        assert_eq!(tier, Some(Tier::DrawRefused));
        assert_eq!(finish(&mut draws, &points, true), Ok(Some(1)));
        assert_eq!(draws.calling_creates.count, 2, "both made in line");
        assert!(draws.states.is_empty());
        assert_eq!(finish(&mut draws, &points, false), Ok(Some(1)), "found");
        draws.calling_creates.slow = 0;
        lines.1 = geometry;
        // No code the driver takes: only its size is looked at here, past
        // the bound with all three entries and not with any two.
        let a_third: Blob = Ok(vec![0; STATE_AT_ONCE_BYTES / 3 + 1].into());
        for (id, profile) in [
            (vertex, VERTEX_PROFILE),
            (geometry, GEOMETRY_PROFILE),
            (pixel, PIXEL_PROFILE),
        ] {
            let compiled = (Compile::Done(a_third.clone()), false);
            draws.compiled.insert((id.unwrap(), profile), compiled);
        }
        assert_eq!(finish(&mut draws, &lines, false), Ok(None), "past it");
        assert!(draws.states.contains_key(&lines), "no entry waited for");
        // Refused for its nine targets. Its vertex text, dropped since it
        // was compiled, takes longer to make again than a slow create.
        let rebuild = || {
            std::thread::sleep(SLOW_CALLING_CREATE);
            Some(VERTEX.to_string())
        };
        let dropped = ShaderText::rebuildable(VERTEX, Arc::new(rebuild), usize::MAX);
        dropped.id();
        anaconda_memory::shed_text();
        let mut nine_targets = triangles.clone();
        nine_targets.3 = vec![DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32; 9];
        let texts = [Some(dropped), None, texts[2].clone(), None];
        let refused = draws.finish(&nine_targets, &texts, None, true, &mut Vec::new());
        assert!(refused.is_err());
        let creates = draws.calling_creates;
        assert_eq!((creates.count, creates.slow), (3, 0), "texts not timed");
    }

    #[test]
    fn the_consoles_16_bit_depth_with_stencil_is_drawn_as_24_bit() {
        assert_eq!(host_format(XBOX_D16_UNORM_S8_UINT), 45);
        assert_eq!(host_format(119), 46);
        assert_eq!(host_format(120), 47);
        assert_eq!(host_format(55), 55, "D16_UNORM is the PC's own");
        let d16s8 = DXGI_FORMAT(XBOX_D16_UNORM_S8_UINT as i32);
        assert_eq!(host_depth_bias(-2, d16s8), -512);
        assert_eq!(host_depth_bias(i32::MAX, d16s8), i32::MAX);
        assert_eq!(host_depth_bias(-2, DXGI_FORMAT_D24_UNORM_S8_UINT), -2);
    }

    #[test]
    fn a_wide_entry_line_says_each_stage_from_when_it_was_asked() {
        let asked = Instant::now();
        let at = |ms| asked + Duration::from_millis(ms);
        let times = [asked, at(9000), at(9040), at(12_040), at(12_540)];
        assert_eq!(
            wide_entry_line(true, times, "DXC", 4096),
            "8-region entry made: waited 9000 ms, lowered 40 ms, compiled 3000 ms (DXC, 4096 bytes), driver 500 ms"
        );
        assert!(wide_entry_line(false, times, "FXC", 0).starts_with("8-region entry not made: "));
    }
}
