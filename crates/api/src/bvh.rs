//! The console's ray tracing structure builder, `XboxBvhBuilder` (§5 step
//! 11). Its prebuild call sized the title's result buffers at zero as a
//! stub: the title then asked its allocator for 0 bytes, hit its own int3
//! twice and kept a null result buffer (run 58). This answers sizes from
//! the inputs' triangle, box and instance counts.
//!
//! shortcut: the sizes are a generous bound, not the console's BVH layout,
//! counted as `GraphicsNotServed`; take them from the host device's
//! prebuild call, or the console's node layout, when structures are built
//! (step 6 onwards).

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};

/// Bytes of a `D3D12_RAYTRACING_GEOMETRY_DESC`.
const GEOMETRY_DESC_BYTES: usize = 0x38;
/// Bytes a bound gives each triangle, box or instance, and every structure.
const PER_ITEM: u64 = 256;
const BASE: u64 = 4096;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO`.
#[repr(C)]
#[derive(Debug, PartialEq)]
struct Prebuild {
    result: u64,
    scratch: u64,
    update_scratch: u64,
}

/// Triangles or boxes in one `D3D12_RAYTRACING_GEOMETRY_DESC`.
///
/// # Safety
/// `desc` points at a geometry description.
unsafe fn items(desc: *const u8) -> u64 {
    let u32_at = |at: usize| u64::from(unsafe { desc.add(at).cast::<u32>().read_unaligned() });
    match u32_at(0) {
        // Triangles: indices if an index format is given, else vertices.
        0 if u32_at(0x10) != 0 => u32_at(0x18) / 3,
        0 => u32_at(0x1c) / 3,
        // Boxes.
        _ => unsafe { desc.add(8).cast::<u64>().read_unaligned() },
    }
}

/// Sizes for `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`: type at
/// +0, flags +4, count +8, layout +12 (array or array of pointers), and the
/// descriptions (or instances' address) at +16.
///
/// # Safety
/// `inputs` points at the inputs, and their descriptions are readable.
unsafe fn prebuild(inputs: *const u8) -> Prebuild {
    let u32_at = |at: usize| unsafe { inputs.add(at).cast::<u32>().read_unaligned() };
    let (kind, flags, count, layout) = (u32_at(0), u32_at(4), u32_at(8), u32_at(12));
    let descs = unsafe { inputs.add(16).cast::<*const u8>().read_unaligned() };
    let n = if kind == 0 || descs.is_null() {
        // Top level: one item an instance.
        u64::from(count)
    } else {
        (0..count as usize)
            .map(|i| {
                let desc = if layout == 1 {
                    unsafe { descs.cast::<*const u8>().add(i).read_unaligned() }
                } else {
                    unsafe { descs.add(i * GEOMETRY_DESC_BYTES) }
                };
                if desc.is_null() {
                    0
                } else {
                    unsafe { items(desc) }
                }
            })
            .sum()
    };
    let round = |b: u64| b.div_ceil(256) * 256;
    let scratch = round(BASE + n * PER_ITEM / 2);
    Prebuild {
        result: round(BASE + n * PER_ITEM),
        scratch,
        // ALLOW_UPDATE.
        update_scratch: if flags & 1 != 0 { scratch } else { 0 },
    }
}

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(this,
/// inputs, stream, info)`.
extern "win64" fn prebuild_info(
    _this: *const u8,
    inputs: *const u8,
    _stream: *const u8,
    info: *mut Prebuild,
) {
    if inputs.is_null() || info.is_null() {
        return;
    }
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    // SAFETY: the title's inputs and out block.
    unsafe { info.write_unaligned(prebuild(inputs)) };
}

fn is_prebuild(name: &str) -> bool {
    name.split_once('!').is_some_and(|(_, f)| {
        f.starts_with("?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@")
    })
}

/// Serves the builder's prebuild call.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if is_prebuild(&slot.name) {
            // SAFETY: the method's signature; it lives as long as the program.
            unsafe { table.insert(&slot.name, prebuild_info as *const ()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_58s_cube_gets_room_and_update_scratch() {
        // Run 58's inputs: bottom level, ALLOW_UPDATE, one triangle
        // description right after the inputs, 36 R16 indices, 8 vertices.
        let mut b = [0u8; 0x18 + GEOMETRY_DESC_BYTES];
        b[0] = 1;
        b[4] = 1;
        b[8] = 1;
        let desc = b.as_ptr() as usize + 0x18;
        b[16..24].copy_from_slice(&desc.to_le_bytes());
        b[0x18 + 0x10] = 0x39;
        b[0x18 + 0x14] = 6;
        b[0x18 + 0x18] = 36;
        b[0x18 + 0x1c] = 8;
        let p = unsafe { prebuild(b.as_ptr()) };
        assert_eq!(p.result, 4096 + 12 * 256);
        assert_eq!(p.scratch, 4096 + 12 * 128);
        assert_eq!(p.update_scratch, p.scratch);
        assert_eq!(p.result % 256, 0);
    }

    #[test]
    fn top_level_counts_instances_and_no_update_without_the_flag() {
        let mut b = [0u8; 24];
        b[8] = 10;
        b[16] = 0x40; // an instances address, not read
        let p = unsafe { prebuild(b.as_ptr()) };
        assert_eq!(p.result, 4096 + 2560);
        assert_eq!(p.update_scratch, 0);
    }

    #[test]
    fn only_the_prebuild_method_is_served() {
        assert!(is_prebuild("xboxbvhbuilder.dll!?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z"));
        assert!(!is_prebuild(
            "xboxbvhbuilder.dll!?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z"
        ));
    }
}
